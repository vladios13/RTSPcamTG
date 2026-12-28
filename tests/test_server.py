import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from app import server, state


def test_camera_health_and_cards_before_first_frame(monkeypatch):
    names = ['fresh', 'lost', 'waiting', 'failed']
    monkeypatch.setattr(state, 'config', {'streams': [{'label': n} for n in names]})
    monkeypatch.setattr(state, 'framebuffer', {'fresh': 1, 'lost': 2})
    monkeypatch.setattr(state, 'frame_times', {'fresh': 99.875, 'lost': 95, 'failed': None})
    monkeypatch.setattr(state, 'time', SimpleNamespace(monotonic=lambda: 100))
    data = json.loads(asyncio.run(server.api_stats(None)).body)
    assert data['streams'] == ['fresh']
    assert data['cameras'] == {
        'fresh': {'status': 'online', 'age_ms': 125},
        'lost': {'status': 'offline', 'age_ms': 5000},
        'waiting': {'status': 'connecting', 'age_ms': None},
        'failed': {'status': 'offline', 'age_ms': None},
    }
    page = asyncio.run(server.mainList(None)).body.decode()
    assert all(f'data-camera="{name}"' in page for name in names)
    assert 'data-camera="lost"' in asyncio.run(server.videoPage(None, 'lost')).body.decode()
    assert state.framebuffer['lost'] == 2


@pytest.mark.parametrize('camera', [
    {'min_box_height_px': value} for value in (-1, True, 2.5, '20', None)
] + [{'zone_anchor': 'feet'}, {'zone_anchor': None}, None, {'url': ''}]
  + [{'label': v} for v in ('', ' ', '.', '..', 'a/b', 'a\\b', 'old', 'a_framed', 'a_processed')]
  + [{'detect_in_polygon': v} for v in (
      [[0, 0], [1, 1]], [[0, 0], [1, 1], [2, 2]], [[0, 0], [0, 2], [1, '1']],
      [[0, 0], [2, 2], [2, 0], [0, 2]],
  )])
def test_invalid_camera_rejected_before_save(camera, monkeypatch):
    monkeypatch.setattr(server, '_schedule_streams_reload', lambda: pytest.fail('unexpected reload'))
    monkeypatch.setattr(state, 'config', {})
    if camera is not None:
        camera = {'label': 'new', 'url': 'rtsp://new', **camera}
    request = SimpleNamespace(json={'streams': [{'label': 'old', 'url': 'rtsp://old'}, camera]})
    assert asyncio.run(server.configSave(request)).status == 400
    assert state.config == {}


def test_incomplete_config_cannot_overwrite_skipped_cameras(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state, 'config_incomplete', True)
    path = tmp_path / 'config.json'
    original = '{"streams": [{"label": "old_framed", "url": "rtsp://old"}]}'
    path.write_text(original)
    request = SimpleNamespace(json={'streams': []})
    assert asyncio.run(server.configSave(request)).status == 409
    assert path.read_text() == original


def test_save_camera_filters_and_legacy_stream(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, '_schedule_streams_reload', lambda: None)
    monkeypatch.setattr(server, '_restart_bot', lambda: None)
    monkeypatch.setattr(state, 'config', {})
    config = {'tg_token': 'private-token', 'streams': [
        {'label': 'old', 'url': 'rtsp://user:private-password@cam'},
        {'label': 'new', 'url': 'rtsp://new', 'min_box_height_px': 20,
         'zone_anchor': 'bottom_center', 'detect_in_polygon': [[-5, 0], [10, -5], [0, 10]]},  # зону можно сдвинуть за край кадра
    ]}
    assert asyncio.run(server.configSave(SimpleNamespace(json=config))).status == 200
    assert json.loads((tmp_path / 'config.json').read_text()) == config
    assert 'config.save' in caplog.text
    assert 'private-token' not in caplog.text and 'private-password' not in caplog.text
