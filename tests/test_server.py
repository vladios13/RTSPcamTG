import asyncio
import json
from types import SimpleNamespace

import pytest

from app import server, state


@pytest.mark.parametrize('camera', [
    {'min_box_height_px': value} for value in (-1, True, 2.5, '20', None)
] + [{'zone_anchor': 'feet'}, {'zone_anchor': None}, None])
def test_invalid_filter_rejected_before_save(camera, monkeypatch):
    monkeypatch.setattr(server, '_schedule_streams_reload', lambda: pytest.fail('unexpected reload'))
    monkeypatch.setattr(state, 'config', {})
    request = SimpleNamespace(json={'streams': [{}, camera]})
    assert asyncio.run(server.configSave(request)).status == 400
    assert state.config == {}


def test_save_camera_filters_and_legacy_stream(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, '_schedule_streams_reload', lambda: None)
    monkeypatch.setattr(server, '_restart_bot', lambda: None)
    monkeypatch.setattr(state, 'config', {})
    config = {'streams': [{'label': 'old'}, {'label': 'new', 'min_box_height_px': 20,
                                           'zone_anchor': 'bottom_center'}]}
    assert asyncio.run(server.configSave(SimpleNamespace(json=config))).status == 200
    assert json.loads((tmp_path / 'config.json').read_text()) == config
