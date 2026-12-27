import json
import logging
import sys

from app import state


def test_init_discards_only_invalid_camera_filters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state, 'config', {})
    monkeypatch.setattr(state, 'config_incomplete', False)
    monkeypatch.setattr(state, 'logger', logging.Logger('test-init'))
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    streams = [
        {'label': 'a', 'url': 'rtsp://a', 'min_box_height_px': -1, 'zone_anchor': 'bottom_center'},
        {'label': 'b', 'url': 'rtsp://b', 'min_box_height_px': 20, 'zone_anchor': 'unknown'},
        {'label': 'legacy', 'url': 'rtsp://c'},
        {'label': 'a', 'url': 'rtsp://duplicate'},
        {'label': '../outside', 'url': 'rtsp://x'},
        {'label': 'zone', 'url': 'rtsp://x', 'detect_in_polygon': [[0, 0], [1, 1]]},
    ]
    (tmp_path / 'config.json').write_text(json.dumps({'streams': streams}))

    try:
        state.init()
        assert state.config_incomplete
        assert state.config['streams'] == [
            {'label': 'a', 'url': 'rtsp://a', 'zone_anchor': 'bottom_center'},
            {'label': 'b', 'url': 'rtsp://b', 'min_box_height_px': 20},
            {'label': 'legacy', 'url': 'rtsp://c'},
        ]
    finally:
        for handler in state.logger.handlers:
            handler.close()
