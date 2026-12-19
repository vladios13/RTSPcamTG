import json
import logging
import sys

from app import state


def test_init_discards_only_invalid_camera_filters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state, 'config', {})
    monkeypatch.setattr(state, 'logger', logging.Logger('test-init'))
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    streams = [
        {'label': 'a', 'min_box_height_px': -1, 'zone_anchor': 'bottom_center'},
        {'label': 'b', 'min_box_height_px': 20, 'zone_anchor': 'unknown'},
        {'label': 'legacy'},
    ]
    (tmp_path / 'config.json').write_text(json.dumps({'streams': streams}))

    try:
        state.init()
        assert state.config['streams'] == [
            {'label': 'a', 'zone_anchor': 'bottom_center'},
            {'label': 'b', 'min_box_height_px': 20},
            {'label': 'legacy'},
        ]
    finally:
        for handler in state.logger.handlers:
            handler.close()
