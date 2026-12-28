import time
from unittest.mock import Mock

import numpy as np
import pytest
from shapely.geometry.polygon import Polygon

from app import detector, state


def test_load_classes_populates_classes_and_colors():
    detector.classes = None
    detector.COLORS = None
    detector.load_classes()
    assert detector.classes is not None
    assert len(detector.classes) == 80
    assert detector.classes[0] == 'person'
    assert detector.COLORS.shape == (80, 3)


class TestLetterbox:
    def test_square_output(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        padded, ratio, (pad_left, pad_top) = detector.letterbox(img, detector.INPUT_SIZE)
        assert padded.shape[:2] == (detector.INPUT_SIZE, detector.INPUT_SIZE)

    def test_wide_frame_pads_vertically_only(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)  # 16:9
        padded, ratio, (pad_left, pad_top) = detector.letterbox(img, detector.INPUT_SIZE)
        assert pad_left == 0
        assert pad_top > 0

    def test_tall_frame_pads_horizontally_only(self):
        img = np.zeros((1280, 720, 3), dtype=np.uint8)  # 9:16
        padded, ratio, (pad_left, pad_top) = detector.letterbox(img, detector.INPUT_SIZE)
        assert pad_top == 0
        assert pad_left > 0


class TestGetImageDifference:
    def test_identical_frames_are_zero(self):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        assert detector.get_image_difference(img, img.copy()) == 0.0

    def test_different_shapes_are_one(self):
        a = np.zeros((100, 100, 3), dtype=np.uint8)
        b = np.zeros((50, 50, 3), dtype=np.uint8)
        assert detector.get_image_difference(a, b) == 1.0

    def test_different_frames_are_between_zero_and_one(self):
        a = np.zeros((100, 100, 3), dtype=np.uint8)
        b = np.full((100, 100, 3), 255, dtype=np.uint8)
        diff = detector.get_image_difference(a, b)
        assert 0.0 < diff <= 1.0


def test_run_inference_filters_candidates_and_maps_boxes(monkeypatch):
    out = np.zeros((1, 84, 3), dtype=np.float32)
    out[0, :4, :] = np.array([208, 208, 80, 40])[:, None]
    out[0, 4, :] = [0.5, 0.6, 0.25]
    out[0, 6, 1] = 0.75
    net = Mock()
    net.forward.return_value = out
    monkeypatch.setattr(detector, 'net', net)
    frame = np.zeros((104, 208, 3), dtype=np.uint8)

    assert detector.run_inference(frame) == [
        {'class_id': 2, 'confidence': 0.75, 'box': [84, 42, 40, 20]},
    ]
    out[0, 4:, 1] = 0
    assert detector.run_inference(frame) == []


def test_nms_only_suppresses_duplicates_of_same_class(monkeypatch):
    out = np.zeros((1, 84, 3), dtype=np.float32)
    out[0, :4, :] = np.array([208, 208, 80, 40])[:, None]
    out[0, 5, 0] = 0.95
    out[0, 4, 1:] = [0.85, 0.75]
    net = Mock()
    net.forward.return_value = out
    monkeypatch.setattr(detector, 'net', net)
    results = detector.run_inference(np.zeros((416, 416, 3), dtype=np.uint8))
    assert [det['class_id'] for det in results] == [1, 0]


def test_crop_clips_edges_and_keeps_black_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr(state, 'OUTPUT_DIR', tmp_path)
    monkeypatch.setattr(detector, 'classes', ['person'])
    write = Mock(return_value=True)
    monkeypatch.setattr(detector.cv2, 'imwrite', write)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    detector.save_bounded_image(frame, 0, 0.9, -3, -2, 4, 12)
    detector.save_bounded_image(frame, 0, 0.9, -5, 1, -2, 4)
    write.assert_called_once()
    assert write.call_args.args[1].shape == (10, 4, 3)


def test_process_frame_continues_after_camera_error(monkeypatch):
    cameras = [{'label': name} for name in ('bad', 'stale', 'missing', 'ok')]
    monkeypatch.setattr(state, 'config', {'streams': cameras})
    now = detector.time.monotonic()
    monkeypatch.setattr(state, 'frame_times', {'bad': now, 'stale': now - 60, 'ok': now})
    monkeypatch.setattr(state, 'framebuffer', {'bad': 1, 'stale': 3, 'missing': 4, 'ok': 2})
    monkeypatch.setattr(state, 'stats', {})
    monkeypatch.setattr(state, 'stopProcess', False)
    monkeypatch.setattr(detector.time, 'sleep', lambda _: setattr(state, 'stopProcess', True))
    monkeypatch.setattr(detector, 'detect', Mock(side_effect=[ValueError('bad frame'), 'result']))
    detector.processFrame()
    assert detector.detect.call_count == 2
    assert state.framebuffer['ok_framed'] == 'result'
    assert state.stats['images_processed'] == 1


class TestApplyAlarmPolicy:
    def setup_method(self):
        detector.notified = []
        detector.classes = ['person', 'bottle']

    def _det(self, class_id=0, confidence=0.9, box=(100, 100, 20, 20)):
        return {'class_id': class_id, 'confidence': confidence, 'box': list(box)}

    def test_ignored_class_is_not_alerted(self):
        decisions = detector.apply_alarm_policy('cam1', [self._det(class_id=1)], None)
        assert decisions[0]['status'] == 'ignored'

    def test_no_polygon_alerts_immediately(self):
        decisions = detector.apply_alarm_policy('cam1', [self._det()], None)
        assert decisions[0]['status'] == 'alert'

    def test_point_inside_polygon_alerts(self):
        polygon = Polygon([(0, 0), (0, 500), (500, 500), (500, 0)])
        decisions = detector.apply_alarm_policy('cam1', [self._det()], polygon)
        assert decisions[0]['status'] == 'alert'

    def test_point_outside_polygon_is_not_alerted(self):
        polygon = Polygon([(0, 0), (0, 10), (10, 10), (10, 0)])
        decisions = detector.apply_alarm_policy('cam1', [self._det()], polygon)
        assert decisions[0]['status'] == 'outside_zone'

    def test_min_height_is_inclusive_and_small_boxes_do_not_consume_antispam(self):
        detections = [self._det(box=(100, 100, 20, h)) for h in (19.9, 20)]
        decisions = detector.apply_alarm_policy('cam1', detections, None, min_box_height_px=20)
        assert [d['status'] for d in decisions] == ['too_small', 'alert']

    def test_feet_inside_center_outside(self):
        zone = Polygon([(0, 115), (200, 115), (200, 150), (0, 150)])
        det = self._det()
        assert detector.apply_alarm_policy('cam1', [det], zone)[0]['status'] == 'outside_zone'
        decision, = detector.apply_alarm_policy('cam1', [det], zone, zone_anchor='bottom_center')
        assert decision['status'] == 'alert'
        assert decision['point'] == (110, 120)
        assert detector.notified[0]['point'] == (110, 110)

    def test_feet_outside_center_inside(self):
        zone = Polygon([(0, 0), (200, 0), (200, 115), (0, 115)])
        det = self._det()
        decision, = detector.apply_alarm_policy('cam1', [det], zone, zone_anchor='bottom_center')
        assert decision['status'] == 'outside_zone'
        assert detector.apply_alarm_policy('cam1', [det], zone)[0]['status'] == 'alert'

    def test_bottom_beyond_frame_uses_last_pixel_without_changing_antispam(self):
        zone = Polygon([(0, 115), (200, 115), (200, 120), (0, 120)])
        det = self._det(box=(100, 90, 20, 40))
        decision, = detector.apply_alarm_policy(
            'cam1', [det], zone, zone_anchor='bottom_center', frame_height=120,
        )
        assert decision['point'] == (110, 119)
        assert decision['status'] == 'alert'
        assert detector.notified[0]['point'] == (110, 110)

    def test_failed_alarm_retries_without_losing_old_antispam(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(state, 'config', {'tg_chat': 42})
        monkeypatch.setattr(state, 'stats', {})
        monkeypatch.setattr(state, 'stopDetection', False)
        frame = np.zeros((160, 160, 3), dtype=np.uint8)
        monkeypatch.setattr(state, 'framebuffer', {'cam1': frame})
        monkeypatch.setattr(detector, 'net', object())
        monkeypatch.setattr(detector, 'COLORS', np.ones((1, 3)))
        monkeypatch.setattr(detector, 'run_inference', Mock(return_value=[self._det()]))
        monkeypatch.setattr(detector.cv2, 'imwrite', Mock(side_effect=[False, True]))
        monkeypatch.setattr(detector, 'save_bounded_image', Mock(side_effect=OSError('crop failure')))
        send = Mock()
        monkeypatch.setattr(detector.notifier, 'send_alarm_photo', send)
        detector.checkAlarm('cam1', 'person', (5, 5))
        with pytest.raises(OSError, match='Failed to save alarm'):
            detector.detect({'label': 'cam1'})
        assert state.get_counter('alarms') == 0
        assert 'cam1_processed' not in state.framebuffer
        send.assert_not_called()
        assert not detector.checkAlarm('cam1', 'person', (5, 5))
        detector.detect({'label': 'cam1'})
        send.assert_called_once()
        assert state.get_counter('alarms') == 1
        assert not detector.checkAlarm('cam1', 'person', (110, 110))

    def test_detect_skips_identical_frame_after_drawing(self, monkeypatch):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        monkeypatch.setattr(state, 'framebuffer', {'cam1': frame})
        monkeypatch.setattr(state, 'stopDetection', False)
        monkeypatch.setattr(detector, 'net', object())
        monkeypatch.setattr(detector, 'COLORS', np.full((1, 3), 255.0))
        infer = Mock(return_value=[self._det(box=(10, 20, 60, 60))])
        monkeypatch.setattr(detector, 'run_inference', infer)
        monkeypatch.setattr(detector, 'dispatch_alarm', Mock())

        assert detector.detect({'label': 'cam1'}).any()
        assert not state.framebuffer['cam1_processed'].any()
        state.framebuffer['cam1'] = np.zeros_like(frame)
        assert detector.detect({'label': 'cam1'}) is None
        infer.assert_called_once()

    def test_detect_applies_stream_filters_and_frame_height(self, monkeypatch):
        stream = {'label': 'cam1', 'min_box_height_px': 20, 'zone_anchor': 'bottom_center',
                  'detect_in_polygon': [(0, 115), (200, 115), (200, 120), (0, 120)]}
        monkeypatch.setattr(state, 'framebuffer', {'cam1': np.zeros((120, 200, 3), dtype=np.uint8)})
        monkeypatch.setattr(state, 'stopDetection', False)
        monkeypatch.setattr(detector, 'net', object())
        detections = [self._det(box=(10, 100, 20, 18)), self._det()]
        monkeypatch.setattr(detector, 'run_inference', lambda image: detections)
        monkeypatch.setattr(detector, 'draw_prediction', Mock())
        dispatch = Mock()
        monkeypatch.setattr(detector, 'dispatch_alarm', dispatch)

        detector.detect(stream)

        decisions = dispatch.call_args.args[3]
        assert [d['status'] for d in decisions] == ['too_small', 'alert']
        assert decisions[1]['point'] == (110, 119)

    def test_anchor_without_zone_keeps_center(self):
        decision, = detector.apply_alarm_policy('cam1', [self._det()], None, zone_anchor='bottom_center')
        assert decision['status'] == 'alert'
        assert decision['point'] == (110, 110)

    def test_repeated_detection_is_suppressed(self):
        det = self._det()
        first = detector.apply_alarm_policy('cam1', [det], None)
        second = detector.apply_alarm_policy('cam1', [det], None)
        assert first[0]['status'] == 'alert'
        assert second[0]['status'] == 'suppressed'

    def test_ignored_class_does_not_consume_antispam_state(self):
        # Игнорируемый класс не должен звать checkAlarm — иначе он "съест"
        # антиспам-слот того же класса/точки для будущей неигнорируемой детекции.
        detector.classes = ['bottle']
        detector.apply_alarm_policy('cam1', [self._det(class_id=0)], None)
        assert detector.notified == []


    def test_outside_zone_does_not_consume_antispam_state(self):
        # Объект вне зоны не должен занимать антиспам-слот — иначе при входе
        # в зону в пределах 30px первая тревога была бы подавлена.
        polygon = Polygon([(0, 0), (0, 10), (10, 10), (10, 0)])
        detector.apply_alarm_policy('cam1', [self._det()], polygon)
        assert detector.notified == []


class TestCheckAlarm:
    def setup_method(self):
        detector.notified = []

    def test_same_object_same_spot_is_suppressed_within_window(self):
        assert detector.checkAlarm('cam1', 'person', (100, 100)) is True
        assert detector.checkAlarm('cam1', 'person', (100, 100)) is False

    def test_different_camera_is_not_suppressed(self):
        assert detector.checkAlarm('cam1', 'person', (100, 100)) is True
        assert detector.checkAlarm('cam2', 'person', (100, 100)) is True

    def test_far_enough_point_is_not_suppressed(self):
        assert detector.checkAlarm('cam1', 'person', (100, 100)) is True
        assert detector.checkAlarm('cam1', 'person', (200, 200)) is True

    def test_outside_window_is_not_suppressed(self):
        now = time.time()
        detector.notified = [
            {'cam': 'cam1', 'name': 'person', 'point': (100, 100), 'time': now - 301},
        ]
        assert detector.checkAlarm('cam1', 'person', (100, 100)) is True


class TestResumeIfExpired:
    def _run(self, monkeypatch, stop, until):
        sent = []
        monkeypatch.setattr(detector.notifier, 'send_text', lambda chat, text: sent.append(chat))
        monkeypatch.setattr(state, 'config', {'tg_chat': 42})
        monkeypatch.setattr(state, 'stopDetection', stop)
        monkeypatch.setattr(state, 'detection_paused_until', until)
        detector.resume_if_expired()
        return sent

    def test_expired_pause_resumes_and_notifies(self, monkeypatch):
        assert self._run(monkeypatch, True, time.time() - 1) == [42]
        assert state.stopDetection is False
        assert state.detection_paused_until is None

    def test_active_pause_stays(self, monkeypatch):
        assert self._run(monkeypatch, True, time.time() + 60) == []
        assert state.stopDetection is True

    def test_indefinite_pause_stays(self, monkeypatch):
        assert self._run(monkeypatch, True, None) == []
        assert state.stopDetection is True
