import threading
from unittest.mock import Mock

import pytest

from app import state, stream


@pytest.fixture(autouse=True)
def cameras(monkeypatch):
    monkeypatch.setattr(state, 'config', {
        'streams': [{'label': 'cam1', 'url': 'rtsp://x'}],
        'stream_startup_delay_s': 0,
    })
    monkeypatch.setattr(state, 'framebuffer', {})
    monkeypatch.setattr(state, 'frame_times', {})
    yield
    stream.stop()


def test_reload_cancels_pending_timer_and_previous_generation(monkeypatch):
    started = threading.Event()

    def fake_process(name, url, stop, delay):
        started.set()
        stop.wait()

    monkeypatch.setattr(stream, 'processStream', fake_process)
    stream.loadStreams()
    assert started.wait(1)
    first, = stream._stream_threads
    started.clear()
    stream.loadStreams(delay=60)
    timer = stream._restart_timer
    stream.loadStreams()
    assert started.wait(1)
    timer.function(*timer.args)  # cancel() may race with dispatch
    assert len(stream._stream_threads) == 1
    assert not first.is_alive()


def test_stagger_does_not_block_start_or_stop(monkeypatch):
    state.config['streams'].append({'label': 'cam2', 'url': 'rtsp://y'})
    state.config['stream_startup_delay_s'] = 60
    opened = threading.Event()
    cap = Mock()
    cap.isOpened.return_value = False
    cap.release.side_effect = opened.set
    make = Mock(return_value=cap)
    monkeypatch.setattr(stream, '_make_cap', make)
    stream.loadStreams()
    assert opened.wait(1)
    workers = list(stream._stream_threads)
    assert len(workers) == 2
    stream.stop()
    assert not any(t.is_alive() for t in workers)
    make.assert_called_once_with('rtsp://x')


def test_read_returning_after_reload_cannot_publish(monkeypatch):
    reading, resume = threading.Event(), threading.Event()

    def read():
        reading.set()
        resume.wait(3)
        return True, 'old'

    cap = Mock(read=read)
    monkeypatch.setattr(stream, '_make_cap', lambda url: cap)
    stream.loadStreams()
    assert reading.wait(1)
    worker, = stream._stream_threads
    stream.loadStreams(delay=60)
    resume.set()
    worker.join(1)
    assert not worker.is_alive()
    assert not state.framebuffer and not state.frame_times
    cap.release.assert_called_once()


def test_first_failure_then_successful_reconnect(monkeypatch):
    cap = Mock()
    cap.isOpened.side_effect = [False, True]
    cap.read.return_value = True, 'new'
    monkeypatch.setattr(stream, '_make_cap', lambda url: cap)
    monkeypatch.setattr(state, 'stats', {})
    event = Mock()
    event.is_set.side_effect = [False, False, False, True]

    def wait(delay):
        expected = 'offline' if delay else 'connecting'
        assert state.camera_health('cam1')['status'] == expected
        return False

    event.wait.side_effect = wait
    stream.processStream('cam1', 'rtsp://x', event, 0)
    assert state.framebuffer['cam1'] == 'new'
    assert state.camera_health('cam1')['status'] == 'online'
