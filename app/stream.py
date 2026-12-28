import os
import cv2
import threading
import time

from app import state
from app.state import RTSP_TIMEOUT_MS

# RTSP timeouts (calibration knobs). READ = per-frame stall detection: lower = faster death
# detection, but too low false-trips on a slow-delivering camera. OPEN is looser because a
# slow-handshaking camera/NVR needs more room to complete DESCRIBE/SETUP/PLAY before the first frame.
RTSP_OPEN_TIMEOUT_MS = 10000

# Force RTSP over TCP; timeout (µs) prevents VideoCapture() from blocking on a dead link.
# FFmpeg 5.x renamed the RTSP socket option stimeout->timeout; the old name is ignored (default 30s).
# discardcorrupt: drop partially-decoded frames (lost mid-frame slice) instead of returning them
# half-smeared — read() gives ret=False for those, so the reconnect/skip logic handles them cleanly.
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = (
    f'rtsp_transport;tcp|timeout;{RTSP_TIMEOUT_MS * 1000}|fflags;discardcorrupt'
)

_stream_threads: list = []
_stop = threading.Event()
_request_lock = threading.Lock()
_load_lock = threading.Lock()
_restart_timer = None


def _make_cap(url):
    """Open VideoCapture with RTSP open/read timeouts.
    Timeouts must go through the constructor params: cap.set() after open does NOT
    reach the FFmpeg interrupt callback (that's why reads hung for the default 30s)."""
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_OPEN_TIMEOUT_MS,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_TIMEOUT_MS,
    ])


def _reconnect_delay(attempt):
    """Exponential backoff: 5s, 10s, 20s, 40s, capped at 60s."""
    return min(5 * (2 ** attempt), 60)


def processStream(name, url, stop_event, startup_delay):
    # Keep the generation's buffer even if a blocking read outlives reload.
    frames, times = state.framebuffer, state.frame_times
    if stop_event.wait(startup_delay):
        return
    state.logger.debug(f'processStream thread started: {name}')

    err = 0
    reconnect_attempt = 0
    ever_connected = False
    cap = _make_cap(url)
    try:
        while not stop_event.is_set():
            if not cap.isOpened():
                cap.release()
                delay = _reconnect_delay(reconnect_attempt)
                reconnect_attempt += 1
                if not ever_connected:
                    times[name] = None
                    state.logger.warning(
                        'Stream %s: initial connection failed (attempt %d), retrying in %ds',
                        name, reconnect_attempt, delay,
                    )
                    state.increase_counter('stream_connect_failures')
                else:
                    state.logger.warning('Stream %s: cap not opened, reconnecting in %ds...', name, delay)
                    state.increase_counter('stream_resets')
                err = 0
                if stop_event.wait(delay):
                    break
                cap = _make_cap(url)
                continue
            read_start = time.monotonic()
            ret, frame = cap.read()
            if stop_event.is_set():
                break
            if ret:
                err = 0
                reconnect_attempt = 0
                ever_connected = True
                frames[name] = frame
                times[name] = time.monotonic()
            else:
                err += 1
                # A read that blocked ~the full timeout is a real stall: the interrupt
                # callback aborted FFmpeg mid-RTP-packet, so the cap is desynced and keeps
                # yielding "Too short data"/corrupt macroblocks. Reopening is the only fix —
                # don't keep reading the broken handle.
                stalled = (time.monotonic() - read_start) * 1000 >= RTSP_TIMEOUT_MS * 0.8
                if stalled or err > 20:
                    reason = 'read timeout, desynced' if stalled else '%d consecutive errors' % err
                    state.logger.warning('Stream %s: %s, reconnecting...', name, reason)
                    cap.release()
                    err = 0
                    # stream_resets is counted by the not-cap.isOpened() branch on the next
                    # iteration; release here and let it handle backoff + reopen + counting.
                else:
                    if err % 10 == 1:
                        state.logger.debug('Stream %s: no frame (err=%d)', name, err)
                    stop_event.wait(0.5)
    finally:
        cap.release()
        state.logger.debug(f'Released VideoCapture: {name}')


def _join_workers():
    deadline = time.monotonic() + RTSP_TIMEOUT_MS / 1000 + 2
    for t in _stream_threads:
        t.join(timeout=max(0, deadline - time.monotonic()))
        if t.is_alive():
            state.logger.warning('Stream %s: old thread did not stop in time', t.name)
    _stream_threads.clear()


def _start_workers(event):
    with _load_lock:
        if event.is_set():
            return
        _join_workers()
        delay = state.config.get('stream_startup_delay_s', 2)
        for i, s in enumerate(state.config['streams']):
            if event.is_set():
                break
            t = threading.Thread(
                target=processStream, name=s['label'],
                args=(s['label'], s['url'], event, i * delay), daemon=True,
            )
            t.start()
            _stream_threads.append(t)


def _cancel():
    _stop.set()
    if _restart_timer is not None:
        _restart_timer.cancel()


def loadStreams(delay=0):
    global _stop, _restart_timer
    # Config saves must not wait for a previous timer joining blocked reads.
    with _request_lock:
        _cancel()
        _stop = event = threading.Event()
        state.framebuffer = {}
        state.frame_times = {}
        if delay:
            _restart_timer = threading.Timer(delay, _start_workers, args=(event,))
            _restart_timer.daemon = True
            _restart_timer.start()
            return
    _start_workers(event)


def stop():
    with _request_lock:
        _cancel()
        with _load_lock:
            _join_workers()
