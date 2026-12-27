import asyncio
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape
from sanic import Sanic, response
from sanic.response import html
import cv2
import json
from threading import Lock, Timer

from app import notifier
from app import stream
from app import state
from app.i18n import languages, t
from app.utils import zero_division


env = Environment(
    loader=FileSystemLoader('templates'),
    autoescape=select_autoescape(['html', 'xml', 'tpl', 'j2'])
)
env.globals['t'] = t
env.globals['languages'] = languages


def template(tpl, **kwargs):
    t = env.get_template(tpl)
    return html(t.render(kwargs))


app = Sanic('RTSPcamTG')

app.static('/static', './static', name='static')
app.static('/alarm-files', './alarm', name='alarm_files')


@app.route('/')
async def mainList(request):
    filtered = {k: v for k, v in state.framebuffer.items() if not k.endswith(('_processed', '_framed'))}
    return template(
        'index.html',
        images=filtered,
        alarms=state.get_counter('alarms'),
        processed=state.get_counter('images_processed'),
        skipped=state.get_counter('images_skipped'),
        avg=zero_division(state.get_counter('images_time'), state.get_counter('images_processed')),
        skip_avg=zero_division(state.get_counter('skipped_time'), state.get_counter('images_skipped')),
        diff_avg=zero_division(state.get_counter('total_skip_diff'), state.get_counter('images_skipped')),
        diff_avg2=zero_division(state.get_counter('total_diff'), state.get_counter('total_processed')),
        total=state.get_counter('images_time'),
        stream_resets=state.get_counter('stream_resets'),
        connect_failures=state.get_counter('stream_connect_failures'),
        size=state.get_size(),
    )


@app.route('/video/<tag>')
async def videoPage(request, tag):
    return template('video.html', tag=tag)


@app.route('/config')
async def configPage(request):
    return template('config.html')


@app.route('/config.json')
async def configJson(request):
    return response.json(state.config)


_bot_restart_lock = Lock()
_stream_restart_timer = None


def _schedule_streams_reload():
    global _stream_restart_timer
    state.stopStreams = True
    if _stream_restart_timer is not None:
        _stream_restart_timer.cancel()
    _stream_restart_timer = Timer(5, stream.loadStreams)
    _stream_restart_timer.daemon = True
    _stream_restart_timer.start()


def _restart_bot():
    with _bot_restart_lock:
        notifier.stop()
        notifier.initBot()
        notifier.begin()


@app.post('/config.save')
async def configSave(request):
    if state.config_incomplete:
        return response.json({'error': 'Incomplete configuration: fix config.json and restart'}, status=409)
    bb = request.json
    if not isinstance(bb, dict) or not isinstance(bb.get('streams'), list):
        return response.json({'error': 'invalid config'}, status=400)
    labels = set()
    for i, camera in enumerate(bb['streams']):
        if not isinstance(camera, dict):
            return response.json({'error': f'invalid streams[{i}]'}, status=400)
        error = state.invalid_camera_field(camera, labels)
        if error:
            return response.json({'error': f'invalid streams[{i}].{error}'}, status=400)
        labels.add(camera['label'])
        for field in state.invalid_filter_fields(camera):
            return response.json({'error': f'invalid streams[{i}].{field}'}, status=400)
    lang = bb.get('lang')
    if lang is not None and (not isinstance(lang, str) or lang not in languages()):
        return response.json({'error': 'unknown lang'}, status=400)
    state.logger.info('config.save: %d stream(s)', len(labels))
    state.config = bb

    _schedule_streams_reload()

    await asyncio.to_thread(_restart_bot)

    with open('config.json', 'w') as file:
        file.write(json.dumps(state.config, indent=2, ensure_ascii=False))

    return response.json(bb)


@app.route('/favicon.ico')
async def favicon(request):
    return response.empty(status=204)


def _jpeg_response(frame, extra_headers=None):
    ok, jpg = cv2.imencode('.jpg', frame)
    if not ok:
        return response.html('No image', status=404)
    headers = {'Cache-Control': 'no-store'}
    if extra_headers:
        headers.update(extra_headers)
    return response.raw(jpg.tobytes(), content_type='image/jpeg', headers=headers)


@app.route('/snapshot/<tag>')
async def snapshot(request, tag):
    frame = state.framebuffer.get(tag)
    if frame is None:
        return response.html('No image', status=404)
    frame = frame.copy()
    for s in state.config['streams']:
        if s['label'] == tag and s.get('detect_in_polygon'):
            ctr = np.array(s['detect_in_polygon']).reshape((-1, 1, 2)).astype(np.int32)
            cv2.drawContours(frame, [ctr], -1, (0, 255, 0), 3)
    return _jpeg_response(frame)


@app.route('/snapshot/raw/<tag>')
async def snapshot_raw(request, tag):
    frame = state.framebuffer.get(tag)
    if frame is None:
        return response.html('No image', status=404)
    frame = frame.copy()
    h, w = frame.shape[:2]
    return _jpeg_response(frame, {'X-Frame-Width': str(w), 'X-Frame-Height': str(h)})


@app.route('/api/stats')
async def api_stats(request):
    return response.json({
        'alarms': state.get_counter('alarms'),
        'processed': state.get_counter('images_processed'),
        'skipped': state.get_counter('images_skipped'),
        'avg': zero_division(state.get_counter('images_time'), state.get_counter('images_processed')),
        'skip_avg': zero_division(state.get_counter('skipped_time'), state.get_counter('images_skipped')),
        'diff_avg': zero_division(state.get_counter('total_skip_diff'), state.get_counter('images_skipped')),
        'diff_avg2': zero_division(state.get_counter('total_diff'), state.get_counter('total_processed')),
        'total': state.get_counter('images_time'),
        'stream_resets': state.get_counter('stream_resets'),
        'connect_failures': state.get_counter('stream_connect_failures'),
        'size': state.get_size(),
        'streams': [k for k in state.framebuffer if not k.endswith(('_processed', '_framed'))],
    })


@app.route('/about')
async def about_page(request):
    return template('about.html')


@app.route('/movement')
async def movement_page(request):
    return template('movement.html')


@app.route('/api/movement')
async def api_movement(request):
    result = {}
    for cam, entries in state.frame_stats.items():
        # Downsample: max 300 points per camera
        step = max(1, len(entries) // 300)
        sampled = entries[::step]
        result[cam] = [
            {'t': round(e['time'] * 1000), 'v': round(e['stat'] * 1000, 3)}
            for e in sampled
        ]
    return response.json(result)


@app.route('/api/alarms')
async def api_alarms(request):
    cam_filter = request.args.get('cam', 'all')
    try:
        offset = max(0, int(request.args.get('offset', 0)))
        limit = min(200, max(1, int(request.args.get('limit', 50))))
    except ValueError:
        return response.json({'error': 'invalid offset or limit'}, status=400)

    alarm_dir = Path('alarm')
    all_files = []
    cams = []

    if alarm_dir.exists():
        cam_dirs = sorted([d for d in alarm_dir.iterdir() if d.is_dir()])
        cams = [d.name for d in cam_dirs]

        for cam_dir in cam_dirs:
            if cam_filter != 'all' and cam_dir.name != cam_filter:
                continue
            date_dirs = sorted([d for d in cam_dir.iterdir() if d.is_dir()], reverse=True)
            for date_dir in date_dirs:
                for f in sorted(date_dir.iterdir(), reverse=True):
                    if f.suffix.lower() != '.jpg':
                        continue
                    # Разбираем время из имени: 2026-03-23_22_45_08_807018.jpg
                    parts = f.stem.split('_')
                    time_str = f'{parts[1]}:{parts[2]}:{parts[3]}' if len(parts) >= 4 else ''
                    all_files.append({
                        'cam': cam_dir.name,
                        'date': date_dir.name,
                        'time': time_str,
                        'url': f'/alarm-files/{cam_dir.name}/{date_dir.name}/{f.name}',
                        '_sort': f.name,
                    })

    # Сортируем по имени файла (содержит полный timestamp) — новые первые
    all_files.sort(key=lambda x: x['_sort'], reverse=True)
    for item in all_files:
        del item['_sort']

    total = len(all_files)
    return response.json({
        'items': all_files[offset:offset + limit],
        'has_more': (offset + limit) < total,
        'cams': cams,
    })


def begin():
    # single_process=True — сервер остаётся в текущем процессе (без worker-manager fork
    # Sanic ≥ 22.9), иначе хендлеры не видят framebuffer/stats из потоков детектора.
    app.run(host='0.0.0.0', port=8000, single_process=True)
