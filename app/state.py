import os
import time
from sys import getsizeof
from itertools import chain
from collections import deque

import json
import logging
import logging.handlers
import sys
import threading


def total_size(o, handlers={}):
    """Returns the approximate memory footprint of an object and all of its contents."""
    dict_handler = lambda d: chain.from_iterable(d.items())
    all_handlers = {
        tuple: iter,
        list: iter,
        deque: iter,
        dict: dict_handler,
        set: iter,
        frozenset: iter,
    }
    all_handlers.update(handlers)
    seen = set()
    default_size = getsizeof(0)

    def sizeof(o):
        if id(o) in seen:
            return 0
        seen.add(id(o))
        s = getsizeof(o, default_size)
        for typ, handler in all_handlers.items():
            if isinstance(o, typ):
                s += sum(map(sizeof, handler(o)))
                break
        return s

    return sizeof(o)


framebuffer = {}
stats = {}
frame_stats = {}
start_time = time.time()

stopStreams = False
stopDetection = False
detection_paused_until = None
pause_lock = threading.Lock()
stopProcess = False


OUTPUT_DIR = 'output'
WEIGHTS_PATH = 'cfg/yolov8n.onnx'
CLASSES_PATH = 'cfg/yolov8.txt'

config = {'streams': []}
logger = logging.getLogger()


def handle_exception(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))


def invalid_filter_fields(stream):
    height = stream.get('min_box_height_px', 0)
    if type(height) is not int or height < 0:
        yield 'min_box_height_px'
    if stream.get('zone_anchor', 'center') not in ('center', 'bottom_center'):
        yield 'zone_anchor'


def init():
    """Читает config.json и настраивает логирование. Вызывается из main.py первым делом."""
    global config
    if os.path.exists('config.json'):
        with open('config.json') as f:
            try:
                config = json.load(f)
            except Exception:
                config = {'streams': []}

    logFormatter = logging.Formatter("%(asctime)s [%(threadName)-12.12s] [%(levelname)-5.5s]  %(message)s")
    logger.setLevel(getattr(logging, str(config.get('log_level', 'INFO')).upper(), logging.INFO))

    fileHandler = logging.handlers.RotatingFileHandler('camtgrtsp.log', maxBytes=10 * 1024 * 1024, backupCount=3, encoding='utf-8')
    fileHandler.setFormatter(logFormatter)
    logger.addHandler(fileHandler)

    consoleHandler = logging.StreamHandler()
    consoleHandler.setFormatter(logFormatter)
    logger.addHandler(consoleHandler)

    sys.excepthook = handle_exception

    if not isinstance(config.get('streams'), list):
        logger.warning('Invalid streams list, no cameras loaded')
        config['streams'] = []
    for stream in config['streams'][:]:
        if not isinstance(stream, dict):
            logger.warning('Skipping invalid camera entry')
            config['streams'].remove(stream)
            continue
        for field in invalid_filter_fields(stream):
            logger.warning('[%s] Invalid %s, using default', stream.get('label'), field)
            del stream[field]


def add_framestat(name, stat):
    data = []
    if name in frame_stats:
        data = frame_stats[name]
    data.append({'time': time.time(), 'stat': stat})
    # Ограничиваем буфер последними 3 часами (~2 точки/сек × 10800 сек = 21600 записей)
    frame_stats[name] = data[-21600:]


def get_size():
    return total_size(framebuffer) / (1024 * 1024)


def get_counter(name):
    return stats.get(name, 0)


def increase_counter(name, value=1):
    stats[name] = get_counter(name) + value
