import cv2
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon
import os
import os.path
import datetime
import html
import numpy as np
import time

from app import state
from app.i18n import t
from app import notifier

classes = None
# Имена классов — в нейминге ultralytics COCO (см. cfg/yolov8.txt).
# Отличия от darknet-имён YOLOv4: tvmonitor→tv, aeroplane→airplane,
# motorbike→motorcycle, pottedplant→potted plant, diningtable→dining table.
ignored_classes = [
    'tv', 'sports ball', 'bottle', 'bird', 'truck', 'bicycle', 'banana', 'surfboard',
    'refrigerator', 'sheep', 'traffic light', 'airplane', 'motorcycle', 'umbrella', 'chair',
    'boat', 'potted plant', 'fire hydrant', 'train', 'bus', 'bowl', 'cup', 'frisbee', 'bench',
    'dining table', 'suitcase', 'backpack', 'vase',
    'elephant', 'bear', 'teddy bear', 'zebra', 'giraffe', 'tennis racket', 'kite',
]

COLORS = None

notified = []
net = None   # инициализируется через init_model() при старте


def load_classes():
    """Загружает имена классов и цвета рамок. Вызывается из main.py при старте."""
    global classes, COLORS
    with open(state.CLASSES_PATH, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    COLORS = np.random.uniform(0, 255, size=(len(classes), 3))


def _get_cuda_device_count():
    """Возвращает количество доступных CUDA-устройств, 0 если CUDA недоступна.
    
    """
    if not hasattr(cv2, 'cuda'):
        return 0
    try:
        count = cv2.cuda.getCudaEnabledDeviceCount()
        return count if count > 0 else 0
    except cv2.error as e:
        state.logger.debug('CUDA probe failed: %s', e)
        return 0


def init_model():
    """Загружает YOLOv8 ONNX-модель один раз при старте. Вызывается из main.py."""
    global net
    state.logger.info('Loading YOLOv8 ONNX model: %s', state.WEIGHTS_PATH)
    net = cv2.dnn.readNetFromONNX(state.WEIGHTS_PATH)
    state.logger.info('YOLOv8 ONNX model loaded successfully')

    cuda_devices = _get_cuda_device_count()
    if cuda_devices > 0:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        state.logger.info('YOLO: CUDA backend enabled (%d device(s))', cuda_devices)
    else:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        state.logger.info('YOLO: CPU backend (CUDA unavailable)')


INPUT_SIZE = 416  # размер входа сети (совпадает с imgsz при экспорте ONNX)


def letterbox(img, new_shape=INPUT_SIZE, color=(114, 114, 114)):
    """Ресайз с сохранением пропорций и паддингом до квадрата new_shape×new_shape.

    Повторяет препроцессинг ultralytics (LetterBox), чтобы не искажать
    16:9-кадры при сжатии до квадрата. Возвращает (padded, r, (pad_left, pad_top)),
    где r — коэффициент масштаба, pad_* — смещения для обратного пересчёта боксов.
    """
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_w, new_h = round(w * r), round(h * r)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw, dh = new_shape - new_w, new_shape - new_h
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=color)
    return padded, r, (left, top)


def save_bounded_image(image, class_id, confidence, x, y, x_plus_w, y_plus_h):
    roi = image[max(0, y):max(0, y_plus_h), max(0, x):max(0, x_plus_w)]
    if not roi.size:
        return
    label = str(classes[class_id])
    dirname = os.path.join(state.OUTPUT_DIR, label, datetime.datetime.now().strftime('%Y-%m-%d'))
    os.makedirs(dirname, exist_ok=True)

    filename = (
        label + '_' +
        datetime.datetime.now().strftime('%Y-%m-%d_%H_%M_%S_%f') +
        '_conf' + '{:.2f}'.format(confidence) + '.jpg'
    )
    state.logger.debug('Saving bounding box: %s', filename)
    if not cv2.imwrite(os.path.join(dirname, filename), roi):
        state.logger.error('Failed to save crop: %s', filename)


def draw_prediction(img, class_id, confidence, x, y, x_plus_w, y_plus_h):
    label = str(classes[class_id])
    color = COLORS[class_id]
    cv2.rectangle(img, (x, y), (x_plus_w, y_plus_h), color, 3)
    cv2.putText(img, label, (x - 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 3)


def perform_alarm(name, image, alarm):
    now = datetime.datetime.now()  # часовой пояс — из TZ контейнера (docker-compose.yml)
    directory = os.path.join('alarm', name, now.strftime('%Y-%m-%d'))
    path = os.path.join(directory, now.strftime('%Y-%m-%d_%H_%M_%S_%f') + '.jpg')

    os.makedirs(directory, exist_ok=True)
    if not cv2.imwrite(path, image):
        raise OSError(f'Failed to save alarm: {path}')
    state.logger.warning('[ALARM] cam=%s objects=%d path=%s', name, len(alarm), path)
    state.increase_counter('alarms')

    timestamp_str = now.strftime('%Y-%m-%d %H:%M:%S')
    object_lines = '\n'.join('  ' + line for line in alarm)

    caption = (
        f'<b>[ALARM]</b>  <b>{html.escape(name)}</b>\n'
        f'<i>{timestamp_str}</i>\n'
        f'\n'
        f"{t('bot.detected')} ({len(alarm)}):\n"
        f'{object_lines}'
    )

    # Telegram ограничивает caption фото до 1024 символов
    if len(caption) > 1024:
        caption = caption[:1021] + '...'

    if state.config.get('tg_chat'):
        try:
            notifier.send_alarm_photo(
                chat_id=state.config['tg_chat'], photo_path=path, caption=caption,
            )
        except Exception:
            state.logger.exception('[%s] Failed to enqueue saved alarm', name)


def get_image_difference(image_1, image_2):
    """
    Нормализованная мера попиксельного различия кадров [0..1].
    0 = одинаковые кадры, больше = сильнее изменение.
    """
    if image_1.shape != image_2.shape:
        return 1.0
    diff = cv2.absdiff(image_1, image_2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY) if diff.ndim == 3 else diff
    return float(np.mean(gray)) / 255.0


def run_inference(image):
    """Гоняет YOLO по кадру, возвращает сырые детекции после NMS.

    Без рисования/zone-check/antispam/I-O. Каждый элемент —
    {'class_id', 'confidence', 'box': [x, y, w, h]} в пикселях image.
    """
    padded, ratio, (pad_left, pad_top) = letterbox(image, INPUT_SIZE)
    blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE),
                                 (0, 0, 0), True, crop=False)
    net.setInput(blob)
    # Выход YOLOv8: (1, 84, N) — 4 коорд бокса (cx,cy,w,h) + 80 class scores.
    # Без objectness (в отличие от YOLOv4). Транспонируем в (N, 84).
    out = net.forward()[0].T

    class_ids = []
    confidences = []
    boxes = []
    conf_threshold = 0.5
    nms_threshold = 0.4

    best_scores = out[:, 4:].max(axis=1)
    for idx in np.flatnonzero(best_scores > conf_threshold):
        row = out[idx]
        cx, cy, w, h = row[:4]
        # Обратный letterbox-пересчёт в пиксели исходного кадра.
        x = (cx - w / 2 - pad_left) / ratio
        y = (cy - h / 2 - pad_top) / ratio
        class_ids.append(int(row[4:].argmax()))
        confidences.append(float(best_scores[idx]))
        boxes.append([x, y, w / ratio, h / ratio])

    indices = cv2.dnn.NMSBoxesBatched(boxes, confidences, class_ids, conf_threshold, nms_threshold)

    return [
        {'class_id': class_ids[idx], 'confidence': confidences[idx], 'box': boxes[idx]}
        for idx in indices
    ]


def apply_alarm_policy(cam, detections, polygon, *, min_box_height_px=0,
                       zone_anchor='center', frame_height=None):
    """Решает, какие детекции алертить.

    Мутирует antispam-состояние через checkAlarm(), но не трогает диск/сеть.
    Возвращает детекции, дополненные 'point' и 'status':
    'ignored' | 'too_small' | 'suppressed' | 'alert' | 'outside_zone'.
    """
    decisions = []
    for det in detections:
        x, y, w, h = det['box']
        center = (round(x + w / 2), round(y + h / 2))
        zone_point = center
        if polygon is not None and zone_anchor == 'bottom_center':
            bottom = round(y + h)
            if frame_height is not None:
                bottom = min(bottom, frame_height - 1)
            zone_point = (center[0], bottom)
        alarm_object_name = str(classes[det['class_id']])

        if alarm_object_name in ignored_classes:
            state.logger.debug('Ignored: %s (in ignored_classes)', alarm_object_name)
            status = 'ignored'
        elif h < min_box_height_px:
            status = 'too_small'
        elif polygon is not None and not polygon.contains(Point(*zone_point)):
            state.logger.debug('Found %s outside detection zone, skipping', alarm_object_name)
            status = 'outside_zone'
        elif not checkAlarm(cam, alarm_object_name, center):
            status = 'suppressed'
        else:
            status = 'alert'

        decisions.append({**det, 'point': zone_point, 'status': status})
    return decisions


def dispatch_alarm(cam, orgImage, framed_image, decisions):
    """Принимает решения алертинга: сохраняет кропы и уведомляет в Telegram."""
    alerts = [dec for dec in decisions if dec['status'] == 'alert']
    if not alerts:
        return
    alarm = [f'{classes[dec["class_id"]]}: {dec["confidence"]:.2%}' for dec in alerts]
    perform_alarm(cam, framed_image, alarm)
    for dec in alerts:
        x, y, w, h = dec['box']
        try:
            save_bounded_image(orgImage, dec['class_id'], dec['confidence'],
                               round(x), round(y), round(x + w), round(y + h))
        except (OSError, cv2.error):
            state.logger.exception('[%s] Failed to save crop', cam)


def detect(stream):
    global notified
    if net is None:
        state.logger.warning('detect() called before init_model()')
        return None

    name = stream['label']
    name2 = name + '_processed'

    frames = state.framebuffer
    frame = frames.get(name)
    if frame is None or state.stopDetection:
        return None

    prev_frame = frames.get(name2)
    if prev_frame is not None:
        commutative_image_diff = get_image_difference(frame, prev_frame)
        state.increase_counter('total_diff', commutative_image_diff)
        state.increase_counter('total_processed')
        state.add_framestat(name, commutative_image_diff)

        # Порог 0.005 соответствует ~1.3/255 средней разнице пикселей
        if commutative_image_diff < 0.005:
            state.increase_counter('total_skip_diff', commutative_image_diff)
            state.logger.debug('[%s] skipping frame: diff=%.4f (below threshold)', name, commutative_image_diff)
            return None

    detections = run_inference(frame)
    # При сбое до записи тревоги повторяем кадр, сохраняя антиспам прошлых тревог.
    previous = notified.copy()
    try:
        image = _process_detections(stream, frame, detections)
    except Exception:
        notified = previous
        raise
    frames[name2] = frame
    return image


def _process_detections(stream, frame, detections):
    name = stream['label']
    polygon = None
    if stream.get('detect_in_polygon'):
        polygon = Polygon(stream['detect_in_polygon'])

    decisions = apply_alarm_policy(
        name, detections, polygon,
        min_box_height_px=stream.get('min_box_height_px', 0),
        zone_anchor=stream.get('zone_anchor', 'center'),
        frame_height=frame.shape[0],
    )

    image = frame.copy()
    for dec in decisions:
        x, y, w, h = dec['box']
        draw_prediction(image, dec['class_id'], dec['confidence'], round(x), round(y), round(x + w), round(y + h))
        if dec['status'] == 'alert':
            cv2.circle(image, dec['point'], 5, (0, 0, 255), -1)
        elif dec['status'] == 'outside_zone':
            cv2.circle(image, dec['point'], 5, (0, 255, 0), -1)

    dispatch_alarm(name, frame, image, decisions)
    return image


def checkAlarm(cam, name, point):
    """
    Антиспам алертов.

    Подавляет повторные уведомления об одном и том же объекте
    в одном месте в течение "WINDOW" секунд.
    Считается повтором если:
      - совпадает камера (cam)
      - совпадает класс объекта (name)
      - объект находится в радиусе 30px от предыдущего (Manhattan distance)

    Возвращает True если алерт нужно отправить, False если подавить.
    """
    global notified
    now = time.time()
    WINDOW = 60 * 5  # Окно антиспама: 5 минут

    notified = [a for a in notified if now - a['time'] < WINDOW]

    for alarm in notified:
        if (alarm['cam'] == cam
                and alarm['name'] == name
                and abs(alarm['point'][0] - point[0]) + abs(alarm['point'][1] - point[1]) < 30):
            state.logger.debug('Antispam: suppressed %s cam=%s at (%d,%d), repeat within %ds window',
                               name, cam, point[0], point[1], WINDOW)
            return False

    notified.append({'cam': cam, 'name': name, 'point': point, 'time': now})
    return True


def resume_if_expired():
    """Снимает временную паузу (/ustop 30m) по истечении срока и сообщает в tg_chat."""
    with state.pause_lock:
        until = state.detection_paused_until
        if not state.stopDetection or until is None or time.time() < until:
            return
        state.stopDetection = False
        state.detection_paused_until = None
    state.logger.info('Detection auto-resumed: pause expired')
    if state.config.get('tg_chat'):
        notifier.send_text(state.config['tg_chat'], t('bot.detection_auto_resumed'))


def processFrame():
    state.logger.info('processFrame started, monitoring %d stream(s)', len(state.config['streams']))
    while not state.stopProcess:
        resume_if_expired()
        for stream_cfg in state.config['streams']:
            frames = state.framebuffer
            if state.camera_health(stream_cfg['label'])['status'] == 'online':
                begin = time.monotonic()
                try:
                    framed = detect(stream_cfg)
                except Exception:
                    state.logger.exception('[%s] Detection failed', stream_cfg['label'])
                    continue
                took = time.monotonic() - begin
                if framed is not None:
                    frames[stream_cfg['label'] + '_framed'] = framed
                    state.increase_counter('images_processed')
                    state.increase_counter('images_time', took)
                    state.logger.debug('[%s] detection took: %.3fs', stream_cfg['label'], took)
                else:
                    state.increase_counter('images_skipped')
                    state.increase_counter('skipped_time', took)

        time.sleep(0.5)
    state.logger.info('processFrame exiting')
