# RTSPcamTG

Мониторинг IP-камер по RTSP с детекцией объектов (YOLOv8) и отправкой уведомлений в Telegram. Без облачных зависимостей.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-5C3EE8?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ONNX-00FFFF?logo=onnx&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Telegram](https://img.shields.io/badge/Telegram-Bot-26A5E4?logo=telegram&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Linux-FCC624?logo=linux&logoColor=black)

## Скриншоты

<!-- Главная страница (сетка камер) -->
<!-- Лента событий -->
<!-- Редактор конфига / polygon-зоны -->

## Быстрый старт

Веса модели (`cfg/yolov8n.onnx`, ~13 МБ) уже в репозитории — скачивать отдельно не нужно.

```bash
# 1. Клонируйте репозиторий
git clone https://github.com/vladios13/RTSPcamTG.git
cd RTSPcamTG

# 2. Заполните конфиг
cp config.json.example config.json
# Откройте config.json и укажите tg_token, tg_chat и RTSP-потоки

# 3. Создайте директории для хранения детекций
mkdir -p output alarm

# 4. Запустите
docker compose build && docker compose up -d
```

Зоны детекции настраиваются через Web UI: `http://127.0.0.1:8000/config`

## Настройка

Отредактируйте `config.json` перед запуском:

```json
{
  "tg_token": "123456:ABC-DEF...",
  "tg_chat": -100123456789,
  "tg_admins": [123456789],
  "stream_startup_delay_s": 2,
  "log_level": "INFO",
  "lang": "ru",
  "streams": [
    {
      "label": "front_door",
      "url": "rtsp://user:pass@192.168.1.10/stream",
      "detect_in_polygon": [[100,200],[400,200],[400,500],[100,500]],
      "ignore": []
    }
  ]
}
```

`detect_in_polygon` — список точек (x, y). Редактор полигонов доступен в Web UI (`/config`).

В редакторе каждой камеры можно задать два необязательных поля:

- `min_box_height_px` — целое число ≥ 0. Объекты ниже порога в пикселях исходного кадра не вызывают тревогу. `0` (по умолчанию) отключает фильтр. Проверьте порог на людях вдали и на тех, кто только появляется у края кадра: видимая часть объекта может быть ниже порога.
- `zone_anchor` — точка для проверки полигона: `center` (по умолчанию) или `bottom_center` (середина нижнего края рамки). Если нижний край рамки выходит за кадр, `bottom_center` проверяется на последней строке изображения (например, `y = 575` при высоте 576 пикселей). Сама граница полигона не входит в зону. Антиспам всегда использует центр исходной рамки.

При сохранении неверные значения отклоняются. При запуске вместо неверных значений из файла используются настройки по умолчанию с предупреждением в логе.

`tg_admins` — список Telegram user ID, которым разрешены команды бота (`/status`, `/ustop`, `/ustart`). Помимо них команды доступны владельцу в личке с ботом (`tg_chat` = ID пользователя) и администраторам супергруппы, если `tg_chat` — её ID. Если не задано ни `tg_chat`, ни `tg_admins` — команды не работают ни у кого. Чужие сообщения игнорируются молча, отказ пишется в лог.

`lang` — язык Web UI, по умолчанию `ru`. Переключается в `/config` («Интерфейс» → «Язык») и применяется сразу после сохранения.

`log_level` — `DEBUG` / `INFO` / `WARNING` / `ERROR`, по умолчанию `INFO`. Применяется после рестарта; неизвестное значение молча откатывается на `INFO`.

## Web UI

Bootstrap 5.3.3, без jQuery, адаптивный. Шрифт Manrope, светлая тема, индиго акцент. Снапшоты камер обновляются каждые 2 секунды через onload-цепочку — без накопления очереди запросов к серверу.

| Путь (порт 8000) | Описание |
|---|---|
| `/` | Сетка live-снапшотов всех камер |
| `/config` | Настройка потоков, Telegram, polygon-зон |
| `/video/<tag>` | Live-просмотр одной камеры |
| `/movement` | Лента событий: последние 50 кадров из `alarm/`, фильтр по камере, пагинация |
| `/api/stats`, `/api/movement`, `/api/alarms` | JSON API |

## Как работает

- Система получает видео с камер по RTSP и анализирует каждый кадр через YOLOv8n (инференс через ONNX + `cv2.dnn`).
- Если в заданной зоне обнаружен человек (или другой отслеживаемый объект) — отправляется фото в Telegram с подписью: камера, время, что обнаружено.
- Одно и то же срабатывание не дублируется: повторные уведомления об одном объекте в той же точке подавляются на 5 минут.
- При обрыве соединения с камерой система автоматически переподключается с нарастающим интервалом: 5→10→20→40→60 сек.
- Данные сохраняются на диск: кропы объектов в `output/` и полные кадры тревог в `alarm/`.

Telegram-команды: `/ustop` — пауза детекции до `/ustart`, `/ustop 30m` — пауза на время (`s`/`m`/`h`/`d`, не больше 24h) с авто-возвратом и сообщением в `tg_chat`, `/ustart` — возобновить, `/status` — аптайм, счётчики и свежесть кадров по камерам.

## Пересборка модели

Если нужно обновить или сменить веса — `scripts/export_yolov8.py` экспортирует `yolov8n.pt` в ONNX:

```bash
python -m venv /tmp/yolo-export && . /tmp/yolo-export/bin/activate
pip install ultralytics onnx onnxslim
python scripts/export_yolov8.py   # → cfg/yolov8n.onnx
```

## Зависимости

- Python 3.11
- OpenCV 4.9.0
- YOLOv8n (ONNX, ~13 МБ, в комплекте, скачивать отдельно не нужно)
- aiogram 3.7.0
- Sanic 24.12.0
- Shapely, Jinja2
- Docker / docker-compose (лимит CPU контейнера: 0.4)

---

Основано на [Nalorokk/ultracam](https://github.com/Nalorokk/ultracam), развивается независимо.
