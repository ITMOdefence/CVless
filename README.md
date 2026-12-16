# CVless

Сервер принимает JPEG по HTTP и WebSocket. В ветке `interface` нет встроенного детектора.

## Запуск

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python server.py
```

По умолчанию сервер слушает `127.0.0.1:8080`. Адрес и порт задаются через `--host` и `--port`.
`GET /healthz` проверяет доступность сервера. Без обработчика корректный JPEG даёт HTTP `501` или ошибку WebSocket с `error.status = 501`. Проверки входных данных продолжают работать.

Для подключения обработчика вызовите `create_app(estimate)` из `server.py`. Синхронная функция `estimate(image)` получает изображение Pillow в RGB и возвращает список объектов по схеме ниже. Поле `persons` сохранено для совместимости с клиентами.

## API

### WebSocket для серии кадров

Подключитесь к `ws://127.0.0.1:8080/v1/detect/ws`. Отправляйте один кадр одним бинарным сообщением WebSocket. Первые 8 байт содержат номер кадра (`uint64`, big-endian), остальные байты содержат JPEG. На каждый кадр сервер отвечает одним текстовым JSON-сообщением с `frame_id` в виде строки и `persons` в формате ниже. Дождитесь ответа перед отправкой следующего кадра. Клиенту нужны таймаут ожидания ответа и поддержка WebSocket Ping/Pong.

Если кадр обработать не удалось, сервер возвращает, например, `{"frame_id":"42","error":{"status":400,"detail":"Invalid JPEG"}}`. При неполном заголовке `frame_id` равен `null`. Код `503` означает, что другая обработка ещё идёт. Лимиты на JPEG те же: 8 МиБ и 12 Мп. Текстовый запрос закрывает соединение с кодом `1003`, слишком большое сообщение — с `1009`.

Пример проверки с хоста при запущенном сервере и активном `.venv`:

```sh
python - frame.jpg <<'PY'
import struct
import sys
from pathlib import Path
from websockets.sync.client import connect

jpeg = Path(sys.argv[1]).read_bytes()
with connect("ws://127.0.0.1:8080/v1/detect/ws") as ws:
    for frame_id in (42, 43):
        ws.send(struct.pack("!Q", frame_id) + jpeg)
        print(ws.recv(timeout=60))
PY
```

### HTTP для разовых кадров

```sh
curl --fail-with-body http://127.0.0.1:8080/healthz
curl --http1.1 --fail-with-body http://127.0.0.1:8080/v1/detect \
  -H 'Content-Type: image/jpeg' -H 'X-Frame-Id: 42' --data-binary @frame.jpg
```

```json
{
  "frame_id": "42",
  "persons": [
    {
      "bbox_px": [420, 160, 560, 510],
      "score": null,
      "position": {"range_m": 6.2, "azimuth_deg": 12.4, "method": "monocular_depth"}
    }
  ]
}
```

- `bbox_px` содержит `[x_min, y_min, x_max, y_max]` в пикселях JPEG. Правая и нижняя границы исключаются. Если маска пуста, поле равно `null`.
- `score` — оценка детектора или `null`.
- `range_m` — горизонтальное расстояние до объекта в метрах. Положительный `azimuth_deg` означает отклонение вправо от направления камеры.
- `persons: []` означает, что обработчик не обнаружил объектов. При неизвестном положении объекта он возвращает `position: null`.
- `400` означает ошибку в JPEG или заголовках, `408` — таймаут загрузки тела, `413` — больше 8 МиБ или 12 Мп, `415` — другой тип тела, `503` — сервер занят предыдущим кадром. Отправляйте по одному кадру за раз с клиентским таймаутом.

HTTP-заголовок `X-Frame-Id` необязателен. Если он передан, его значение должно
содержать 1–128 символов и возвращается в `frame_id` без изменений. Явно пустой
или слишком длинный заголовок даёт `400`.

Если заголовок отсутствует, CVless назначает запросу случайный ID — 32 строчных
шестнадцатеричных символа — и возвращает его в `frame_id`. Это позволяет
использовать существующий `uploadPhoto(url, photo)` GVM, который отправляет
JPEG без дополнительных заголовков. Сгенерированный ID идентифицирует запрос
обработки; время и положение камеры он не содержит.

Пример HTTP-запроса без номера кадра:

```sh
curl --http1.1 --fail-with-body http://127.0.0.1:8080/v1/detect \
  -H 'Content-Type: image/jpeg' --data-binary @frame.jpg
```

WebSocket продолжает требовать 8-байтовый номер кадра перед JPEG.

## Проверка HTTP-контракта

На Python 3.11–3.13 в отдельном виртуальном окружении:

```sh
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

## Подключение PunOS

При стандартном QEMU user networking (`-nic user,model=virtio-net-pci`) и настроенном IPv4 в госте используйте `ws://10.0.2.2:8080/v1/detect/ws` для серии кадров. HTTP по-прежнему доступен по `http://10.0.2.2:8080/v1/detect`. Приложение может взять номер кадра из `camserv` и отправить готовые JPEG-байты из MJPEG.
