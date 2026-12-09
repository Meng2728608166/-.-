# ЛР1. Инференс и развёртывание языковой модели

Собственный OpenAI-совместимый сервер (llama.cpp) + клиент-измеритель в каркасе
ЛР0. Три опыта: длина запроса → TTFT, длина ответа → скорость генерации, число
клиентов → пропускная способность и задержки.

## Установка

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
```

## Сервер

Нужны бинарники `llama-server` (build b13098 или новее) и GGUF-файл модели;
пути задаются переменными окружения `LLAMA_SERVER` и `LLAMA_MODEL`, по умолчанию
используются локальные пути этой машины (см. `scripts/start_server.ps1`).

```powershell
# эксперименты 1-2: один слот, контекст 8192
.\scripts\start_server.ps1 -Slots 1 -Port 8080

# эксперимент 3: четыре слота, контекст 16384 (4096 на слот)
.\scripts\start_server.ps1 -Slots 4 -Port 8080
```

Паспорт сервера (модель, ревизия, формат весов, флаги, ёмкость KV-кеша) —
`server_passport.md`; адрес и имя модели для клиента — `endpoint.yaml`.

## Данные

```bash
python scripts/fetch_text.py     # Pride and Prejudice, Gutenberg #1342, SHA-256 в data/manifest.json
```

## Опыты

```bash
python exp1.py --config configs/exp1.yaml    # TTFT от длины запроса + кеш префикса
python exp2.py --config configs/exp2.yaml    # полное время и TPOT от длины ответа
python exp3.py --config configs/exp3.yaml    # 1, 2, 4 клиента: пропускная способность, goodput
```

Перед каждой серией — прогревочный запрос, в статистику он не входит. Каждый опыт
пишет `runs/<run_id>/` (`config.yaml`, `metadata.json`, `results.jsonl`,
`metrics.json`) и запись в MLflow.

## Проверки

```bash
python scripts/check_impl.py
```

Арифметика метрик на заданных отметках, ровно 64 токена при `max_tokens=64` и
`ignore_eos`, одинаковый запрос при температуре 0, сверка ёмкости KV-кеша из
журнала с формулой.

## Таблицы и рисунки

```bash
python scripts/analyze.py     # reports/tables.md, reports/numbers.json, reports/figures/*.png
```
