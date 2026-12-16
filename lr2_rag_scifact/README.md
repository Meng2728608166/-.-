# ЛР2. Базовый RAG по SciFact

Поиск по 5183 аннотациям, сборка контекста в бюджете 2048 токенов, ответ по JSON
Schema со ссылкой на документ и предложения; три режима (LLM-only, RAG, Oracle) и
разбор ошибок по этапам.

## Установка

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
```

Нужен запущенный сервер модели из ЛР1: адрес и имя модели — в `endpoint.yaml`.

## Данные

```bash
python scripts/fetch_data.py     # официальный релиз SciFact, проверка SHA-256
python scripts/make_split.py     # метки, dev/holdout 90/210, публичные файлы, манифест
python scripts/build_index.py    # эмбеддинги bge-small-en-v1.5 -> data/index.npz
```

`make_split.py` фиксирует разбиение **до любых опытов**: в каждом классе
утверждения сортируются по `sha256("scifact:<id>")`, первые 30 идут в dev.
Система видит только `data/claims_public_dev.jsonl` (id и текст утверждения):
ни меток, ни evidence, ни cited_doc_ids. Эталон читает только `evaluate.py` и
только в режиме Oracle (это диагностика, а не система).

## Запуски

```bash
python run.py --config configs/llm_only.yaml    # 90 вызовов
python run.py --config configs/rag_k3.yaml      # 90 вызовов, k=3
python run.py --config configs/oracle.yaml      # 60 вызовов, SUPPORT/CONTRADICT
python run.py --config configs/rag_k1.yaml      # 90 вызовов
python run.py --config configs/rag_k5.yaml      # 90 вызовов
```

Каждый запуск — отдельный каталог `runs/<run_id>/` с `config.yaml`,
`metadata.json`, `results.jsonl` (дописывается после каждого вызова) и
`metrics.json`. В `results.jsonl` по каждому утверждению: найденные документы с
оценками, переданные документы и номера предложений, токены промпта, сырой ответ,
разобранный JSON, статус разбора, время поиска и генерации.

## Оценка и отчёт

```bash
python evaluate.py
```

Считает Hit@k, Recall@k, MRR@k на Q+ (60 утверждений dev с обоснованием), долю
переданного обоснования, Accuracy и recall по классам, долю верных ссылок,
попарные переходы (исправил/испортил) и четыре разобранных случая. Результат —
`reports/tables.md`, `reports/numbers.json`, `reports/cases.md`,
`reports/figures/*.png`.

## Проверки перед опытами

`scripts/check_impl.py` проверяет формулу метрик поиска на примере из работы,
детектор «обоснование передано», отказ разбора при неизвестной метке, лишнем поле
и ссылке на непереданное предложение, а также близость вектора запроса и того же
текста как документа.
