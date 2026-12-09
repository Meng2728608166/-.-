# ЛР0. Воспроизводимый эксперимент: подбор гиперпараметров нейросети

Каркас одного запуска: конфигурация → `python train.py --config ...` → каталог
`runs/<run_id>/` → журнал MLflow. Плюс поиск гиперпараметров в Optuna и скрипты,
которые строят таблицы и рисунки отчёта из сохранённых результатов.

## Установка

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows;  source .venv/bin/activate на Linux
pip install -r requirements.txt
```

Версии всех библиотек зафиксированы в `requirements.txt`; они же пишутся в
`metadata.json` каждого запуска.

## Данные и разбиение

```bash
python scripts/make_split.py
```

Скрипт строит `data/split.json` (1077 / 360 / 360, стратификация, `split_seed=0`),
проверяет, что части не пересекаются и в каждой есть все 10 классов, и записывает
`data/manifest.json` с источником, версией scikit-learn, правилом разбиения и
SHA-256 файла разбиения. Этот хеш проверяется при каждом запуске.

## Один запуск

```bash
python train.py --config configs/base.yaml                 # обучение + val
python train.py --config configs/base.yaml --seed 3        # другой seed
python train.py --config configs/best.yaml --seed 101 --eval-test
```

Итоговая конфигурация (после подстановки `--seed`) сохраняется в
`runs/<run_id>/config.yaml`. Оценка на test выполняется только с `--eval-test`.

Каталог запуска: `config.yaml`, `metadata.json`, `history.csv` (дописывается после
каждой эпохи), `predictions.csv`, `metrics.json` (пересчитан из `predictions.csv`
и `history.csv`).

Запуск не начинается, если рабочее дерево git грязное; отладочный обход —
`--allow-dirty` (такие запуски идут в `runs_debug/` и в отчёт не попадают).

## Серии

```bash
# Эксперимент 1: повторяемость и разброс
python scripts/run_series.py --name repeat --config configs/base.yaml --seeds 0
python scripts/run_series.py --name base_seeds --config configs/base.yaml --seeds 1-5

# Эксперимент 3: честное сравнение на новых seed, с test
python scripts/run_series.py --name final --config configs/base.yaml,configs/best.yaml \
    --seeds 101-105 --eval-test
```

Каждая серия пишет `runs/_series_<name>.json` со списком запланированных запусков
и полученных `run_id` — это знаменатель отчёта.

## Поиск гиперпараметров

```bash
python search.py --target 10     # сессия прерывается после 10 trial
python search.py --target 40     # продолжение: load_if_exists=True, trial 11..40
python scripts/export_best.py    # configs/best.yaml из лучшего trial
```

Изучение — `lr0_search` в `sqlite:///optuna.db`, TPE с `seed=42`,
MedianPruner(n_startup_trials=5, n_warmup_steps=5). Каждый trial — вложенный
запуск MLflow под родительским запуском сегмента поиска; результаты каждого trial
дописываются в `runs/<search_run_id>/results.jsonl`.

## Проверки реализации

```bash
python scripts/check_impl.py
```

Проверяет формулу точности, пересчёт `metrics.json` из `predictions.csv`,
побитовую повторяемость при одинаковом seed, отказ от запуска на грязном дереве и
отклонение конфигурации с `lr: -1`.

## Отчёт

```bash
python scripts/analyze.py     # reports/figures/*.png, reports/tables.md, reports/numbers.json
```

Все числа и рисунки отчёта строятся из `runs/` и `optuna.db`; вручную из
терминала они не переносятся. Журнал MLflow смотрится через
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Структура

```
configs/      base.yaml, best.yaml, search_space.yaml
data/         split.json, manifest.json
src/          common.py (запуск, git, хеши), data.py, trainer.py, tracking.py
train.py      один запуск
search.py     поиск Optuna (продолжаемый)
scripts/      make_split.py, run_series.py, export_best.py, check_impl.py, analyze.py
forecast.md   прогноз, записанный до серии
reports/      report.md, figures/, tables.md, numbers.json
```
