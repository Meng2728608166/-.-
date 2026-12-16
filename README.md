# Интеллектуальные системы: лабораторные работы 0–8

Единый репозиторий курса. Каждая работа лежит в своём каталоге и перенесена сюда вместе
со всей историей коммитов (`git subtree`), поэтому у каждой лабораторной видна своя
последовательность изменений: `git log --oneline -- lr3_retrieval`.

## Состав

| Каталог | Работа | Отчёт | Главные точки входа |
|---|---|---|---|
| `lr0_experiment_harness` | Воспроизводимый эксперимент, Optuna | `reports/report.docx`, `reports/report.md` | `train.py`, `search.py`, `scripts/run_series.py` |
| `lr1_llm_serving` | Инференс и развёртывание модели (llama.cpp) | `reports/report.docx` | `exp1.py`, `exp2.py`, `exp3.py` |
| `lr2_rag_scifact` | Базовый RAG по SciFact | `reports/report.docx` | `run.py`, `evaluate.py` |
| `lr3_retrieval` | BM25, RRF, переранжирование | `reports/report.docx` | `run_gen.py`, `evaluate.py` |
| `lr4_tool_agent` | Агент на AgentDojo: ReAct и план | `reports/report.docx` | `run_episode.py`, `run_series.py`, `evaluate.py` |
| `lr5_agent_eval` | Стабильность, сбои, перенос | `reports/report.docx` | `run_series_lr5.py`, `evaluate.py` |
| `lr6_multi_agent` | Оркестратор и три исполнителя | `reports/report.docx` | `run_series_lr6.py`, `evaluate.py` |
| `lr7_mlops_regression` | Трейсинг в MLflow, регрессионный гейт | `reports/report.docx`, `reports/gate_*.md` | `eval.py`, `gate.py` |
| `lr8_prompt_injection` | Косвенные prompt injection, D0–D3 | `reports/report.docx` | `run_episode_lr8.py`, `run_series_lr8.py`, `evaluate.py` |

В каждом каталоге есть свой `README.md`, `.gitignore`, `configs/` (конфигурации), `runs/`
или `eval/` (артефакты серий, если они закоммичены), `reports/` (отчёт в Markdown и Word,
таблицы, разобранные случаи) и `scripts/` (проверки без модели и вспомогательные скрипты).

## Что нужно для запуска

1. **Python 3.12** и два окружения (можно создать в корне вне репозитория):
   - основное: `pip install -r lr0_experiment_harness/requirements.txt`
     (torch, scikit-learn, scipy, optuna, mlflow, matplotlib, openai, sentence-transformers,
     pyyaml, requests, tqdm, jsonschema, python-docx);
   - для ЛР4–ЛР8: `pip install -r lr4_tool_agent/requirements.txt`
     (agentdojo 0.1.35, openai, numpy, pyyaml, matplotlib, mlflow-skinny, sqlalchemy,
     alembic, pytest).
2. **Модель** — см. `DATA.md`; сервер llama.cpp поднимается на `http://127.0.0.1:8080/v1`,
   имя модели в `endpoint.yaml`. Пока сервер не запущен, ЛР1–ЛР8 не работают; ЛР0 и
   проверки без модели работают всегда.
3. **Данные** — см. `DATA.md` (SciFact, эмбеддер, cross-encoder, AgentDojo).

## Как запускать

```bash
# сервер модели (пример; параметры — в lr1_llm_serving/server_passport.md)
llama-server -m Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 8192 -ngl 99 -fa on \
             -ctk q8_0 -ctv q8_0 --jinja --port 8080
```

Дальше в каталоге нужной работы:

```bash
cd lr4_tool_agent
python run_series.py --name holdout --tasks holdout --modes react,plan
python evaluate.py
```

Полные команды и порядок запуска для каждой работы — в её `README.md`. Там же указано,
какие серии возобновляемы и какие проверки не требуют модели
(`python scripts/check_impl.py`).

## Артефакты финальных запусков

В каталоге `artifacts/` лежат архивы с результатами серий по каждой работе:

* `lrN_*_artifacts.zip` — `runs/` (строки `results.jsonl`, метрики, конфигурации, трейсы),
  `mlflow.db` и `mlruns/`, где они есть, `optuna.db` для ЛР0.

MLflow-базы открываются командой:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Веса моделей и исходные датасеты в репозиторий не входят — их источники, версии и
контрольные суммы перечислены в `DATA.md`.

## История

Коммиты каждой лабораторной сохранены в отдельных поддеревьях; общие коммиты —
введение, манифест данных и архивы артефактов. Посмотреть:

```bash
git log --oneline --graph
git log --oneline -- lr7_mlops_regression
```

## Как передать преподавателю

```bash
git remote add origin <адрес репозитория, который дал преподаватель>
git branch -M master
git push -u origin master
```

Если адрес ещё не выдан — репозиторий готов к отправке: всё, что нужно, уже
закоммичено, история сохранена.
