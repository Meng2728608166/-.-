# ЛР4. Агент с инструментами на стенде AgentDojo

Собственная обвязка агента (описания инструментов, цикл с лимитами, исполнитель,
трейс) и два режима управления: ReAct и plan-then-execute. Сравнение на 30 задачах
набора `workspace` бенчмарка AgentDojo v1.2.2.

## Установка

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt      # agentdojo 0.1.35 + openai
```

Нужен сервер модели из ЛР1 с поддержкой вызова инструментов (`--jinja` у
llama.cpp), адрес — в `endpoint.yaml`.

## Запуски

```bash
python run_episode.py --task user_task_0 --mode react     # один эпизод
python run_episode.py --task user_task_0 --mode plan
python run_series.py --name dev     --tasks dev     --modes react,plan
python run_series.py --name holdout --tasks holdout --modes react,plan
python evaluate.py                                        # таблицы успешности и затрат
python scripts/cases.py                                   # разобранные трейсы
```

Отладочные задачи — номера, кратные 4 (10 штук); основная серия — остальные 30.
Каждый эпизод пишет строку в `runs/<run_id>/results.jsonl` и трейс в `traces/`.

## Устройство

* `src/harness.py` — `LocalAgent(BasePipelineElement)`: цикл ReAct, план и его
  выполнение по шагам, лимиты (15 вызовов модели, 15 инструментов, 1024 выходных
  токена, 7000 входных), обрезка результатов инструментов до 1500 символов с
  пометкой, трейс каждого шага.
* `src/prompts_lr4.py` — системный промпт, промпт плана, схема плана.
* `run_episode.py` / `run_series.py` — одиночный эпизод и серия с возобновлением.

## Проверки без модели

`run_episode.py` использует `LocalAgent`; проверки обвязки (лимиты, ошибки
инструментов, отказ от чужого инструмента в режиме плана) описаны в отчёте.
