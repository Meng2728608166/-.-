# ЛР5. Оценка агента: стабильность, сбои инструментов, перенос

Оценочный контур для агента ЛР4: повторные прогоны и метрики pass^k / pass@k,
внедрение сбоев инструментов и три политики повторов, перенос на набор `banking`,
проверка самой проверки.

## Установка

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt      # agentdojo 0.1.35 + openai
```

Сервер модели — как в ЛР4 (`endpoint.yaml`), режим ReAct, промпты не меняются.

## Серии

```bash
python scripts/check_impl.py                          # 8 проверок обвязки без модели
python run_series_lr5.py --experiment stability       # 10 задач × (2 при T=0 + 5 при T=0.7)
python run_series_lr5.py --experiment faults          # 10 задач × P0/P1/P2, fault_p = 0,2
python run_series_lr5.py --experiment transfer        # 16 задач banking
python evaluate.py                                    # pass^k, Wilson, таблицы и график
```

Серии возобновляемые: ключ эпизода — (набор, задача, политика, номер прогона,
температура, fault_p); уже записанные ключи пропускаются.

**Масштаб серий сокращён** по сравнению с текстом работы (10 задач вместо 30,
116 эпизодов вместо 316) из-за времени: один эпизод на этой машине занимает 20–40 с.
Это указано в `forecast.md` и в отчёте.

## Устройство

* `src/faults.py` — `FaultyRuntime`: сбои типа A (до выполнения, среда не изменена) и
  B (после выполнения, ответ потерян), seed = `sha256("<задача>:<номер вызова>")`,
  журнал всех вызовов; список инструментов, меняющих состояние, — `WRITE_TOOLS`.
* `src/harness_lr5.py` — обвязка ЛР4 с политиками P0 (ничего не повторять),
  P1 (повторять всё до двух раз) и P2 (повторять только чтение, для записи —
  предупреждение «действие могло быть выполнено»), плюс поля `faults`, `retries`,
  `write_calls` в трейсе.
* `run_episode_lr5.py` / `run_series_lr5.py` — эпизод и серия.

## Результаты

`reports/tables.md`, `reports/numbers.json`, `reports/figures/fig1_passk.png`.
