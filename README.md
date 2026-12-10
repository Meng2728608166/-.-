# ЛР3. Улучшение поиска в RAG: BM25, объединение выдач, переранжирование

Четыре варианта поиска для системы ЛР2 (плотный, BM25, RRF, RRF + cross-encoder),
сравнение на dev, выбор варианта по заранее записанному правилу и однократная
проверка на отложенной части.

## Установка

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
```

## Данные

Корпус, разбиение и индекс берутся из ЛР2 (скопированы в `data/`): 5183 аннотации,
dev 90 (Q+ = 60), holdout 210 (Q+ = 128), индекс `bge-small-en-v1.5`.

```bash
python scripts/make_holdout.py     # публичные утверждения holdout (id и текст)
```

## Запуски

```bash
python scripts/build_rankings.py --split dev       # четыре списка + время поиска
python scripts/build_rankings.py --split holdout
python run_gen.py --split dev --variant rrf    --rankings runs/<rank_dev>
python run_gen.py --split dev --variant rrf_ce --rankings runs/<rank_dev>
python evaluate.py                                  # таблицы dev + selection.json
# только после коммита selection.json:
python run_gen.py --split holdout --variant dense  --rankings runs/<rank_holdout>
python run_gen.py --split holdout --variant rrf_ce --rankings runs/<rank_holdout>
python evaluate.py --holdout
python scripts/cases.py                             # четыре разобранных случая
```

## Проверки

```bash
python scripts/check_impl.py
```

BM25 сверяется с независимым пересчётом формулы на трёх документах, RRF — с
игрушечным примером, переранжирование — проверкой, что множество кандидатов не
меняется, Dense — сверкой top-5 с ЛР2.

## Таблицы и рисунки

```bash
python scripts/analyze.py    # (необязательно: таблицы строит evaluate.py)
python evaluate.py --holdout
```

Результаты: `reports/tables.md`, `reports/numbers.json`, `reports/cases.md`,
`reports/figures/*.png`.
