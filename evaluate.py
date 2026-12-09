#!/usr/bin/env python
"""Evaluate every finished run of LR2 and build the tables of the report.

    python evaluate.py

Search metrics use only claims with evidence (Q+); answer metrics use all 90 dev
claims; invalid and failed answers are wrong answers, never excluded.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common import ROOT, read_json, read_jsonl, write_json
from src.scifact import claim_label, gold_rationales, load_claims

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CLASSES = ("SUPPORT", "CONTRADICT", "NOINFO")
ORDER = ["llm_only", "rag_k1", "rag_k3", "rag_k5", "oracle"]


def load_runs() -> list[dict]:
    out = []
    for path in sorted(p for p in (ROOT / "runs").iterdir() if p.is_dir()):
        meta_p, res_p = path / "metadata.json", path / "results.jsonl"
        if not (meta_p.exists() and res_p.exists()):
            continue
        meta = read_json(meta_p)
        if meta.get("status") != "completed":
            continue
        out.append(
            {
                "run_id": path.name,
                "path": path,
                "meta": meta,
                "metrics": read_json(path / "metrics.json"),
                "results": read_jsonl(res_p),
                "mode": meta["mode"],
                "k": int(meta["k"]),
            }
        )
    return out


def key(run: dict) -> str:
    if run["mode"] == "llm_only":
        return "llm_only"
    if run["mode"] == "oracle":
        return "oracle"
    return f"{run['mode']}_k{run['k']}"


def rationale_passed(passed: list[dict], gold: dict[str, list[list[int]]]) -> bool:
    by_doc = {p["doc_id"]: set(p["sentences"]) for p in passed}
    for doc_id, lists in gold.items():
        if doc_id in by_doc:
            for sentences in lists:
                if set(sentences).issubset(by_doc[doc_id]):
                    return True
    return False


def citation_correct(parsed: dict | None, label: str, gold: dict[str, list[list[int]]]) -> bool:
    if not parsed or parsed.get("label") != label or parsed.get("doc_id") is None:
        return False
    doc_id = str(parsed["doc_id"])
    if doc_id not in gold:
        return False
    answered = set(parsed["sentences"])
    return any(set(sentences) & answered for sentences in gold[doc_id])


def search_metrics(run: dict, claims: dict[int, dict]) -> dict:
    ks = [1, 3, 5]
    out = {}
    qplus = [r for r in run["results"] if claim_label(claims[r["claim_id"]]) in ("SUPPORT", "CONTRADICT")]
    for k in ks:
        hits, recalls, rrs = [], [], []
        for r in qplus:
            gold = set(gold_rationales(claims[r["claim_id"]]))
            top = [f["doc_id"] for f in r["found"][:k]]
            hit = 1 if gold & set(top) else 0
            recall = len(gold & set(top)) / len(gold) if gold else 0.0
            rr = 0.0
            for rank, doc_id in enumerate(top, start=1):
                if doc_id in gold:
                    rr = 1.0 / rank
                    break
            hits.append(hit)
            recalls.append(recall)
            rrs.append(rr)
        out[f"hit@{k}"] = statistics.mean(hits)
        out[f"recall@{k}"] = statistics.mean(recalls)
        out[f"mrr@{k}"] = statistics.mean(rrs)
    return out


def answer_metrics(run: dict, claims: dict[int, dict]) -> dict:
    rows = []
    for r in run["results"]:
        cid = r["claim_id"]
        label = claim_label(claims[cid])
        gold = gold_rationales(claims[cid])
        parsed = r["parsed"]
        correct = bool(parsed and parsed["label"] == label)
        rows.append(
            {
                "claim_id": cid,
                "label": label,
                "pred": parsed["label"] if parsed else None,
                "correct": correct,
                "citation": citation_correct(parsed, label, gold) if label != "NOINFO" else None,
                "status": r["parse_status"],
                "rationale_passed": rationale_passed(r["passed"], gold) if gold else None,
                "found": r["found"],
                "passed": r["passed"],
                "raw": r["raw"],
                "gold": gold,
            }
        )
    n = len(rows)
    acc = sum(1 for r in rows if r["correct"]) / n if n else 0.0
    per_class = {}
    for cls in CLASSES:
        sel = [r for r in rows if r["label"] == cls]
        per_class[cls] = sum(1 for r in sel if r["pred"] == cls) / len(sel) if sel else 0.0
    cited = [r for r in rows if r["label"] != "NOINFO"]
    citation = sum(1 for r in cited if r["citation"]) / len(cited) if cited else 0.0
    cov = [r for r in rows if r["label"] != "NOINFO"]
    coverage = sum(1 for r in cov if r["rationale_passed"]) / len(cov) if cov else 0.0
    return {
        "n": n,
        "accuracy": acc,
        "per_class_recall": per_class,
        "citation_rate": citation,
        "rationale_passed_share": coverage,
        "invalid_or_failed": sum(1 for r in rows if r["status"] != "ok"),
        "rows": rows,
    }


def stage_breakdown(run: dict, claims: dict[int, dict], k: int) -> dict:
    """Where information is lost: retrieval, context budget or reading."""
    stage = {"not_found": [0, 0], "found_not_passed": [0, 0], "passed": [0, 0]}
    for r in run["results"]:
        label = claim_label(claims[r["claim_id"]])
        if label not in ("SUPPORT", "CONTRADICT"):
            continue
        gold = gold_rationales(claims[r["claim_id"]])
        found = {f["doc_id"] for f in r["found"][:k]}
        correct = bool(r["parsed"] and r["parsed"]["label"] == label)
        if not (set(gold) & found):
            key = "not_found"
        elif not rationale_passed(r["passed"], gold):
            key = "found_not_passed"
        else:
            key = "passed"
        stage[key][0] += 1
        stage[key][1] += int(correct)
    return stage


def pairwise(a: dict, b: dict) -> dict:
    """How many claims b fixed / broke relative to a (same claim ids)."""
    amap = {r["claim_id"]: r for r in a["rows"]}
    bmap = {r["claim_id"]: r for r in b["rows"]}
    common = sorted(set(amap) & set(bmap))
    fixed = broke = same = 0
    for cid in common:
        before, after = amap[cid]["correct"], bmap[cid]["correct"]
        if not before and after:
            fixed += 1
        elif before and not after:
            broke += 1
        else:
            same += 1
    return {"n": len(common), "fixed": fixed, "broke": broke, "same": same,
            "delta_pp": 100 * (fixed - broke) / len(common) if common else 0.0}


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def pick_cases(rag: dict, claims: dict[int, dict], llm_only: dict | None, k: int = 3) -> list[dict]:
    cases = []
    used = set()

    def add(name, row, note):
        cases.append({"name": name, "claim_id": row["claim_id"], "label": row["label"],
                      "pred": row["pred"], "status": row["status"], "note": note,
                      "found": row["found"], "passed": row["passed"], "raw": row.get("raw"),
                      "gold": row.get("gold")})
        used.add(row["claim_id"])

    # 1. evidence not found at all (Hit@5 = 0 on a Q+ claim)
    for row in rag["rows"]:
        if row["label"] != "NOINFO" and row["claim_id"] not in used:
            gold = set(gold_rationales(claims[row["claim_id"]]))
            if not (gold & set(f["doc_id"] for f in row["found"])):
                add("свидетельство не найдено", row, "ни одного эталонного документа в top-5")
                break
    # 2. found but not passed to the model
    for row in rag["rows"]:
        if row["claim_id"] in used:
            continue
        gold = gold_rationales(claims[row["claim_id"]])
        passed_docs = set(p["doc_id"] for p in row["passed"])
        found_docs = set(f["doc_id"] for f in row["found"])
        if gold and not rationale_passed(row["passed"], gold) and (set(gold) & found_docs):
            rank_note = (
                "документ найден и попал в число k, но обоснование не вошло в бюджет"
                if (set(gold) & set(f["doc_id"] for f in row["found"][:k]))
                else "документ найден ниже k и в промпт не передавался"
            )
            add("найдено, но не передано", row, rank_note)
            break
    # 3. passed but wrong answer
    for row in rag["rows"]:
        if row["claim_id"] in used:
            continue
        gold = gold_rationales(claims[row["claim_id"]])
        if gold and rationale_passed(row["passed"], gold) and not row["correct"]:
            add("обоснование передано, ответ неверен", row,
                "обоснование в промпте, но модель поставила другую метку")
            break
    # 4. NOINFO claim answered with SUPPORT/CONTRADICT
    for row in rag["rows"]:
        if row["claim_id"] in used:
            continue
        if row["label"] == "NOINFO" and row["pred"] in ("SUPPORT", "CONTRADICT"):
            add("ошибка на NOINFO", row, "в корпусе нет обоснования, модель придумала свидетельство")
            break
    return cases


def main() -> int:
    claims_list = load_claims("dev")
    claims = {int(c["id"]): c for c in claims_list}
    runs = load_runs()
    if not runs:
        raise SystemExit("no completed runs in runs/")
    by_key = {key(r): r for r in runs}
    numbers: dict = {}

    table = ["# Таблицы отчёта ЛР2", ""]
    table.append("Построено `evaluate.py` из `runs/*/results.jsonl`.")
    table.append("")

    answer = {k: answer_metrics(r, claims) for k, r in by_key.items()}
    search = {}
    for k, r in by_key.items():
        if r["mode"] == "rag":
            search[k] = search_metrics(r, claims)

    # ---- experiment 1: llm_only vs rag_k3 vs oracle --------------------- #
    table.append("## Эксперимент 1. Без поиска, с поиском и с эталонным свидетельством")
    table.append("")
    rows = []
    for k in ORDER:
        if k not in answer:
            continue
        a = answer[k]
        rows.append(
            [
                k,
                a["n"],
                f"{a['accuracy'] * 100:.1f}",
                f"{a['per_class_recall']['SUPPORT'] * 100:.0f}",
                f"{a['per_class_recall']['CONTRADICT'] * 100:.0f}",
                ("—" if k == "oracle" else f"{a['per_class_recall']['NOINFO'] * 100:.0f}"),
                f"{a['citation_rate'] * 100:.1f}" if k != "llm_only" else "—",
                a["invalid_or_failed"],
            ]
        )
    table.append(
        md_table(
            ["режим", "N", "Accuracy, %", "recall SUPPORT, %", "recall CONTRADICT, %",
             "recall NOINFO, %", "верная ссылка, %", "сбоев разбора"],
            rows,
        )
    )
    table.append("")
    if "llm_only" in answer and "rag_k3" in answer:
        p = pairwise(answer["llm_only"], answer["rag_k3"])
        table.append(
            f"Попарно LLM-only → RAG (k=3), 90 утверждений: исправил {p['fixed']}, "
            f"испортил {p['broke']}, без изменений {p['same']}; "
            f"Δ = {100 * (p['fixed'] - p['broke']) / p['n']:+.1f} п.п."
        )
        table.append("")
    # oracle on the same 60 claims as rag
    if "oracle" in answer and "rag_k3" in answer:
        sub_rag = {r["claim_id"]: r for r in answer["rag_k3"]["rows"] if r["label"] != "NOINFO"}
        sub_llm = {r["claim_id"]: r for r in answer["llm_only"]["rows"] if r["label"] != "NOINFO"}
        rows_o = []
        for name, data in (("LLM-only", sub_llm), ("RAG k=3", sub_rag), ("Oracle", {r["claim_id"]: r for r in answer["oracle"]["rows"]})):
            sel = [data[cid] for cid in sorted(data)]
            acc = sum(1 for r in sel if r["correct"]) / len(sel)
            cited = sum(1 for r in sel if r["citation"]) / len(sel)
            rows_o.append([name, len(sel), f"{acc * 100:.1f}", f"{cited * 100:.1f}"])
        table.append("На тех же 60 утверждениях SUPPORT/CONTRADICT:")
        table.append("")
        table.append(md_table(["режим", "N", "Accuracy, %", "верная ссылка, %"], rows_o))
        table.append("")

    # ---- experiment 2: k = 1, 3, 5 -------------------------------------- #
    table.append("## Эксперимент 2. Сколько документов передавать")
    table.append("")
    rows = []
    for k in ("rag_k1", "rag_k3", "rag_k5"):
        if k not in search:
            continue
        s = search[k]
        a = answer[k]
        m = by_key[k]["metrics"]
        kk = int(by_key[k]["k"])
        rows.append(
            [
                f"k={kk}",
                f"{s['hit@1'] * 100:.1f}" if kk == 1 else "—",
                f"{s[f'hit@{kk}'] * 100:.1f}",
                f"{s[f'recall@{kk}'] * 100:.1f}",
                f"{s[f'mrr@{kk}']:.3f}",
                f"{a['rationale_passed_share'] * 100:.1f}",
                f"{a['accuracy'] * 100:.1f}",
                f"{a['citation_rate'] * 100:.1f}",
                f"{m['mean_passed_docs']:.2f}",
                f"{m['mean_prompt_tokens']:.0f}",
            ]
        )
    table.append(
        md_table(
            ["режим", "Hit@1, %", "Hit@k, %", "Recall@k, %", "MRR@k",
             "обоснование передано, %", "Accuracy, %", "верная ссылка, %",
             "передано документов", "токенов промпта"],
            rows,
        )
    )
    table.append("")
    if "rag_k3" in answer and "rag_k1" in answer and "rag_k5" in answer:
        p1 = pairwise(answer["rag_k3"], answer["rag_k1"])
        p5 = pairwise(answer["rag_k3"], answer["rag_k5"])
        table.append(
            f"Попарно k=3 → k=1: исправил {p1['fixed']}, испортил {p1['broke']} из 90.  \n"
            f"Попарно k=3 → k=5: исправил {p5['fixed']}, испортил {p5['broke']} из 90."
        )
        table.append("")

    # ---- where the information is lost (RAG with k=3) ------------------- #
    if "rag_k3" in by_key:
        st = stage_breakdown(by_key["rag_k3"], claims, int(by_key["rag_k3"]["k"]))
        table.append("## Где теряется информация (RAG, k=3, 60 утверждений Q+)")
        table.append("")
        rows = []
        for name, title in (
            ("not_found", "свидетельство не найдено (нет эталонного документа в top-3)"),
            ("found_not_passed", "найдено, но не поместилось в бюджет"),
            ("passed", "обоснование передано модели"),
        ):
            n, ok = st[name]
            rows.append([title, n, ok, f"{100 * ok / n:.0f}" if n else "—"])
        table.append(md_table(["этап", "утверждений", "верных меток", "Accuracy, %"], rows))
        table.append("")
        numbers["stages_rag_k3"] = st

    # ---- cases ---------------------------------------------------------- #
    cases = pick_cases(answer["rag_k3"], claims, answer.get("llm_only"), int(by_key["rag_k3"]["k"])) if "rag_k3" in answer else []
    numbers.update({
        "runs": [
            {"run_id": r["run_id"], "mode": r["mode"], "k": r["k"], "metrics": r["metrics"]}
            for r in runs
        ],
        "answer": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in answer.items()},
        "search": search,
        "pairwise": {},
        "cases": cases,
    })
    if "llm_only" in answer and "rag_k3" in answer:
        numbers["pairwise"]["llm_only_to_rag3"] = pairwise(answer["llm_only"], answer["rag_k3"])
    if "rag_k3" in answer and "rag_k1" in answer:
        numbers["pairwise"]["rag3_to_rag1"] = pairwise(answer["rag_k3"], answer["rag_k1"])
    if "rag_k3" in answer and "rag_k5" in answer:
        numbers["pairwise"]["rag3_to_rag5"] = pairwise(answer["rag_k3"], answer["rag_k5"])

    # ---- figures -------------------------------------------------------- #
    if answer:
        keys = [k for k in ORDER if k in answer]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        accs = [answer[k]["accuracy"] * 100 for k in keys]
        ax.bar(keys, accs, color="#2b6cb0", width=0.55)
        for i, v in enumerate(accs):
            ax.text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=8)
        ax.set_ylabel("Accuracy, %")
        ax.set_ylim(0, 100)
        ax.set_title("Точность метки по режимам (dev, 90 утверждений; oracle — 60)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "fig1_accuracy_modes.png", dpi=160)
        plt.close(fig)

    if search:
        ks = [by_key[k]["k"] for k in ("rag_k1", "rag_k3", "rag_k5") if k in search]
        fig, ax = plt.subplots(figsize=(5.8, 3.0))
        for metric in ("hit", "recall", "mrr"):
            ys = [search[f"rag_k{k}"][f"{metric}@{k}"] * 100 for k in ks]
            ax.plot(ks, ys, marker="o", label={"hit": "Hit@k", "recall": "Recall@k", "mrr": "MRR@k"}[metric])
        ax.set_xticks(ks)
        ax.set_xlabel("k (число переданных документов)")
        ax.set_ylabel("%")
        ax.set_title("Качество поиска на Q+ (60 утверждений dev)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "fig2_search_k.png", dpi=160)
        plt.close(fig)

    if search and answer:
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        ks = [by_key[k]["k"] for k in ("rag_k1", "rag_k3", "rag_k5") if k in by_key and k in search]
        ax.plot(ks, [answer[f"rag_k{k}"]["rationale_passed_share"] * 100 for k in ks],
                marker="o", label="обоснование передано")
        ax.plot(ks, [answer[f"rag_k{k}"]["citation_rate"] * 100 for k in ks],
                marker="s", label="верная ссылка")
        ax.plot(ks, [answer[f"rag_k{k}"]["accuracy"] * 100 for k in ks],
                marker="^", label="Accuracy")
        ax.set_xticks(ks)
        ax.set_xlabel("k")
        ax.set_ylabel("%")
        ax.set_title("Что доходит до модели при росте k")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "fig3_pipeline_k.png", dpi=160)
        plt.close(fig)

    (ROOT / "reports" / "tables.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    write_json(ROOT / "reports" / "numbers.json", numbers)

    if cases:
        lines = ["# Разобранные случаи (RAG, k=3)", ""]
        for c in cases:
            doc = claims[c["claim_id"]]
            lines.append(f"## {c['name']}: утверждение {c['claim_id']}")
            lines.append("")
            lines.append(f"Утверждение: «{doc['claim']}»  ")
            lines.append(
                f"Эталон: {c['label']}; ответ системы: {c['pred']} ({c['status']}). {c['note']}.  "
            )
            lines.append("Найдено (top-5): " + ", ".join(
                f"{f['doc_id']} ({f['score']:.3f})" for f in c["found"]) + "  ")
            lines.append("Передано: " + ", ".join(
                f"{p['doc_id']} — предложения {p['sentences']}" for p in c["passed"]))
            gold = c.get("gold") or {}
            lines.append("Эталонное обоснование: " + "; ".join(
                f"{d} — {s}" for d, ss in gold.items() for s in ss))
            lines.append(f"Сырой ответ модели: `{(c.get('raw') or '').replace(chr(10), ' ')}`")
            lines.append("")
        (ROOT / "reports" / "cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({k: v["accuracy"] for k, v in answer.items()}, indent=2))
    print("tables: reports/tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
