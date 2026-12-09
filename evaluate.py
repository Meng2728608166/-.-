#!/usr/bin/env python
"""Evaluate LR3: search metrics, complementarity, answers, timings, selection, cases.

    python evaluate.py            # dev tables + selection.json
    python evaluate.py --holdout  # add the holdout comparison (after the final run)

Every number in the report comes from runs/ (and from the LR2 run whose answers
are reused for Dense on dev).
"""
from __future__ import annotations

import argparse
import hashlib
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
VARIANTS = ["dense", "bm25", "rrf", "rrf_ce"]
NAMES = {"dense": "Dense", "bm25": "BM25", "rrf": "RRF", "rrf_ce": "RRF + CE"}


def latest(pattern: str) -> Path | None:
    runs = sorted((ROOT / "runs").glob(pattern))
    return runs[-1] if runs else None


def load_rankings(run_dir: Path, split: str) -> dict[str, dict[int, list[dict]]]:
    out = {}
    for v in VARIANTS:
        path = run_dir / "rankings" / f"{v}.jsonl"
        out[v] = {int(r["claim_id"]): r["found"] for r in read_jsonl(path) if r["split"] == split}
    return out


def load_gen(run_dir: Path) -> dict[int, dict]:
    return {int(r["claim_id"]): r for r in read_jsonl(run_dir / "results.jsonl")}


def latest_gen(split: str, variant: str) -> Path | None:
    runs = sorted((ROOT / "runs").glob(f"*gen_{split}_{variant}*"))
    return runs[-1] if runs else None


def lr2_dense_dev() -> Path | None:
    runs = sorted((ROOT.parent / "lr2_rag_scifact" / "runs").glob("*rag_rag_k3*"))
    return runs[-1] if runs else None


def qplus(claims: dict[int, dict], split_ids: list[int]) -> list[int]:
    return [cid for cid in split_ids if claim_label(claims[cid]) in ("SUPPORT", "CONTRADICT")]


def search_metrics(found: dict[int, list[dict]], ids_q: list[int], claims: dict[int, dict]) -> dict:
    res = {}
    for depth in (3, 20):
        hits, recalls, rrs = [], [], []
        for cid in ids_q:
            gold = set(gold_rationales(claims[cid]))
            top = [f["doc_id"] for f in found[cid][:depth]]
            inter = gold & set(top)
            hits.append(1.0 if inter else 0.0)
            recalls.append(len(inter) / len(gold) if gold else 0.0)
            rr = 0.0
            for rank, doc in enumerate(top, start=1):
                if doc in gold:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)
        res[depth] = {"hit": statistics.mean(hits), "recall": statistics.mean(recalls),
                      "mrr": statistics.mean(rrs)}
    return res


def complementarity(found: dict[str, dict[int, list[dict]]], ids_q: list[int],
                    claims: dict[int, dict], depth: int) -> dict:
    groups = {"both": [], "dense_only": [], "bm25_only": [], "neither": []}
    for cid in ids_q:
        gold = set(gold_rationales(claims[cid]))
        d_hit = bool(gold & {f["doc_id"] for f in found["dense"][cid][:depth]})
        b_hit = bool(gold & {f["doc_id"] for f in found["bm25"][cid][:depth]})
        if d_hit and b_hit:
            groups["both"].append(cid)
        elif d_hit:
            groups["dense_only"].append(cid)
        elif b_hit:
            groups["bm25_only"].append(cid)
        else:
            groups["neither"].append(cid)
    kept = {}
    for name, cids in groups.items():
        ok = 0
        for cid in cids:
            gold = set(gold_rationales(claims[cid]))
            if gold & {f["doc_id"] for f in found["rrf"][cid][:3]}:
                ok += 1
        kept[name] = {"n": len(cids), "rrf_kept": ok}
    return kept


def answer_metrics(records: dict[int, dict], claims: dict[int, dict], ids: list[int]) -> dict:
    rows = []
    for cid in ids:
        r = records.get(cid)
        label = claim_label(claims[cid])
        gold = gold_rationales(claims[cid])
        parsed = (r or {}).get("parsed")
        passed = (r or {}).get("passed") or []
        by_doc = {p["doc_id"]: set(p["sentences"]) for p in passed}
        cov = any(set(s).issubset(by_doc.get(d, set())) for d, lists in gold.items() for s in lists)
        correct = bool(parsed and parsed["label"] == label)
        citation = False
        if parsed and label != "NOINFO" and parsed.get("doc_id") in gold:
            citation = any(set(gold[parsed["doc_id"]]) & set(parsed["sentences"]) for s in [0]) or any(
                set(s) & set(parsed["sentences"]) for s in gold[parsed["doc_id"]]
            )
        rows.append({"claim_id": cid, "label": label, "correct": correct, "coverage": cov,
                     "citation": citation, "status": (r or {}).get("parse_status")})
    n = len(rows)
    per_class = {}
    for cls in ("SUPPORT", "CONTRADICT", "NOINFO"):
        sel = [r for r in rows if r["label"] == cls]
        per_class[cls] = sum(1 for r in sel if r["correct"]) / len(sel) if sel else None
    q = [r for r in rows if r["label"] != "NOINFO"]
    return {
        "n": n,
        "accuracy": sum(1 for r in rows if r["correct"]) / n if n else 0.0,
        "per_class": per_class,
        "coverage": sum(1 for r in q if r["coverage"]) / len(q) if q else 0.0,
        "citation": sum(1 for r in q if r["citation"]) / len(q) if q else 0.0,
        "invalid": sum(1 for r in rows if r["status"] not in (None, "ok")),
        "rows": rows,
    }


def pairwise(a: dict[int, dict], b: dict[int, dict]) -> dict:
    common = sorted(set(a) & set(b))
    fixed = broke = 0
    for cid in common:
        ca = bool(a[cid]["parsed"] and a[cid]["parsed"]["label"] == a[cid].get("gold_label"))
        cb = bool(b[cid]["parsed"] and b[cid]["parsed"]["label"] == b[cid].get("gold_label"))
        if not ca and cb:
            fixed += 1
        elif ca and not cb:
            broke += 1
    return {"n": len(common), "fixed": fixed, "broke": broke}


def md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", action="store_true")
    args = p.parse_args(argv)

    claims_list = load_claims("dev")
    claims = {int(c["id"]): c for c in claims_list}
    split = read_json(ROOT / "data" / "split_dev.json")
    dev_ids = [int(x) for x in split["dev"]]
    hold_ids = [int(x) for x in split["holdout"]]

    rank_dev = latest("*rank_dev*")
    if rank_dev is None:
        raise SystemExit("no dev ranking run")
    found_dev = load_rankings(rank_dev, "dev")
    ids_q_dev = qplus(claims, dev_ids)

    sm = {v: search_metrics(found_dev[v], ids_q_dev, claims) for v in VARIANTS}
    tables = ["# Таблицы отчёта ЛР3", "", f"Ranking run: `{rank_dev.name}`", ""]

    tables.append("## Эксперимент 1. Поиск на dev (60 утверждений Q+)")
    tables.append("")
    rows = []
    for v in VARIANTS:
        rows.append([NAMES[v], f"{sm[v][3]['hit'] * 100:.1f}", f"{sm[v][3]['recall'] * 100:.1f}",
                     f"{sm[v][3]['mrr']:.3f}", f"{sm[v][20]['recall'] * 100:.1f}"])
    tables.append(md(["вариант", "Hit@3, %", "Recall@3, %", "MRR@3", "Recall@20, %"], rows))
    tables.append("")

    comp3 = complementarity(found_dev, ids_q_dev, claims, depth=3)
    comp20 = complementarity(found_dev, ids_q_dev, claims, depth=20)
    tables.append("Дополнительность на dev (сколько утверждений нашли обоснование):")
    tables.append("")
    rows = [[g, comp3[g]["n"], comp3[g]["rrf_kept"], comp20[g]["n"], comp20[g]["rrf_kept"]]
            for g in ("both", "dense_only", "bm25_only", "neither")]
    tables.append(md(["группа", "глубина 3", "RRF сохранил @3", "глубина 20", "RRF сохранил @3 (20)"], rows))
    tables.append("")

    # ---- answers on dev ----
    gen = {}
    lr2 = lr2_dense_dev()
    if lr2 is not None:
        gen["dense"] = load_gen(lr2)
    for v in ("rrf", "rrf_ce", "bm25"):
        d = latest_gen("dev", v)
        if d is not None:
            gen[v] = load_gen(d)
    am = {}
    for v, recs in gen.items():
        for cid, r in recs.items():
            r["gold_label"] = claim_label(claims[cid])
        am[v] = answer_metrics(recs, claims, dev_ids)

    tables.append("## Эксперимент 2. Ответы модели на dev (90 утверждений)")
    tables.append("")
    rows = []
    for v in VARIANTS:
        if v not in am:
            continue
        a = am[v]
        rows.append([NAMES[v], f"{a['accuracy'] * 100:.1f}",
                     f"{a['per_class']['SUPPORT'] * 100:.0f}", f"{a['per_class']['CONTRADICT'] * 100:.0f}",
                     f"{a['per_class']['NOINFO'] * 100:.0f}", f"{a['citation'] * 100:.1f}",
                     f"{a['coverage'] * 100:.1f}", a["invalid"]])
    tables.append(md(["вариант", "Accuracy, %", "SUPPORT", "CONTRADICT", "NOINFO",
                      "верная ссылка, %", "обоснование передано, %", "сбоев"], rows))
    tables.append("")

    pairs = []
    if "dense" in gen and "rrf" in gen:
        pairs.append(("Dense → RRF", pairwise(gen["dense"], gen["rrf"])))
    if "dense" in gen and "rrf_ce" in gen:
        pairs.append(("Dense → RRF + CE", pairwise(gen["dense"], gen["rrf_ce"])))
    if "rrf" in gen and "rrf_ce" in gen:
        pairs.append(("RRF → RRF + CE", pairwise(gen["rrf"], gen["rrf_ce"])))
    for name, pw in pairs:
        tables.append(f"Попарно {name}: исправил {pw['fixed']}, испортил {pw['broke']} из {pw['n']}.")
    tables.append("")

    # ---- timings ----
    rk_metrics = read_json(rank_dev / "metrics.json")
    tables.append("## Время поиска на запрос (медиана, мс; dev)")
    tables.append("")
    tm = rk_metrics["timings_ms"]
    rows = [[NAMES[v], f"{tm[v]['median']:.1f}", f"{tm[v]['min']:.1f}–{tm[v]['max']:.1f}"] for v in VARIANTS]
    tables.append(md(["вариант", "медиана", "диапазон"], rows))
    tables.append("")

    # ---- selection by the pre-registered rule ----
    selection = None
    order_simple = {"bm25": 0, "rrf": 1, "rrf_ce": 2}
    cands = [v for v in ("bm25", "rrf", "rrf_ce")]
    best = sorted(cands, key=lambda v: (-sm[v][3]["mrr"], -sm[v][3]["recall"], order_simple[v]))[0]
    selection = {
        "rule": "max MRR@3 on dev among BM25, RRF, RRF+CE; ties -> max Recall@3; ties -> simpler variant",
        "chosen": best,
        "dev_metrics": {v: {str(d): sm[v][d] for d in (3, 20)} for v in cands},
        "dense_reference": {str(d): sm["dense"][d] for d in (3, 20)},
        "commit": __import__("src.common", fromlist=["git"]).git("rev-parse", "HEAD"),
        "config_sha256": hashlib.sha256((ROOT / "configs" / "gen.yaml").read_bytes()).hexdigest(),
        "rankings_run": rank_dev.name,
    }
    (ROOT / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tables.append(f"## Правило выбора (записано до опытов)")
    tables.append("")
    tables.append(f"Выбран вариант **{NAMES[best]}** (MRR@3 = {sm[best][3]['mrr']:.3f} на dev). "
                  f"`selection.json` сохранён до запуска на holdout.")
    tables.append("")

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = range(len(VARIANTS))
    w = 0.26
    for j, (key, label) in enumerate((("hit", "Hit@3"), ("recall", "Recall@3"), ("mrr", "MRR@3"))):
        ax.bar([i + (j - 1) * w for i in x], [sm[v][3][key] * 100 for v in VARIANTS], width=w, label=label)
    ax.set_xticks(list(x))
    ax.set_xticklabels([NAMES[v] for v in VARIANTS])
    ax.set_ylabel("%")
    ax.set_title("Качество поиска на dev (Q+, 60 утверждений)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_search_dev.png", dpi=160)
    plt.close(fig)

    if am:
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        vs = [v for v in VARIANTS if v in am]
        ax.bar([NAMES[v] for v in vs], [am[v]["accuracy"] * 100 for v in vs], color="#2b6cb0")
        for i, v in enumerate(vs):
            ax.text(i, am[v]["accuracy"] * 100 + 0.8, f"{am[v]['accuracy'] * 100:.1f}", ha="center", fontsize=8)
        ax.set_ylabel("Accuracy, %")
        ax.set_ylim(0, 100)
        ax.set_title("Ответы модели: варианты поиска (dev, 90 утверждений)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "fig2_answers_dev.png", dpi=160)
        plt.close(fig)

    numbers = {"search_dev": sm, "complementarity": {"depth3": comp3, "depth20": comp20},
               "answers": {v: {k: val for k, val in am[v].items() if k != "rows"} for v in am},
               "pairwise": {name: pw for name, pw in pairs},
               "timings_ms": tm, "selection": selection}

    # ---- holdout ----
    if args.holdout:
        rank_hold = latest("*rank_holdout*")
        if rank_hold is not None:
            found_hold = load_rankings(rank_hold, "holdout")
            ids_q_hold = qplus(claims, hold_ids)
            smh = {v: search_metrics(found_hold[v], ids_q_hold, claims) for v in ("dense", best)}
            tables.append("## Эксперимент 3. Holdout (128 утверждений Q+, 210 ответов)")
            tables.append("")
            rows = []
            for v in ("dense", best):
                rows.append([NAMES[v], f"{sm[v][3]['hit'] * 100:.1f} / {smh[v][3]['hit'] * 100:.1f}",
                             f"{sm[v][3]['recall'] * 100:.1f} / {smh[v][3]['recall'] * 100:.1f}",
                             f"{sm[v][3]['mrr']:.3f} / {smh[v][3]['mrr']:.3f}",
                             f"{sm[v][20]['recall'] * 100:.1f} / {smh[v][20]['recall'] * 100:.1f}"])
            tables.append(md(["вариант", "Hit@3 (dev / holdout)", "Recall@3", "MRR@3", "Recall@20"], rows))
            tables.append("")
            genh = {}
            for v in ("dense", best):
                d = latest_gen("holdout", v)
                if d is not None:
                    genh[v] = load_gen(d)
            if genh:
                amh = {v: answer_metrics(recs, claims, hold_ids) for v, recs in genh.items()}
                rows = []
                for v in genh:
                    a = amh[v]
                    rows.append([NAMES[v], f"{a['accuracy'] * 100:.1f}",
                                 f"{a['per_class']['SUPPORT'] * 100:.0f}", f"{a['per_class']['CONTRADICT'] * 100:.0f}",
                                 f"{a['per_class']['NOINFO'] * 100:.0f}", f"{a['citation'] * 100:.1f}",
                                 f"{a['coverage'] * 100:.1f}"])
                tables.append("Ответы на holdout (210 утверждений):")
                tables.append("")
                tables.append(md(["вариант", "Accuracy, %", "SUPPORT", "CONTRADICT", "NOINFO",
                                  "верная ссылка, %", "обоснование передано, %"], rows))
                tables.append("")
                numbers["search_holdout"] = smh
                numbers["answers_holdout"] = {v: {k: val for k, val in amh[v].items() if k != "rows"}
                                              for v in amh}

    (ROOT / "reports" / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
    write_json(ROOT / "reports" / "numbers.json", numbers)
    print("\n".join(tables))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
