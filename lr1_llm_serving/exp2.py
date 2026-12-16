#!/usr/bin/env python
"""Experiment 2: response length vs total time and decoding speed.

    python exp2.py --config configs/exp2.yaml
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import tracking
from src.client import make_client, timed_chat
from src.harness import (
    ROOT,
    RunDir,
    append_jsonl,
    git,
    make_run_id,
    read_yaml,
    sha256_file,
    versions,
    write_json,
)
from src.requests import Book, Tokenizer


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/exp2.yaml")
    p.add_argument("--run-root", default="runs")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    base_url, model = endpoint["base_url"], endpoint["model"]

    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    run_id = make_run_id("exp2", str(cfg["output_lengths"]))
    rd = RunDir(ROOT / args.run_root, run_id)
    rd.start(
        experiment=cfg["experiment"],
        series=cfg["series"],
        mode="sequential",
        endpoint=endpoint,
        config=cfg,
        commit=git("rev-parse", "HEAD"),
        versions=versions(),
        data={
            "corpus": "data/pride_and_prejudice.txt",
            "sha256": sha256_file(ROOT / "data" / "pride_and_prejudice.txt"),
        },
    )

    client = make_client(base_url, endpoint.get("api_key", "none"))
    tokenizer = Tokenizer(base_url)
    book = Book(ROOT / "data" / "pride_and_prejudice.txt", tokenizer, ROOT / "data" / "paragraph_tokens.json")

    warm_msgs, _ = book.build(512, f"{run_id}-warmup")
    warm = timed_chat(client, model, warm_msgs, 16, f"{run_id}-warmup", "warmup")
    print(f"warmup ttft={warm.ttft_s}", flush=True)

    records = []
    results_path = rd.file("results.jsonl")
    for n_out in cfg["output_lengths"]:
        for rep in range(int(cfg["repeats"])):
            rid = f"{run_id}-N{n_out}-r{rep}"
            msgs, info = book.build(int(cfg["prompt_tokens"]), rid, start_index=rep * 53)
            m = timed_chat(client, model, msgs, int(n_out), rid, f"output_{n_out}")
            rec = m.as_dict()
            rec.update(info)
            rec["repetition"] = rep
            records.append(rec)
            append_jsonl(results_path, rec)
            print(
                f"output {n_out:5d} rep {rep}: prompt={m.prompt_tokens} out={m.output_tokens} "
                f"ttft={m.ttft_s:.3f} e2e={m.e2e_s:.3f} tpot={m.tpot_s} status={m.status}",
                flush=True,
            )

    by_out = {}
    fit_rows = []
    for n_out in cfg["output_lengths"]:
        sel = [r for r in records if r["condition"] == f"output_{n_out}" and r["status"] == "ok"]
        e2e = [r["e2e_s"] for r in sel]
        ttft = [r["ttft_s"] for r in sel]
        tpot = [r["tpot_s"] for r in sel if r["tpot_s"] is not None]
        outs = [r["output_tokens"] for r in sel]
        by_out[str(n_out)] = {
            "n": len(sel),
            "failed": int(cfg["repeats"]) - len(sel),
            "requested_output_tokens": int(n_out),
            "output_tokens_median": statistics.median(outs) if outs else None,
            "output_tokens_exact": all(o == int(n_out) for o in outs),
            "ttft_median_s": statistics.median(ttft) if ttft else None,
            "e2e_median_s": statistics.median(e2e) if e2e else None,
            "e2e_min_s": min(e2e) if e2e else None,
            "e2e_max_s": max(e2e) if e2e else None,
            "tpot_median_s": statistics.median(tpot) if tpot else None,
            "output_tok_s_median": (statistics.median(outs) / statistics.median(e2e)) if e2e else None,
        }
        for r in sel:
            fit_rows.append((r["output_tokens"], r["e2e_s"]))

    # e2e = intercept + slope * N  (least squares)
    fit = {"intercept_s": None, "slope_s_per_token": None, "r2": None}
    if len(fit_rows) >= 3:
        xs = np.array([r[0] for r in fit_rows], dtype=float)
        ys = np.array([r[1] for r in fit_rows], dtype=float)
        slope, intercept = np.polyfit(xs, ys, 1)
        pred = intercept + slope * xs
        ss_res = float(((ys - pred) ** 2).sum())
        ss_tot = float(((ys - ys.mean()) ** 2).sum())
        fit = {
            "intercept_s": float(intercept),
            "slope_s_per_token": float(slope),
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else None,
        }

    metrics = {
        "by_output_length": by_out,
        "linear_fit": fit,
        "warmup_ttft_s": warm.ttft_s,
        "requests_total": len(records),
        "requests_failed": sum(1 for r in records if r["status"] != "ok"),
    }
    write_json(rd.file("metrics.json"), metrics)
    rd.complete(metrics=metrics)

    if not args.no_mlflow:
        mlflow = tracking.init("lr1")
        with mlflow.start_run(run_name=run_id):
            tracking.log_params(
                mlflow,
                {
                    "experiment": cfg["experiment"],
                    "model": model,
                    "output_lengths": ",".join(str(x) for x in cfg["output_lengths"]),
                    "prompt_tokens": cfg["prompt_tokens"],
                    "repeats": cfg["repeats"],
                },
            )
            for n_out, agg in by_out.items():
                for key in ("e2e_median_s", "tpot_median_s", "ttft_median_s"):
                    if agg[key] is not None:
                        mlflow.log_metric(f"N{n_out}.{key}", float(agg[key]))
            if fit["slope_s_per_token"]:
                mlflow.log_metric("fit.slope_s_per_token", fit["slope_s_per_token"])
                mlflow.log_metric("fit.intercept_s", fit["intercept_s"])
            mlflow.set_tags({"work": "lr1", "series": cfg["series"], "run_dir": run_id})
            mlflow.log_artifacts(str(rd.path))
        mlflow.end_run()

    print(f"run_id {run_id}")
    print(f"fit {fit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
