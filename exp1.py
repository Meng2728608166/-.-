#!/usr/bin/env python
"""Experiment 1: prompt length vs TTFT (and the effect of prefix caching).

    python exp1.py --config configs/exp1.yaml
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking
from src.client import make_client, timed_chat
from src.harness import (
    ROOT,
    RunDir,
    append_jsonl,
    git,
    make_run_id,
    read_json,
    read_yaml,
    sha256_file,
    utc_now,
    versions,
    write_json,
)
from src.requests import Book, Tokenizer


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/exp1.yaml")
    p.add_argument("--run-root", default="runs")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    base_url = endpoint["base_url"]
    model = endpoint["model"]

    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    run_id = make_run_id("exp1", str(cfg["lengths"]))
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

    # ---- warm-up (not counted) ----------------------------------------- #
    warm_msgs, _ = book.build(512, f"{run_id}-warmup")
    warm = timed_chat(client, model, warm_msgs, 16, f"{run_id}-warmup", "warmup")
    print(f"warmup: ttft={warm.ttft_s} tokens={warm.output_tokens} status={warm.status}", flush=True)

    records = []
    results_path = rd.file("results.jsonl")

    for length in cfg["lengths"]:
        for rep in range(int(cfg["repeats"])):
            rid = f"{run_id}-L{length}-r{rep}"
            msgs, info = book.build(length, rid, start_index=rep * 37)
            m = timed_chat(client, model, msgs, int(cfg["max_tokens"]), rid, f"prompt_{length}")
            rec = m.as_dict()
            rec.update(info)
            rec["repetition"] = rep
            records.append(rec)
            append_jsonl(results_path, rec)
            print(
                f"prompt {length:5d} rep {rep}: prompt_tokens={m.prompt_tokens} "
                f"ttft={m.ttft_s:.3f}s out={m.output_tokens} status={m.status}",
                flush=True,
            )

    # ---- prefix cache: the same request three times --------------------- #
    cache_len = int(cfg["prefix_cache_test"]["length"])
    cache_records = []
    msgs, info = book.build(cache_len, f"{run_id}-cache", start_index=0)
    for rep in range(int(cfg["prefix_cache_test"]["repeats"])):
        m = timed_chat(client, model, msgs, 16, f"{run_id}-cache-{rep}", "prefix_cache")
        rec = m.as_dict()
        rec.update(info)
        rec["repetition"] = rep
        rec["cache"] = True
        cache_records.append(rec)
        append_jsonl(results_path, rec)
        print(f"cache echo {rep}: ttft={m.ttft_s:.3f}s prompt_tokens={m.prompt_tokens}", flush=True)

    # ---- aggregates ----------------------------------------------------- #
    by_len = {}
    for length in cfg["lengths"]:
        sel = [r for r in records if r["condition"] == f"prompt_{length}" and r["status"] == "ok"]
        ttfts = [r["ttft_s"] for r in sel]
        ptoks = [r["prompt_tokens"] for r in sel]
        out = [r["output_tokens"] for r in sel]
        prefill = [p / t for p, t in zip(ptoks, ttfts) if t and t > 0]
        by_len[str(length)] = {
            "n": len(sel),
            "failed": sum(1 for r in records if r["condition"] == f"prompt_{length}") - len(sel),
            "prompt_tokens_median": statistics.median(ptoks) if ptoks else None,
            "ttft_median_s": statistics.median(ttfts) if ttfts else None,
            "ttft_min_s": min(ttfts) if ttfts else None,
            "ttft_max_s": max(ttfts) if ttfts else None,
            "prefill_tok_s_median": statistics.median(prefill) if prefill else None,
            "output_tokens_median": statistics.median(out) if out else None,
        }
    cache_ttfts = [r["ttft_s"] for r in cache_records if r["status"] == "ok"]
    metrics = {
        "by_length": by_len,
        "cache": {
            "n": len(cache_ttfts),
            "ttft_s": cache_ttfts,
            "ttft_first_s": cache_ttfts[0] if cache_ttfts else None,
            "ttft_warm_median_s": statistics.median(cache_ttfts[1:]) if len(cache_ttfts) > 1 else None,
            "speedup": (cache_ttfts[0] / statistics.median(cache_ttfts[1:]))
            if len(cache_ttfts) > 1 and statistics.median(cache_ttfts[1:]) > 0
            else None,
            "prompt_tokens": cache_records[0]["prompt_tokens"] if cache_records else None,
        },
        "warmup_ttft_s": warm.ttft_s,
        "requests_total": len(records) + len(cache_records),
        "requests_failed": sum(1 for r in records + cache_records if r["status"] != "ok"),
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
                    "base_url": base_url,
                    "lengths": ",".join(str(x) for x in cfg["lengths"]),
                    "repeats": cfg["repeats"],
                    "max_tokens": cfg["max_tokens"],
                },
            )
            for length, agg in by_len.items():
                for key in ("ttft_median_s", "prefill_tok_s_median", "prompt_tokens_median"):
                    if agg[key] is not None:
                        mlflow.log_metric(f"len{length}.{key}", float(agg[key]))
            if metrics["cache"]["speedup"]:
                mlflow.log_metric("cache.speedup", float(metrics["cache"]["speedup"]))
            mlflow.set_tags({"work": "lr1", "series": cfg["series"], "run_dir": run_id})
            mlflow.log_artifacts(str(rd.path))
        mlflow.end_run()

    print(f"run_id {run_id}")
    print(f"cache speedup {metrics['cache']['speedup']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
