#!/usr/bin/env python
"""Experiment 3: concurrent clients, throughput, latency and goodput.

    python exp3.py --config configs/exp3.yaml

Each of the c clients sends the next request as soon as the previous one is
answered. A request is "good" when it meets the interactive limits declared in
the config (TTFT p90 and median TPOT).
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from src import tracking
from src.client import make_async_client, timed_chat_async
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
    p.add_argument("--config", default="configs/exp3.yaml")
    p.add_argument("--run-root", default="runs")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    return p.parse_args(argv)


def server_metrics(base_url: str) -> dict:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    try:
        r = requests.get(f"{root}/metrics", timeout=5)
        if r.status_code != 200:
            return {"available": False, "status": r.status_code}
        keep = {}
        for line in r.text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            name = line.split("{")[0].split(" ")[0]
            if any(tag in name for tag in ("requests", "kv_cache", "tokens", "slots", "prompt")):
                keep[name] = line.strip()[:200]
        return {"available": True, "lines": keep}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}


async def run_level(client, model, book, cfg, level: int, run_id: str, records_path: Path) -> dict:
    n_requests = max(int(cfg["requests_floor"]), int(cfg["requests_per_client"]) * level)
    queue: deque = deque(range(n_requests))
    results = []
    before = server_metrics(cfg["_base_url"])
    t_start = None
    lock = asyncio.Lock()

    async def worker(k: int) -> None:
        nonlocal t_start
        while True:
            try:
                idx = queue.popleft()
            except IndexError:
                return
            rid = f"{run_id}-c{level}-w{k}-n{idx}"
            msgs, info = book.build(int(cfg["prompt_tokens"]), rid, start_index=(idx * 71 + k * 13) % 900)
            async with lock:
                if t_start is None:
                    t_start = __import__("time").perf_counter()
            m = await timed_chat_async(
                client, model, msgs, int(cfg["max_tokens"]), rid, f"level_{level}"
            )
            rec = m.as_dict()
            rec.update(info)
            rec["concurrent_clients"] = level
            rec["worker"] = k
            rec["request_index"] = idx
            results.append(rec)
            append_jsonl(records_path, rec)

    await asyncio.gather(*(worker(k) for k in range(level)))
    after = server_metrics(cfg["_base_url"])
    import time

    t_end = max(r["client_finished_at"] for r in results)
    wall = t_end - t_start
    ok = [r for r in results if r["status"] == "ok"]
    ttfts = [r["ttft_s"] for r in ok]
    tpots = [r["tpot_s"] for r in ok if r["tpot_s"] is not None]
    out_tokens = sum(r["output_tokens"] or 0 for r in ok)
    ttft_limit = float(cfg["limits"]["ttft_s"])
    tpot_limit = float(cfg["limits"]["tpot_s"])
    good = [
        r
        for r in ok
        if r["ttft_s"] is not None
        and r["ttft_s"] <= ttft_limit
        and r["tpot_s"] is not None
        and r["tpot_s"] <= tpot_limit
    ]
    agg = {
        "clients": level,
        "requests": n_requests,
        "requests_ok": len(ok),
        "requests_failed": len(results) - len(ok),
        "wall_s": round(wall, 3),
        "output_tokens": out_tokens,
        "throughput_tok_s": round(out_tokens / wall, 2) if wall > 0 else None,
        "requests_per_s": round(len(ok) / wall, 3) if wall > 0 else None,
        "ttft_median_s": round(statistics.median(ttfts), 4) if ttfts else None,
        "ttft_p90_s": round(float(__import__("numpy").percentile(ttfts, 90)), 4) if ttfts else None,
        "ttft_max_s": round(max(ttfts), 4) if ttfts else None,
        "tpot_median_s": round(statistics.median(tpots), 4) if tpots else None,
        "tpot_p90_s": round(float(__import__("numpy").percentile(tpots, 90)), 4) if tpots else None,
        "e2e_median_s": round(statistics.median([r["e2e_s"] for r in ok]), 3) if ok else None,
        "goodput_rps": round(len(good) / wall, 3) if wall > 0 else None,
        "good_fraction": round(len(good) / n_requests, 3),
        "limits": cfg["limits"],
        "server_metrics_before": before,
        "server_metrics_after": after,
    }
    print(
        f"level {level}: thr={agg['throughput_tok_s']} tok/s rps={agg['requests_per_s']} "
        f"ttft_p90={agg['ttft_p90_s']} tpot_med={agg['tpot_median_s']} goodput={agg['goodput_rps']}",
        flush=True,
    )
    return agg


async def amain(args) -> int:
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    base_url, model = endpoint["base_url"], endpoint["model"]
    cfg["_base_url"] = base_url

    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    run_id = make_run_id("exp3", str(cfg["levels"]))
    rd = RunDir(ROOT / args.run_root, run_id)
    rd.start(
        experiment=cfg["experiment"],
        series=cfg["series"],
        mode="async, c clients",
        endpoint=endpoint,
        config=cfg,
        commit=git("rev-parse", "HEAD"),
        versions=versions(),
        data={"corpus": "data/pride_and_prejudice.txt", "sha256": sha256_file(ROOT / "data" / "pride_and_prejudice.txt")},
    )

    client = make_async_client(base_url, endpoint.get("api_key", "none"), timeout=600.0)
    tokenizer = Tokenizer(base_url)
    book = Book(ROOT / "data" / "pride_and_prejudice.txt", tokenizer, ROOT / "data" / "paragraph_tokens.json")

    # one warm-up request per server start
    from src.client import make_client, timed_chat

    sync_client = make_client(base_url, endpoint.get("api_key", "none"))
    warm_msgs, _ = book.build(512, f"{run_id}-warmup")
    warm = timed_chat(sync_client, model, warm_msgs, 16, f"{run_id}-warmup", "warmup")
    print(f"warmup ttft={warm.ttft_s}", flush=True)

    records_path = rd.file("results.jsonl")
    levels = []
    for level in cfg["levels"]:
        levels.append(await run_level(client, model, book, cfg, int(level), run_id, records_path))

    metrics = {
        "levels": levels,
        "limits": cfg["limits"],
        "warmup_ttft_s": warm.ttft_s,
        "requests_total": sum(l["requests"] for l in levels),
        "requests_failed": sum(l["requests_failed"] for l in levels),
        "max_clients_within_limits": max(
            [l["clients"] for l in levels if l["good_fraction"] >= 0.9], default=0
        ),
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
                    "levels": ",".join(str(x) for x in cfg["levels"]),
                    "prompt_tokens": cfg["prompt_tokens"],
                    "max_tokens": cfg["max_tokens"],
                    "ttft_limit_s": cfg["limits"]["ttft_s"],
                    "tpot_limit_s": cfg["limits"]["tpot_s"],
                },
            )
            for lv in levels:
                for key in ("throughput_tok_s", "requests_per_s", "ttft_median_s", "ttft_p90_s",
                            "tpot_median_s", "goodput_rps", "good_fraction"):
                    if lv[key] is not None:
                        mlflow.log_metric(f"c{lv['clients']}.{key}", float(lv[key]))
            mlflow.set_tags({"work": "lr1", "series": cfg["series"], "run_dir": run_id})
            mlflow.log_artifacts(str(rd.path))
        mlflow.end_run()

    print(f"run_id {run_id}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    return asyncio.run(amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
