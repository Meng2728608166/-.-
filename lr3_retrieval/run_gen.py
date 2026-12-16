#!/usr/bin/env python
"""Generate answers for one ranking variant of LR3.

    python run_gen.py --split dev --variant rrf --rankings runs/<rank_run_id>
    python run_gen.py --split holdout --variant dense --rankings runs/<rank_run_id>

The model, prompts, JSON Schema and the 2048-token budget are exactly those of
LR2; only the three documents handed to the context builder change.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking
from src.client import make_client
from src.common import (
    ROOT,
    RunDir,
    append_jsonl,
    git,
    make_run_id,
    read_json,
    read_jsonl,
    read_yaml,
    sha256_file,
    utc_now,
    versions,
    write_json,
    write_yaml,
)
from src.context import Tokenizer, assemble
from src.prompts import RESPONSE_FORMAT, build_rag_prompt, parse_answer, rag_parts
from src.scifact import load_corpus


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "holdout"], required=True)
    p.add_argument("--variant", choices=["dense", "bm25", "rrf", "rrf_ce"], required=True)
    p.add_argument("--rankings", required=True, help="run directory or its rankings sub-directory")
    p.add_argument("--config", default="configs/gen.yaml")
    p.add_argument("--run-root", default="runs")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    base_url, model = endpoint["base_url"], endpoint["model"]

    if git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    rank_dir = Path(args.rankings)
    if not rank_dir.is_absolute():
        rank_dir = ROOT / rank_dir
    if (rank_dir / "rankings").is_dir():
        rank_dir = rank_dir / "rankings"
    rank_path = rank_dir / f"{args.variant}.jsonl"
    rankings = {int(r["claim_id"]): r for r in read_jsonl(rank_path)}
    claims = read_jsonl(ROOT / "data" / ("claims_public_dev.jsonl" if args.split == "dev" else "claims_public_holdout.jsonl"))
    corpus = load_corpus()

    run_id = make_run_id(f"gen_{args.split}_{args.variant}", str(len(claims)))
    rd = RunDir(ROOT / args.run_root, run_id)
    rd.start(
        experiment="lr3",
        split=args.split,
        variant=args.variant,
        k=int(cfg["k"]),
        n_claims=len(claims),
        endpoint={"base_url": base_url, "model": model},
        config=cfg,
        commit=git("rev-parse", "HEAD"),
        versions=versions(),
        rankings={"path": str(rank_path.relative_to(ROOT)), "sha256": sha256_file(rank_path)},
        data={"claims": {"path": f"data/claims_public_{args.split}.jsonl",
                         "sha256": sha256_file(ROOT / "data" / f"claims_public_{args.split}.jsonl")}},
    )
    write_yaml(rd.file("config.yaml"), cfg)

    client = make_client(base_url, endpoint.get("api_key", "none"), timeout=900.0)
    tok = Tokenizer(base_url)
    results_path = rd.file("results.jsonl")

    warm = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with the single word: ok"}],
        max_tokens=8,
        temperature=0.0,
    )
    write_json(rd.file("warmup.json"), {"reply": warm.choices[0].message.content})

    records = []
    t_run = time.perf_counter()
    for i, claim in enumerate(claims):
        if args.limit is not None and i >= args.limit:
            break
        cid = int(claim["id"])
        rank = rankings.get(cid)
        if rank is None:
            raise SystemExit(f"claim {cid} is missing in {rank_path}")
        top = [(int(f["doc_id"]), float(f["score"])) for f in rank["found"][: int(cfg["k"])]]
        preamble, tail = rag_parts(claim["claim"])
        block, passed, prompt_tokens = assemble(
            top, corpus, preamble, tail, int(cfg["budget_tokens"]), tok, margin=int(cfg["budget_margin"])
        )
        messages = build_rag_prompt(claim["claim"], block)

        t1 = time.perf_counter()
        raw, status, usage = None, "ok", None
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=int(cfg["max_output_tokens"]),
                temperature=float(cfg["temperature"]),
                response_format=RESPONSE_FORMAT,
            )
            raw = resp.choices[0].message.content
            usage = resp.usage
        except Exception as exc:  # noqa: BLE001
            status = f"error:{type(exc).__name__}:{exc}"
        gen_s = time.perf_counter() - t1

        passed_map = {p["doc_id"]: set(p["sentences"]) for p in passed}
        parsed, parse_status = (parse_answer(raw, passed_map) if status == "ok" else (None, "error"))

        rec = {
            "claim_id": cid,
            "claim": claim["claim"],
            "split": args.split,
            "variant": args.variant,
            "k": int(cfg["k"]),
            "found_top5": rank["found"][:5],
            "passed": passed,
            "prompt_tokens": prompt_tokens,
            "usage_prompt_tokens": getattr(usage, "prompt_tokens", None),
            "usage_output_tokens": getattr(usage, "completion_tokens", None),
            "raw": raw,
            "parsed": parsed,
            "parse_status": parse_status,
            "status": "ok" if status == "ok" else status,
            "generation_time_s": round(gen_s, 3),
        }
        records.append(rec)
        append_jsonl(results_path, rec)
        print(f"[{i + 1}/{len(claims)}] {args.variant} claim {cid} {parsed and parsed['label']} {parse_status} {gen_s:.1f}s", flush=True)

    ok = [r for r in records if r["status"] == "ok" and r["parse_status"] == "ok"]
    metrics = {
        "split": args.split,
        "variant": args.variant,
        "n_planned": len(claims),
        "n_records": len(records),
        "n_ok": len(ok),
        "n_parse_invalid": len(records) - len(ok),
        "mean_prompt_tokens": statistics.mean(r["usage_prompt_tokens"] or r["prompt_tokens"] for r in records),
        "mean_generation_s": statistics.mean(r["generation_time_s"] for r in records),
        "run_wall_s": round(time.perf_counter() - t_run, 1),
        "budget_tokens": int(cfg["budget_tokens"]),
        "finished_at": utc_now(),
    }
    write_json(rd.file("metrics.json"), metrics)
    rd.complete(metrics=metrics)

    mlflow = tracking.init("lr3")
    with mlflow.start_run(run_name=run_id):
        tracking.log_params(mlflow, {"split": args.split, "variant": args.variant, "model": model,
                                     "budget": cfg["budget_tokens"], "k": cfg["k"]})
        tracking.log_metrics(mlflow, {k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifacts(str(rd.path))
    mlflow.end_run()

    print(f"run_id {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
