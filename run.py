#!/usr/bin/env python
"""One RAG run: all dev claims in one mode with one k.

    python run.py --config configs/rag_k3.yaml

Modes: llm_only, rag, oracle. Every call is appended to results.jsonl; the run
directory gets config.yaml, metadata.json, results.jsonl and metrics.json.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
import traceback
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
from src.index import (
    BGE_QUERY_PREFIX,
    check_index_integrity,
    encode_queries,
    load_encoder,
    load_index,
    query_prefix,
    search,
)
from src.prompts import (
    RESPONSE_FORMAT,
    build_llm_only_prompt,
    build_oracle_prompt,
    build_rag_prompt,
    parse_answer,
    rag_parts,
)
from src.scifact import claim_label, gold_rationales, load_claims, load_corpus


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-root", default="runs")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="debug: only the first N claims")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    base_url, model = endpoint["base_url"], endpoint["model"]
    mode, k = cfg["mode"], int(cfg.get("k", 0))

    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    corpus = load_corpus()
    claims = read_jsonl(ROOT / "data" / "claims_public_dev.jsonl")
    gold_claims = load_claims("dev") if mode == "oracle" else None
    emb, doc_ids = load_index()
    meta = check_index_integrity()
    encoder = load_encoder(cfg["encoder"], cfg.get("encoder_revision"))
    tok = Tokenizer(base_url)

    run_id = make_run_id(f"rag_{mode}_k{k}", str(len(claims)))
    rd = RunDir(ROOT / args.run_root, run_id)
    rd.start(
        experiment=cfg["experiment"],
        series=cfg.get("series", f"{mode}_k{k}"),
        mode=mode,
        k=k,
        n_claims=len(claims),
        config=cfg,
        endpoint={"base_url": base_url, "model": model},
        commit=git("rev-parse", "HEAD"),
        versions=versions(),
        data={
            "claims": {"path": "data/claims_public_dev.jsonl", "sha256": sha256_file(ROOT / "data" / "claims_public_dev.jsonl")},
            "index": {"path": meta["index_path"], "sha256": meta["index_sha256"], "encoder": meta.get("encoder_name"),
                      "revision": meta.get("hf_revision"), "dim": meta["dim"], "truncated_share": meta["truncated_share"]},
        },
        started_at=utc_now(),
    )
    write_yaml(rd.file("config.yaml"), cfg)

    client = make_client(base_url, endpoint.get("api_key", "none"), timeout=600.0)
    results_path = rd.file("results.jsonl")

    # ---- warm-up on a training claim, never counted -------------------- #
    train_public = read_jsonl(ROOT / "data" / "claims_public_train.jsonl")[0]
    warm_messages = build_llm_only_prompt(train_public["claim"])
    warm = client.chat.completions.create(
        model=model, messages=warm_messages, max_tokens=32, temperature=0.0,
        response_format=RESPONSE_FORMAT,
    )
    write_json(rd.file("warmup.json"), {"claim": train_public["claim"], "raw": warm.choices[0].message.content})

    queries = encode_queries(encoder, [c["claim"] for c in claims], query_prefix(cfg["encoder"]))
    gold_by_id = {int(c["id"]): c for c in (gold_claims or [])}

    def _oracle_inputs(claim_id: int):
        gold = gold_claims and gold_by_id.get(claim_id)
        if not gold:
            return None
        rats = gold_rationales(gold)
        for doc_id, lists in rats.items():
            doc = corpus.get(int(doc_id))
            if doc and lists:
                return doc, lists[0]
        return None

    records = []
    t_run0 = time.perf_counter()
    for i, (claim, qvec) in enumerate(zip(claims, queries)):
        if args.limit is not None and i >= args.limit:
            break
        cid = int(claim["id"])
        t0 = time.perf_counter()
        found = search(qvec, emb, doc_ids, int(cfg.get("top_k_stored", 5)))
        search_s = time.perf_counter() - t0

        if mode == "oracle":
            pair = _oracle_inputs(cid)
            if pair is None:
                continue
            doc, sentences = pair
            messages = build_oracle_prompt(claim["claim"], doc, sentences)
            passed = [{"doc_id": str(doc["doc_id"]), "score": None, "sentences": sentences}]
            prompt_tokens = tok.prompt_tokens(messages)
        elif mode == "llm_only":
            messages = build_llm_only_prompt(claim["claim"])
            passed = []
            prompt_tokens = tok.prompt_tokens(messages)
        else:
            preamble, tail = rag_parts(claim["claim"])
            # only the first k documents of the ranking may enter the prompt
            block, passed, prompt_tokens = assemble(
                found[:k], corpus, preamble, tail, int(cfg["budget_tokens"]), tok,
                margin=int(cfg.get("budget_margin", 48)),
            )
            messages = build_rag_prompt(claim["claim"], block)
            prompt_tokens = tok.prompt_tokens(messages)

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
        if status == "ok":
            parsed, parse_status = parse_answer(raw, passed_map, require_citation=(mode != "llm_only"))
        else:
            parsed, parse_status = None, "error"

        rec = {
            "claim_id": cid,
            "claim": claim["claim"],
            "mode": mode,
            "k": k,
            "found": [{"doc_id": str(d), "score": s} for d, s in found],
            "passed": passed,
            "prompt_tokens": prompt_tokens,
            "usage_prompt_tokens": getattr(usage, "prompt_tokens", None),
            "usage_output_tokens": getattr(usage, "completion_tokens", None),
            "raw": raw,
            "parsed": parsed,
            "parse_status": parse_status,
            "status": "ok" if status == "ok" else status,
            "search_time_s": round(search_s, 5),
            "generation_time_s": round(gen_s, 3),
        }
        records.append(rec)
        append_jsonl(results_path, rec)
        print(
            f"[{i + 1}/{len(claims)}] claim {cid} k={k} passed={len(passed)} "
            f"ptok={rec['usage_prompt_tokens'] or prompt_tokens} ans={parsed and parsed['label']} "
            f"{parse_status} {gen_s:.1f}s",
            flush=True,
        )

    ok = [r for r in records if r["status"] == "ok" and r["parse_status"] == "ok"]
    invalid = [r for r in records if r["parse_status"] != "ok"]
    metrics = {
        "mode": mode,
        "k": k,
        "n_planned": len(claims),
        "n_records": len(records),
        "n_ok": len(ok),
        "n_failed": len(records) - len(ok),
        "n_parse_invalid": len(invalid),
        "parse_status_counts": _counts([r["parse_status"] for r in records]),
        "mean_prompt_tokens": statistics.mean(r["usage_prompt_tokens"] or r["prompt_tokens"] for r in records),
        "max_prompt_tokens": max((r["usage_prompt_tokens"] or r["prompt_tokens"]) for r in records),
        "mean_passed_docs": statistics.mean(len(r["passed"]) for r in records) if mode != "llm_only" else 0.0,
        "mean_passed_sentences": statistics.mean(sum(len(p["sentences"]) for p in r["passed"]) for r in records),
        "mean_search_ms": 1000 * statistics.mean(r["search_time_s"] for r in records),
        "mean_generation_s": statistics.mean(r["generation_time_s"] for r in records),
        "run_wall_s": round(time.perf_counter() - t_run0, 1),
        "budget_tokens": int(cfg["budget_tokens"]),
    }
    write_json(rd.file("metrics.json"), metrics)
    rd.complete(metrics=metrics)

    if not args.no_mlflow:
        mlflow = tracking.init("lr2")
        with mlflow.start_run(run_name=run_id):
            tracking.log_params(
                mlflow,
                {"mode": mode, "k": k, "model": model, "budget": cfg["budget_tokens"],
                 "encoder": meta.get("encoder_name"), "max_output": cfg["max_output_tokens"]},
            )
            tracking.log_metrics(
                mlflow,
                {key: value for key, value in metrics.items() if isinstance(value, (int, float))},
            )
            mlflow.set_tags({"work": "lr2", "series": cfg.get("series", mode), "run_dir": run_id})
            mlflow.log_artifacts(str(rd.path))
        mlflow.end_run()

    print(f"run_id {run_id}")
    print(f"failed {metrics['n_failed']} of {metrics['n_records']}")
    return 0


def _counts(values: list[str]) -> dict:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        raise
