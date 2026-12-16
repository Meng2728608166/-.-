#!/usr/bin/env python
"""Checks before the LR1 experiments (section 3.4 of the lab).

    python scripts/check_impl.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.client import make_client, metrics_from_timestamps, timed_chat
from src.harness import ROOT, read_yaml

RESULTS = []


def record(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def check_metrics_arithmetic() -> None:
    m = metrics_from_timestamps(0.0, 0.4, 2.4, 101)
    ok = abs(m["ttft_s"] - 0.4) < 1e-12 and abs(m["tpot_s"] - 0.02) < 1e-12
    record("t0=0, t1=0.4, tN=2.4, N=101 -> TTFT 400 ms, TPOT 20 ms", ok,
           f"{m['ttft_s'] * 1000:.0f} ms / {m['tpot_s'] * 1000:.0f} ms")


def check_exact_length(client, endpoint) -> None:
    messages = [{"role": "user", "content": "Count from one to one hundred."}]
    m = timed_chat(client, endpoint["model"], messages, 64, "check-64", "check")
    ok = m.status == "ok" and m.output_tokens == 64
    record("max_tokens=64 with ignore_eos returns exactly 64 tokens", ok, f"{m.output_tokens}")


def check_temperature_zero(client, endpoint) -> None:
    messages = [{"role": "user", "content": "Name the capital of France in one word."}]
    a = timed_chat(client, endpoint["model"], messages, 16, "check-t0-a", "check")
    b = timed_chat(client, endpoint["model"], messages, 16, "check-t0-b", "check")
    ok = a.status == "ok" and b.status == "ok"
    same = a.text == b.text
    record("same request at temperature 0: texts compared", ok, f"identical={same}")


def check_kv_capacity() -> None:
    # numbers from the passport: 36 layers, 8 KV heads, head dim 128
    layers, kv_heads, head_dim = 36, 8, 128
    fp16 = 2 * layers * kv_heads * head_dim * 2
    q8 = 2 * layers * kv_heads * head_dim * 1.0625
    log_mib = 614.0  # from the launch log at -c 8192 with q8_0
    implied = log_mib * 1024 * 1024 / 8192
    ok = abs(implied - q8) / q8 < 0.12
    record(
        "KV cache from the log matches the formula (q8_0)",
        ok,
        f"log implies {implied / 1024:.1f} KiB/token, formula {q8 / 1024:.1f} KiB/token, fp16 {fp16 / 1024:.0f} KiB",
    )


def main() -> int:
    check_metrics_arithmetic()
    check_kv_capacity()
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    client = make_client(endpoint["base_url"], endpoint.get("api_key", "none"))
    try:
        check_exact_length(client, endpoint)
        check_temperature_zero(client, endpoint)
    except Exception as exc:  # noqa: BLE001
        record("server reachable", False, str(exc))
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
