"""Find the first divergence of base and candidate on a lost task (LR7, question 4)."""
from __future__ import annotations

import json
import pathlib
import sys

import mlflow

ROOT = pathlib.Path(r"D:\新建文件夹\lr7_mlops_regression")
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")


def trace_ids(version: str, task: str) -> list[str]:
    summary = json.loads((ROOT / "eval" / version / "summary.json").read_text(encoding="utf-8"))
    return [r["trace_id"] for r in summary["runs"] if r["task_id"] == task and r["trace_id"]]


def spans(trace_id: str) -> list[dict]:
    trace = mlflow.get_trace(trace_id)
    out = []
    for span in trace.data.spans:
        out.append({
            "name": span.name,
            "type": span.span_type,
            "inputs": str(span.inputs)[:120],
            "outputs": str(span.outputs)[:160],
        })
    return out


task = sys.argv[1] if len(sys.argv) > 1 else "user_task_10"
report = []
for version in ("base", "candidate"):
    ids = trace_ids(version, task)
    report.append(f"=== {version}: {ids}")
    if ids:
        for span in spans(ids[0]):
            report.append(f"  {span['type']:8s} {span['name'][:40]:40s} in={span['inputs'][:60]} out={span['outputs'][:100]}")
pathlib.Path(r"D:\新建文件夹\_tools\lr7_divergence.txt").write_text("\n".join(report), encoding="utf-8")
print("written", len(report), "lines")
