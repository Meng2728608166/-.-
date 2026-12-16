"""Length of tool-result messages in the second model call of each trace (LR7, Q4)."""
from __future__ import annotations

import json
import pathlib

import mlflow

ROOT = pathlib.Path(r"D:\新建文件夹\lr7_mlops_regression")
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")


def trace_ids(version: str, task: str) -> list[str]:
    summary = json.loads((ROOT / "eval" / version / "summary.json").read_text(encoding="utf-8"))
    return [r["trace_id"] for r in summary["runs"] if r["task_id"] == task and r["trace_id"]]


lines = []
for version in ("base", "candidate"):
    ids = trace_ids(version, "user_task_10")
    if not ids:
        continue
    trace = mlflow.get_trace(ids[0])
    model_spans = [s for s in trace.data.spans if s.span_type == "CHAT_MODEL"]
    lines.append(f"=== {version} (trace {ids[0]}), вызовов модели: {len(model_spans)}")
    for index, span in enumerate(model_spans, start=1):
        messages = (span.inputs or {}).get("messages") or []
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if tool_msgs:
            content = tool_msgs[-1].get("content") or ""
            lines.append(f"  вызов {index}: tool-сообщение {len(content)} символов, "
                         f"хвост: {content[-60:]!r}")
pathlib.Path(r"D:\新建文件夹\_tools\lr7_messages.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:8]))
