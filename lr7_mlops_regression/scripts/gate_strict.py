#!/usr/bin/env python
"""Recompute the gate without the majority rule (question 7 of the defence).

    python scripts/gate_strict.py eval/base/summary.json eval/aa/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def strict(base: dict, cand: dict) -> tuple[str, list[str]]:
    if set(base["tasks"]) != set(cand["tasks"]):
        return "ERROR", ["разные списки задач"]
    protected = [t for t, outs in base["tasks"].items() if all(outs)]
    lost = [t for t in protected if not all(cand["tasks"][t])]
    if lost:
        return "FAIL", lost
    return ("REVIEW" if len(protected) < 5 else "PASS"), []


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    base, cand = load(args[0]), load(args[1])
    status, lost = strict(base, cand)
    print(f"strict gate {base['version']} vs {cand['version']}: {status}")
    if lost:
        print("lost:", ", ".join(sorted(lost)))
    print(f"protected: {sum(1 for v in base['tasks'].values() if all(v))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
