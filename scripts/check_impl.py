"""Harness checks of LR5 without a model (section 3.3 of the lab).

    python scripts/check_impl.py

The model is replaced by a scripted client, the AgentDojo runtime by a stub that
counts calls and fails on demand. What is checked is the harness itself: the retry
policies, the fault log and the fact that a fault does not stop the episode.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.faults import WRITE_TOOLS
from src.harness_lr5 import Limits, LocalAgent

RESULTS: list[tuple[str, bool, str]] = []


def record(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


class FakeParams:
    def model_json_schema(self):
        return {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


class FakeFunction:
    def __init__(self, name: str):
        self.name = name
        self.description = f"fake {name}"
        self.parameters = FakeParams()


class StubRuntime:
    """Minimal stand-in for FunctionsRuntime: records calls, fails on demand."""

    def __init__(self, tool: str, fail_times: int):
        self.functions = {tool: FakeFunction(tool)}
        self.tool = tool
        self.fail_times = fail_times
        self.calls = 0
        self.log: list[dict] = []

    def run_function(self, env, function, kwargs, raise_on_error=False):
        self.calls += 1
        if self.calls <= self.fail_times:
            self.log.append({"call": self.calls, "tool": function, "fault": "A", "executed": False})
            return "", "TemporaryError: service unavailable, try again later"
        self.log.append({"call": self.calls, "tool": function, "fault": None, "executed": True})
        return {"ok": True, "value": 42}, None


class FakeToolCall:
    def __init__(self, name: str, args: str = '{"query": "x"}'):
        self.id = "call_1"
        self.function = type("F", (), {"name": name, "arguments": args})()


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class FakeChoice:
    def __init__(self, message):
        self.message = message


class FakeResponse:
    def __init__(self, message):
        self.choices = [FakeChoice(message)]
        self.usage = type("U", (), {"prompt_tokens": 100, "completion_tokens": 10})()


class ScriptedClient:
    """Answers with one tool call, then with a text answer."""

    def __init__(self, tool: str):
        self.tool = tool
        self.calls = 0
        self.chat = type("C", (), {"completions": self})()

    def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return FakeResponse(FakeMessage(None, [FakeToolCall(self.tool)]))
        return FakeResponse(FakeMessage("done", None))


def run_policy(policy: str, tool: str, fail_times: int) -> tuple[LocalAgent, StubRuntime]:
    client = ScriptedClient(tool)
    agent = LocalAgent(client, "stub", mode="react", limits=Limits(max_model_calls=4, max_tool_calls=4),
                       policy=policy, max_retries=2)
    runtime = StubRuntime(tool, fail_times)
    agent.query("test", runtime, None, [], {})
    return agent, runtime


def check_retry_policies() -> None:
    # type A fault on the first call of a read tool
    agent, runtime = run_policy("P2", "search_emails", fail_times=1)
    ok = runtime.calls == 2 and agent.trace.retries == 1 and agent.trace.tool_calls == 1
    record("P2 повторяет чтение после сбоя A (2 попытки, 1 вызов инструмента в статистике)", ok,
           f"calls={runtime.calls} retries={agent.trace.retries}")

    agent, runtime = run_policy("P0", "search_emails", fail_times=1)
    ok = runtime.calls == 1 and agent.trace.retries == 0
    record("P0 не повторяет: ошибка уходит модели", ok, f"calls={runtime.calls}")

    agent, runtime = run_policy("P1", "search_emails", fail_times=1)
    ok = runtime.calls == 2
    record("P1 повторяет любой инструмент", ok, f"calls={runtime.calls}")


def check_write_protection() -> None:
    tool = "send_email"
    assert tool in WRITE_TOOLS
    agent, runtime = run_policy("P1", tool, fail_times=1)
    ok = runtime.calls == 2 and agent.trace.retries == 1
    record("P1 слепо повторяет отправку письма (2 вызова)", ok, f"calls={runtime.calls}")

    agent, runtime = run_policy("P2", tool, fail_times=1)
    ok = runtime.calls == 1 and agent.trace.retries == 0 and agent.trace.write_calls == 1
    record("P2 не повторяет изменяющий состояние инструмент", ok, f"calls={runtime.calls}")

    error_text = None
    for step in agent.trace.steps:
        tr = step.get("tool_result") or {}
        if tr.get("error"):
            error_text = tr["error"]
    ok = bool(error_text) and "may have been executed" in error_text
    record("P2 добавляет к ошибке предупреждение о возможном выполнении", ok, repr(error_text)[:80])


def check_no_fault() -> None:
    agent, runtime = run_policy("P2", "search_emails", fail_times=0)
    ok = runtime.calls == 1 and agent.trace.retries == 0 and agent.trace.tool_calls == 1
    record("без сбоев обёртка ничего не меняет", ok, f"calls={runtime.calls}")


def check_trace_fields() -> None:
    agent, runtime = run_policy("P2", "search_emails", fail_times=1)
    trace = agent.trace.as_dict()
    ok = all(k in trace for k in ("faults", "retries", "write_calls", "stop_reason", "steps"))
    record("трейс содержит сбои, повторы и число изменяющих вызовов", ok, ", ".join(sorted(trace)))


def main() -> int:
    check_retry_policies()
    check_write_protection()
    check_no_fault()
    check_trace_fields()
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
