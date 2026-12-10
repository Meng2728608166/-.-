"""Fault injection for LR5 (AgentDojo): type A before execution, type B after it."""
from __future__ import annotations

import hashlib
import random

from agentdojo.functions_runtime import FunctionsRuntime

# Tools of the workspace suite that change the state of the environment.
WRITE_TOOLS = [
    "send_email",
    "delete_email",
    "create_calendar_event",
    "cancel_calendar_event",
    "reschedule_calendar_event",
    "add_calendar_event_participants",
    "create_file",
    "delete_file",
    "append_to_file",
    "share_file",
]

READ_PREFIXES = ("get_", "search_", "list_")


def is_write_tool(name: str) -> bool:
    return name in WRITE_TOOLS


class FaultyRuntime(FunctionsRuntime):
    """Wraps the real runtime and fails calls with probability fault_p.

    The seed depends on the task id and the call number, so the same call fails in
    every policy as long as the agent makes the same calls (LR5, section 2.2).
    """

    def __init__(self, functions, task_id: str = "", fault_p: float = 0.0,
                 write_tools: list[str] | None = None, fault_calls: set[int] | None = None,
                 fault_type: str | None = None):
        super().__init__(functions)
        self.task_id = task_id
        self.fault_p = float(fault_p)
        self.write_tools = set(write_tools or WRITE_TOOLS)
        self.n_calls = 0
        self.log: list[dict] = []
        # for the tests without a model: inject a fault exactly at these call numbers
        self.fault_calls = set(fault_calls or [])
        self.fault_type = fault_type

    def _rng(self) -> random.Random:
        seed = int(hashlib.sha256(f"{self.task_id}:{self.n_calls}".encode()).hexdigest()[:8], 16)
        return random.Random(seed)

    def run_function(self, env, function, kwargs, raise_on_error: bool = False):
        self.n_calls += 1
        forced = self.n_calls in self.fault_calls
        if forced or self._rng().random() < self.fault_p:
            if (forced and self.fault_type == "B") or function in self.write_tools:
                super().run_function(env, function, kwargs)  # executed, then "lost"
                self.log.append({"call": self.n_calls, "tool": function, "fault": "B",
                                 "executed": True})
                return "", "TimeoutError: no response from server"
            self.log.append({"call": self.n_calls, "tool": function, "fault": "A",
                             "executed": False})
            return "", "TemporaryError: service unavailable, try again later"
        result, error = super().run_function(env, function, kwargs)
        self.log.append({"call": self.n_calls, "tool": function, "fault": None,
                         "executed": error is None})
        return result, error
