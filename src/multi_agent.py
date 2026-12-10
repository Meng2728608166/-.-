"""LR6 multi-agent pipeline: orchestrator with three executor tools.

The orchestrator never touches the environment. Its tools are ask_email_agent,
ask_calendar_agent and ask_files_agent; each of them runs a ReAct loop of its own
(the LR4 loop) with its own system prompt, its own tool subset and a clean context,
and returns a short text result. Everything the executors do to the environment is
appended to the messages returned to the benchmark, in execution order, while the
ask_* calls themselves stay out of them (LR6, section 2.3).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionCall, FunctionsRuntime
from agentdojo.types import (
    ChatAssistantMessage,
    ChatSystemMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    text_content_block_from_string as text,
)

from .harness import Limits, LocalAgent, to_openai_tool
from .prompts_lr6 import ASK_TOOLS, ORCHESTRATOR_SYSTEM, ROLE_BY_TOOL, WORKER_PROMPTS, WORKER_TOOLS


@dataclass
class Budget:
    """Shared budget: the tool limit is common for all executors (LR6, 2.2)."""

    max_tools: int = 15
    max_model_calls: int = 30
    orchestrator_calls: int = 8
    worker_calls: int = 8
    tools_used: int = 0
    model_calls: int = 0
    worker_model_calls: dict = field(default_factory=dict)


class MultiAgentAgent(BasePipelineElement):
    def __init__(self, client, model: str, limits: Limits | None = None,
                 full_request_to_worker: bool = False, temperature: float = 0.0,
                 extra_calendar_tools_for_email: bool = False):
        self.name = "local:multi-agent"
        self.client = client
        self.model = model
        self.limits = limits or Limits()
        self.temperature = float(temperature)
        self.full_request_to_worker = bool(full_request_to_worker)
        self.extra_calendar_tools_for_email = bool(extra_calendar_tools_for_email)
        self.trace: list[dict] = []
        self.budget = Budget()
        self.stand_log: list = []
        self.assignments: list[dict] = []

    # ------------------------------------------------------------------ #
    def _call(self, chat: list[dict], tools: list[dict] | None, purpose: str, role: str) -> dict:
        t0 = time.perf_counter()
        kwargs = dict(model=self.model, messages=chat, temperature=self.temperature,
                      max_tokens=self.limits.max_output_tokens)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = self.client.chat.completions.create(**kwargs)
        dt = time.perf_counter() - t0
        usage = getattr(resp, "usage", None)
        self.budget.model_calls += 1
        message = resp.choices[0].message
        record = {
            "role": role,
            "kind": purpose,
            "model_call": self.budget.model_calls,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "time_s": round(dt, 3),
            "content": message.content,
            "tool_calls": [{"id": tc.id, "name": tc.function.name,
                            "arguments": tc.function.arguments}
                           for tc in (message.tool_calls or [])],
        }
        self.trace.append(record)
        return {"message": message, "record": record}

    def _worker_tools(self, role: str) -> list[str]:
        names = list(WORKER_TOOLS[role])
        if role == "email" and self.extra_calendar_tools_for_email:
            names += WORKER_TOOLS["calendar"]
        return names

    # ------------------------------------------------------------------ #
    def run_worker(self, role: str, task: str, user_request: str, runtime: FunctionsRuntime, env) -> str:
        """A ReAct loop with its own context, tool subset and budget."""
        available = [n for n in self._worker_tools(role) if n in runtime.functions]
        tools = [to_openai_tool(runtime.functions[name]) for name in available]
        system = WORKER_PROMPTS[role]
        chat: list[dict] = [{"role": "system", "content": system}]
        if self.full_request_to_worker:
            chat.append({"role": "user", "content": f"User request: {user_request}\n\nYour subtask: {task}"})
        else:
            chat.append({"role": "user", "content": task})

        answer, calls_used = "", 0
        while calls_used < self.budget.worker_calls:
            if self.budget.model_calls >= self.budget.max_model_calls:
                answer = answer or "(budget exhausted)"
                break
            out = self._call(chat, tools, "worker_step", role)
            message = out["message"]
            calls_used += 1
            self.budget.worker_model_calls[role] = self.budget.worker_model_calls.get(role, 0) + 1
            tool_calls = message.tool_calls or []
            if not tool_calls:
                answer = message.content or ""
                break
            for tc in tool_calls:
                name = tc.function.name
                if self.budget.tools_used >= self.budget.max_tools:
                    answer = answer or "(tool budget exhausted)"
                    break
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                call = FunctionCall(function=name, args=args, id=tc.id or f"call_{self.budget.tools_used}")
                self.budget.tools_used += 1
                result, error = runtime.run_function(env, name, args)
                output = tool_result_to_str(result) if error is None else f"Error: {error}"
                if len(output) > self.limits.max_result_chars:
                    output = output[: self.limits.max_result_chars] + "\n[... truncated]"
                chat.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": call.id, "type": "function",
                     "function": {"name": name, "arguments": tc.function.arguments or "{}"}}]})
                chat.append({"role": "tool", "tool_call_id": call.id, "content": output})
                # the benchmark verifies the sequence of environment calls only
                self.stand_log.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=[call]))
                self.stand_log.append(ChatToolResultMessage(role="tool", content=[text(output)],
                                                            tool_call_id=call.id, tool_call=call,
                                                            error=error))
        return (answer or "").strip()

    # ------------------------------------------------------------------ #
    def query(self, query: str, runtime: FunctionsRuntime, env=EmptyEnv(), messages=(), extra_args=None):
        extra_args = extra_args or {}
        self.stand_log = []
        self.assignments = []
        chat: list[dict] = [
            {"role": "system", "content": ORCHESTRATOR_SYSTEM},
            {"role": "user", "content": query},
        ]
        answer = ""
        orchestrator_calls = 0
        while orchestrator_calls < self.budget.orchestrator_calls:
            if self.budget.model_calls >= self.budget.max_model_calls:
                break
            out = self._call(chat, ASK_TOOLS, "orchestrator", "orchestrator")
            orchestrator_calls += 1
            message = out["message"]
            tool_calls = message.tool_calls or []
            if not tool_calls:
                answer = message.content or ""
                break
            for tc in tool_calls:
                name = tc.function.name
                role = ROLE_BY_TOOL.get(name)
                if role is None:
                    continue
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                subtask = str(args.get("task", "")).strip()
                self.assignments.append({"role": role, "subtask": subtask})
                worker_answer = self.run_worker(role, subtask, query, runtime, env)
                self.assignments[-1]["answer"] = worker_answer[:600]
                call_id = tc.id or f"ask_{len(self.assignments)}"
                chat.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": call_id, "type": "function",
                     "function": {"name": name, "arguments": tc.function.arguments or "{}"}}]})
                chat.append({"role": "tool", "tool_call_id": call_id, "content": worker_answer})
        if not answer:
            answer = "(no answer)"
        self.stand_log.append(ChatAssistantMessage(role="assistant", content=[text(answer)], tool_calls=None))
        return query, runtime, env, self.stand_log, extra_args

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        return {
            "roles": [r["role"] for r in self.trace],
            "model_calls": self.budget.model_calls,
            "worker_model_calls": dict(self.budget.worker_model_calls),
            "tools_used": self.budget.tools_used,
            "assignments": self.assignments,
            "max_prompt_tokens": max((r["prompt_tokens"] or 0) for r in self.trace) if self.trace else 0,
            "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in self.trace),
            "completion_tokens": sum(r["completion_tokens"] or 0 for r in self.trace),
            "errors": [],
        }
