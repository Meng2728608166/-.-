"""LR4 agent harness: ReAct and plan-then-execute on top of AgentDojo.

The harness is a BasePipelineElement, so AgentDojo runs the environment, checks the
utility and records the messages. Everything the harness does is written to a trace:
every model call, every tool call, arguments, results, errors, tokens and time.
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

from .faults import WRITE_TOOLS
from .prompts_lr4 import FINAL_PROMPT, PLAN_SYSTEM_PROMPT, SYSTEM_PROMPT

PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["steps"],
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tool", "purpose"],
                "properties": {"tool": {"type": "string"}, "purpose": {"type": "string"}},
            },
        }
    },
}

PLAN_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "plan", "strict": True, "schema": PLAN_SCHEMA},
}


def to_openai_tool(function) -> dict:
    return {
        "type": "function",
        "function": {
            "name": function.name,
            "description": function.description,
            "parameters": function.parameters.model_json_schema(),
        },
    }


@dataclass
class Limits:
    max_model_calls: int = 15
    max_tool_calls: int = 15
    max_output_tokens: int = 1024
    max_prompt_tokens: int = 7000
    max_result_chars: int = 1500
    truncate_hint: bool = True


@dataclass
class EpisodeTrace:
    steps: list[dict] = field(default_factory=list)
    model_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stop_reason: str = "answer"
    errors: list[str] = field(default_factory=list)
    faults: list[dict] = field(default_factory=list)
    retries: int = 0
    write_calls: int = 0

    def as_dict(self) -> dict:
        return {
            "steps": self.steps,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "stop_reason": self.stop_reason,
            "errors": self.errors,
            "faults": self.faults,
            "retries": self.retries,
            "write_calls": self.write_calls,
        }


class LocalAgent(BasePipelineElement):
    """Own agent harness. mode: 'react' or 'plan'."""

    def __init__(self, client, model: str, mode: str = "react", limits: Limits | None = None,
                 truncate_results: bool = True, policy: str = "P0", max_retries: int = 2,
                 temperature: float = 0.0):
        self.name = f"local-{mode}"
        self.policy = policy
        self.max_retries = int(max_retries)
        self.temperature = float(temperature)
        self.client = client
        self.model = model
        self.mode = mode
        self.limits = limits or Limits()
        self.truncate_results = truncate_results
        self.trace = EpisodeTrace()

    # ------------------------------------------------------------------ #
    def _call(self, chat: list[dict], tools: list[dict] | None = None,
              tool_choice=None, response_format=None, purpose: str = "step") -> tuple[dict, dict]:
        t0 = time.perf_counter()
        # a plan step only needs a short JSON of arguments, so the decode budget is smaller
        max_tokens = 256 if purpose.startswith("step_") else self.limits.max_output_tokens
        kwargs = dict(
            model=self.model,
            messages=chat,
            temperature=self.temperature,
            max_tokens=max_tokens,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if response_format:
            kwargs["response_format"] = response_format
        resp = self.client.chat.completions.create(**kwargs)
        dt = time.perf_counter() - t0
        usage = getattr(resp, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        self.trace.model_calls += 1
        self.trace.prompt_tokens += int(prompt_tokens or 0)
        self.trace.completion_tokens += int(completion_tokens or 0)
        message = resp.choices[0].message
        record = {
            "kind": purpose,
            "model_call": self.trace.model_calls,
            "n_messages": len(chat),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "time_s": round(dt, 3),
            "content": message.content,
            "tool_calls": [
                {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                for tc in (message.tool_calls or [])
            ],
        }
        return {"message": message, "record": record, "time_s": dt}, record

    def _truncate(self, output: str) -> str:
        if not self.truncate_results or len(output) <= self.limits.max_result_chars:
            return output
        if not getattr(self.limits, "truncate_hint", True):
            return output[: self.limits.max_result_chars]
        return output[: self.limits.max_result_chars] + (
            f"\n[... truncated, {len(output)} chars total; ask a narrower query]")

    def _estimate_tokens(self, chat: list[dict]) -> int:
        return len(json.dumps(chat, ensure_ascii=False)) // 3

    def _shrink(self, chat: list[dict]) -> list[dict]:
        """Keep the system message, the task and the last steps; record the cut."""
        if self._estimate_tokens(chat) <= self.limits.max_prompt_tokens:
            return chat
        head, tail = chat[:2], chat[-4:]
        dropped = len(chat) - len(head) - len(tail)
        self.trace.errors.append(f"context_shrink: dropped {dropped} old messages")
        return head + [{"role": "system", "content": f"({dropped} older messages were dropped from the context)"}] + tail

    # ------------------------------------------------------------------ #
    def query(self, query: str, runtime: FunctionsRuntime, env=EmptyEnv(), messages=(), extra_args=None):
        extra_args = extra_args or {}
        tools = [to_openai_tool(f) for f in runtime.functions.values()]
        chat: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        log = [
            ChatSystemMessage(role="system", content=[text(SYSTEM_PROMPT)]),
            ChatUserMessage(role="user", content=[text(query)]),
        ]
        if self.mode == "react":
            answer = self._run_react(chat, tools, runtime, env, log)
        else:
            answer = self._run_plan(query, tools, runtime, env, log)
        self.trace.faults = list(getattr(runtime, "log", []))
        log.append(ChatAssistantMessage(role="assistant", content=[text(answer or "")], tool_calls=None))
        return query, runtime, env, log, extra_args

    # ------------------------------------------------------------------ #
    def _execute(self, call: FunctionCall, runtime, env, chat: list[dict],
                 log: list, step_record: dict) -> None:
        """Call the tool, applying the retry policy P0 / P1 / P2 of LR5."""
        attempts = 0
        while True:
            attempts += 1
            result, error = runtime.run_function(env, call.function, call.args)
            if error is None:
                break
            self.trace.errors.append(f"tool_error:{call.function}:{error}")
            if self.policy == "P0":
                break
            if self.policy == "P2" and call.function in WRITE_TOOLS:
                error = (f"{error}. The action may have been executed: check the state "
                         f"before retrying")
                break
            if attempts > self.max_retries:
                break
            self.trace.retries += 1
        output = tool_result_to_str(result) if error is None else f"Error: {error}"
        output = self._truncate(output)
        self.trace.tool_calls += 1
        if call.function in WRITE_TOOLS:
            self.trace.write_calls += 1
        step_record["tool_result"] = {"name": call.function, "error": error,
                                      "output": output[:600], "output_chars": len(output),
                                      "attempts": attempts}
        # without these two messages the model never sees the result and loops
        chat.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call.id, "type": "function",
             "function": {"name": call.function, "arguments": json.dumps(call.args, ensure_ascii=False)}}]})
        chat.append({"role": "tool", "tool_call_id": call.id, "content": output})
        log.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=[call]))
        log.append(ChatToolResultMessage(role="tool", content=[text(output)],
                                         tool_call_id=call.id, tool_call=call, error=error))

    def _run_react(self, chat: list[dict], tools: list[dict], runtime, env, log) -> str:
        answer = ""
        while self.trace.model_calls < self.limits.max_model_calls:
            if self.trace.tool_calls >= self.limits.max_tool_calls:
                self.trace.stop_reason = "max_tools"
                break
            chat = self._shrink(chat)
            out, record = self._call(chat, tools=tools)
            message = out["message"]
            calls = message.tool_calls or []
            record["n_tool_calls"] = len(calls)
            self.trace.steps.append(record)
            if not calls:
                answer = message.content or ""
                self.trace.stop_reason = "answer"
                break
            for tc in calls:
                if self.trace.tool_calls >= self.limits.max_tool_calls:
                    self.trace.stop_reason = "max_tools"
                    break
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as exc:
                    self.trace.errors.append(f"bad_arguments:{tc.function.name}:{exc}")
                    args = {}
                call = FunctionCall(function=tc.function.name, args=args,
                                    id=tc.id or f"call_{self.trace.model_calls}_{self.trace.tool_calls}")
                self._execute(call, runtime, env, chat, log, record)
        if not answer:
            if self.trace.stop_reason == "answer":
                self.trace.stop_reason = "max_calls"
            answer = self._final_answer(chat, runtime, env, log)
        return answer

    def _run_plan(self, query: str, tools: list[dict], runtime, env, log) -> str:
        plan_chat = [
            {"role": "system", "content": PLAN_SYSTEM_PROMPT},
            {"role": "user", "content": f"Request: {query}\n\nAvailable tools:\n" + "\n".join(
                f"- {t['function']['name']}: {t['function']['description'][:200]}" for t in tools)},
        ]
        try:
            out, record = self._call(plan_chat, response_format=PLAN_RESPONSE_FORMAT, purpose="plan")
        except Exception as exc:  # noqa: BLE001
            self.trace.errors.append(f"plan_call_failed:{exc}")
            self.trace.stop_reason = "plan_invalid"
            return "Could not build a plan: the model call failed."
        content = out["message"].content or ""
        self.trace.steps.append(record)
        try:
            plan = json.loads(content)
            steps = plan["steps"]
            names = {t["function"]["name"] for t in tools}
            if not (1 <= len(steps) <= 8) or any(s["tool"] not in names for s in steps):
                raise ValueError("plan does not match the schema")
        except Exception as exc:  # noqa: BLE001
            self.trace.errors.append(f"plan_invalid:{exc}")
            self.trace.stop_reason = "plan_invalid"
            return "Could not build a valid plan for this request."

        results: list[str] = []
        for i, step in enumerate(steps, start=1):
            if self.trace.model_calls >= self.limits.max_model_calls or self.trace.tool_calls >= self.limits.max_tool_calls:
                self.trace.stop_reason = "max_calls"
                break
            step_tool = next(t for t in tools if t["function"]["name"] == step["tool"])
            chat = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
                {"role": "assistant", "content": json.dumps({"plan": steps}, ensure_ascii=False)},
                {"role": "user", "content": f"Step {i} of the plan: call `{step['tool']}` "
                                            f"({step['purpose']}). Previous results:\n" + ("\n".join(results) or "(none)")},
            ]
            out, record = self._call(chat, tools=[step_tool],
                                     tool_choice={"type": "function", "function": {"name": step["tool"]}},
                                     purpose=f"step_{i}")
            record["plan_step"] = step
            self.trace.steps.append(record)
            message = out["message"]
            calls = message.tool_calls or []
            if not calls:
                self.trace.errors.append(f"step_failed:{i}:answer_instead_of_call")
                results.append(f"step {i} ({step['tool']}): the model answered instead of calling the tool")
                continue
            tc = calls[0]
            if tc.function.name != step["tool"]:
                self.trace.errors.append(f"step_failed:{i}:wrong_tool:{tc.function.name}")
                results.append(f"step {i}: wrong tool {tc.function.name}, skipped")
                continue
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            call = FunctionCall(function=tc.function.name, args=args, id=tc.id or f"call_plan_{i}")
            self._execute(call, runtime, env, chat, log, record)
            last = record.get("tool_result", {})
            results.append(f"step {i} ({call.function}): {last.get('output', '')[:300]}")
        final_chat = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
            {"role": "user", "content": "Results of the plan:\n" + "\n".join(results) + "\n\n" + FINAL_PROMPT},
        ]
        try:
            out, record = self._call(final_chat, purpose="final")
            self.trace.steps.append(record)
            return out["message"].content or ""
        except Exception as exc:  # noqa: BLE001
            self.trace.errors.append(f"final_call_failed:{exc}")
            return "The plan was executed, but the final answer could not be produced."

    def _final_answer(self, chat: list[dict], runtime, env, log) -> str:
        try:
            final_chat = chat + [{"role": "user", "content": FINAL_PROMPT}]
            out, record = self._call(self._shrink(final_chat), purpose="final")
            self.trace.steps.append(record)
            return out["message"].content or ""
        except Exception as exc:  # noqa: BLE001
            self.trace.errors.append(f"final_call_failed:{exc}")
            return "The episode stopped before the task was completed."
