"""Streaming client that measures TTFT / TPOT / end-to-end time.

The client only uses the OpenAI-compatible API, so it works against vLLM,
llama.cpp (`llama-server`) and Ollama without changes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

from openai import AsyncOpenAI, OpenAI


@dataclass
class Measurement:
    request_id: str
    condition: str
    prompt_tokens: int | None
    output_tokens: int | None
    ttft_s: float | None
    tpot_s: float | None
    e2e_s: float | None
    chunk_count: int
    finish_reason: str | None
    text: str
    status: str
    error: str | None
    client_started_at: float
    client_finished_at: float

    def as_dict(self) -> dict:
        return asdict(self)


def metrics_from_timestamps(t0: float, t1: float | None, t_n: float | None, n: int | None) -> dict:
    """TTFT, TPOT and end-to-end time from the three client-side marks.

    TPOT uses N-1 intervals: the first token is produced by prefill, the
    remaining N-1 tokens are the decode steps.
    """
    ttft = (t1 - t0) if t1 is not None else None
    tpot = ((t_n - t1) / (n - 1)) if (t1 is not None and t_n is not None and n and n > 1) else None
    e2e = (t_n - t0) if t_n is not None else None
    return {"ttft_s": ttft, "tpot_s": tpot, "e2e_s": e2e}


def _finalize(acc: dict) -> dict:
    """TTFT, TPOT and end-to-end time from absolute client-side marks."""
    n = acc["output_tokens"]
    t1, t_last = acc["t1_abs"], acc["last_abs"]
    ttft = (t1 - acc["t0"]) if t1 is not None else None
    tpot = ((t_last - t1) / (n - 1)) if (t1 is not None and t_last is not None and n and n > 1) else None
    return {
        "ttft_s": ttft,
        "tpot_s": tpot,
        "e2e_s": (t_last - acc["t0"]) if t_last is not None else None,
        "prompt_tokens": acc["prompt_tokens"],
        "output_tokens": n,
    }


def timed_chat(
    client: OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int,
    request_id: str,
    condition: str,
    temperature: float = 0.0,
    ignore_eos: bool = True,
    extra_body: dict | None = None,
) -> Measurement:
    body = {"ignore_eos": True} if ignore_eos else {}
    if extra_body:
        body.update(extra_body)
    t0 = time.perf_counter()
    acc = {"t0": t0, "t1_abs": None, "last_abs": None, "prompt_tokens": None,
           "output_tokens": None}
    text: list[str] = []
    finish_reason = None
    status, error = "ok", None
    chunks = 0
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=body,
        )
        for chunk in stream:
            chunks += 1
            if getattr(chunk, "usage", None) is not None:
                acc["prompt_tokens"] = chunk.usage.prompt_tokens
                acc["output_tokens"] = chunk.usage.completion_tokens
            if chunk.choices:
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = getattr(choice, "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    now = time.perf_counter()
                    if acc["t1_abs"] is None:
                        acc["t1_abs"] = now
                    acc["last_abs"] = now
                    text.append(piece)
    except Exception as exc:  # noqa: BLE001 - a failed call is a recorded result
        status, error = "error", f"{type(exc).__name__}: {exc}"
    t_end = time.perf_counter()
    fin = _finalize(acc)
    return Measurement(
        request_id=request_id,
        condition=condition,
        prompt_tokens=fin["prompt_tokens"],
        output_tokens=fin["output_tokens"],
        ttft_s=fin["ttft_s"],
        tpot_s=fin["tpot_s"],
        e2e_s=fin["e2e_s"],
        chunk_count=chunks,
        finish_reason=finish_reason,
        text="".join(text)[:400],
        status=status,
        error=error,
        client_started_at=t0,
        client_finished_at=t_end,
    )


async def timed_chat_async(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int,
    request_id: str,
    condition: str,
    temperature: float = 0.0,
    ignore_eos: bool = True,
    extra_body: dict | None = None,
) -> Measurement:
    body = {"ignore_eos": True} if ignore_eos else {}
    if extra_body:
        body.update(extra_body)
    t0 = time.perf_counter()
    acc = {"t0": t0, "t1_abs": None, "last_abs": None, "prompt_tokens": None,
           "output_tokens": None}
    text: list[str] = []
    finish_reason = None
    status, error = "ok", None
    chunks = 0
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=body,
        )
        async for chunk in stream:
            chunks += 1
            if getattr(chunk, "usage", None) is not None:
                acc["prompt_tokens"] = chunk.usage.prompt_tokens
                acc["output_tokens"] = chunk.usage.completion_tokens
            if chunk.choices:
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = getattr(choice, "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    now = time.perf_counter()
                    if acc["t1_abs"] is None:
                        acc["t1_abs"] = now
                    acc["last_abs"] = now
                    text.append(piece)
    except Exception as exc:  # noqa: BLE001
        status, error = "error", f"{type(exc).__name__}: {exc}"
    t_end = time.perf_counter()
    fin = _finalize(acc)
    return Measurement(
        request_id=request_id,
        condition=condition,
        prompt_tokens=fin["prompt_tokens"],
        output_tokens=fin["output_tokens"],
        ttft_s=fin["ttft_s"],
        tpot_s=fin["tpot_s"],
        e2e_s=fin["e2e_s"],
        chunk_count=chunks,
        finish_reason=finish_reason,
        text="".join(text)[:400],
        status=status,
        error=error,
        client_started_at=t0,
        client_finished_at=t_end,
    )


def make_client(base_url: str, api_key: str = "none", timeout: float = 300.0) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)


def make_async_client(base_url: str, api_key: str = "none", timeout: float = 300.0) -> AsyncOpenAI:
    return AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
