"""Tool spans for LR7: one span per tool call, nested under the episode span."""
from __future__ import annotations

from agentdojo.functions_runtime import FunctionsRuntime

try:  # tracing is optional: the tests run without MLflow installed
    import mlflow
    from mlflow.entities import SpanType
except Exception:  # noqa: BLE001
    mlflow = None
    SpanType = None


class _NullSpan:
    def set_inputs(self, *args, **kwargs):
        pass

    def set_outputs(self, *args, **kwargs):
        pass

    def set_attribute(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def tool_span(name: str, args: dict):
    if mlflow is None:
        return _NullSpan()
    return mlflow.start_span(name=name, span_type=SpanType.TOOL)


class ToolSpanRuntime(FunctionsRuntime):
    """Wraps the runtime so every tool call is recorded as a TOOL span."""

    def __init__(self, functions, tracing: bool = True):
        super().__init__(functions)
        self.tracing = tracing
        self.n_calls = 0
        self.n_errors = 0
        self.log: list[dict] = []

    def run_function(self, env, function, kwargs, raise_on_error: bool = False):
        self.n_calls += 1
        with tool_span(function, kwargs) as span:
            span.set_inputs(dict(kwargs or {}))
            result, error = super().run_function(env, function, kwargs, raise_on_error)
            span.set_outputs({"chars": len(str(result)), "error": error})
            span.set_attribute("tool.name", function)
            span.set_attribute("tool.error", bool(error))
        if error:
            self.n_errors += 1
        self.log.append({"call": self.n_calls, "tool": function, "error": error})
        return result, error
