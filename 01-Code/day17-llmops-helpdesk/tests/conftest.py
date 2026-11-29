"""Shared fixtures: one in-memory span collector for the whole test session (OpenTelemetry allows one global
TracerProvider per process), a traced in-process MCP server per test module, and helpers. No API calls."""

from __future__ import annotations

import json
import os

import pytest

os.environ.pop("HELPDESK_OTLP_ENDPOINT", None)  # tests never export to an external backend

from lab_it_helpdesk.models import ModelTurn, ScriptedModel, ToolCall  # noqa: E402

from evals.run_eval import SpanCollector  # noqa: E402
from helpdesk_agent import telemetry as tm  # noqa: E402

COLLECTOR = SpanCollector()
tm.setup_tracing("helpdesk-tests", otlp_endpoint="", extra_exporters=[COLLECTOR])


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def collector():
    COLLECTOR.clear()
    return COLLECTOR


def turn(text: str = "", calls=(), usage=None) -> ModelTurn:
    tcs = [ToolCall(f"c{i}", name, json.dumps(args)) for i, (name, args) in enumerate(calls)]
    return ModelTurn(text=text, tool_calls=tcs, usage=usage or {"prompt_tokens": 0, "completion_tokens": 0})


class NamedScripted(ScriptedModel):
    """A scripted model that reports a real model name and usage, to test token/cost attributes offline."""

    def __init__(self, turns, name="openai/gpt-oss-120b"):
        super().__init__(turns)
        self.name = name
