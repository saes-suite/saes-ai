"""Comprehensive unit tests for SAES-AI multi-provider agent loops, discovery, context, and routes."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import saes
from fastapi.testclient import TestClient

from saes_ai.chat.agent import (
    DEFAULT_OLLAMA_NUM_CTX,
    StatisticalChatAgent,
    _get_ollama_num_ctx,
    _post_with_retry,
    _sanitize_error_message,
    _summarize_tool_result,
    _truncate_tool_result,
)
from saes_ai.chat.context import build_analysis_context
from saes_ai.chat.tools import ToolContext
from saes_ai.server.app import app

MULTI_CSV = "\n".join(
    [
        "algorithm,instance,metric,run_id,value,maximize",
        "NSGAII,ZDT1,HV,0,0.82,True",
        "NSGAII,ZDT1,HV,1,0.83,True",
        "NSGAII,ZDT1,HV,2,0.84,True",
        "MOEAD,ZDT1,HV,0,0.72,True",
        "MOEAD,ZDT1,HV,1,0.73,True",
        "MOEAD,ZDT1,HV,2,0.74,True",
        "NSGAII,ZDT2,HV,0,0.79,True",
        "NSGAII,ZDT2,HV,1,0.80,True",
        "NSGAII,ZDT2,HV,2,0.81,True",
        "MOEAD,ZDT2,HV,0,0.69,True",
        "MOEAD,ZDT2,HV,1,0.70,True",
        "MOEAD,ZDT2,HV,2,0.71,True",
    ]
) + "\n"


_ORIG_HTTPX_CLIENT = httpx.Client


def _make_mock_httpx_client(handler: Any) -> type[httpx.Client]:
    """Build an httpx.Client subclass backed by an in-memory MockTransport."""
    transport = httpx.MockTransport(handler)

    class _MockClient(_ORIG_HTTPX_CLIENT):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    return _MockClient


def test_agent_helpers_and_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SAES_OLLAMA_NUM_CTX", "32768")
    assert _get_ollama_num_ctx() == 32768
    monkeypatch.setenv("SAES_OLLAMA_NUM_CTX", "invalid")
    assert _get_ollama_num_ctx() == DEFAULT_OLLAMA_NUM_CTX

    err = RuntimeError("GET https://api.example.com?key=secret123&x=1 failed")
    assert "secret123" not in _sanitize_error_message(err)
    assert "key=***" in _sanitize_error_message(err)

    big = _truncate_tool_result({"payload": "a" * 20000})
    assert big.endswith('[truncated for brevity]"}')
    assert len(big) <= 12050

    assert "Error:" in _summarize_tool_result("any", {"ok": False, "error": "boom"})
    assert "Found 2" in _summarize_tool_result("list_datasets", {"ok": True, "datasets_count": 2})
    assert "valid" in _summarize_tool_result("inspect_dataset", {"ok": True, "is_valid": True, "row_count": 10})
    assert "Edited" in _summarize_tool_result("edit_dataset", {"ok": True, "is_valid": False, "error_count": 1})
    assert "Created" in _summarize_tool_result("create_dataset", {"ok": True, "filename": "a.csv", "row_count": 5})
    assert "KPIs" in _summarize_tool_result("get_dataset_kpis", {"ok": True, "filename": "a.csv", "total_rows": 5})
    assert "Normality" in _summarize_tool_result("explore_dataset", {"ok": True, "normality_passed_count": 1})
    assert "significant" in _summarize_tool_result(
        "run_statistical_analysis", {"ok": True, "significant_cells_count": 1}
    )
    assert "visualize/stats" in _summarize_tool_result(
        "navigate_ui", {"ok": True, "action": {"view": "visualize", "tab": "stats"}}
    )
    assert _summarize_tool_result("other_tool", {"ok": True}) == "Completed"

    # Empty context
    assert "No statistical analysis" in build_analysis_context(None, None)

    # Full context with multi-instance dataset & report
    ds = saes.load(io.StringIO(MULTI_CSV))
    rep = saes.analyze(ds, generate_plots=False)
    ctx_md = build_analysis_context(rep, ds)
    assert "Global Non-Parametric & Bayesian Algorithm Rankings" in ctx_md
    assert "Friedman" in ctx_md
    assert "Bayesian Leader" in ctx_md

    (tmp_path / "bench.csv").write_text(MULTI_CSV, encoding="utf-8")
    tctx = ToolContext(
        datasets_dir=tmp_path,
        active_dataset_name="bench.csv",
        staged_csv=MULTI_CSV,
        staged_filename="upload.csv",
        current_view="visualize",
        current_tab="stats",
    )
    agent = StatisticalChatAgent(provider="local", tool_context=tctx)
    agent.set_context(rep, ds)
    runtime_ctx = agent._build_runtime_context()
    assert "bench.csv" in runtime_ctx
    assert "upload.csv" in runtime_ctx
    assert "visualize (tab: `stats`)" in runtime_ctx


def test_post_with_retry_handles_transient_429() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        res = _post_with_retry(c, "https://api.test/v1", json_payload={"x": 1})
        assert res.status_code == 200
        assert calls["n"] == 2


def test_openai_agent_tool_loop_reasoning_and_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "bench.csv").write_text(MULTI_CSV, encoding="utf-8")
    tctx = ToolContext(datasets_dir=tmp_path, active_dataset_name="bench.csv")

    # Missing model
    no_model = StatisticalChatAgent(provider="openai", api_key="sk-test", model="", tool_context=tctx)
    assert "No model specified for OpenAI" in no_model.ask("hi")

    step = {"i": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        step["i"] += 1
        if step["i"] == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<think>Inspecting storage</think>Let me list datasets.",
                                "reasoning_content": "Need to check available datasets first.",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "list_datasets", "arguments": "{}"},
                                    },
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {
                                            "name": "navigate_ui",
                                            "arguments": json.dumps({"view": "visualize", "tab": "stats"}),
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>Done</think>Found bench.csv and navigated to stats.",
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _make_mock_httpx_client(handler))
    agent = StatisticalChatAgent(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test",
        tool_context=tctx,
        history=[{"role": "user", "content": "prev"}],
    )
    events = list(agent.stream_events("List datasets and open stats"))
    types = {e["type"] for e in events}
    assert {"thought", "tool_call", "ui_action", "tool_result", "token"}.issubset(types)
    answer = "".join(e["token"] for e in events if e["type"] == "token")
    assert "Found bench.csv" in answer
    assert len(agent.history) == 3

    # Error path
    def err_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server fail")

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _make_mock_httpx_client(err_handler))
    err_ans = agent.ask("Trigger failure")
    assert "OpenAI API error" in err_ans


def test_anthropic_agent_tool_loop_and_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "bench.csv").write_text(MULTI_CSV, encoding="utf-8")
    tctx = ToolContext(datasets_dir=tmp_path, active_dataset_name="bench.csv")

    no_model = StatisticalChatAgent(provider="anthropic", api_key="sk-ant", model=None, tool_context=tctx)
    assert "No model specified for Anthropic" in no_model.ask("hi")

    step = {"i": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        step["i"] += 1
        if step["i"] == 1:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "Checking KPIs"},
                        {"type": "text", "text": "Calling KPI tool."},
                        {
                            "type": "tool_use",
                            "id": "tu_1",
                            "name": "get_dataset_kpis",
                            "input": {"dataset_name": "bench.csv"},
                        },
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": "NSGAII leads on HV."}]},
        )

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _make_mock_httpx_client(handler))
    agent = StatisticalChatAgent(
        provider="anthropic",
        model="claude-3-7-sonnet",
        api_key="sk-ant",
        tool_context=tctx,
        history=[{"role": "assistant", "content": "Hello"}],
    )
    events = list(agent.stream_events("Who leads?"))
    assert any(e["type"] == "thought" for e in events)
    assert any(e["type"] == "tool_call" and e["tool"] == "get_dataset_kpis" for e in events)
    assert "NSGAII leads" in "".join(e["token"] for e in events if e["type"] == "token")

    monkeypatch.setattr(
        "saes_ai.chat.agent.httpx.Client",
        _make_mock_httpx_client(lambda req: httpx.Response(500, text="boom")),
    )
    assert "Claude API error" in agent.ask("fail")


def test_gemini_agent_tool_loop_and_redaction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "bench.csv").write_text(MULTI_CSV, encoding="utf-8")
    tctx = ToolContext(datasets_dir=tmp_path, active_dataset_name="bench.csv")

    no_model = StatisticalChatAgent(provider="gemini", api_key="gem-secret", model="", tool_context=tctx)
    assert "No model specified for Gemini" in no_model.ask("hi")

    step = {"i": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        step["i"] += 1
        if step["i"] == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": "Planning analysis", "thought": True},
                                    {"text": "Running tool"},
                                    {"functionCall": {"name": "list_datasets", "args": {}}},
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"role": "model", "parts": [{"text": "Found 1 dataset."}]}}]},
        )

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _make_mock_httpx_client(handler))
    agent = StatisticalChatAgent(
        provider="gemini",
        model="models/gemini-2.5-flash",
        api_key="gem-secret-key-999",
        tool_context=tctx,
        history=[{"role": "assistant", "content": "prev"}],
    )
    events = list(agent.stream_events("List datasets"))
    assert any(e["type"] == "tool_call" and e["tool"] == "list_datasets" for e in events)
    assert "Found 1 dataset." in "".join(e["token"] for e in events if e["type"] == "token")

    # API key must be redacted on HTTP errors
    monkeypatch.setattr(
        "saes_ai.chat.agent.httpx.Client",
        _make_mock_httpx_client(lambda req: httpx.Response(500, text="fail")),
    )
    err_reply = agent.ask("fail")
    assert "Gemini API error" in err_reply
    assert "gem-secret-key-999" not in err_reply


def test_local_ollama_tool_loop_v1_fallback_and_400_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "bench.csv").write_text(MULTI_CSV, encoding="utf-8")
    tctx = ToolContext(datasets_dir=tmp_path, active_dataset_name="bench.csv")

    # 1. /v1 local OpenAI-compatible path
    def v1_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Local v1 reply"}}]},
        )

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _make_mock_httpx_client(v1_handler))
    v1_agent = StatisticalChatAgent(
        provider="local", model="llama3.2", base_url="http://127.0.0.1:1234/v1", tool_context=tctx
    )
    assert "Local v1 reply" in v1_agent.ask("hi")

    # 2. Ollama 400 retry without tools + tool-calling + empty double nudge
    step = {"i": 0}

    def ollama_handler(req: httpx.Request) -> httpx.Response:
        step["i"] += 1
        if step["i"] == 1:
            return httpx.Response(400, text="model does not support tools")
        if step["i"] == 2:
            body = json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": "<think>Checking</think>Calling tool",
                        "tool_calls": [{"function": {"name": "list_datasets", "arguments": "{}"}}],
                    },
                    "done": True,
                }
            )
            return httpx.Response(200, text=body + "\n")
        body = json.dumps({"message": {"role": "assistant", "content": "Ollama done!"}, "done": True})
        return httpx.Response(200, text=body + "\n")

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _make_mock_httpx_client(ollama_handler))
    local_agent = StatisticalChatAgent(
        provider="local", model="qwen3:8b", base_url="http://127.0.0.1:11434", tool_context=tctx
    )
    reply = local_agent.ask("list")
    assert "Ollama done!" in reply

    # 3. Unknown provider without env keys
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    unknown_agent = StatisticalChatAgent(provider="mystery", model="x", tool_context=tctx)
    assert "Unsupported AI provider" in unknown_agent.ask("hello")


def test_probe_pull_and_start_ollama_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SAES_IN_DOCKER", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("SAES_OLLAMA_BASE_URL", raising=False)

    # Local Ollama with installed models
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/api/tags"):
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}, {"name": "llama3.2"}]})
        if url.endswith("/api/pull"):
            if json.loads(req.content).get("stream"):
                return httpx.Response(200, text='{"status":"pulling"}\n{"status":"success"}\n')
            return httpx.Response(200, json={"status": "success"})
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]},
                    ]
                },
            )
        if "api.openai.com" in url:
            return httpx.Response(
                200,
                json={"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-4o"}, {"id": "whisper-1"}]},
            )
        if "api.anthropic.com" in url:
            return httpx.Response(200, json={"data": [{"id": "claude-3-7-sonnet"}]})
        return httpx.Response(404)

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _make_mock_httpx_client(handler))

    assert StatisticalChatAgent.fetch_local_models() == ["qwen3:8b", "llama3.2"]
    assert StatisticalChatAgent.probe_provider("local")["status"] == "ok"
    assert StatisticalChatAgent.probe_provider("gemini", api_key="k")["models"] == ["gemini-2.5-pro"]
    assert StatisticalChatAgent.probe_provider("openai", api_key="k")["models"] == ["gpt-4o-mini", "gpt-4o"]
    assert StatisticalChatAgent.probe_provider("anthropic", api_key="k")["models"] == ["claude-3-7-sonnet"]
    assert StatisticalChatAgent.probe_provider("unknown")["status"] == "error"

    assert StatisticalChatAgent.pull_ollama_model("llama3.2")["status"] == "ok"
    stream_lines = list(StatisticalChatAgent.stream_pull_ollama_model("llama3.2"))
    assert len(stream_lines) == 2

    # Missing keys
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert StatisticalChatAgent.probe_provider("openai", api_key="")["status"] == "error"
    assert StatisticalChatAgent.probe_provider("anthropic", api_key="")["status"] == "error"
    assert StatisticalChatAgent.probe_provider("gemini", api_key="")["status"] == "error"

    # Mock start_ollama_service (binary found & not found)
    monkeypatch.setattr("saes_ai.chat.agent.shutil.which", lambda _: "/usr/local/bin/ollama")
    monkeypatch.setattr("saes_ai.chat.agent.subprocess.Popen", lambda *a, **kw: object())
    monkeypatch.setattr("saes_ai.chat.agent.time.sleep", lambda _: None)
    assert StatisticalChatAgent.start_ollama_service() is True

    monkeypatch.setattr("saes_ai.chat.agent.shutil.which", lambda _: None)
    monkeypatch.setattr("saes_ai.chat.agent.os.path.exists", lambda _: False)
    assert StatisticalChatAgent.start_ollama_service() is False


def test_chat_stream_routes_emit_all_event_types(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    (tmp_path / "bench.csv").write_text(MULTI_CSV, encoding="utf-8")

    step = {"i": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        step["i"] += 1
        if step["i"] == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Creating plot and opening UI.",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {
                                            "name": "generate_plot",
                                            "arguments": json.dumps({"plot_type": "boxplot", "metric": "HV"}),
                                        },
                                    },
                                    {
                                        "id": "c2",
                                        "type": "function",
                                        "function": {
                                            "name": "navigate_ui",
                                            "arguments": json.dumps({"view": "visualize", "tab": "charts"}),
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Chart rendered inline."}}]},
        )

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _make_mock_httpx_client(handler))
    test_client = TestClient(app)
    res = test_client.post(
        "/api/v1/chat/stream",
        json={
            "query": "Plot boxplot and navigate to charts",
            "dataset_name": "bench.csv",
            "provider": "openai",
            "model": "gpt-4o-mini",
            "api_key": "sk-test",
            "alpha": 0.05,
        },
    )
    assert res.status_code == 200
    events = [json.loads(line) for line in res.text.strip().splitlines() if line.strip()]
    event_types = {ev["type"] for ev in events}
    assert {"thought", "tool_call", "artifact", "ui_action", "tool_result", "token", "done"}.issubset(event_types)
    done_ev = [ev for ev in events if ev["type"] == "done"][-1]
    assert done_ev["done"] is True
    assert len(done_ev["artifacts"]) == 1
    assert len(done_ev["ui_actions"]) == 1
