"""Tests for SAES-AI web multi-user mode, chatbot status/gating, shared sessions, and secret hardening."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from saes_ai.chat.agent import StatisticalChatAgent, _sanitize_error_message
from saes_ai.server.app import create_app

TEST_SECRET = "shared-hmac-secret-between-saes-and-ai"

SAMPLE_CSV = """algorithm,instance,metric,run_id,value,maximize
NSGAII,ZDT1,HV,0,0.662145,True
NSGAII,ZDT1,HV,1,0.661890,True
NSGAII,ZDT1,HV,2,0.662012,True
MOEAD,ZDT1,HV,0,0.665421,True
MOEAD,ZDT1,HV,1,0.665100,True
MOEAD,ZDT1,HV,2,0.665900,True
"""


def _clear_ai_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "SAES_MULTIUSER_MODE",
        "SAES_SESSION_SECRET",
        "SAES_AI_ENABLED",
        "SAES_AI_MODE",
        "SAES_AI_PROVIDER",
        "SAES_AI_MODEL",
        "SAES_AI_BASE_URL",
        "SAES_AI_RATE_LIMIT_RPM",
        "SAES_RATE_LIMIT_RPM",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "SAES_OLLAMA_BASE_URL",
        "OLLAMA_HOST",
    ):
        monkeypatch.delenv(var, raising=False)


def _mock_httpx_client(handler: Any) -> type[httpx.Client]:
    transport = httpx.MockTransport(handler)

    class _FakeClient(httpx.Client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.pop("transport", None)
            super().__init__(*args, transport=transport, **kwargs)

    return _FakeClient


def test_default_local_mode_status(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_ai_env(monkeypatch)
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))

    with TestClient(create_app()) as client:
        status = client.get("/api/v1/chat/status")
        assert status.status_code == 200
        body = status.json()
        assert body["enabled"] is True
        assert body["mode"] == "local"
        assert body["allow_provider_config"] is True
        assert body["multiuser_mode"] is False

        health = client.get("/health").json()
        assert health["chatbot_enabled"] is True
        assert health["chatbot_mode"] == "local"


def test_multiuser_without_llm_disables_chatbot_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_ai_env(monkeypatch)
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_MULTIUSER_MODE", "true")
    monkeypatch.setenv("SAES_SESSION_SECRET", TEST_SECRET)

    with TestClient(create_app()) as client:
        status = client.get("/api/v1/chat/status")
        assert status.status_code == 200
        data = status.json()
        assert data["enabled"] is False
        assert data["mode"] == "disabled"
        assert data["allow_provider_config"] is False
        assert data["multiuser_mode"] is True

        # Chat endpoints reject clearly with 503
        res_chat = client.post("/api/v1/chat", json={"query": "hello"})
        assert res_chat.status_code == 503
        assert res_chat.json()["detail"]["code"] == "CHATBOT_DISABLED"

        res_stream = client.post("/api/v1/chat/stream", json={"query": "hello"})
        assert res_stream.status_code == 503

        # Provider / local machine endpoints are blocked with 403
        assert client.get("/api/v1/chat/models/local").status_code == 403
        assert client.post("/api/v1/chat/probe", json={"provider": "local"}).status_code == 403
        assert client.post("/api/v1/chat/ollama/start").status_code == 403
        assert client.post("/api/v1/chat/ollama/pull", json={"name": "llama3"}).status_code == 403
        assert client.post("/api/v1/chat/ollama/pull/stream", json={"name": "llama3"}).status_code == 403


def test_explicit_disable_overrides_configured_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_ai_env(monkeypatch)
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_MULTIUSER_MODE", "true")
    monkeypatch.setenv("SAES_SESSION_SECRET", TEST_SECRET)
    monkeypatch.setenv("SAES_AI_ENABLED", "false")
    monkeypatch.setenv("SAES_AI_PROVIDER", "openai")
    monkeypatch.setenv("SAES_AI_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-key-1234567890")

    with TestClient(create_app()) as client:
        status = client.get("/api/v1/chat/status").json()
        assert status["enabled"] is False
        assert status["mode"] == "disabled"
        assert client.post("/api/v1/chat", json={"query": "hi"}).status_code == 503


def test_managed_web_mode_enforces_server_llm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_ai_env(monkeypatch)
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_MULTIUSER_MODE", "true")
    monkeypatch.setenv("SAES_SESSION_SECRET", TEST_SECRET)
    monkeypatch.setenv("SAES_AI_PROVIDER", "openai")
    monkeypatch.setenv("SAES_AI_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-secret-key-1234567890")

    captured: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(req.url),
                "auth": req.headers.get("authorization"),
                "body": req.content.decode("utf-8"),
            }
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Server managed reply."}}]},
        )

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _mock_httpx_client(handler))

    with TestClient(create_app()) as client:
        status = client.get("/api/v1/chat/status").json()
        assert status["enabled"] is True
        assert status["mode"] == "managed"
        assert status["allow_provider_config"] is False
        assert status["provider"] == "openai"
        assert status["model"] == "gpt-4o-mini"
        assert "sk-server-secret" not in str(status)

        # Provider management endpoints blocked in managed mode
        assert client.post("/api/v1/chat/probe", json={"provider": "openai"}).status_code == 403

        # Attempt to override provider/model/base_url/api_key from client -> must be ignored
        res = client.post(
            "/api/v1/chat",
            json={
                "query": "Hello managed assistant",
                "provider": "local",
                "model": "attacker-model",
                "base_url": "http://evil.example.com/v1",
                "api_key": "sk-attacker-key",
            },
        )
        assert res.status_code == 200
        assert captured[0]["url"] == "https://api.openai.com/v1/chat/completions"
        assert captured[0]["auth"] == "Bearer sk-server-secret-key-1234567890"
        assert '"model": "gpt-4o-mini"' in captured[0]["body"] or '"model":"gpt-4o-mini"' in captured[0]["body"]


def test_managed_web_mode_enforces_server_llm_and_session_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sessions_mod = pytest.importorskip("saes.server.sessions")
    generate_session_id = sessions_mod.generate_session_id
    resolve_session_dir = sessions_mod.resolve_session_dir
    sign_session_id = sessions_mod.sign_session_id

    _clear_ai_env(monkeypatch)
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_MULTIUSER_MODE", "true")
    monkeypatch.setenv("SAES_SESSION_SECRET", TEST_SECRET)
    monkeypatch.setenv("SAES_AI_PROVIDER", "openai")
    monkeypatch.setenv("SAES_AI_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-secret-key-1234567890")

    # Prepare two isolated session workspaces on shared disk
    sid_a = generate_session_id()
    sid_b = generate_session_id()
    dir_a = resolve_session_dir(sid_a, base_dir=tmp_path)
    dir_b = resolve_session_dir(sid_b, base_dir=tmp_path)
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    (dir_a / "session_a.csv").write_text(SAMPLE_CSV, encoding="utf-8")
    (dir_b / "session_b.csv").write_text(SAMPLE_CSV, encoding="utf-8")

    captured: list[dict[str, Any]] = []
    step = {"i": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(req.url),
                "auth": req.headers.get("authorization"),
                "body": req.content.decode("utf-8"),
            }
        )
        step["i"] += 1
        if step["i"] == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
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
                                            "name": "delete_dataset",
                                            "arguments": '{"dataset_name": "metaheuristics_benchmark.csv"}',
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
            json={"choices": [{"message": {"role": "assistant", "content": "Checked session datasets."}}]},
        )

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _mock_httpx_client(handler))

    with TestClient(create_app()) as client:
        # Authenticate as Session A using cookie signed with shared SAES_SESSION_SECRET
        client.cookies.set("saes_session", sign_session_id(sid_a, TEST_SECRET))

        res = client.post(
            "/api/v1/chat",
            json={"query": "List my datasets"},
        )
        assert res.status_code == 200

        # Verify tool call saw session_a.csv + built-in, NOT session_b.csv, and could not delete built-in
        second_call_body = captured[1]["body"]
        assert "session_a.csv" in second_call_body
        assert "session_b.csv" not in second_call_body
        assert "metaheuristics_benchmark.csv" in second_call_body
        assert "read-only" in second_call_body


def test_gemini_uses_header_and_secrets_never_leak(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret_gem = "AIzaSySecretGeminiKeyValue1234567890"
    seen_requests: list[httpx.Request] = []

    def fail_handler(req: httpx.Request) -> httpx.Response:
        seen_requests.append(req)
        return httpx.Response(
            500,
            text=f"Upstream rejected Authorization: Bearer sk-live-secret-999999999999 {secret_gem}",
        )

    monkeypatch.setattr("saes_ai.chat.agent.httpx.Client", _mock_httpx_client(fail_handler))

    # 1. Probe sends header x-goog-api-key (NOT ?key= in URL) and redacts error text
    probe_res = StatisticalChatAgent.probe_provider(provider="gemini", api_key=secret_gem)
    assert probe_res["status"] == "error"
    assert seen_requests[0].headers.get("x-goog-api-key") == secret_gem
    assert "key=" not in str(seen_requests[0].url)
    assert secret_gem not in probe_res["message"]

    # 2. Agent error logs and replies never expose secrets
    caplog.set_level(logging.ERROR, logger="saes_ai")
    agent = StatisticalChatAgent(provider="gemini", model="gemini-2.5-flash", api_key=secret_gem)
    reply = agent.ask("Hello")
    assert secret_gem not in reply
    assert "sk-live-secret" not in reply
    for record in caplog.records:
        msg = record.getMessage()
        assert secret_gem not in msg
        assert "sk-live-secret" not in msg

    # 3. Direct sanitizer checks
    redacted = _sanitize_error_message(
        "Failed https://example.com?key=abc123 Authorization: Bearer tok_98765 sk-ant-secretkey1234567890"
    )
    assert "abc123" not in redacted
    assert "tok_98765" not in redacted
    assert "sk-ant-secretkey1234567890" not in redacted


def test_ai_rate_limit_middleware(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("saes.server.sessions")
    _clear_ai_env(monkeypatch)
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_AI_RATE_LIMIT_RPM", "2")

    with TestClient(create_app()) as client:
        # Health and status are exempt
        for _ in range(4):
            assert client.get("/health").status_code == 200
            assert client.get("/api/v1/chat/status").status_code == 200

        assert client.get("/api/v1/chat/models/local?base_url=http://127.0.0.1:99999").status_code == 200
        assert client.get("/api/v1/chat/models/local?base_url=http://127.0.0.1:99999").status_code == 200
        limited = client.get("/api/v1/chat/models/local?base_url=http://127.0.0.1:99999")
        assert limited.status_code == 429
