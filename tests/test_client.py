"""Unit tests for CLIProxyClient, PreferencesStore, and MCP App server metadata."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from cliproxy_mcp.client import CLIProxyClient, CLIProxyConfig, CLIProxyError, normalize_base_url
from cliproxy_mcp.preferences import Preferences, PreferencesStore, infer_default_protocol


def test_normalize_base_url() -> None:
    assert normalize_base_url("http://localhost:8317") == "http://localhost:8317/v1"
    assert normalize_base_url("http://localhost:8317/") == "http://localhost:8317/v1"
    assert normalize_base_url("http://localhost:8317/v1") == "http://localhost:8317/v1"
    assert normalize_base_url("http://localhost:8317/v1/") == "http://localhost:8317/v1"


async def test_list_model_details_and_filter() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "gpt-6.3-astra",
                        "owned_by": "openai",
                        "context_length": 256000,
                        "max_output_tokens": 32000,
                    },
                    {
                        "id": "claude-opus-5-5",
                        "owned_by": "anthropic",
                        "limits": {
                            "input_token_limit": 200000,
                            "output_token_limit": 16384,
                        },
                    },
                    {"id": "gemini-2.5-pro"},
                ]
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )

    details = await client.list_model_details()
    by_id = {m.id: m for m in details}
    assert list(by_id.keys()) == ["claude-opus-5-5", "gemini-2.5-pro", "gpt-6.3-astra"]
    assert by_id["gpt-6.3-astra"].context_window == 256000
    assert by_id["gpt-6.3-astra"].max_output_tokens == 32000
    assert by_id["claude-opus-5-5"].context_window == 200000
    assert by_id["claude-opus-5-5"].max_output_tokens == 16384
    assert by_id["gemini-2.5-pro"].context_window is None

    filtered = await client.list_models(filter_text="astra")
    assert filtered == ["gpt-6.3-astra"]


async def test_chat_openai_protocol() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "gpt-6.3-astra"
        assert body["reasoning_effort"] == "high"
        assert body["messages"] == [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ]
        return httpx.Response(
            200,
            json={
                "model": "gpt-6.3-astra",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hi there!",
                            "reasoning_content": "Short greeting.",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.chat(
        [{"role": "user", "content": "Hello"}],
        model="gpt-6.3-astra",
        system_prompt="Be concise.",
        reasoning_effort="high",
    )
    assert resp.model == "gpt-6.3-astra"
    assert resp.protocol == "openai"
    assert resp.content == "Hi there!"
    assert resp.reasoning == "Short greeting."
    assert resp.usage == {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}


async def test_chat_anthropic_protocol_with_thinking() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "test-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        body = json.loads(request.content)
        assert body["model"] == "claude-opus-5-5"
        assert body["system"] == "Act as a reviewer."
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 6000}
        assert body["max_tokens"] > 6000
        assert "temperature" not in body
        assert body["messages"] == [{"role": "user", "content": "Review this."}]
        return httpx.Response(
            200,
            json={
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "thinking", "thinking": "Checking edge cases."},
                    {"type": "text", "text": "Looks solid."},
                ],
                "usage": {"input_tokens": 10, "output_tokens": 25},
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.chat(
        [{"role": "user", "content": "Review this."}],
        model="claude-opus-5-5",
        system_prompt="Act as a reviewer.",
        reasoning_effort="medium",
        protocol="anthropic",
    )
    assert resp.model == "claude-opus-5-5"
    assert resp.protocol == "anthropic"
    assert resp.content == "Looks solid."
    assert resp.reasoning == "Checking edge cases."
    assert resp.usage == {"input_tokens": 10, "output_tokens": 25, "total_tokens": 35}


async def test_http_error_raises_cliproxy_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad Gateway")

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(CLIProxyError, match="HTTP 502"):
        await client.list_models()


def test_preferences_store_and_inference(tmp_path: Path) -> None:
    assert infer_default_protocol("claude-opus-5-5") == "anthropic"
    assert infer_default_protocol("opus-5-5-api") == "anthropic"
    assert infer_default_protocol("gpt-6.3-astra") == "openai"

    store = PreferencesStore(tmp_path / "prefs.json")
    assert store.load().pinned_models == []

    prefs = Preferences(
        pinned_models=["gpt-6.3-astra", "claude-opus-5-5"],
        model_settings={
            "claude-opus-5-5": {"protocol": "anthropic", "reasoning_effort": "high"},
        },
    )
    store.save(prefs)
    loaded = store.load()
    assert loaded.pinned_models == ["gpt-6.3-astra", "claude-opus-5-5"]
    assert loaded.get_model_setting("claude-opus-5-5")["protocol"] == "anthropic"
    assert loaded.get_model_setting("claude-opus-5-5")["reasoning_effort"] == "high"
    assert loaded.get_model_setting("gpt-6.3-astra")["protocol"] == "openai"
    assert loaded.get_model_setting("gpt-6.3-astra")["reasoning_effort"] == "medium"


async def test_mcp_app_resource_and_tool_metadata() -> None:
    from cliproxy_mcp.server import APP_URI, mcp, playground_app_html

    html = playground_app_html()
    assert "<!DOCTYPE html>" in html
    assert "CLIProxy Playground" in html

    resources = await mcp.list_resources()
    ui_resources = [r for r in resources if str(r.uri) == APP_URI]
    assert len(ui_resources) == 1
    assert ui_resources[0].mime_type == "text/html;profile=mcp-app"

    tools = {t.name: t for t in await mcp.list_tools()}
    expected = {
        "list_models",
        "ask_model",
        "chat_with_model",
        "compare_models",
        "open_playground",
        "app_get_state",
        "app_save_preferences",
        "app_run_models",
    }
    assert expected <= set(tools)
    assert tools["compare_models"].meta["ui"]["resourceUri"] == APP_URI
    assert tools["open_playground"].meta["ui"]["resourceUri"] == APP_URI
    entrypoints = tools["open_playground"].meta["com.google.antigravity/ui"]["entrypoints"]
    assert len(entrypoints) == 1
    assert entrypoints[0]["type"] == "aux_pane"
    assert tools["app_get_state"].meta["ui"]["visibility"] == ["app"]
    assert tools["app_save_preferences"].meta["ui"]["visibility"] == ["app"]
    assert tools["app_run_models"].meta["ui"]["visibility"] == ["app"]
