"""Unit tests for CLIProxyClient and MCP tool helpers."""

from __future__ import annotations

import json

import httpx
import pytest

from cliproxy_mcp.client import CLIProxyClient, CLIProxyConfig, CLIProxyError, normalize_base_url


def test_normalize_base_url() -> None:
    assert normalize_base_url("http://localhost:8317") == "http://localhost:8317/v1"
    assert normalize_base_url("http://localhost:8317/") == "http://localhost:8317/v1"
    assert normalize_base_url("http://localhost:8317/v1") == "http://localhost:8317/v1"
    assert normalize_base_url("http://localhost:8317/v1/") == "http://localhost:8317/v1"


async def test_list_models_and_filter() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "gpt-6.3-astra"},
                    {"id": "claude-opus-4-6"},
                    {"id": "gemini-2.5-pro"},
                ]
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )

    all_models = await client.list_models()
    assert all_models == ["claude-opus-4-6", "gemini-2.5-pro", "gpt-6.3-astra"]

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


async def test_chat_anthropic_protocol() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "test-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        body = json.loads(request.content)
        assert body["model"] == "claude-opus-4-6"
        assert body["system"] == "Act as a reviewer."
        assert body["messages"] == [{"role": "user", "content": "Review this."}]
        return httpx.Response(
            200,
            json={
                "model": "claude-opus-4-6",
                "content": [
                    {"type": "thinking", "thinking": "Checking edge cases."},
                    {"type": "text", "text": "Looks solid."},
                ],
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.chat(
        [{"role": "user", "content": "Review this."}],
        model="claude-opus-4-6",
        system_prompt="Act as a reviewer.",
        protocol="anthropic",
    )
    assert resp.model == "claude-opus-4-6"
    assert resp.protocol == "anthropic"
    assert resp.content == "Looks solid."
    assert resp.reasoning == "Checking edge cases."


async def test_http_error_raises_cliproxy_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad Gateway")

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(CLIProxyError, match="HTTP 502"):
        await client.list_models()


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
    assert {"list_models", "ask_model", "chat_with_model", "compare_models", "open_playground", "app_get_state", "app_run_models"} <= set(tools)
    assert tools["compare_models"].meta["ui"]["resourceUri"] == APP_URI
    assert tools["open_playground"].meta["ui"]["resourceUri"] == APP_URI
    assert len(tools["open_playground"].meta["com.google.antigravity/ui"]["entrypoints"]) == 2
    assert tools["app_get_state"].meta["ui"]["visibility"] == ["app"]
    assert tools["app_run_models"].meta["ui"]["visibility"] == ["app"]

