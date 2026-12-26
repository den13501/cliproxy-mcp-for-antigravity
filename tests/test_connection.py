"""Tests for runtime endpoint switching, LAN auto-fallback, and connection UI tools."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from cliproxy_mcp import server
from cliproxy_mcp.client import CLIProxyClient, CLIProxyConfig, CLIProxyError
from cliproxy_mcp.connection import (
    ConnectionResolver,
    probe_endpoint,
    redact_url_userinfo,
)
from cliproxy_mcp.preferences import (
    ConnectionPreferences,
    EndpointProfile,
    PreferencesStore,
    validate_and_normalize_endpoint_url,
)


def test_validate_and_normalize_endpoint_url() -> None:
    assert (
        validate_and_normalize_endpoint_url("http://192.168.1.50:8317")
        == "http://192.168.1.50:8317/v1"
    )
    assert (
        validate_and_normalize_endpoint_url("https://proxy.example.com/v1/")
        == "https://proxy.example.com/v1"
    )

    for bad in (
        "",
        "   ",
        "192.168.1.50:8317",
        "file:///etc/passwd",
        "ftp://192.168.1.50:8317/v1",
        "http://user:secret@192.168.1.50:8317/v1",
        "http://192.168.1.50:8317/v1?foo=bar",
        "http://192.168.1.50:8317/v1#frag",
        "http://192.168.1.50:99999/v1",
    ):
        with pytest.raises(ValueError):
            validate_and_normalize_endpoint_url(bad)


def test_redact_url_userinfo() -> None:
    assert (
        redact_url_userinfo("https://user:secret@proxy.example.com:8443/v1")
        == "https://proxy.example.com:8443/v1"
    )
    assert (
        redact_url_userinfo("http://192.168.1.50:8317/v1")
        == "http://192.168.1.50:8317/v1"
    )


def test_preferences_store_preserves_model_and_connection_settings(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "prefs.json")

    conn = ConnectionPreferences.from_dict(
        {
            "mode": "auto",
            "auto_lan_endpoint_id": "home-lan",
            "endpoints": [
                {"id": "home-lan", "name": "家中內網", "base_url": "http://192.168.1.50:8317"}
            ],
        },
        strict=True,
    )
    store.update_connection(conn)
    store.update_model_prefs(
        pinned_models=["gpt-6.3-astra"],
        model_settings={"gpt-6.3-astra": {"protocol": "openai", "reasoning_effort": "high"}},
    )

    loaded = store.load()
    assert loaded.pinned_models == ["gpt-6.3-astra"]
    assert loaded.model_settings["gpt-6.3-astra"]["reasoning_effort"] == "high"
    assert loaded.connection.mode == "auto"
    assert loaded.connection.auto_lan_endpoint_id == "home-lan"
    assert loaded.connection.endpoints[0].base_url == "http://192.168.1.50:8317/v1"

    # Updating connection again must keep pinned models intact
    store.update_connection(
        ConnectionPreferences(mode="env", endpoints=loaded.connection.endpoints)
    )
    reloaded = store.load()
    assert reloaded.pinned_models == ["gpt-6.3-astra"]
    assert reloaded.connection.mode == "env"

    # Strict parsing rejects invalid URLs while lenient loading falls back safely
    with pytest.raises(ValueError):
        ConnectionPreferences.from_dict(
            {"mode": "manual", "endpoints": [{"id": "bad", "name": "Bad", "base_url": "ftp://x"}]},
            strict=True,
        )
    lenient = ConnectionPreferences.from_dict(
        {"mode": "manual", "endpoints": [{"id": "bad", "name": "Bad", "base_url": "ftp://x"}]},
        strict=False,
    )
    assert lenient.mode == "env"
    assert lenient.endpoints == []


async def test_probe_endpoint_validates_payload_and_errors() -> None:
    seen_auth: list[str | None] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "gpt-6.3-astra"}, {"id": "claude-opus-5-5"}]})

    ok_res = await probe_endpoint(
        "http://192.168.1.50:8317",
        api_key="my-secret-key",
        transport=httpx.MockTransport(ok_handler),
    )
    assert ok_res.ok is True
    assert ok_res.normalized_url == "http://192.168.1.50:8317/v1"
    assert ok_res.model_count == 2
    assert ok_res.latency_ms is not None and ok_res.latency_ms >= 1
    assert seen_auth == ["Bearer my-secret-key"]

    # Random HTML page (e.g. router admin UI on another network) must NOT pass as CLIProxy
    html_res = await probe_endpoint(
        "http://192.168.1.50:8317/v1",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, text="<html><body>Router Login</body></html>")
        ),
    )
    assert html_res.ok is False
    assert html_res.error is not None

    # 401 unauthorized must fail
    auth_res = await probe_endpoint(
        "http://192.168.1.50:8317/v1",
        transport=httpx.MockTransport(lambda _req: httpx.Response(401, text="Unauthorized")),
    )
    assert auth_res.ok is False
    assert "401" in (auth_res.error or "")

    # Connect error must fail cleanly
    def conn_err(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable")

    err_res = await probe_endpoint(
        "http://192.168.1.50:8317/v1",
        transport=httpx.MockTransport(conn_err),
    )
    assert err_res.ok is False
    assert err_res.error == "無法連線至目標位址"


async def test_connection_resolver_manual_and_auto_caching() -> None:
    env_cfg = CLIProxyConfig(base_url="https://wan.example.com/v1", api_key="k")
    lan_ep = EndpointProfile(id="home-lan", name="家中內網", base_url="http://192.168.1.50:8317/v1")
    resolver = ConnectionResolver(probe_timeout=0.5, lan_cache_ttl=60.0, fallback_cache_ttl=60.0)

    # Manual mode selects custom endpoint directly without probing
    manual_prefs = ConnectionPreferences(
        mode="manual",
        active_endpoint_id="home-lan",
        endpoints=[lan_ep],
    )
    cfg, resolved = await resolver.resolve(env_cfg, manual_prefs)
    assert cfg.base_url == "http://192.168.1.50:8317/v1"
    assert resolved.source == "manual"
    assert resolved.label == "家中內網"

    # Auto mode probes LAN once and caches result
    probe_calls = 0

    def lan_ok(request: httpx.Request) -> httpx.Response:
        nonlocal probe_calls
        probe_calls += 1
        return httpx.Response(200, json={"data": [{"id": "gpt-6.3-astra"}]})

    auto_prefs = ConnectionPreferences(
        mode="auto",
        auto_lan_endpoint_id="home-lan",
        endpoints=[lan_ep],
    )
    transport_ok = httpx.MockTransport(lan_ok)
    cfg1, res1 = await resolver.resolve(env_cfg, auto_prefs, transport=transport_ok)
    cfg2, res2 = await resolver.resolve(env_cfg, auto_prefs, transport=transport_ok)
    assert cfg1.base_url == "http://192.168.1.50:8317/v1"
    assert res1.source == "auto_lan"
    assert cfg2.base_url == "http://192.168.1.50:8317/v1"
    assert res2.source == "auto_lan"
    assert probe_calls == 1

    # force_probe=True re-probes even within cache TTL
    await resolver.resolve(env_cfg, auto_prefs, force_probe=True, transport=transport_ok)
    assert probe_calls == 2

    # When LAN is unreachable (e.g. office mobile hotspot), falls back to WAN and caches
    fail_calls = 0

    def lan_fail(request: httpx.Request) -> httpx.Response:
        nonlocal fail_calls
        fail_calls += 1
        raise httpx.ConnectError("no route to host")

    resolver.invalidate()
    transport_fail = httpx.MockTransport(lan_fail)
    cfg_fb1, res_fb1 = await resolver.resolve(env_cfg, auto_prefs, transport=transport_fail)
    cfg_fb2, res_fb2 = await resolver.resolve(env_cfg, auto_prefs, transport=transport_fail)
    assert cfg_fb1.base_url == "https://wan.example.com/v1"
    assert res_fb1.source == "auto_fallback"
    assert cfg_fb2.base_url == "https://wan.example.com/v1"
    assert res_fb2.source == "auto_fallback"
    assert fail_calls == 1


async def test_server_auto_lan_connect_error_retries_on_wan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefs_path = tmp_path / "prefs.json"
    monkeypatch.setenv("CLIPROXY_PREFS_PATH", str(prefs_path))
    monkeypatch.setenv("CLIPROXY_BASE_URL", "https://wan.example.com/v1")
    monkeypatch.setenv("CLIPROXY_API_KEY", "test-key")

    store = PreferencesStore(prefs_path)
    lan_ep = EndpointProfile(id="home-lan", name="家中內網", base_url="http://192.168.1.50:8317/v1")
    conn = ConnectionPreferences(mode="auto", auto_lan_endpoint_id="home-lan", endpoints=[lan_ep])
    store.update_connection(conn)

    # Pre-seed resolver cache as if laptop was just at home on LAN
    server._connection_resolver.invalidate()
    await server._connection_resolver.resolve(
        CLIProxyConfig.from_env(),
        conn,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"data": [{"id": "gpt-6.3-astra"}]})
        ),
    )

    attempted_urls: list[str] = []

    async def fake_list_model_details(self: CLIProxyClient, filter_text: str | None = None):
        attempted_urls.append(self.config.base_url)
        if self.config.base_url == "http://192.168.1.50:8317/v1":
            raise httpx.ConnectError("switched to mobile hotspot")
        from cliproxy_mcp.client import ModelInfo

        return [ModelInfo(id="gpt-6.3-astra")]

    monkeypatch.setattr(CLIProxyClient, "list_model_details", fake_list_model_details)

    out = await server.list_models()
    assert "gpt-6.3-astra" in out
    # First tried cached LAN, then seamlessly fell back to WAN!
    assert attempted_urls == [
        "http://192.168.1.50:8317/v1",
        "https://wan.example.com/v1",
    ]

    # Next call should go straight to WAN without hitting dead LAN again
    attempted_urls.clear()
    await server.list_models()
    assert attempted_urls == ["https://wan.example.com/v1"]
    server._connection_resolver.invalidate()


async def test_app_save_connection_and_tool_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefs_path = tmp_path / "prefs.json"
    monkeypatch.setenv("CLIPROXY_PREFS_PATH", str(prefs_path))
    monkeypatch.setenv("CLIPROXY_BASE_URL", "https://wan.example.com/v1")
    monkeypatch.setenv("CLIPROXY_API_KEY", "secret-token")
    server._connection_resolver.invalidate()

    # Verify connection management tools are strictly app-only (hidden from LLM tool calls)
    tools = {t.name: t for t in await server.mcp.list_tools()}
    assert tools["app_save_connection"].meta == {"ui": {"visibility": ["app"]}}
    assert tools["app_test_endpoint"].meta == {"ui": {"visibility": ["app"]}}

    seen_urls: list[str] = []

    async def fake_list_model_details(self: CLIProxyClient, filter_text: str | None = None):
        seen_urls.append(self.config.base_url)
        from cliproxy_mcp.client import ModelInfo

        return [ModelInfo(id="gpt-6.3-astra"), ModelInfo(id="claude-opus-5-5")]

    monkeypatch.setattr(CLIProxyClient, "list_model_details", fake_list_model_details)

    # Save manual LAN endpoint via app_save_connection -> immediately reloads models from LAN
    res = await server.app_save_connection(
        mode="manual",
        endpoints=[
            {"id": "home-lan", "name": "家中內網", "base_url": "http://192.168.1.50:8317"}
        ],
        active_endpoint_id="home-lan",
        auto_lan_endpoint_id="home-lan",
    )
    payload = res.structured_content
    assert payload is not None
    assert payload["error"] is None
    assert len(payload["models"]) == 2
    assert payload["connection"]["resolved"]["base_url"] == "http://192.168.1.50:8317/v1"
    assert payload["connection"]["resolved"]["source"] == "manual"
    assert seen_urls == ["http://192.168.1.50:8317/v1"]
    # API key must never appear in UI state payload
    assert "secret-token" not in str(payload)

    # Invalid URL is rejected with CLIProxyError
    with pytest.raises(CLIProxyError):
        await server.app_save_connection(
            mode="manual",
            endpoints=[{"id": "bad", "name": "Bad", "base_url": "javascript:alert(1)"}],
            active_endpoint_id="bad",
        )

    server._connection_resolver.invalidate()
