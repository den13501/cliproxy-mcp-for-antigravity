"""Runtime CLIProxy endpoint resolution, LAN probing, and auto-fallback caching."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from cliproxy_mcp.client import CLIProxyConfig
from cliproxy_mcp.preferences import (
    ConnectionPreferences,
    validate_and_normalize_endpoint_url,
)

DEFAULT_AUTO_PROBE_TIMEOUT_SECONDS = 1.2
DEFAULT_LAN_CACHE_TTL_SECONDS = 120.0
DEFAULT_FALLBACK_CACHE_TTL_SECONDS = 180.0
TEST_ENDPOINT_TIMEOUT_SECONDS = 5.0


def _read_probe_timeout() -> float:
    raw = os.environ.get("CLIPROXY_LAN_PROBE_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_AUTO_PROBE_TIMEOUT_SECONDS
    try:
        val = float(raw)
    except ValueError:
        return DEFAULT_AUTO_PROBE_TIMEOUT_SECONDS
    if not math.isfinite(val) or val <= 0:
        return DEFAULT_AUTO_PROBE_TIMEOUT_SECONDS
    return min(val, 10.0)


def redact_url_userinfo(url: str) -> str:
    """Strip any embedded userinfo from a URL before displaying it in UI payloads."""
    try:
        parsed = urlparse(url)
        if parsed.username is None and parsed.password is None:
            return url
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
        return urlunparse(parsed._replace(netloc=netloc))
    except ValueError:
        return url


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of probing a CLIProxy `/v1/models` endpoint."""

    ok: bool
    normalized_url: str
    latency_ms: int | None = None
    model_count: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "normalized_url": self.normalized_url,
            "latency_ms": self.latency_ms,
            "model_count": self.model_count,
            "error": self.error,
        }


@dataclass(frozen=True)
class ResolvedEndpoint:
    """Effective CLIProxy endpoint selected for a request."""

    base_url: str
    source: str  # "env" | "manual" | "auto_lan" | "auto_fallback"
    label: str
    endpoint_id: str | None = None
    latency_ms: int | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_url": redact_url_userinfo(self.base_url),
            "source": self.source,
            "label": self.label,
            "endpoint_id": self.endpoint_id,
            "latency_ms": self.latency_ms,
            "fallback_reason": self.fallback_reason,
        }


@dataclass
class _AutoCacheEntry:
    cache_key: tuple[str, str, str, str]
    resolved: ResolvedEndpoint
    expires_at: float


async def probe_endpoint(
    base_url: str,
    *,
    api_key: str = "",
    timeout_seconds: float = TEST_ENDPOINT_TIMEOUT_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ProbeResult:
    """Probe `GET /v1/models` to verify CLIProxy reachability and measure latency."""
    try:
        normalized = validate_and_normalize_endpoint_url(base_url)
    except ValueError as exc:
        return ProbeResult(ok=False, normalized_url=str(base_url or "").strip(), error=str(exc))

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(
            base_url=normalized,
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
            follow_redirects=False,
        ) as client:
            resp = await client.get("/models", headers=headers)
    except httpx.TimeoutException:
        return ProbeResult(
            ok=False,
            normalized_url=normalized,
            error=f"連線逾時（>{timeout_seconds:.1f}s）",
        )
    except httpx.ConnectError:
        return ProbeResult(
            ok=False,
            normalized_url=normalized,
            error="無法連線至目標位址",
        )
    except httpx.HTTPError as exc:
        return ProbeResult(
            ok=False,
            normalized_url=normalized,
            error=f"連線錯誤：{exc}",
        )

    latency_ms = max(1, round((time.perf_counter() - start) * 1000))
    if not resp.is_success:
        if resp.status_code in {401, 403}:
            return ProbeResult(
                ok=False,
                normalized_url=normalized,
                latency_ms=latency_ms,
                error=f"驗證失敗 (HTTP {resp.status_code})",
            )
        return ProbeResult(
            ok=False,
            normalized_url=normalized,
            latency_ms=latency_ms,
            error=f"HTTP {resp.status_code}",
        )

    try:
        data = resp.json()
    except (json.JSONDecodeError, ValueError):
        return ProbeResult(
            ok=False,
            normalized_url=normalized,
            latency_ms=latency_ms,
            error="回應不是有效的 JSON（非 CLIProxy /v1/models）",
        )

    raw_items = data.get("data", data) if isinstance(data, dict) else data
    if not isinstance(raw_items, list):
        return ProbeResult(
            ok=False,
            normalized_url=normalized,
            latency_ms=latency_ms,
            error="回應格式非 CLIProxy /v1/models",
        )

    model_ids = {
        str(item["id"]) if isinstance(item, dict) and "id" in item else item
        for item in raw_items
        if (isinstance(item, dict) and "id" in item) or isinstance(item, str)
    }
    return ProbeResult(
        ok=True,
        normalized_url=normalized,
        latency_ms=latency_ms,
        model_count=len(model_ids),
    )


class ConnectionResolver:
    """Resolves the active CLIProxyConfig from env defaults + saved connection preferences."""

    def __init__(
        self,
        *,
        probe_timeout: float | None = None,
        lan_cache_ttl: float = DEFAULT_LAN_CACHE_TTL_SECONDS,
        fallback_cache_ttl: float = DEFAULT_FALLBACK_CACHE_TTL_SECONDS,
    ) -> None:
        self._probe_timeout_override = probe_timeout
        self.lan_cache_ttl = lan_cache_ttl
        self.fallback_cache_ttl = fallback_cache_ttl
        self._cache: _AutoCacheEntry | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    @property
    def probe_timeout(self) -> float:
        if self._probe_timeout_override is not None:
            return self._probe_timeout_override
        return _read_probe_timeout()

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def invalidate(self) -> None:
        """Clear cached auto-probe result (e.g. after settings change or manual reprobe)."""
        self._cache = None

    def mark_auto_lan_failed(
        self,
        env_config: CLIProxyConfig,
        conn_prefs: ConnectionPreferences,
        *,
        reason: str = "內網連線失敗，已自動切換外網",
    ) -> tuple[CLIProxyConfig, ResolvedEndpoint]:
        """Immediately fall back to env_config when a cached LAN endpoint stops responding."""
        lan_ep = conn_prefs.get_auto_lan_endpoint()
        resolved = ResolvedEndpoint(
            base_url=env_config.base_url,
            source="auto_fallback",
            label="自動 · 外網預設",
            endpoint_id=None,
            latency_ms=None,
            fallback_reason=reason,
        )
        if lan_ep is not None:
            cache_key = (lan_ep.id, lan_ep.base_url, env_config.base_url, env_config.api_key)
            self._cache = _AutoCacheEntry(
                cache_key=cache_key,
                resolved=resolved,
                expires_at=time.monotonic() + self.fallback_cache_ttl,
            )
        else:
            self._cache = None
        return env_config, resolved

    async def resolve(
        self,
        env_config: CLIProxyConfig,
        conn_prefs: ConnectionPreferences,
        *,
        force_probe: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> tuple[CLIProxyConfig, ResolvedEndpoint]:
        """Resolve effective CLIProxyConfig and metadata for the current request."""
        if conn_prefs.mode == "manual":
            ep = conn_prefs.get_endpoint(conn_prefs.active_endpoint_id)
            if ep is not None:
                resolved = ResolvedEndpoint(
                    base_url=ep.base_url,
                    source="manual",
                    label=ep.name,
                    endpoint_id=ep.id,
                )
                return replace(env_config, base_url=ep.base_url), resolved
            return env_config, ResolvedEndpoint(
                base_url=env_config.base_url,
                source="env",
                label="預設 (ENV)",
            )

        if conn_prefs.mode != "auto":
            return env_config, ResolvedEndpoint(
                base_url=env_config.base_url,
                source="env",
                label="預設 (ENV)",
            )

        lan_ep = conn_prefs.get_auto_lan_endpoint()
        if lan_ep is None:
            return env_config, ResolvedEndpoint(
                base_url=env_config.base_url,
                source="env",
                label="預設 (ENV)",
            )

        cache_key = (lan_ep.id, lan_ep.base_url, env_config.base_url, env_config.api_key)
        now = time.monotonic()
        if (
            not force_probe
            and self._cache is not None
            and self._cache.cache_key == cache_key
            and now < self._cache.expires_at
        ):
            cached = self._cache.resolved
            return replace(env_config, base_url=cached.base_url), cached

        async with self._get_lock():
            now = time.monotonic()
            if (
                not force_probe
                and self._cache is not None
                and self._cache.cache_key == cache_key
                and now < self._cache.expires_at
            ):
                cached = self._cache.resolved
                return replace(env_config, base_url=cached.base_url), cached

            probe = await probe_endpoint(
                lan_ep.base_url,
                api_key=env_config.api_key,
                timeout_seconds=self.probe_timeout,
                transport=transport,
            )
            if probe.ok:
                resolved = ResolvedEndpoint(
                    base_url=lan_ep.base_url,
                    source="auto_lan",
                    label=f"自動 · {lan_ep.name}",
                    endpoint_id=lan_ep.id,
                    latency_ms=probe.latency_ms,
                )
                ttl = self.lan_cache_ttl
            else:
                resolved = ResolvedEndpoint(
                    base_url=env_config.base_url,
                    source="auto_fallback",
                    label="自動 · 外網預設",
                    endpoint_id=None,
                    latency_ms=None,
                    fallback_reason=probe.error or "內網不可達",
                )
                ttl = self.fallback_cache_ttl

            self._cache = _AutoCacheEntry(
                cache_key=cache_key,
                resolved=resolved,
                expires_at=time.monotonic() + ttl,
            )
            return replace(env_config, base_url=resolved.base_url), resolved
