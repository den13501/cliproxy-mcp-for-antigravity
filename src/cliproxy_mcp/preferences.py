"""Persistent user preferences for CLIProxy MCP (pinned models, per-model defaults, and endpoints)."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

VALID_PROTOCOLS = {"openai", "anthropic"}
VALID_EFFORTS = {"off", "low", "medium", "high", "xhigh"}
VALID_CONNECTION_MODES = {"env", "manual", "auto"}
MAX_ENDPOINTS = 12
MAX_ENDPOINT_NAME_LEN = 40
MAX_ENDPOINT_ID_LEN = 40
_ENDPOINT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")
_STORE_LOCK = threading.Lock()


def default_prefs_path() -> Path:
    override = os.environ.get("CLIPROXY_PREFS_PATH", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".gemini" / "config" / "cliproxy_prefs.json"


def infer_default_protocol(model_id: str, fallback: str = "openai") -> str:
    """Infer the most suitable API protocol from a model ID."""
    lower = model_id.lower()
    if any(token in lower for token in ("claude", "opus", "sonnet", "haiku", "fable")):
        return "anthropic"
    return fallback if fallback in VALID_PROTOCOLS else "openai"


def validate_and_normalize_endpoint_url(url: str) -> str:
    """Validate an HTTP(S) CLIProxy base URL and normalize it to end with `/v1`."""
    if not isinstance(url, str):
        raise ValueError("Endpoint URL must be a string.")
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Endpoint URL cannot be empty.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Endpoint URL must use http:// or https://, got: {cleaned!r}")
    if not parsed.hostname:
        raise ValueError(f"Endpoint URL is missing a valid hostname: {cleaned!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Endpoint URL must not contain embedded credentials (user:pass@).")
    if parsed.query or parsed.fragment:
        raise ValueError("Endpoint URL must not contain query parameters or fragments.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Endpoint URL has an invalid port: {cleaned!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Endpoint URL port out of range: {port}")

    normalized = cleaned.rstrip("/")
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return normalized


def _sanitize_endpoint_id(raw_id: Any) -> str:
    if isinstance(raw_id, str):
        candidate = raw_id.strip()
        if _ENDPOINT_ID_RE.match(candidate):
            return candidate
    return f"ep-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class EndpointProfile:
    """A user-defined CLIProxy endpoint (name + normalized base URL; API key stays in env)."""

    id: str
    name: str
    base_url: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "base_url": self.base_url,
        }


@dataclass
class ConnectionPreferences:
    """Saved connection mode and custom endpoint profiles."""

    mode: str = "env"
    active_endpoint_id: str | None = None
    auto_lan_endpoint_id: str | None = None
    endpoints: list[EndpointProfile] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: Any, *, strict: bool = False) -> ConnectionPreferences:
        """Validate and sanitize connection preferences.

        When `strict=True` (used for explicit user saves), invalid endpoint URLs or modes raise
        `ValueError` instead of being silently dropped.
        """
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            if strict:
                raise ValueError("Connection settings must be an object.")
            return cls()

        mode_raw = raw.get("mode", "env")
        if isinstance(mode_raw, str) and mode_raw.strip().lower() in VALID_CONNECTION_MODES:
            mode = mode_raw.strip().lower()
        else:
            if strict:
                raise ValueError(
                    f"Invalid connection mode {mode_raw!r}. Expected one of: env, manual, auto."
                )
            mode = "env"

        endpoints_raw = raw.get("endpoints")
        endpoints: list[EndpointProfile] = []
        seen_ids: set[str] = set()
        if isinstance(endpoints_raw, list):
            if strict and len(endpoints_raw) > MAX_ENDPOINTS:
                raise ValueError(f"Too many endpoints ({len(endpoints_raw)}); maximum is {MAX_ENDPOINTS}.")
            for idx, item in enumerate(endpoints_raw[:MAX_ENDPOINTS], start=1):
                if not isinstance(item, dict):
                    if strict:
                        raise ValueError(f"Endpoint #{idx} must be an object.")
                    continue
                raw_url = item.get("base_url")
                try:
                    norm_url = validate_and_normalize_endpoint_url(raw_url)
                except ValueError:
                    if strict:
                        raise
                    continue

                ep_id = _sanitize_endpoint_id(item.get("id"))
                while ep_id in seen_ids:
                    ep_id = f"ep-{uuid.uuid4().hex[:8]}"
                seen_ids.add(ep_id)

                raw_name = item.get("name")
                name = raw_name.strip()[:MAX_ENDPOINT_NAME_LEN] if isinstance(raw_name, str) else ""
                if not name:
                    parsed = urlparse(norm_url)
                    name = (parsed.hostname or f"端點 {idx}")[:MAX_ENDPOINT_NAME_LEN]

                endpoints.append(EndpointProfile(id=ep_id, name=name, base_url=norm_url))
        elif strict and endpoints_raw is not None:
            raise ValueError("endpoints must be a list.")

        valid_ids = {ep.id for ep in endpoints}

        active_raw = raw.get("active_endpoint_id")
        active_id = (
            active_raw.strip()
            if isinstance(active_raw, str) and active_raw.strip() in valid_ids
            else None
        )

        auto_raw = raw.get("auto_lan_endpoint_id")
        auto_id = (
            auto_raw.strip()
            if isinstance(auto_raw, str) and auto_raw.strip() in valid_ids
            else None
        )

        if mode == "manual" and active_id is None:
            if endpoints:
                active_id = endpoints[0].id
            else:
                mode = "env"

        if mode == "auto" and auto_id is None and endpoints:
            auto_id = endpoints[0].id

        return cls(
            mode=mode,
            active_endpoint_id=active_id,
            auto_lan_endpoint_id=auto_id,
            endpoints=endpoints,
        )

    def get_endpoint(self, endpoint_id: str | None) -> EndpointProfile | None:
        if not endpoint_id:
            return None
        for ep in self.endpoints:
            if ep.id == endpoint_id:
                return ep
        return None

    def get_auto_lan_endpoint(self) -> EndpointProfile | None:
        ep = self.get_endpoint(self.auto_lan_endpoint_id)
        if ep is not None:
            return ep
        return self.endpoints[0] if self.endpoints else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "active_endpoint_id": self.active_endpoint_id,
            "auto_lan_endpoint_id": self.auto_lan_endpoint_id,
            "endpoints": [ep.to_dict() for ep in self.endpoints],
        }


@dataclass
class Preferences:
    """Saved preferences shared between the Playground UI and MCP tools."""

    pinned_models: list[str] = field(default_factory=list)
    model_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    connection: ConnectionPreferences = field(default_factory=ConnectionPreferences)

    @classmethod
    def from_dict(cls, raw: Any) -> Preferences:
        """Validate and sanitize raw dict data into a safe Preferences instance."""
        if not isinstance(raw, dict):
            return cls()

        pinned_raw = raw.get("pinned_models")
        pinned: list[str] = []
        seen_pinned: set[str] = set()
        if isinstance(pinned_raw, list):
            for item in pinned_raw:
                if isinstance(item, str):
                    cleaned_id = item.strip()
                    if cleaned_id and cleaned_id not in seen_pinned:
                        seen_pinned.add(cleaned_id)
                        pinned.append(cleaned_id)

        settings_raw = raw.get("model_settings")
        settings: dict[str, dict[str, Any]] = {}
        if isinstance(settings_raw, dict):
            for model_id, cfg in settings_raw.items():
                if not isinstance(model_id, str) or not model_id.strip() or not isinstance(cfg, dict):
                    continue
                cleaned_cfg: dict[str, Any] = {}
                proto = cfg.get("protocol")
                if isinstance(proto, str) and proto in VALID_PROTOCOLS:
                    cleaned_cfg["protocol"] = proto
                effort = cfg.get("reasoning_effort")
                if isinstance(effort, str) and effort in VALID_EFFORTS:
                    cleaned_cfg["reasoning_effort"] = effort
                mt = cfg.get("max_tokens")
                if isinstance(mt, int) and not isinstance(mt, bool) and mt > 0:
                    cleaned_cfg["max_tokens"] = mt
                if cleaned_cfg:
                    settings[model_id.strip()] = cleaned_cfg

        connection = ConnectionPreferences.from_dict(raw.get("connection"), strict=False)
        return cls(pinned_models=pinned, model_settings=settings, connection=connection)

    def get_model_setting(self, model_id: str, fallback_protocol: str = "openai") -> dict[str, Any]:
        saved = self.model_settings.get(model_id, {})
        protocol = saved.get("protocol")
        if not isinstance(protocol, str) or protocol not in VALID_PROTOCOLS:
            protocol = infer_default_protocol(model_id, fallback=fallback_protocol)

        effort = saved.get("reasoning_effort")
        if not isinstance(effort, str) or effort not in VALID_EFFORTS:
            effort = "medium"

        max_tokens = saved.get("max_tokens")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            max_tokens = None

        return {
            "protocol": protocol,
            "reasoning_effort": effort,
            "max_tokens": max_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "pinned_models": list(self.pinned_models),
            "model_settings": {k: dict(v) for k, v in self.model_settings.items()},
            "connection": self.connection.to_dict(),
        }


class PreferencesStore:
    """Atomic JSON file store for CLIProxy preferences."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_prefs_path()

    def load(self) -> Preferences:
        with _STORE_LOCK:
            return self._load_unlocked()

    def _load_unlocked(self) -> Preferences:
        if not self.path.is_file():
            return Preferences()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return Preferences()
        return Preferences.from_dict(raw)

    def save(self, prefs: Preferences) -> Preferences:
        with _STORE_LOCK:
            return self._save_unlocked(prefs)

    def update_model_prefs(
        self,
        pinned_models: list[str],
        model_settings: dict[str, dict[str, Any]],
    ) -> Preferences:
        """Atomically update pinned_models & model_settings while preserving connection settings."""
        with _STORE_LOCK:
            existing = self._load_unlocked()
            updated = Preferences.from_dict(
                {
                    "pinned_models": pinned_models,
                    "model_settings": model_settings,
                    "connection": existing.connection.to_dict(),
                }
            )
            return self._save_unlocked(updated)

    def update_connection(self, connection: ConnectionPreferences) -> Preferences:
        """Atomically update connection settings while preserving pinned models & model settings."""
        with _STORE_LOCK:
            existing = self._load_unlocked()
            updated = Preferences(
                pinned_models=list(existing.pinned_models),
                model_settings={k: dict(v) for k, v in existing.model_settings.items()},
                connection=connection,
            )
            return self._save_unlocked(updated)

    def _save_unlocked(self, prefs: Preferences) -> Preferences:
        sanitized = Preferences.from_dict(prefs.to_dict())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(sanitized.to_dict(), ensure_ascii=False, indent=2) + "\n"

        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=f".{self.path.stem}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return sanitized
