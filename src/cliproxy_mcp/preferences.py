"""Persistent user preferences for CLIProxy MCP (pinned models & per-model defaults)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_PROTOCOLS = {"openai", "anthropic"}
VALID_EFFORTS = {"off", "low", "medium", "high", "xhigh"}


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


@dataclass
class ModelPreference:
    """Per-model protocol and reasoning defaults."""

    protocol: str
    reasoning_effort: str = "medium"
    max_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "protocol": self.protocol,
            "reasoning_effort": self.reasoning_effort,
        }
        if self.max_tokens is not None:
            data["max_tokens"] = self.max_tokens
        return data


@dataclass
class Preferences:
    """Saved preferences shared between the Playground UI and MCP tools."""

    pinned_models: list[str] = field(default_factory=list)
    model_settings: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get_model_setting(self, model_id: str, fallback_protocol: str = "openai") -> dict[str, Any]:
        saved = self.model_settings.get(model_id, {})
        protocol = saved.get("protocol")
        if protocol not in VALID_PROTOCOLS:
            protocol = infer_default_protocol(model_id, fallback=fallback_protocol)

        effort = saved.get("reasoning_effort")
        if effort not in VALID_EFFORTS:
            effort = "medium"

        max_tokens = saved.get("max_tokens")
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            max_tokens = None

        return {
            "protocol": protocol,
            "reasoning_effort": effort,
            "max_tokens": max_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "pinned_models": self.pinned_models,
            "model_settings": self.model_settings,
        }


class PreferencesStore:
    """JSON file store for CLIProxy preferences."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_prefs_path()

    def load(self) -> Preferences:
        if not self.path.is_file():
            return Preferences()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return Preferences()
        if not isinstance(raw, dict):
            return Preferences()

        pinned_raw = raw.get("pinned_models", [])
        pinned = [str(m) for m in pinned_raw if isinstance(m, str) and m.strip()]

        settings_raw = raw.get("model_settings", {})
        settings: dict[str, dict[str, Any]] = {}
        if isinstance(settings_raw, dict):
            for model_id, cfg in settings_raw.items():
                if not isinstance(model_id, str) or not isinstance(cfg, dict):
                    continue
                cleaned: dict[str, Any] = {}
                if cfg.get("protocol") in VALID_PROTOCOLS:
                    cleaned["protocol"] = cfg["protocol"]
                if cfg.get("reasoning_effort") in VALID_EFFORTS:
                    cleaned["reasoning_effort"] = cfg["reasoning_effort"]
                mt = cfg.get("max_tokens")
                if isinstance(mt, int) and mt > 0:
                    cleaned["max_tokens"] = mt
                if cleaned:
                    settings[model_id] = cleaned

        return Preferences(pinned_models=pinned, model_settings=settings)

    def save(self, prefs: Preferences) -> Preferences:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(prefs.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return prefs
