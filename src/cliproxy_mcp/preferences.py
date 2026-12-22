"""Persistent user preferences for CLIProxy MCP (pinned models & per-model defaults)."""

from __future__ import annotations

import json
import os
import tempfile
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
class Preferences:
    """Saved preferences shared between the Playground UI and MCP tools."""

    pinned_models: list[str] = field(default_factory=list)
    model_settings: dict[str, dict[str, Any]] = field(default_factory=dict)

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

        return cls(pinned_models=pinned, model_settings=settings)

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
        }


class PreferencesStore:
    """Atomic JSON file store for CLIProxy preferences."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_prefs_path()

    def load(self) -> Preferences:
        if not self.path.is_file():
            return Preferences()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return Preferences()
        return Preferences.from_dict(raw)

    def save(self, prefs: Preferences) -> Preferences:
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
