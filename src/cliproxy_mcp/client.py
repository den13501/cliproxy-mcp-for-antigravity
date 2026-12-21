"""Async HTTP client for CLIProxy (OpenAI-compatible & Anthropic-compatible APIs)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx

ANTHROPIC_THINKING_BUDGETS: dict[str, int] = {
    "low": 2048,
    "medium": 6000,
    "high": 12000,
    "xhigh": 24000,
}

CONTEXT_WINDOW_KEYS = (
    "context_window",
    "context_length",
    "max_context_length",
    "max_context_tokens",
    "input_token_limit",
    "max_input_tokens",
)

MAX_OUTPUT_KEYS = (
    "max_output_tokens",
    "max_completion_tokens",
    "output_token_limit",
    "max_tokens",
)


class CLIProxyError(RuntimeError):
    """Raised when CLIProxy returns an error or an unexpected payload."""


@dataclass(frozen=True)
class CLIProxyConfig:
    """Runtime configuration loaded from environment variables."""

    base_url: str
    api_key: str = ""
    default_model: str = ""
    default_protocol: str = "openai"
    timeout: float = 180.0
    anthropic_version: str = "2023-06-01"

    @classmethod
    def from_env(cls) -> CLIProxyConfig:
        base_url = os.environ.get("CLIPROXY_BASE_URL", "").strip()
        if not base_url:
            raise CLIProxyError(
                "CLIPROXY_BASE_URL is not set. "
                "Please configure it in your MCP server env (e.g. http://localhost:8317/v1)."
            )

        timeout_raw = os.environ.get("CLIPROXY_TIMEOUT", "180").strip()
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise CLIProxyError(f"Invalid CLIPROXY_TIMEOUT value: {timeout_raw!r}") from exc

        protocol = os.environ.get("CLIPROXY_PROTOCOL", "openai").strip().lower()
        if protocol not in {"openai", "anthropic"}:
            raise CLIProxyError(
                f"Invalid CLIPROXY_PROTOCOL value: {protocol!r}. Expected 'openai' or 'anthropic'."
            )

        return cls(
            base_url=normalize_base_url(base_url),
            api_key=os.environ.get("CLIPROXY_API_KEY", "").strip(),
            default_model=os.environ.get("CLIPROXY_DEFAULT_MODEL", "").strip(),
            default_protocol=protocol,
            timeout=timeout,
            anthropic_version=os.environ.get("CLIPROXY_ANTHROPIC_VERSION", "2023-06-01").strip(),
        )


def normalize_base_url(url: str) -> str:
    """Normalize base URL so it always ends with `/v1` (without trailing slash)."""
    cleaned = url.strip().rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def _extract_positive_int(item: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    """Search top-level and common nested metadata dicts for a positive integer limit."""
    containers: list[dict[str, Any]] = [item]
    for nested_key in ("limits", "metadata", "capabilities", "architecture", "top_provider"):
        nested = item.get(nested_key)
        if isinstance(nested, dict):
            containers.append(nested)

    for container in containers:
        for key in keys:
            val = container.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    return None


@dataclass(frozen=True)
class ModelInfo:
    """Metadata reported by CLIProxy `/v1/models` for a single model."""

    id: str
    owned_by: str | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "owned_by": self.owned_by,
            "context_window": self.context_window,
            "max_output_tokens": self.max_output_tokens,
        }


@dataclass(frozen=True)
class ModelResponse:
    """Normalized response from either OpenAI or Anthropic endpoints."""

    model: str
    protocol: str
    content: str
    reasoning: str | None = None
    usage: dict[str, Any] | None = None


class CLIProxyClient:
    """Async client supporting OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`."""

    def __init__(
        self,
        config: CLIProxyConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport

    def _build_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.config.base_url,
            timeout=httpx.Timeout(self.config.timeout),
            transport=self._transport,
        )

    def _openai_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _anthropic_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self.config.anthropic_version,
        }
        if self.config.api_key:
            headers["x-api-key"] = self.config.api_key
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    async def list_model_details(self, filter_text: str | None = None) -> list[ModelInfo]:
        """Fetch available models and any reported context/output token limits from `GET /v1/models`."""
        async with self._build_client() as client:
            resp = await client.get("/models", headers=self._openai_headers())
        self._raise_for_status(resp)

        data = resp.json()
        raw_items = data.get("data", data) if isinstance(data, dict) else data
        if not isinstance(raw_items, list):
            raise CLIProxyError(f"Unexpected /models response format: {data!r}")

        by_id: dict[str, ModelInfo] = {}
        for item in raw_items:
            if isinstance(item, dict) and "id" in item:
                model_id = str(item["id"])
                owned_by = item.get("owned_by")
                by_id[model_id] = ModelInfo(
                    id=model_id,
                    owned_by=str(owned_by) if isinstance(owned_by, str) and owned_by else None,
                    context_window=_extract_positive_int(item, CONTEXT_WINDOW_KEYS),
                    max_output_tokens=_extract_positive_int(item, MAX_OUTPUT_KEYS),
                )
            elif isinstance(item, str):
                by_id[item] = ModelInfo(id=item)

        infos = sorted(by_id.values(), key=lambda m: m.id)
        if filter_text:
            needle = filter_text.strip().lower()
            infos = [m for m in infos if needle in m.id.lower()]
        return infos

    async def list_models(self, filter_text: str | None = None) -> list[str]:
        """Fetch available model IDs from `GET /v1/models`."""
        return [info.id for info in await self.list_model_details(filter_text=filter_text)]

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        protocol: str | None = None,
    ) -> ModelResponse:
        """Send a chat completion request via OpenAI or Anthropic protocol."""
        target_model = (model or self.config.default_model).strip()
        if not target_model:
            raise CLIProxyError(
                "No model specified and CLIPROXY_DEFAULT_MODEL is not set. "
                "Call list_models first or pass a model ID."
            )

        resolved_protocol = (protocol or "auto").strip().lower()
        if resolved_protocol == "auto":
            resolved_protocol = self.config.default_protocol
        if resolved_protocol not in {"openai", "anthropic"}:
            raise CLIProxyError(
                f"Unsupported protocol {resolved_protocol!r}. Use 'auto', 'openai', or 'anthropic'."
            )

        effort = (reasoning_effort or "").strip().lower()
        if effort in {"", "off", "none"}:
            normalized_effort: str | None = None
        else:
            normalized_effort = effort

        if resolved_protocol == "anthropic":
            return await self._chat_anthropic(
                target_model,
                messages,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=normalized_effort,
            )

        return await self._chat_openai(
            target_model,
            messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=normalized_effort,
        )

    async def _chat_openai(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> ModelResponse:
        payload_messages: list[dict[str, str]] = []
        if system_prompt:
            payload_messages.append({"role": "system", "content": system_prompt})
        payload_messages.extend(messages)

        payload: dict[str, Any] = {
            "model": model,
            "messages": payload_messages,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort

        async with self._build_client() as client:
            resp = await client.post(
                "/chat/completions",
                headers=self._openai_headers(),
                json=payload,
            )
        self._raise_for_status(resp)

        data = resp.json()
        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise CLIProxyError(f"Unexpected OpenAI response (no choices): {data!r}")

        message = choices[0].get("message", {})
        content = self._extract_text(message.get("content"))
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = self._extract_text(reasoning)

        usage = self._normalize_usage(data.get("usage"))
        return ModelResponse(
            model=str(data.get("model") or model),
            protocol="openai",
            content=content,
            reasoning=reasoning,
            usage=usage,
        )

    async def _chat_anthropic(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> ModelResponse:
        system_parts: list[str] = []
        if system_prompt:
            system_parts.append(system_prompt)

        filtered_messages: list[dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_parts.append(content)
            else:
                filtered_messages.append({"role": role, "content": content})

        resolved_max_tokens = max_tokens or 4096
        payload: dict[str, Any] = {
            "model": model,
            "messages": filtered_messages,
            "max_tokens": resolved_max_tokens,
        }

        if reasoning_effort and reasoning_effort in ANTHROPIC_THINKING_BUDGETS:
            budget = ANTHROPIC_THINKING_BUDGETS[reasoning_effort]
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            if payload["max_tokens"] <= budget:
                payload["max_tokens"] = budget + 4096
        elif temperature is not None:
            # Anthropic disallows non-1 temperature when extended thinking is enabled.
            payload["temperature"] = temperature

        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        async with self._build_client() as client:
            resp = await client.post(
                "/messages",
                headers=self._anthropic_headers(),
                json=payload,
            )
        self._raise_for_status(resp)

        data = resp.json()
        blocks = data.get("content", [])
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        if isinstance(blocks, list):
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
                elif btype == "thinking" and isinstance(block.get("thinking"), str):
                    thinking_parts.append(block["thinking"])
        elif isinstance(blocks, str):
            text_parts.append(blocks)

        usage = self._normalize_usage(data.get("usage"))
        return ModelResponse(
            model=str(data.get("model") or model),
            protocol="anthropic",
            content="\n".join(text_parts).strip(),
            reasoning="\n".join(thinking_parts).strip() or None,
            usage=usage,
        )

    @staticmethod
    def _normalize_usage(raw_usage: Any) -> dict[str, int] | None:
        if not isinstance(raw_usage, dict):
            return None
        input_tokens = raw_usage.get("input_tokens")
        if input_tokens is None:
            input_tokens = raw_usage.get("prompt_tokens")
        output_tokens = raw_usage.get("output_tokens")
        if output_tokens is None:
            output_tokens = raw_usage.get("completion_tokens")
        total_tokens = raw_usage.get("total_tokens")
        if total_tokens is None and isinstance(input_tokens, int) and isinstance(output_tokens, int):
            total_tokens = input_tokens + output_tokens

        normalized: dict[str, int] = {}
        if isinstance(input_tokens, int):
            normalized["input_tokens"] = input_tokens
        if isinstance(output_tokens, int):
            normalized["output_tokens"] = output_tokens
        if isinstance(total_tokens, int):
            normalized["total_tokens"] = total_tokens
        return normalized or None

    @staticmethod
    def _extract_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "\n".join(parts)
        return str(content)

    @staticmethod
    def _raise_for_status(resp: httpx.Response) -> None:
        if resp.is_success:
            return
        body = resp.text.strip()
        if len(body) > 1000:
            body = body[:1000] + "... (truncated)"
        raise CLIProxyError(f"CLIProxy HTTP {resp.status_code}: {body}")
