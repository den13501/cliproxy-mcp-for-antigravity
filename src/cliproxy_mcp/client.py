"""Async HTTP client for CLIProxy (OpenAI-compatible & Anthropic-compatible APIs)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx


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

    async def list_models(self, filter_text: str | None = None) -> list[str]:
        """Fetch available model IDs from `GET /v1/models`."""
        async with self._build_client() as client:
            resp = await client.get("/models", headers=self._openai_headers())
        self._raise_for_status(resp)

        data = resp.json()
        raw_items = data.get("data", data) if isinstance(data, dict) else data
        if not isinstance(raw_items, list):
            raise CLIProxyError(f"Unexpected /models response format: {data!r}")

        models: list[str] = []
        for item in raw_items:
            if isinstance(item, dict) and "id" in item:
                models.append(str(item["id"]))
            elif isinstance(item, str):
                models.append(item)

        models = sorted(set(models))
        if filter_text:
            needle = filter_text.strip().lower()
            models = [m for m in models if needle in m.lower()]
        return models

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

        if resolved_protocol == "anthropic":
            return await self._chat_anthropic(
                target_model,
                messages,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        return await self._chat_openai(
            target_model,
            messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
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

        return ModelResponse(
            model=str(data.get("model") or model),
            protocol="openai",
            content=content,
            reasoning=reasoning,
            usage=data.get("usage"),
        )

    async def _chat_anthropic(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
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

        payload: dict[str, Any] = {
            "model": model,
            "messages": filtered_messages,
            "max_tokens": max_tokens or 4096,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if temperature is not None:
            payload["temperature"] = temperature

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

        return ModelResponse(
            model=str(data.get("model") or model),
            protocol="anthropic",
            content="\n".join(text_parts).strip(),
            reasoning="\n".join(thinking_parts).strip() or None,
            usage=data.get("usage"),
        )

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
