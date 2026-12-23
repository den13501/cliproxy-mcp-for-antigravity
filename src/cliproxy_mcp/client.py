"""Async HTTP client for CLIProxy (OpenAI-compatible & Anthropic-compatible APIs)."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import mimetypes
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

MAX_SINGLE_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB per image (unified across client & registry)
MAX_TOTAL_IMAGE_BYTES = 40 * 1024 * 1024  # 40 MiB total per image request/response batch
MAX_IMAGE_JSON_RESPONSE_BYTES = int(MAX_TOTAL_IMAGE_BYTES * 4 / 3) + 2 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 4096


def detect_image_mime(data: bytes) -> str | None:
    """Verify actual image format from file magic bytes (PNG, JPEG, WebP)."""
    if len(data) < 12:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _extract_origin(url: str) -> tuple[str, str, int] | None:
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, parsed.hostname.lower(), port)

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
    default_image_model: str = "gpt-image-2.6"
    default_protocol: str = "openai"
    timeout: float = 180.0
    anthropic_version: str = "2023-06-01"
    stream: bool = True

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
        if not math.isfinite(timeout) or timeout <= 0:
            raise CLIProxyError(
                f"CLIPROXY_TIMEOUT must be a finite positive number, got: {timeout_raw!r}"
            )

        protocol = os.environ.get("CLIPROXY_PROTOCOL", "openai").strip().lower()
        if protocol not in {"openai", "anthropic"}:
            raise CLIProxyError(
                f"Invalid CLIPROXY_PROTOCOL value: {protocol!r}. Expected 'openai' or 'anthropic'."
            )

        stream_raw = os.environ.get("CLIPROXY_STREAM", "true").strip().lower()
        stream = stream_raw not in {"0", "false", "no", "off"}

        return cls(
            base_url=normalize_base_url(base_url),
            api_key=os.environ.get("CLIPROXY_API_KEY", "").strip(),
            default_model=os.environ.get("CLIPROXY_DEFAULT_MODEL", "").strip(),
            default_image_model=os.environ.get("CLIPROXY_DEFAULT_IMAGE_MODEL", "gpt-image-2.6").strip()
            or "gpt-image-2.6",
            default_protocol=protocol,
            timeout=timeout,
            anthropic_version=os.environ.get("CLIPROXY_ANTHROPIC_VERSION", "2023-06-01").strip(),
            stream=stream,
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


@dataclass(frozen=True)
class AgenticResponse:
    """Normalized response from a multi-step tool-calling loop."""

    model: str
    protocol: str
    content: str
    reasoning: str | None = None
    usage: dict[str, int] | None = None
    steps: int = 1
    tool_trace: list[str] = field(default_factory=list)
    explore_effort: str | None = None
    final_effort: str | None = None
    stopped_by_time_budget: bool = False


@dataclass(frozen=True)
class GeneratedImage:
    """Single generated or edited image payload returned by CLIProxy."""

    data: bytes
    mime_type: str
    revised_prompt: str | None = None
    generation_id: str | None = None


@dataclass(frozen=True)
class ImageGenerationResponse:
    """Normalized response from `/v1/images/generations` or `/v1/images/edits`."""

    model: str
    images: list[GeneratedImage]
    output_format: str = "png"
    size: str | None = None
    quality: str | None = None
    background: str | None = None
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
        on_chunk: Callable[[str, str], None] | None = None,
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
                on_chunk=on_chunk,
            )

        return await self._chat_openai(
            target_model,
            messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=normalized_effort,
            on_chunk=on_chunk,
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
        on_chunk: Callable[[str, str], None] | None = None,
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
            if on_chunk is not None:
                message, resp_model, usage = await self._post_openai_chat(
                    client,
                    payload,
                    use_stream=self.config.stream,
                    on_chunk=on_chunk,
                )
                content = self._extract_text(message.get("content"))
                reasoning = message.get("reasoning_content") or message.get("reasoning")
                if reasoning is not None and not isinstance(reasoning, str):
                    reasoning = self._extract_text(reasoning)
                return ModelResponse(
                    model=resp_model or model,
                    protocol="openai",
                    content=content,
                    reasoning=reasoning,
                    usage=usage,
                )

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
        on_chunk: Callable[[str, str], None] | None = None,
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

        resolved_max_tokens = max_tokens or 8192
        payload: dict[str, Any] = {
            "model": model,
            "messages": filtered_messages,
            "max_tokens": resolved_max_tokens,
        }

        if reasoning_effort and reasoning_effort in ANTHROPIC_THINKING_BUDGETS:
            budget = ANTHROPIC_THINKING_BUDGETS[reasoning_effort]
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            if payload["max_tokens"] < budget + 16384:
                payload["max_tokens"] = budget + 16384
        elif temperature is not None:
            # Anthropic disallows non-1 temperature when extended thinking is enabled.
            payload["temperature"] = temperature

        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        async with self._build_client() as client:
            if on_chunk is not None:
                _blocks, text_parts, thinking_parts, _tools, resp_model, usage = (
                    await self._post_anthropic_messages(
                        client,
                        payload,
                        use_stream=self.config.stream,
                        on_chunk=on_chunk,
                    )
                )
                return ModelResponse(
                    model=resp_model or model,
                    protocol="anthropic",
                    content="\n".join(text_parts).strip(),
                    reasoning="\n".join(thinking_parts).strip() or None,
                    usage=usage,
                )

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
    def _normalize_effort(value: str | None) -> str | None:
        cleaned = (value or "").strip().lower()
        return None if cleaned in {"", "off", "none"} else cleaned

    @staticmethod
    def _explore_cutoff_seconds(time_budget_seconds: float | None) -> float | None:
        if time_budget_seconds is None or time_budget_seconds <= 0:
            return None
        reserve = min(55.0, time_budget_seconds * 0.45)
        return max(10.0, time_budget_seconds - reserve)

    async def agentic_chat(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], str],
        model: str | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        explore_reasoning_effort: str | None = None,
        protocol: str | None = None,
        max_steps: int = 8,
        time_budget_seconds: float | None = None,
        on_progress: Callable[[int, str, list[str]], None] | None = None,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> AgenticResponse:
        """Run a multi-step tool-calling loop over OpenAI or Anthropic protocol.

        Supports split-effort execution (fast exploration with `explore_reasoning_effort`,
        followed by a deep final synthesis turn at `reasoning_effort`) and a soft
        `time_budget_seconds` that wraps up exploration early so the final answer still lands.
        """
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

        final_effort = self._normalize_effort(reasoning_effort)
        if explore_reasoning_effort is None:
            explore_effort = final_effort
        else:
            explore_effort = self._normalize_effort(explore_reasoning_effort)
        step_limit = max(1, min(int(max_steps or 8), 20))

        if resolved_protocol == "anthropic":
            return await self._agentic_anthropic(
                target_model,
                prompt,
                tools=tools,
                tool_executor=tool_executor,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                explore_effort=explore_effort,
                final_effort=final_effort,
                max_steps=step_limit,
                time_budget_seconds=time_budget_seconds,
                on_progress=on_progress,
                on_chunk=on_chunk,
            )

        return await self._agentic_openai(
            target_model,
            prompt,
            tools=tools,
            tool_executor=tool_executor,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            explore_effort=explore_effort,
            final_effort=final_effort,
            max_steps=step_limit,
            time_budget_seconds=time_budget_seconds,
            on_progress=on_progress,
            on_chunk=on_chunk,
        )

    async def _post_openai_chat(
        self,
        client: httpx.AsyncClient,
        payload: dict[str, Any],
        *,
        use_stream: bool,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> tuple[dict[str, Any], str | None, dict[str, int] | None]:
        """POST /chat/completions using SSE streaming (with JSON fallback) or non-streaming."""
        if not use_stream:
            resp = await client.post(
                "/chat/completions",
                headers=self._openai_headers(),
                json=payload,
            )
            self._raise_for_status(resp)
            data = resp.json()
            return self._parse_openai_json_body(data, on_chunk=on_chunk)

        stream_payload = dict(payload)
        stream_payload["stream"] = True
        stream_payload["stream_options"] = {"include_usage": True}

        for attempt in range(2):
            async with client.stream(
                "POST",
                "/chat/completions",
                headers=self._openai_headers(),
                json=stream_payload,
            ) as resp:
                if not resp.is_success:
                    raw_body = (await resp.aread()).decode("utf-8", errors="replace").strip()
                    if (
                        attempt == 0
                        and resp.status_code == 400
                        and "stream_options" in stream_payload
                        and ("stream_options" in raw_body.lower() or "unknown" in raw_body.lower())
                    ):
                        stream_payload.pop("stream_options", None)
                        continue
                    if len(raw_body) > 1000:
                        raw_body = raw_body[:1000] + "... (truncated)"
                    raise CLIProxyError(f"CLIProxy HTTP {resp.status_code}: {raw_body}")

                ctype = resp.headers.get("content-type", "").lower()
                if "application/json" in ctype and "event-stream" not in ctype:
                    raw_body = await resp.aread()
                    data = json.loads(raw_body)
                    return self._parse_openai_json_body(data, on_chunk=on_chunk)

                return await self._consume_openai_sse(resp, on_chunk=on_chunk)

        raise CLIProxyError("OpenAI streaming request failed after retry.")

    def _parse_openai_json_body(
        self,
        data: dict[str, Any],
        *,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> tuple[dict[str, Any], str | None, dict[str, int] | None]:
        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise CLIProxyError(f"Unexpected OpenAI response (no choices): {data!r}")
        message = choices[0].get("message", {})
        if on_chunk:
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning:
                rtext = reasoning if isinstance(reasoning, str) else self._extract_text(reasoning)
                if rtext:
                    on_chunk("reasoning", rtext)
            ctext = self._extract_text(message.get("content"))
            if ctext:
                on_chunk("content", ctext)
        model_name = str(data.get("model")) if data.get("model") else None
        usage = self._normalize_usage(data.get("usage"))
        return message, model_name, usage

    async def _consume_openai_sse(
        self,
        resp: httpx.Response,
        *,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> tuple[dict[str, Any], str | None, dict[str, int] | None]:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_index: dict[int, dict[str, Any]] = {}
        model_name: str | None = None
        usage: dict[str, int] | None = None

        async for raw_line in resp.aiter_lines():
            line = raw_line.strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            try:
                event = json.loads(payload_str)
            except json.JSONDecodeError:
                continue

            if not isinstance(event, dict):
                continue
            if "error" in event and event["error"]:
                raise CLIProxyError(f"CLIProxy stream error: {event['error']}")

            if event.get("model"):
                model_name = str(event["model"])
            if event.get("usage"):
                parsed_usage = self._normalize_usage(event.get("usage"))
                if parsed_usage:
                    usage = parsed_usage

            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            delta = choices[0].get("delta")
            if not isinstance(delta, dict):
                continue

            reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning_delta:
                rtext = (
                    reasoning_delta
                    if isinstance(reasoning_delta, str)
                    else self._extract_text(reasoning_delta)
                )
                if rtext:
                    reasoning_parts.append(rtext)
                    if on_chunk:
                        on_chunk("reasoning", rtext)

            content_delta = delta.get("content")
            if content_delta:
                ctext = (
                    content_delta
                    if isinstance(content_delta, str)
                    else self._extract_text(content_delta)
                )
                if ctext:
                    content_parts.append(ctext)
                    if on_chunk:
                        on_chunk("content", ctext)

            tc_deltas = delta.get("tool_calls")
            if isinstance(tc_deltas, list):
                for tc in tc_deltas:
                    if not isinstance(tc, dict):
                        continue
                    idx = tc.get("index")
                    if not isinstance(idx, int):
                        idx = len(tool_calls_by_index)
                    entry = tool_calls_by_index.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        entry["id"] = str(tc["id"])
                    if tc.get("type"):
                        entry["type"] = str(tc["type"])
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            entry["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += str(fn["arguments"])

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts),
        }
        if reasoning_parts:
            message["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls_by_index:
            message["tool_calls"] = [
                tool_calls_by_index[idx] for idx in sorted(tool_calls_by_index)
            ]
        return message, model_name, usage

    async def _post_anthropic_messages(
        self,
        client: httpx.AsyncClient,
        payload: dict[str, Any],
        *,
        use_stream: bool,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[str], list[str], list[dict[str, Any]], str | None, dict[str, int] | None]:
        """POST /messages using SSE streaming (with JSON fallback) or non-streaming."""
        if not use_stream:
            resp = await client.post(
                "/messages",
                headers=self._anthropic_headers(),
                json=payload,
            )
            self._raise_for_status(resp)
            data = resp.json()
            return self._parse_anthropic_json_body(data, on_chunk=on_chunk)

        stream_payload = dict(payload)
        stream_payload["stream"] = True

        async with client.stream(
            "POST",
            "/messages",
            headers=self._anthropic_headers(),
            json=stream_payload,
        ) as resp:
            if not resp.is_success:
                raw_body = (await resp.aread()).decode("utf-8", errors="replace").strip()
                if len(raw_body) > 1000:
                    raw_body = raw_body[:1000] + "... (truncated)"
                raise CLIProxyError(f"CLIProxy HTTP {resp.status_code}: {raw_body}")

            ctype = resp.headers.get("content-type", "").lower()
            if "application/json" in ctype and "event-stream" not in ctype:
                raw_body = await resp.aread()
                data = json.loads(raw_body)
                return self._parse_anthropic_json_body(data, on_chunk=on_chunk)

            return await self._consume_anthropic_sse(resp, on_chunk=on_chunk)

    def _parse_anthropic_json_body(
        self,
        data: dict[str, Any],
        *,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[str], list[str], list[dict[str, Any]], str | None, dict[str, int] | None]:
        blocks = data.get("content", [])
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_uses: list[dict[str, Any]] = []
        normalized_blocks: list[dict[str, Any]] = []

        if isinstance(blocks, list):
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                normalized_blocks.append(block)
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
                    if on_chunk and block["text"]:
                        on_chunk("content", block["text"])
                elif btype == "thinking" and isinstance(block.get("thinking"), str):
                    thinking_parts.append(block["thinking"])
                    if on_chunk and block["thinking"]:
                        on_chunk("reasoning", block["thinking"])
                elif btype == "tool_use":
                    tool_uses.append(block)
        elif isinstance(blocks, str):
            text_parts.append(blocks)
            normalized_blocks.append({"type": "text", "text": blocks})
            if on_chunk and blocks:
                on_chunk("content", blocks)

        model_name = str(data.get("model")) if data.get("model") else None
        usage = self._normalize_usage(data.get("usage"))
        return normalized_blocks, text_parts, thinking_parts, tool_uses, model_name, usage

    async def _consume_anthropic_sse(
        self,
        resp: httpx.Response,
        *,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[str], list[str], list[dict[str, Any]], str | None, dict[str, int] | None]:
        blocks_by_index: dict[int, dict[str, Any]] = {}
        partial_json_by_index: dict[int, list[str]] = {}
        model_name: str | None = None
        input_tokens: int | None = None
        output_tokens: int | None = None

        async for raw_line in resp.aiter_lines():
            line = raw_line.strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            try:
                event = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue

            etype = event.get("type")
            if etype == "error":
                raise CLIProxyError(f"CLIProxy Anthropic stream error: {event.get('error', event)}")

            if etype == "message_start":
                msg = event.get("message")
                if isinstance(msg, dict):
                    if msg.get("model"):
                        model_name = str(msg["model"])
                    raw_usage = msg.get("usage")
                    if isinstance(raw_usage, dict):
                        norm = self._normalize_usage(raw_usage)
                        if norm:
                            if "input_tokens" in norm:
                                input_tokens = norm["input_tokens"]
                            if "output_tokens" in norm:
                                output_tokens = norm["output_tokens"]

            elif etype == "content_block_start":
                idx = event.get("index")
                cb = event.get("content_block")
                if isinstance(idx, int) and isinstance(cb, dict):
                    btype = cb.get("type")
                    if btype == "text":
                        initial_text = str(cb.get("text") or "")
                        blocks_by_index[idx] = {"type": "text", "text": initial_text}
                        if on_chunk and initial_text:
                            on_chunk("content", initial_text)
                    elif btype == "thinking":
                        initial_think = str(cb.get("thinking") or "")
                        block_copy: dict[str, Any] = {"type": "thinking", "thinking": initial_think}
                        if cb.get("signature"):
                            block_copy["signature"] = str(cb["signature"])
                        blocks_by_index[idx] = block_copy
                        if on_chunk and initial_think:
                            on_chunk("reasoning", initial_think)
                    elif btype == "tool_use":
                        blocks_by_index[idx] = {
                            "type": "tool_use",
                            "id": str(cb.get("id") or ""),
                            "name": str(cb.get("name") or ""),
                            "input": cb.get("input") if isinstance(cb.get("input"), dict) else {},
                        }
                        partial_json_by_index[idx] = []
                    else:
                        blocks_by_index[idx] = dict(cb)

            elif etype == "content_block_delta":
                idx = event.get("index")
                delta = event.get("delta")
                if isinstance(idx, int) and isinstance(delta, dict):
                    dtype = delta.get("type")
                    if idx not in blocks_by_index:
                        if dtype == "text_delta":
                            blocks_by_index[idx] = {"type": "text", "text": ""}
                        elif dtype in {"thinking_delta", "signature_delta"}:
                            blocks_by_index[idx] = {"type": "thinking", "thinking": ""}
                        else:
                            continue
                    block = blocks_by_index[idx]
                    if dtype == "text_delta" and isinstance(delta.get("text"), str):
                        block["text"] = block.get("text", "") + delta["text"]
                        if on_chunk and delta["text"]:
                            on_chunk("content", delta["text"])
                    elif dtype == "thinking_delta" and isinstance(delta.get("thinking"), str):
                        block["thinking"] = block.get("thinking", "") + delta["thinking"]
                        if on_chunk and delta["thinking"]:
                            on_chunk("reasoning", delta["thinking"])
                    elif dtype == "signature_delta" and isinstance(delta.get("signature"), str):
                        block["signature"] = block.get("signature", "") + delta["signature"]
                    elif dtype == "input_json_delta" and isinstance(delta.get("partial_json"), str):
                        partial_json_by_index.setdefault(idx, []).append(delta["partial_json"])

            elif etype == "content_block_stop":
                idx = event.get("index")
                if isinstance(idx, int) and idx in partial_json_by_index and idx in blocks_by_index:
                    raw_json = "".join(partial_json_by_index[idx]).strip()
                    if raw_json:
                        try:
                            parsed = json.loads(raw_json)
                            if isinstance(parsed, dict):
                                blocks_by_index[idx]["input"] = parsed
                        except json.JSONDecodeError:
                            pass

            elif etype == "message_delta":
                raw_usage = event.get("usage")
                if isinstance(raw_usage, dict):
                    norm = self._normalize_usage(raw_usage)
                    if norm:
                        if "input_tokens" in norm:
                            input_tokens = norm["input_tokens"]
                        if "output_tokens" in norm:
                            output_tokens = norm["output_tokens"]

        ordered_blocks = [blocks_by_index[i] for i in sorted(blocks_by_index)]
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_uses: list[dict[str, Any]] = []
        for block in ordered_blocks:
            btype = block.get("type")
            if btype == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
            elif btype == "thinking" and isinstance(block.get("thinking"), str):
                thinking_parts.append(block["thinking"])
            elif btype == "tool_use":
                tool_uses.append(block)

        usage: dict[str, int] | None = None
        if input_tokens is not None or output_tokens is not None:
            usage = {}
            if input_tokens is not None:
                usage["input_tokens"] = input_tokens
            if output_tokens is not None:
                usage["output_tokens"] = output_tokens
            if input_tokens is not None and output_tokens is not None:
                usage["total_tokens"] = input_tokens + output_tokens

        return ordered_blocks, text_parts, thinking_parts, tool_uses, model_name, usage

    async def _agentic_openai(
        self,
        model: str,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], str],
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        explore_effort: str | None = None,
        final_effort: str | None = None,
        max_steps: int = 8,
        time_budget_seconds: float | None = None,
        on_progress: Callable[[int, str, list[str]], None] | None = None,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> AgenticResponse:
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                },
            }
            for spec in tools
        ]

        split_effort = explore_effort != final_effort
        explore_cutoff = self._explore_cutoff_seconds(time_budget_seconds)
        started_at = time.monotonic()

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if split_effort:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        prompt
                        + "\n\n[Phase 1 - Evidence Gathering: Use your read-only tools efficiently "
                        "to inspect any needed files, callers, and tests. Once you have gathered "
                        "all necessary evidence, reply `READY_FOR_FINAL_REVIEW` without calling "
                        "more tools so the deep final review phase can run.]"
                    ),
                }
            )
        else:
            messages.append({"role": "user", "content": prompt})

        total_in = 0
        total_out = 0
        has_usage = False
        reasoning_parts: list[str] = []
        tool_trace: list[str] = []
        final_model = model
        steps_used = 0
        stopped_by_budget = False

        async def _post_turn(
            client: httpx.AsyncClient,
            *,
            allow_tools: bool,
            effort: str | None,
        ) -> dict[str, Any]:
            nonlocal final_model, total_in, total_out, has_usage
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
            }
            if allow_tools:
                payload["tools"] = openai_tools
                payload["tool_choice"] = "auto"
            if temperature is not None:
                payload["temperature"] = temperature
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            if effort:
                payload["reasoning_effort"] = effort

            message, resp_model, usage = await self._post_openai_chat(
                client,
                payload,
                use_stream=self.config.stream,
                on_chunk=on_chunk,
            )
            if resp_model:
                final_model = resp_model
            if usage:
                has_usage = True
                total_in += usage.get("input_tokens", 0)
                total_out += usage.get("output_tokens", 0)

            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning:
                reasoning_parts.append(
                    reasoning if isinstance(reasoning, str) else self._extract_text(reasoning)
                )
            return message

        def _build_response(content: str) -> AgenticResponse:
            return AgenticResponse(
                model=final_model,
                protocol="openai",
                content=content,
                reasoning="\n\n".join(p for p in reasoning_parts if p).strip() or None,
                usage=(
                    {
                        "input_tokens": total_in,
                        "output_tokens": total_out,
                        "total_tokens": total_in + total_out,
                    }
                    if has_usage
                    else None
                ),
                steps=steps_used,
                tool_trace=tool_trace,
                explore_effort=explore_effort,
                final_effort=final_effort,
                stopped_by_time_budget=stopped_by_budget,
            )

        async with self._build_client() as client:
            need_final_synthesis = False
            synthesis_instruction = (
                "Now produce the thorough, deeply reasoned final code review based on ALL "
                "files, diffs, and tool outputs gathered above. Follow all review rules strictly."
            )

            for step in range(1, max_steps + 1):
                steps_used = step
                if on_progress:
                    on_progress(step, "exploring", list(tool_trace))

                message = await _post_turn(client, allow_tools=True, effort=explore_effort)
                tool_calls = message.get("tool_calls") or []

                if not tool_calls:
                    content = self._extract_text(message.get("content"))
                    if not split_effort:
                        return _build_response(content)
                    messages.append({"role": "assistant", "content": content or "READY_FOR_FINAL_REVIEW"})
                    need_final_synthesis = True
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": message.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )

                for call in tool_calls:
                    fn = call.get("function", {}) if isinstance(call, dict) else {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except (json.JSONDecodeError, TypeError):
                        parsed_args = {}
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}

                    tool_trace.append(self._summarize_tool_call(name, parsed_args))
                    result_text = await asyncio.to_thread(tool_executor, name, parsed_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(call.get("id") or ""),
                            "content": result_text,
                        }
                    )

                elapsed = time.monotonic() - started_at
                if explore_cutoff is not None and elapsed >= explore_cutoff:
                    stopped_by_budget = True
                    synthesis_instruction = (
                        "The exploration time budget has been reached. "
                        "Produce your thorough final code review now based on all code and tool "
                        "outputs already inspected."
                    )
                    need_final_synthesis = True
                    break

                if step == max_steps:
                    synthesis_instruction = (
                        "You have reached the tool inspection limit. "
                        "Produce your thorough final code review now based on all code and tool "
                        "outputs already inspected."
                    )
                    need_final_synthesis = True
                    break

            if need_final_synthesis:
                steps_used += 1
                if on_progress:
                    on_progress(steps_used, "synthesizing", list(tool_trace))
                messages.append({"role": "user", "content": synthesis_instruction})
                final_msg = await _post_turn(client, allow_tools=False, effort=final_effort)
                final_text = self._extract_text(final_msg.get("content")).strip()
                if not final_text and final_effort:
                    steps_used += 1
                    if on_progress:
                        on_progress(steps_used, "synthesizing", list(tool_trace))
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response produced no visible text (likely exhausted "
                                "tokens during reasoning). Output the complete final code review "
                                "report directly in plain Markdown now without further tool calls."
                            ),
                        }
                    )
                    retry_msg = await _post_turn(client, allow_tools=False, effort=None)
                    final_text = self._extract_text(retry_msg.get("content")).strip()
                return _build_response(final_text)

        raise CLIProxyError("Agentic OpenAI loop exited unexpectedly without a final response.")

    async def _agentic_anthropic(
        self,
        model: str,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], str],
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        explore_effort: str | None = None,
        final_effort: str | None = None,
        max_steps: int = 8,
        time_budget_seconds: float | None = None,
        on_progress: Callable[[int, str, list[str]], None] | None = None,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> AgenticResponse:
        anthropic_tools = [
            {
                "name": spec["name"],
                "description": spec["description"],
                "input_schema": spec["parameters"],
            }
            for spec in tools
        ]

        split_effort = explore_effort != final_effort
        explore_cutoff = self._explore_cutoff_seconds(time_budget_seconds)
        started_at = time.monotonic()

        initial_prompt = prompt
        if split_effort:
            initial_prompt = (
                prompt
                + "\n\n[Phase 1 - Evidence Gathering: Use your read-only tools efficiently "
                "to inspect any needed files, callers, and tests. Once you have gathered "
                "all necessary evidence, reply `READY_FOR_FINAL_REVIEW` without calling "
                "more tools so the deep final review phase can run.]"
            )

        messages: list[dict[str, Any]] = [{"role": "user", "content": initial_prompt}]
        total_in = 0
        total_out = 0
        has_usage = False
        reasoning_parts: list[str] = []
        tool_trace: list[str] = []
        final_model = model
        steps_used = 0
        stopped_by_budget = False

        async def _post_turn(
            client: httpx.AsyncClient,
            *,
            allow_tools: bool,
            effort: str | None,
        ) -> tuple[Any, list[str], list[dict[str, Any]]]:
            nonlocal final_model, total_in, total_out, has_usage
            default_cap = 16384 if not allow_tools else 8192
            resolved_max_tokens = max_tokens or default_cap
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": resolved_max_tokens,
            }
            if allow_tools:
                payload["tools"] = anthropic_tools
            elif tool_trace:
                # Anthropic spec requires `tools` to remain present when history has tool_use/tool_result.
                payload["tools"] = anthropic_tools
                payload["tool_choice"] = {"type": "none"}
            if system_prompt:
                payload["system"] = system_prompt

            if effort and effort in ANTHROPIC_THINKING_BUDGETS:
                budget = ANTHROPIC_THINKING_BUDGETS[effort]
                payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
                headroom = 16384 if not allow_tools else 8192
                if payload["max_tokens"] < budget + headroom:
                    payload["max_tokens"] = budget + headroom
            elif temperature is not None:
                payload["temperature"] = temperature

            blocks, text_parts, turn_thinking, tool_uses, resp_model, usage = (
                await self._post_anthropic_messages(
                    client,
                    payload,
                    use_stream=self.config.stream,
                    on_chunk=on_chunk,
                )
            )
            if resp_model:
                final_model = resp_model
            if usage:
                has_usage = True
                total_in += usage.get("input_tokens", 0)
                total_out += usage.get("output_tokens", 0)
            reasoning_parts.extend(turn_thinking)
            return blocks, text_parts, tool_uses

        def _build_response(text_parts: list[str]) -> AgenticResponse:
            return AgenticResponse(
                model=final_model,
                protocol="anthropic",
                content="\n".join(text_parts).strip(),
                reasoning="\n\n".join(p for p in reasoning_parts if p).strip() or None,
                usage=(
                    {
                        "input_tokens": total_in,
                        "output_tokens": total_out,
                        "total_tokens": total_in + total_out,
                    }
                    if has_usage
                    else None
                ),
                steps=steps_used,
                tool_trace=tool_trace,
                explore_effort=explore_effort,
                final_effort=final_effort,
                stopped_by_time_budget=stopped_by_budget,
            )

        async with self._build_client() as client:
            need_final_synthesis = False
            pending_user_blocks: list[dict[str, Any]] | None = None
            synthesis_instruction = (
                "Now produce the thorough, deeply reasoned final code review based on ALL "
                "files, diffs, and tool outputs gathered above. Follow all review rules strictly."
            )

            for step in range(1, max_steps + 1):
                steps_used = step
                if on_progress:
                    on_progress(step, "exploring", list(tool_trace))

                blocks, text_parts, tool_uses = await _post_turn(
                    client, allow_tools=True, effort=explore_effort
                )

                if not tool_uses:
                    if not split_effort:
                        return _build_response(text_parts)
                    messages.append({"role": "assistant", "content": blocks or "READY_FOR_FINAL_REVIEW"})
                    pending_user_blocks = [{"type": "text", "text": synthesis_instruction}]
                    need_final_synthesis = True
                    break

                # Preserve full assistant content blocks (including thinking & tool_use)
                messages.append({"role": "assistant", "content": blocks})

                tool_result_blocks: list[dict[str, Any]] = []
                for tu in tool_uses:
                    name = str(tu.get("name") or "")
                    raw_input = tu.get("input")
                    parsed_args = raw_input if isinstance(raw_input, dict) else {}
                    tool_trace.append(self._summarize_tool_call(name, parsed_args))
                    result_text = await asyncio.to_thread(tool_executor, name, parsed_args)
                    tool_result_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": str(tu.get("id") or ""),
                            "content": result_text,
                        }
                    )

                elapsed = time.monotonic() - started_at
                if explore_cutoff is not None and elapsed >= explore_cutoff:
                    stopped_by_budget = True
                    tool_result_blocks.append(
                        {
                            "type": "text",
                            "text": (
                                "The exploration time budget has been reached. "
                                "Produce your thorough final code review now based on all code "
                                "and tool outputs already inspected."
                            ),
                        }
                    )
                    pending_user_blocks = tool_result_blocks
                    need_final_synthesis = True
                    break

                if step == max_steps:
                    tool_result_blocks.append(
                        {
                            "type": "text",
                            "text": (
                                "You have reached the tool inspection limit. "
                                "Produce your thorough final code review now based on all code "
                                "and tool outputs already inspected."
                            ),
                        }
                    )
                    pending_user_blocks = tool_result_blocks
                    need_final_synthesis = True
                    break

                messages.append({"role": "user", "content": tool_result_blocks})

            if need_final_synthesis:
                steps_used += 1
                if on_progress:
                    on_progress(steps_used, "synthesizing", list(tool_trace))
                messages.append(
                    {
                        "role": "user",
                        "content": pending_user_blocks
                        or [{"type": "text", "text": synthesis_instruction}],
                    }
                )
                final_blocks, final_text_parts, _ = await _post_turn(
                    client, allow_tools=False, effort=final_effort
                )
                if not "\n".join(final_text_parts).strip() and final_effort:
                    # Recovery turn: thinking likely consumed the output budget before emitting text.
                    steps_used += 1
                    if on_progress:
                        on_progress(steps_used, "synthesizing", list(tool_trace))
                    if final_blocks:
                        messages.append({"role": "assistant", "content": final_blocks})
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "Your previous turn produced no visible text (likely "
                                        "exhausted max_tokens during thinking). Without extended "
                                        "thinking or tool calls, output the complete final code "
                                        "review report in Markdown now based on all code inspected."
                                    ),
                                }
                            ],
                        }
                    )
                    _, retry_text_parts, _ = await _post_turn(
                        client, allow_tools=False, effort=None
                    )
                    if "\n".join(retry_text_parts).strip():
                        final_text_parts = retry_text_parts
                return _build_response(final_text_parts)

        raise CLIProxyError("Agentic Anthropic loop exited unexpectedly without a final response.")

    @staticmethod
    def _summarize_tool_call(name: str, args: dict[str, Any]) -> str:
        if name == "read_file":
            path = args.get("path", "")
            start = args.get("start_line")
            end = args.get("end_line")
            if start or end:
                return f"read_file({path}:{start or 1}-{end or 'end'})"
            return f"read_file({path})"
        if name == "search_code":
            return f"search_code({args.get('query', '')!r})"
        if name == "list_files":
            return f"list_files({args.get('subdir') or '.'})"
        if name == "git_diff":
            return f"git_diff(ref={args.get('ref') or 'working-tree'})"
        return f"{name}()"

    @staticmethod
    def _normalize_usage(raw_usage: Any) -> dict[str, int] | None:
        if not isinstance(raw_usage, dict):
            return None
        base_in = raw_usage.get("input_tokens")
        if base_in is None:
            base_in = raw_usage.get("prompt_tokens")
        cache_read = raw_usage.get("cache_read_input_tokens")
        cache_create = raw_usage.get("cache_creation_input_tokens")

        input_tokens: int | None = None
        if any(isinstance(v, int) for v in (base_in, cache_read, cache_create)):
            input_tokens = (
                (base_in if isinstance(base_in, int) else 0)
                + (cache_read if isinstance(cache_read, int) else 0)
                + (cache_create if isinstance(cache_create, int) else 0)
            )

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

    def _auth_only_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    @staticmethod
    def _format_to_mime(output_format: str) -> str:
        fmt = output_format.strip().lower().lstrip(".")
        if fmt in {"jpg", "jpeg"}:
            return "image/jpeg"
        if fmt == "webp":
            return "image/webp"
        return "image/png"

    @staticmethod
    def _guess_image_mime(filename: str) -> str:
        guessed, _ = mimetypes.guess_type(filename)
        if guessed and guessed.startswith("image/"):
            return guessed
        return "image/png"

    async def generate_image(
        self,
        prompt: str,
        *,
        model: str | None = None,
        size: str | None = None,
        quality: str | None = None,
        background: str | None = None,
        output_format: str = "png",
        n: int = 1,
    ) -> ImageGenerationResponse:
        """Generate image(s) via OpenAI-compatible `POST /v1/images/generations`."""
        target_model = (model or self.config.default_image_model).strip()
        if not target_model:
            raise CLIProxyError("No image model specified.")

        count = max(1, min(int(n or 1), 4))
        fmt = (output_format or "png").strip().lower()
        if fmt == "jpg":
            fmt = "jpeg"

        payload: dict[str, Any] = {
            "model": target_model,
            "prompt": prompt,
            "n": count,
        }
        if size and size != "auto":
            payload["size"] = size
        if quality and quality != "auto":
            payload["quality"] = quality
        if background and background != "auto":
            payload["background"] = background
        if fmt in {"png", "jpeg", "webp"}:
            payload["output_format"] = fmt

        async with self._build_client() as client:
            async with client.stream(
                "POST",
                "/images/generations",
                headers=self._openai_headers(),
                json=payload,
            ) as resp:
                if not resp.is_success:
                    err_text = await self._read_capped_error(resp)
                    raise CLIProxyError(f"CLIProxy HTTP {resp.status_code}: {err_text}")
                raw_json = await self._read_capped_bytes(
                    resp,
                    MAX_IMAGE_JSON_RESPONSE_BYTES,
                    label="Image API response",
                )
            data = json.loads(raw_json)
            return await self._parse_image_response(client, data, fallback_model=target_model, default_format=fmt)

    async def edit_image(
        self,
        prompt: str,
        reference_images: list[tuple[str, bytes, str]],
        *,
        mask: tuple[str, bytes, str] | None = None,
        model: str | None = None,
        size: str | None = None,
        quality: str | None = None,
        background: str | None = None,
        output_format: str = "png",
        input_fidelity: str | None = None,
        n: int = 1,
    ) -> ImageGenerationResponse:
        """Edit or transform image(s) using reference images via `POST /v1/images/edits`.

        `reference_images` is a list of `(filename, image_bytes, mime_type)` tuples.
        """
        if not reference_images:
            raise CLIProxyError("At least one reference image is required for edit_image.")

        target_model = (model or self.config.default_image_model).strip()
        if not target_model:
            raise CLIProxyError("No image model specified.")

        count = max(1, min(int(n or 1), 4))
        fmt = (output_format or "png").strip().lower()
        if fmt == "jpg":
            fmt = "jpeg"

        form_data: dict[str, str] = {
            "model": target_model,
            "prompt": prompt,
            "n": str(count),
        }
        if size and size != "auto":
            form_data["size"] = size
        if quality and quality != "auto":
            form_data["quality"] = quality
        if background and background != "auto":
            form_data["background"] = background
        if fmt in {"png", "jpeg", "webp"}:
            form_data["output_format"] = fmt
        if input_fidelity and input_fidelity in {"low", "high"}:
            form_data["input_fidelity"] = input_fidelity

        def _build_files(field_name: str) -> list[tuple[str, tuple[str, bytes, str]]]:
            files_list: list[tuple[str, tuple[str, bytes, str]]] = [
                (field_name, (fname, raw, mime)) for fname, raw, mime in reference_images
            ]
            if mask is not None:
                files_list.append(("mask", mask))
            return files_list

        async with self._build_client() as client:
            field_attempts = ["image[]", "image"] if len(reference_images) == 1 else ["image[]"]
            raw_json: bytes | None = None
            for idx, field_name in enumerate(field_attempts):
                async with client.stream(
                    "POST",
                    "/images/edits",
                    headers=self._auth_only_headers(),
                    data=form_data,
                    files=_build_files(field_name),
                ) as resp:
                    if not resp.is_success:
                        if resp.status_code == 400 and idx + 1 < len(field_attempts):
                            continue
                        err_text = await self._read_capped_error(resp)
                        raise CLIProxyError(f"CLIProxy HTTP {resp.status_code}: {err_text}")
                    raw_json = await self._read_capped_bytes(
                        resp,
                        MAX_IMAGE_JSON_RESPONSE_BYTES,
                        label="Image edit API response",
                    )
                    break

            assert raw_json is not None
            data = json.loads(raw_json)
            return await self._parse_image_response(client, data, fallback_model=target_model, default_format=fmt)

    @staticmethod
    async def _read_capped_bytes(resp: httpx.Response, limit: int, *, label: str) -> bytes:
        chunks: list[bytes] = []
        total = 0
        async for chunk in resp.aiter_bytes():
            total += len(chunk)
            if total > limit:
                raise CLIProxyError(
                    f"{label} exceeds {limit // (1024 * 1024)} MiB size limit."
                )
            chunks.append(chunk)
        return b"".join(chunks)

    @staticmethod
    async def _read_capped_error(resp: httpx.Response, limit: int = MAX_ERROR_BODY_BYTES) -> str:
        chunks: list[bytes] = []
        total = 0
        truncated = False
        async for chunk in resp.aiter_bytes():
            if total + len(chunk) > limit:
                remaining = max(0, limit - total)
                if remaining:
                    chunks.append(chunk[:remaining])
                truncated = True
                break
            chunks.append(chunk)
            total += len(chunk)
        text = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if len(text) > 1000:
            text = text[:1000]
            truncated = True
        return f"{text}... (truncated)" if truncated else text

    def _validate_image_download_url(self, url: str) -> None:
        target_origin = _extract_origin(url)
        if target_origin is None:
            raise CLIProxyError(f"Refusing untrusted image download URL: {url!r}")

        allowed_origins: set[tuple[str, str, int]] = set()
        proxy_origin = _extract_origin(self.config.base_url)
        if proxy_origin is not None:
            allowed_origins.add(proxy_origin)

        extra_raw = os.environ.get("CLIPROXY_ALLOWED_IMAGE_HOSTS", "").strip()
        for entry in extra_raw.split(","):
            cleaned = entry.strip()
            if not cleaned:
                continue
            if "://" in cleaned:
                origin = _extract_origin(cleaned)
                if origin is not None:
                    allowed_origins.add(origin)
            else:
                origin = _extract_origin(f"https://{cleaned}")
                if origin is not None:
                    allowed_origins.add(origin)

        if target_origin not in allowed_origins:
            scheme, host, port = target_origin
            raise CLIProxyError(
                f"Refusing to download image from untrusted origin {scheme}://{host}:{port}. "
                "Add the trusted origin to CLIPROXY_ALLOWED_IMAGE_HOSTS if you trust it."
            )

    async def _download_trusted_image(
        self,
        client: httpx.AsyncClient,
        url: str,
    ) -> tuple[bytes, str]:
        self._validate_image_download_url(url)
        async with client.stream("GET", url, follow_redirects=False) as dl:
            if 300 <= dl.status_code < 400:
                raise CLIProxyError(
                    f"Refusing redirect ({dl.status_code}) while downloading upstream image URL."
                )
            if not dl.is_success:
                body = await self._read_capped_error(dl, limit=MAX_ERROR_BODY_BYTES)
                raise CLIProxyError(f"Image download HTTP {dl.status_code}: {body}")

            raw_bytes = await self._read_capped_bytes(
                dl,
                MAX_SINGLE_IMAGE_BYTES,
                label="Downloaded image",
            )

        detected = detect_image_mime(raw_bytes)
        if detected is None:
            raise CLIProxyError("Downloaded upstream URL did not return a valid PNG, JPEG, or WebP image.")
        return raw_bytes, detected

    async def _parse_image_response(
        self,
        client: httpx.AsyncClient,
        data: dict[str, Any],
        *,
        fallback_model: str,
        default_format: str,
    ) -> ImageGenerationResponse:
        raw_items = data.get("data")
        if not isinstance(raw_items, list) or not raw_items:
            raise CLIProxyError(f"Unexpected image API response (no data): {data!r}")

        resolved_format = str(data.get("output_format") or default_format or "png").lower()
        if resolved_format == "jpg":
            resolved_format = "jpeg"
        max_b64_len = int(MAX_SINGLE_IMAGE_BYTES * 4 / 3) + 128

        images: list[GeneratedImage] = []
        total_image_bytes = 0
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            b64 = item.get("b64_json")
            url = item.get("url")
            if isinstance(b64, str) and b64.strip():
                if len(b64) > max_b64_len:
                    raise CLIProxyError(
                        f"Generated image base64 exceeds {MAX_SINGLE_IMAGE_BYTES // (1024 * 1024)} MiB limit."
                    )
                raw_bytes = base64.b64decode(b64)
                if len(raw_bytes) > MAX_SINGLE_IMAGE_BYTES:
                    raise CLIProxyError(
                        f"Generated image exceeds {MAX_SINGLE_IMAGE_BYTES // (1024 * 1024)} MiB limit."
                    )
                detected = detect_image_mime(raw_bytes)
                if detected is None:
                    raise CLIProxyError("Image API returned non-image b64_json payload.")
                mime = detected
            elif isinstance(url, str) and url.strip():
                raw_bytes, mime = await self._download_trusted_image(client, url.strip())
            else:
                continue

            total_image_bytes += len(raw_bytes)
            if total_image_bytes > MAX_TOTAL_IMAGE_BYTES:
                raise CLIProxyError(
                    f"Total generated image batch exceeds {MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MiB limit."
                )

            images.append(
                GeneratedImage(
                    data=raw_bytes,
                    mime_type=mime,
                    revised_prompt=item.get("revised_prompt") if isinstance(item.get("revised_prompt"), str) else None,
                    generation_id=item.get("generation_id") if isinstance(item.get("generation_id"), str) else None,
                )
            )

        if not images:
            raise CLIProxyError("Image API returned no usable image payloads (missing b64_json/url).")

        return ImageGenerationResponse(
            model=str(data.get("model") or fallback_model),
            images=images,
            output_format=resolved_format,
            size=str(data.get("size")) if data.get("size") else None,
            quality=str(data.get("quality")) if data.get("quality") else None,
            background=str(data.get("background")) if data.get("background") else None,
            usage=data.get("usage") if isinstance(data.get("usage"), dict) else None,
        )

    @staticmethod
    def _raise_for_status(resp: httpx.Response) -> None:
        if resp.is_success:
            return
        body = resp.text.strip()
        if len(body) > 1000:
            body = body[:1000] + "... (truncated)"
        raise CLIProxyError(f"CLIProxy HTTP {resp.status_code}: {body}")
