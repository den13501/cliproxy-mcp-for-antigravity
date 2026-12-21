"""MCP server entrypoint exposing CLIProxy models as tools."""

from __future__ import annotations

import asyncio
import time
from typing import Literal

from mcp.server.mcpserver import MCPServer

from cliproxy_mcp.client import CLIProxyClient, CLIProxyConfig, CLIProxyError, ModelResponse

mcp = MCPServer("cliproxy")


def _get_client() -> CLIProxyClient:
    return CLIProxyClient(CLIProxyConfig.from_env())


def _format_response(resp: ModelResponse, *, include_reasoning: bool = False) -> str:
    sections: list[str] = [f"[Model: {resp.model} | Protocol: {resp.protocol}]"]
    if include_reasoning and resp.reasoning:
        sections.append(f"<reasoning>\n{resp.reasoning}\n</reasoning>")
    sections.append(resp.content or "(empty response)")
    return "\n\n".join(sections)


@mcp.tool()
async def list_models(filter: str | None = None) -> str:
    """List available model IDs from your CLIProxy server.

    Args:
        filter: Optional case-insensitive substring to filter model IDs (e.g. "gpt", "astra", "claude").
    """
    client = _get_client()
    models = await client.list_models(filter_text=filter)
    if not models:
        suffix = f" matching {filter!r}" if filter else ""
        return f"No models found{suffix}."
    return "\n".join(models)


@mcp.tool()
async def ask_model(
    prompt: str,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] | None = None,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
    include_reasoning: bool = False,
) -> str:
    """Ask a single prompt to a model hosted on your CLIProxy.

    Args:
        prompt: The user prompt to send to the model.
        model: Target model ID (e.g. "gpt-6.3-astra"). Uses CLIPROXY_DEFAULT_MODEL if omitted.
        system_prompt: Optional system instruction for the model.
        temperature: Optional sampling temperature.
        max_tokens: Optional maximum output tokens.
        reasoning_effort: Optional reasoning effort ("low", "medium", "high", "xhigh") for OpenAI-compatible reasoning models.
        protocol: API protocol to use ("auto", "openai", or "anthropic").
        include_reasoning: Whether to include reasoning/thinking output when returned by the model.
    """
    client = _get_client()
    resp = await client.chat(
        [{"role": "user", "content": prompt}],
        model=model,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        protocol=protocol,
    )
    return _format_response(resp, include_reasoning=include_reasoning)


@mcp.tool()
async def chat_with_model(
    messages: list[dict[str, str]],
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] | None = None,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
    include_reasoning: bool = False,
) -> str:
    """Send a multi-turn conversation to a model on your CLIProxy.

    Args:
        messages: List of message dicts, each with "role" ("user" or "assistant") and "content".
        model: Target model ID. Uses CLIPROXY_DEFAULT_MODEL if omitted.
        system_prompt: Optional system instruction.
        temperature: Optional sampling temperature.
        max_tokens: Optional maximum output tokens.
        reasoning_effort: Optional reasoning effort ("low", "medium", "high", "xhigh").
        protocol: API protocol to use ("auto", "openai", or "anthropic").
        include_reasoning: Whether to include reasoning/thinking output when returned.
    """
    client = _get_client()
    resp = await client.chat(
        messages,
        model=model,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        protocol=protocol,
    )
    return _format_response(resp, include_reasoning=include_reasoning)


@mcp.tool()
async def compare_models(
    prompt: str,
    models: list[str],
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] | None = None,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
) -> str:
    """Ask multiple CLIProxy models the same prompt concurrently and compare their answers.

    Args:
        prompt: The prompt to send to every model.
        models: List of model IDs to query in parallel (e.g. ["gpt-6.3-astra", "claude-opus-4-6"]).
        system_prompt: Optional shared system instruction.
        temperature: Optional sampling temperature.
        max_tokens: Optional maximum output tokens.
        reasoning_effort: Optional reasoning effort for OpenAI-compatible reasoning models.
        protocol: API protocol to use ("auto", "openai", or "anthropic").
    """
    if not models:
        raise CLIProxyError("models list cannot be empty.")

    client = _get_client()

    async def _query_one(model_id: str) -> str:
        start = time.perf_counter()
        try:
            resp = await client.chat(
                [{"role": "user", "content": prompt}],
                model=model_id,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                protocol=protocol,
            )
            elapsed = time.perf_counter() - start
            return f"## {resp.model} ({elapsed:.1f}s)\n\n{resp.content or '(empty response)'}"
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return f"## {model_id} (ERROR after {elapsed:.1f}s)\n\n{exc}"

    results = await asyncio.gather(*(_query_one(m) for m in models))
    return "\n\n---\n\n".join(results)


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
