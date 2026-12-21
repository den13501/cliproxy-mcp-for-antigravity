"""MCP server entrypoint exposing CLIProxy models as tools and an MCP App UI."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from cliproxy_mcp.client import CLIProxyClient, CLIProxyConfig, CLIProxyError, ModelResponse

APP_URI = "ui://cliproxy/app.html"
DEFAULT_APP_HTML_PATH = Path(__file__).parent / "ui" / "app.html"

INLINE_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_URI},
}

PLAYGROUND_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "CLIProxy", "hideFloatingComposer": True},
            {"type": "global", "title": "CLIProxy"},
        ]
    },
}

APP_ONLY_META: dict[str, Any] = {
    "ui": {"visibility": ["app"]},
}

mcp = MCPServer("cliproxy")


def _get_client() -> CLIProxyClient:
    return CLIProxyClient(CLIProxyConfig.from_env())


def _format_response(resp: ModelResponse, *, include_reasoning: bool = False) -> str:
    sections: list[str] = [f"[Model: {resp.model} | Protocol: {resp.protocol}]"]
    if include_reasoning and resp.reasoning:
        sections.append(f"<reasoning>\n{resp.reasoning}\n</reasoning>")
    sections.append(resp.content or "(empty response)")
    return "\n\n".join(sections)


async def _run_models_structured(
    prompt: str,
    models: list[str],
    *,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    protocol: str = "auto",
) -> list[dict[str, Any]]:
    client = _get_client()

    async def _query_one(model_id: str) -> dict[str, Any]:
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
            elapsed = round(time.perf_counter() - start, 2)
            return {
                "model": resp.model,
                "protocol": resp.protocol,
                "elapsed": elapsed,
                "content": resp.content or "(empty response)",
                "reasoning": resp.reasoning,
                "error": None,
            }
        except Exception as exc:
            elapsed = round(time.perf_counter() - start, 2)
            return {
                "model": model_id,
                "protocol": protocol,
                "elapsed": elapsed,
                "content": "",
                "reasoning": None,
                "error": str(exc),
            }

    return list(await asyncio.gather(*(_query_one(m) for m in models)))


def _format_comparison_markdown(results: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for item in results:
        elapsed = item.get("elapsed", 0.0)
        if item.get("error"):
            blocks.append(f"## {item['model']} (ERROR after {elapsed:.1f}s)\n\n{item['error']}")
        else:
            blocks.append(f"## {item['model']} ({elapsed:.1f}s)\n\n{item['content']}")
    return "\n\n---\n\n".join(blocks)


async def _load_playground_state(prompt: str = "") -> dict[str, Any]:
    try:
        config = CLIProxyConfig.from_env()
        client = CLIProxyClient(config)
        models = await client.list_models()
        return {
            "mode": "playground",
            "models": models,
            "default_model": config.default_model,
            "default_protocol": config.default_protocol,
            "prompt": prompt,
            "error": None,
        }
    except Exception as exc:
        return {
            "mode": "playground",
            "models": [],
            "default_model": os.environ.get("CLIPROXY_DEFAULT_MODEL", "").strip(),
            "default_protocol": os.environ.get("CLIPROXY_PROTOCOL", "openai").strip(),
            "prompt": prompt,
            "error": str(exc),
        }


@mcp.resource(
    APP_URI,
    name="CLIProxy Playground",
    description="Interactive MCP App UI for browsing and querying CLIProxy models.",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def playground_app_html() -> str:
    """Return the self-contained HTML document for the CLIProxy MCP App."""
    override = os.environ.get("CLIPROXY_APP_HTML", "").strip()
    html_path = Path(override) if override else DEFAULT_APP_HTML_PATH
    if not html_path.is_file():
        raise CLIProxyError(
            f"MCP App UI bundle not found at {html_path}. Run `npm run build` in the ui/ directory."
        )
    return html_path.read_text(encoding="utf-8")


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


@mcp.tool(title="Compare CLIProxy Models", meta=INLINE_META)
async def compare_models(
    prompt: str,
    models: list[str],
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] | None = None,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
) -> CallToolResult:
    """Ask multiple CLIProxy models the same prompt concurrently and compare their answers.

    Args:
        prompt: The prompt to send to every model.
        models: List of model IDs to query in parallel (e.g. ["gpt-6.3-astra", "claude-opus-5-5"]).
        system_prompt: Optional shared system instruction.
        temperature: Optional sampling temperature.
        max_tokens: Optional maximum output tokens.
        reasoning_effort: Optional reasoning effort for OpenAI-compatible reasoning models.
        protocol: API protocol to use ("auto", "openai", or "anthropic").
    """
    if not models:
        raise CLIProxyError("models list cannot be empty.")

    results = await _run_models_structured(
        prompt,
        models,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        protocol=protocol,
    )
    return CallToolResult(
        content=[TextContent(type="text", text=_format_comparison_markdown(results))],
        structured_content={
            "mode": "compare",
            "prompt": prompt,
            "results": results,
        },
    )


@mcp.tool(title="CLIProxy", meta=PLAYGROUND_META)
async def open_playground(prompt: str | None = None) -> CallToolResult:
    """Open the interactive CLIProxy Playground UI in Antigravity's side pane or sidebar.

    Args:
        prompt: Optional initial prompt to pre-fill in the Playground composer.
    """
    state = await _load_playground_state(prompt=prompt or "")
    count = len(state["models"])
    summary = (
        f"Opened CLIProxy Playground ({count} models available)."
        if not state["error"]
        else f"Opened CLIProxy Playground (warning: {state['error']})."
    )
    return CallToolResult(
        content=[TextContent(type="text", text=summary)],
        structured_content=state,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_get_state() -> CallToolResult:
    """App-only tool: reload available models and defaults for the Playground UI."""
    state = await _load_playground_state()
    return CallToolResult(
        content=[TextContent(type="text", text=f"Loaded {len(state['models'])} models.")],
        structured_content=state,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_run_models(
    prompt: str,
    models: list[str],
    system_prompt: str | None = None,
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] | None = None,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
    include_reasoning: bool = False,
) -> CallToolResult:
    """App-only tool: query one or more CLIProxy models from the Playground UI."""
    if not models:
        raise CLIProxyError("models list cannot be empty.")

    results = await _run_models_structured(
        prompt,
        models,
        system_prompt=system_prompt,
        reasoning_effort=reasoning_effort,
        protocol=protocol,
    )
    if not include_reasoning:
        for item in results:
            item["reasoning"] = None

    return CallToolResult(
        content=[TextContent(type="text", text=_format_comparison_markdown(results))],
        structured_content={
            "mode": "playground",
            "prompt": prompt,
            "results": results,
        },
    )


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
