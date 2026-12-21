"""MCP server entrypoint exposing CLIProxy models as tools and a side-pane MCP App UI."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from cliproxy_mcp.client import (
    CLIProxyClient,
    CLIProxyConfig,
    CLIProxyError,
    ModelInfo,
    ModelResponse,
)
from cliproxy_mcp.preferences import Preferences, PreferencesStore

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
        ]
    },
}

APP_ONLY_META: dict[str, Any] = {
    "ui": {"visibility": ["app"]},
}

ReasoningEffort = Literal["off", "low", "medium", "high", "xhigh"]

mcp = MCPServer("cliproxy")


def _get_client() -> CLIProxyClient:
    return CLIProxyClient(CLIProxyConfig.from_env())


def _get_prefs_store() -> PreferencesStore:
    return PreferencesStore()


def _format_token_count(val: int | None) -> str | None:
    if not val:
        return None
    if val >= 1_000_000 and val % 1_000_000 == 0:
        return f"{val // 1_000_000}M"
    if val >= 1000 and val % 1000 == 0:
        return f"{val // 1000}k"
    if val >= 1024 and val % 1024 == 0:
        return f"{val // 1024}K"
    return str(val)


def _format_model_line(info: ModelInfo) -> str:
    meta_parts: list[str] = []
    ctx = _format_token_count(info.context_window)
    out = _format_token_count(info.max_output_tokens)
    if ctx:
        meta_parts.append(f"ctx: {ctx}")
    if out:
        meta_parts.append(f"max_out: {out}")
    if meta_parts:
        return f"{info.id} ({', '.join(meta_parts)})"
    return info.id


def _resolve_call_options(
    model: str | None,
    config: CLIProxyConfig,
    prefs: Preferences,
    *,
    protocol: str = "auto",
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
) -> tuple[str, str, str | None, int | None]:
    target_model = (model or config.default_model).strip()
    if not target_model:
        raise CLIProxyError(
            "No model specified and CLIPROXY_DEFAULT_MODEL is not set. "
            "Call list_models first or pass a model ID."
        )

    saved = prefs.get_model_setting(target_model, fallback_protocol=config.default_protocol)
    resolved_protocol = saved["protocol"] if protocol == "auto" else protocol
    resolved_effort = saved["reasoning_effort"] if reasoning_effort is None else reasoning_effort
    resolved_max_tokens = saved["max_tokens"] if max_tokens is None else max_tokens
    return target_model, resolved_protocol, resolved_effort, resolved_max_tokens


def _format_response(resp: ModelResponse, *, include_reasoning: bool = False) -> str:
    header_parts = [f"Model: {resp.model}", f"Protocol: {resp.protocol}"]
    if resp.usage:
        in_tok = resp.usage.get("input_tokens")
        out_tok = resp.usage.get("output_tokens")
        if in_tok is not None and out_tok is not None:
            header_parts.append(f"Usage: {in_tok} in / {out_tok} out")
    sections: list[str] = [f"[{' | '.join(header_parts)}]"]
    if include_reasoning and resp.reasoning:
        sections.append(f"<reasoning>\n{resp.reasoning}\n</reasoning>")
    sections.append(resp.content or "(empty response)")
    return "\n\n".join(sections)


async def _run_targets_structured(
    prompt: str,
    targets: list[dict[str, Any]],
    *,
    system_prompt: str | None = None,
    temperature: float | None = None,
) -> list[dict[str, Any]]:
    config = CLIProxyConfig.from_env()
    client = CLIProxyClient(config)
    prefs = _get_prefs_store().load()

    async def _query_one(target: dict[str, Any]) -> dict[str, Any]:
        raw_model = str(target.get("model", "")).strip()
        raw_protocol = str(target.get("protocol") or "auto").strip().lower()
        raw_effort = target.get("reasoning_effort")
        raw_max_tokens = target.get("max_tokens")

        start = time.perf_counter()
        try:
            model_id, protocol, effort, max_tokens = _resolve_call_options(
                raw_model,
                config,
                prefs,
                protocol=raw_protocol,
                reasoning_effort=raw_effort,
                max_tokens=raw_max_tokens if isinstance(raw_max_tokens, int) else None,
            )
            resp = await client.chat(
                [{"role": "user", "content": prompt}],
                model=model_id,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=effort,
                protocol=protocol,
            )
            elapsed = round(time.perf_counter() - start, 2)
            return {
                "model": resp.model,
                "protocol": resp.protocol,
                "reasoning_effort": effort or "off",
                "elapsed": elapsed,
                "content": resp.content or "(empty response)",
                "reasoning": resp.reasoning,
                "usage": resp.usage,
                "error": None,
            }
        except Exception as exc:
            elapsed = round(time.perf_counter() - start, 2)
            return {
                "model": raw_model or "(unknown)",
                "protocol": raw_protocol,
                "reasoning_effort": raw_effort or "off",
                "elapsed": elapsed,
                "content": "",
                "reasoning": None,
                "usage": None,
                "error": str(exc),
            }

    return list(await asyncio.gather(*(_query_one(t) for t in targets)))


def _format_comparison_markdown(results: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for item in results:
        elapsed = item.get("elapsed", 0.0)
        proto = item.get("protocol", "")
        meta = f"{proto}, {elapsed:.1f}s" if proto else f"{elapsed:.1f}s"
        if item.get("error"):
            blocks.append(f"## {item['model']} (ERROR · {meta})\n\n{item['error']}")
        else:
            blocks.append(f"## {item['model']} ({meta})\n\n{item['content']}")
    return "\n\n---\n\n".join(blocks)


async def _load_playground_state(prompt: str = "") -> dict[str, Any]:
    prefs = _get_prefs_store().load()
    try:
        config = CLIProxyConfig.from_env()
        client = CLIProxyClient(config)
        model_infos = await client.list_model_details()
        return {
            "mode": "playground",
            "models": [m.to_dict() for m in model_infos],
            "default_model": config.default_model,
            "default_protocol": config.default_protocol,
            "preferences": prefs.to_dict(),
            "prompt": prompt,
            "error": None,
        }
    except Exception as exc:
        return {
            "mode": "playground",
            "models": [],
            "default_model": os.environ.get("CLIPROXY_DEFAULT_MODEL", "").strip(),
            "default_protocol": os.environ.get("CLIPROXY_PROTOCOL", "openai").strip(),
            "preferences": prefs.to_dict(),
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
    """List available model IDs (and any reported context/output token limits) from your CLIProxy.

    Args:
        filter: Optional case-insensitive substring to filter model IDs (e.g. "gpt", "astra", "claude").
    """
    client = _get_client()
    infos = await client.list_model_details(filter_text=filter)
    if not infos:
        suffix = f" matching {filter!r}" if filter else ""
        return f"No models found{suffix}."
    return "\n".join(_format_model_line(info) for info in infos)


@mcp.tool()
async def ask_model(
    prompt: str,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
    include_reasoning: bool = False,
) -> str:
    """Ask a single prompt to a model hosted on your CLIProxy.

    Uses per-model protocol and reasoning defaults saved in CLIProxy preferences when omitted.

    Args:
        prompt: The user prompt to send to the model.
        model: Target model ID (e.g. "gpt-6.3-astra"). Uses CLIPROXY_DEFAULT_MODEL if omitted.
        system_prompt: Optional system instruction for the model.
        temperature: Optional sampling temperature.
        max_tokens: Optional maximum output tokens.
        reasoning_effort: Optional reasoning effort ("off", "low", "medium", "high", "xhigh").
        protocol: API protocol to use ("auto", "openai", or "anthropic").
        include_reasoning: Whether to include reasoning/thinking output when returned by the model.
    """
    config = CLIProxyConfig.from_env()
    prefs = _get_prefs_store().load()
    target_model, resolved_protocol, resolved_effort, resolved_max_tokens = _resolve_call_options(
        model,
        config,
        prefs,
        protocol=protocol,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
    )
    client = CLIProxyClient(config)
    resp = await client.chat(
        [{"role": "user", "content": prompt}],
        model=target_model,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=resolved_max_tokens,
        reasoning_effort=resolved_effort,
        protocol=resolved_protocol,
    )
    return _format_response(resp, include_reasoning=include_reasoning)


@mcp.tool()
async def chat_with_model(
    messages: list[dict[str, str]],
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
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
        reasoning_effort: Optional reasoning effort ("off", "low", "medium", "high", "xhigh").
        protocol: API protocol to use ("auto", "openai", or "anthropic").
        include_reasoning: Whether to include reasoning/thinking output when returned.
    """
    config = CLIProxyConfig.from_env()
    prefs = _get_prefs_store().load()
    target_model, resolved_protocol, resolved_effort, resolved_max_tokens = _resolve_call_options(
        model,
        config,
        prefs,
        protocol=protocol,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
    )
    client = CLIProxyClient(config)
    resp = await client.chat(
        messages,
        model=target_model,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=resolved_max_tokens,
        reasoning_effort=resolved_effort,
        protocol=resolved_protocol,
    )
    return _format_response(resp, include_reasoning=include_reasoning)


@mcp.tool(title="Compare CLIProxy Models", meta=INLINE_META)
async def compare_models(
    prompt: str,
    models: list[str],
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
) -> CallToolResult:
    """Ask multiple CLIProxy models the same prompt concurrently and compare their answers.

    Args:
        prompt: The prompt to send to every model.
        models: List of model IDs to query in parallel (e.g. ["gpt-6.3-astra", "claude-opus-5-5"]).
        system_prompt: Optional shared system instruction.
        temperature: Optional sampling temperature.
        max_tokens: Optional maximum output tokens.
        reasoning_effort: Optional reasoning effort override for all models.
        protocol: API protocol override ("auto" uses each model's saved/inferred protocol).
    """
    if not models:
        raise CLIProxyError("models list cannot be empty.")

    targets = [
        {
            "model": m,
            "protocol": protocol,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
        }
        for m in models
    ]
    results = await _run_targets_structured(
        prompt,
        targets,
        system_prompt=system_prompt,
        temperature=temperature,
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
    """Open the interactive CLIProxy Playground UI in Antigravity's side pane.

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
    """App-only tool: reload available models, metadata, and saved preferences."""
    state = await _load_playground_state()
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(state, ensure_ascii=False))],
        structured_content=state,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_save_preferences(
    pinned_models: list[str],
    model_settings: dict[str, dict[str, Any]],
) -> CallToolResult:
    """App-only tool: persist pinned models and per-model protocol/thinking preferences."""
    store = _get_prefs_store()
    saved = store.save(
        Preferences(
            pinned_models=pinned_models,
            model_settings=model_settings,
        )
    )
    payload = {"preferences": saved.to_dict()}
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_run_models(
    prompt: str,
    targets: list[dict[str, Any]],
    system_prompt: str | None = None,
    include_reasoning: bool = False,
) -> CallToolResult:
    """App-only tool: query one or more CLIProxy models with per-model protocol & effort."""
    if not targets:
        raise CLIProxyError("targets list cannot be empty.")

    results = await _run_targets_structured(
        prompt,
        targets,
        system_prompt=system_prompt,
    )
    if not include_reasoning:
        for item in results:
            item["reasoning"] = None

    payload = {
        "mode": "playground",
        "prompt": prompt,
        "results": results,
    }
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
