"""MCP server entrypoint exposing CLIProxy models as tools and a side-pane MCP App UI."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from cliproxy_mcp.client import (
    AgenticResponse,
    CLIProxyClient,
    CLIProxyConfig,
    CLIProxyError,
    ImageGenerationResponse,
    ModelInfo,
    ModelResponse,
)
from cliproxy_mcp.connection import (
    ConnectionResolver,
    ResolvedEndpoint,
    probe_endpoint,
    redact_url_userinfo,
)
from cliproxy_mcp.images import (
    MAX_REFERENCE_IMAGES,
    MAX_TOTAL_IMAGE_BYTES,
    ImageRegistry,
    decode_data_url_image,
    load_reference_files,
)
from cliproxy_mcp.jobs import ReviewJob, ReviewJobManager
from cliproxy_mcp.preferences import (
    ConnectionPreferences,
    Preferences,
    PreferencesStore,
)
from cliproxy_mcp.workspace import READONLY_TOOL_SPECS, WorkspaceSandbox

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
ExploreEffort = Literal["auto", "off", "low", "medium", "high", "xhigh"]
ImageSize = Literal["auto", "1024x1024", "1536x1024", "1024x1536"]
ImageQuality = Literal["auto", "low", "medium", "high"]
ImageBackground = Literal["auto", "transparent", "opaque"]
ImageFormat = Literal["png", "jpeg", "webp"]

MAX_COMPARE_TARGETS = 8
MAX_CONCURRENT_MODEL_CALLS = 4

mcp = MCPServer("cliproxy")
_review_jobs = ReviewJobManager()
_image_registry = ImageRegistry()
_connection_resolver = ConnectionResolver()
_model_call_semaphore: asyncio.Semaphore | None = None
_T = TypeVar("_T")


def _get_model_semaphore() -> asyncio.Semaphore:
    global _model_call_semaphore
    if _model_call_semaphore is None:
        _model_call_semaphore = asyncio.Semaphore(MAX_CONCURRENT_MODEL_CALLS)
    return _model_call_semaphore


def _save_and_register_images(
    resp: ImageGenerationResponse,
    *,
    prompt: str,
    output_path: str | None = None,
    overwrite: bool = False,
    elapsed: float = 0.0,
) -> list[dict[str, Any]]:
    return _image_registry.save_and_register(
        resp,
        prompt=prompt,
        output_path=output_path,
        overwrite=overwrite,
        elapsed=elapsed,
    )


def _format_image_summary(
    saved_items: list[dict[str, Any]],
    *,
    action: str,
    model: str,
    elapsed: float,
) -> str:
    lines = [
        f"[{action} | Model: {model} | Count: {len(saved_items)} | Elapsed: {elapsed:.1f}s]",
        "",
    ]
    for idx, item in enumerate(saved_items, start=1):
        size_kb = item["bytes"] / 1024
        meta_bits = [f"{size_kb:.1f} KiB"]
        if item.get("size"):
            meta_bits.append(str(item["size"]))
        if item.get("quality"):
            meta_bits.append(f"quality={item['quality']}")
        lines.append(f"{idx}. Saved to: `{item['path']}` ({', '.join(meta_bits)})")
        if item.get("revised_prompt"):
            lines.append(f"   Revised prompt: {item['revised_prompt']}")
    return "\n".join(lines)


def _get_prefs_store() -> PreferencesStore:
    return PreferencesStore()


async def _resolve_runtime_context(
    *,
    force_probe: bool = False,
) -> tuple[CLIProxyConfig, CLIProxyConfig, Preferences, ResolvedEndpoint]:
    env_config = CLIProxyConfig.from_env()
    prefs = await asyncio.to_thread(_get_prefs_store().load)
    active_config, resolved = await _connection_resolver.resolve(
        env_config,
        prefs.connection,
        force_probe=force_probe,
    )
    return active_config, env_config, prefs, resolved


async def _run_with_auto_fallback(
    active_config: CLIProxyConfig,
    env_config: CLIProxyConfig,
    prefs: Preferences,
    resolved: ResolvedEndpoint,
    call: Callable[[CLIProxyClient], Awaitable[_T]],
) -> tuple[_T, ResolvedEndpoint]:
    client = CLIProxyClient(active_config)
    try:
        return await call(client), resolved
    except (httpx.ConnectError, httpx.ConnectTimeout):
        if resolved.source != "auto_lan":
            raise
        fallback_config, fallback_resolved = _connection_resolver.mark_auto_lan_failed(
            env_config,
            prefs.connection,
            reason="內網連線失敗，已自動切換外網",
        )
        fallback_client = CLIProxyClient(fallback_config)
        return await call(fallback_client), fallback_resolved


def _build_connection_payload(
    env_base_url: str,
    conn_prefs: ConnectionPreferences,
    resolved: ResolvedEndpoint | None,
) -> dict[str, Any]:
    return {
        "env_base_url": redact_url_userinfo(env_base_url),
        "mode": conn_prefs.mode,
        "active_endpoint_id": conn_prefs.active_endpoint_id,
        "auto_lan_endpoint_id": conn_prefs.auto_lan_endpoint_id,
        "endpoints": [ep.to_dict() for ep in conn_prefs.endpoints],
        "resolved": resolved.to_dict() if resolved is not None else None,
    }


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
    if len(targets) > MAX_COMPARE_TARGETS:
        raise CLIProxyError(
            f"Too many models requested ({len(targets)}); maximum per call is {MAX_COMPARE_TARGETS}."
        )
    config, env_config, prefs, resolved = await _resolve_runtime_context()
    sem = _get_model_semaphore()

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
                max_tokens=(
                    raw_max_tokens
                    if isinstance(raw_max_tokens, int) and not isinstance(raw_max_tokens, bool)
                    else None
                ),
            )
            async with sem:
                resp, _ = await _run_with_auto_fallback(
                    config,
                    env_config,
                    prefs,
                    resolved,
                    lambda c: c.chat(
                        [{"role": "user", "content": prompt}],
                        model=model_id,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        reasoning_effort=effort,
                        protocol=protocol,
                    ),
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


async def _load_playground_state(
    prompt: str = "",
    *,
    force_probe: bool = False,
) -> dict[str, Any]:
    try:
        prefs = await asyncio.to_thread(_get_prefs_store().load)
    except Exception:
        prefs = Preferences()
    jobs = [j.to_list_item_dict() for j in _review_jobs.list_jobs()]
    recent_images = _image_registry.recent()
    env_base_url = os.environ.get("CLIPROXY_BASE_URL", "").strip()
    resolved: ResolvedEndpoint | None = None
    try:
        env_config = CLIProxyConfig.from_env()
        env_base_url = env_config.base_url
        active_config, resolved = await _connection_resolver.resolve(
            env_config,
            prefs.connection,
            force_probe=force_probe,
        )
        model_infos, resolved = await _run_with_auto_fallback(
            active_config,
            env_config,
            prefs,
            resolved,
            lambda c: c.list_model_details(),
        )
        return {
            "mode": "playground",
            "models": [m.to_dict() for m in model_infos],
            "default_model": active_config.default_model,
            "default_image_model": active_config.default_image_model,
            "default_protocol": active_config.default_protocol,
            "preferences": prefs.to_dict(),
            "connection": _build_connection_payload(env_base_url, prefs.connection, resolved),
            "jobs": jobs,
            "jobs_revision": _review_jobs.revision,
            "recent_images": recent_images,
            "prompt": prompt,
            "error": None,
        }
    except Exception as exc:
        return {
            "mode": "playground",
            "models": [],
            "default_model": os.environ.get("CLIPROXY_DEFAULT_MODEL", "").strip(),
            "default_image_model": os.environ.get("CLIPROXY_DEFAULT_IMAGE_MODEL", "gpt-image-2.6").strip(),
            "default_protocol": os.environ.get("CLIPROXY_PROTOCOL", "openai").strip(),
            "preferences": prefs.to_dict(),
            "connection": _build_connection_payload(env_base_url, prefs.connection, resolved),
            "jobs": jobs,
            "jobs_revision": _review_jobs.revision,
            "recent_images": recent_images,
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
    active_config, env_config, prefs, resolved = await _resolve_runtime_context()
    infos, _ = await _run_with_auto_fallback(
        active_config,
        env_config,
        prefs,
        resolved,
        lambda c: c.list_model_details(filter_text=filter),
    )
    if not infos:
        suffix = f" matching {filter!r}" if filter else ""
        return f"No models found{suffix}."
    return "\n".join(_format_model_line(info) for info in infos)


REVIEW_SYSTEM_PROMPT = """You are a rigorous senior software engineer performing a code review.
You have read-only tools (`list_files`, `read_file`, `search_code`, `git_diff`) to inspect the repository directly.

Rules for a high-quality review:
1. NEVER guess about code you have not seen. If a diff calls a helper, references a type, or touches shared state, use `search_code` or `read_file` to verify callers, definitions, and tests before making claims.
2. Prioritize real defects: correctness bugs, edge cases, security/injection issues, concurrency/race conditions, resource leaks, broken contracts, and missing test coverage.
3. Group findings by severity: **Critical**, **High**, **Medium**, **Low / Nit**.
4. For every finding, cite exact `path:line`, explain the concrete failure mode, and suggest a specific fix.
5. If no real issues are found after verifying the surrounding code, say so clearly and briefly note what you verified.
6. Respond in the same language as the user's focus/request (default Traditional Chinese if unspecified)."""


def _resolve_explore_effort(final_effort: str | None, explore_effort: str) -> str | None:
    cleaned = (explore_effort or "auto").strip().lower()
    if cleaned == "auto":
        if final_effort in {"high", "xhigh"}:
            return "low"
        return final_effort
    return cleaned


def _build_review_prompt(
    sandbox: WorkspaceSandbox,
    *,
    focus: str | None = None,
    file_paths: list[str] | None = None,
    include_git_diff: bool = True,
    staged_only: bool = False,
    git_ref: str | None = None,
) -> str:
    prompt_sections: list[str] = [
        f"Please review the codebase at `{sandbox.root.name}`.",
    ]
    if focus and focus.strip():
        prompt_sections.append(f"## Review Focus\n{focus.strip()}")

    if include_git_diff:
        status = sandbox.git_status()
        diff = sandbox.git_diff(staged=staged_only, ref=git_ref, paths=file_paths)
        prompt_sections.append(f"## Git Status\n```\n{status}\n```")
        prompt_sections.append(f"## Git Diff\n```diff\n{diff}\n```")

    if file_paths:
        prompt_sections.append("## Requested Files")
        for rel in file_paths:
            prompt_sections.append(f"### {rel}\n```\n{sandbox.read_file(rel)}\n```")

    if not include_git_diff and not file_paths:
        prompt_sections.append(
            "## Top-level Files\n```\n" + sandbox.list_files(max_results=100) + "\n```"
        )

    prompt_sections.append(
        "Use your read-only tools (`read_file`, `search_code`, `list_files`, `git_diff`) "
        "to inspect any surrounding context, callers, or tests you need before writing the final review."
    )
    return "\n\n".join(prompt_sections)


def _format_agentic_response(
    resp: AgenticResponse,
    *,
    include_reasoning: bool = False,
) -> str:
    header_parts = [
        f"Model: {resp.model}",
        f"Protocol: {resp.protocol}",
        f"Steps: {resp.steps}",
    ]
    exp = resp.explore_effort or "off"
    fin = resp.final_effort or "off"
    if exp != fin:
        header_parts.append(f"Effort: {exp} -> {fin}")
    elif fin != "off":
        header_parts.append(f"Effort: {fin}")
    if resp.stopped_by_time_budget:
        header_parts.append("Wrapped early for time budget")
    if resp.usage:
        in_tok = resp.usage.get("input_tokens")
        out_tok = resp.usage.get("output_tokens")
        if in_tok is not None and out_tok is not None:
            header_parts.append(f"Usage: {in_tok} in / {out_tok} out")
    sections: list[str] = [f"[{' | '.join(header_parts)}]"]
    if resp.tool_trace:
        trace_lines = "\n".join(f"- `{item}`" for item in resp.tool_trace)
        sections.append(f"### Inspected via Read-Only Tools ({len(resp.tool_trace)})\n{trace_lines}")
    if include_reasoning and resp.reasoning:
        sections.append(f"<reasoning>\n{resp.reasoning}\n</reasoning>")
    sections.append(resp.content or "(empty response)")
    return "\n\n".join(sections)


def _attach_workspace_files(
    prompt: str,
    workspace_dir: str | None,
    file_paths: list[str] | None,
) -> str:
    if not file_paths:
        return prompt
    if not workspace_dir:
        raise CLIProxyError("workspace_dir is required when file_paths is provided.")
    sandbox = WorkspaceSandbox(workspace_dir)
    blocks = [prompt, "\n---\n## Attached Files (read directly from workspace)"]
    for rel in file_paths:
        blocks.append(f"\n### {rel}\n```\n{sandbox.read_file(rel)}\n```")
    return "\n".join(blocks)


def _preview_prompt(text: str, limit: int = 160) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1] + "…"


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
    workspace_dir: str | None = None,
    file_paths: list[str] | None = None,
) -> str:
    """Ask a single prompt to a model hosted on your CLIProxy.

    Uses per-model protocol and reasoning defaults saved in CLIProxy preferences when omitted.
    Optionally pass `workspace_dir` + `file_paths` so the MCP server reads files directly from disk
    without consuming host agent tokens to copy file contents.

    Args:
        prompt: The user prompt to send to the model.
        model: Target model ID (e.g. "gpt-6.3-astra"). Uses CLIPROXY_DEFAULT_MODEL if omitted.
        system_prompt: Optional system instruction for the model.
        temperature: Optional sampling temperature.
        max_tokens: Optional maximum output tokens.
        reasoning_effort: Optional reasoning effort ("off", "low", "medium", "high", "xhigh").
        protocol: API protocol to use ("auto", "openai", or "anthropic").
        include_reasoning: Whether to include reasoning/thinking output when returned by the model.
        workspace_dir: Optional workspace root directory (required if `file_paths` is set).
        file_paths: Optional list of relative file paths inside `workspace_dir` to attach automatically.
    """
    full_prompt = await asyncio.to_thread(
        _attach_workspace_files, prompt, workspace_dir, file_paths
    )
    config, env_config, prefs, resolved = await _resolve_runtime_context()
    target_model, resolved_protocol, resolved_effort, resolved_max_tokens = _resolve_call_options(
        model,
        config,
        prefs,
        protocol=protocol,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
    )
    effort_label = resolved_effort or "off"
    job = _review_jobs.register_sync(
        model=target_model,
        protocol=resolved_protocol,
        workspace_dir=workspace_dir or "",
        explore_effort=effort_label,
        final_effort=effort_label,
        max_steps=1,
        focus=_preview_prompt(prompt),
        job_type="ask",
        enforce_capacity=False,
    )
    attached_trace = [f"read_file({p})" for p in (file_paths or [])]
    job.update_progress(1, "streaming", attached_trace)

    try:
        resp, _ = await _run_with_auto_fallback(
            config,
            env_config,
            prefs,
            resolved,
            lambda c: c.chat(
                [{"role": "user", "content": full_prompt}],
                model=target_model,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=resolved_max_tokens,
                reasoning_effort=resolved_effort,
                protocol=resolved_protocol,
                on_chunk=job.append_chunk,
            ),
        )
        formatted = _format_response(resp, include_reasoning=include_reasoning)
        job.finish_success(formatted)
        return formatted
    except asyncio.CancelledError:
        job.finish_cancelled()
        raise
    except Exception as exc:
        job.finish_error(str(exc))
        raise


@mcp.tool()
async def review_code(
    workspace_dir: str,
    focus: str | None = None,
    model: str | None = None,
    file_paths: list[str] | None = None,
    include_git_diff: bool = True,
    staged_only: bool = False,
    git_ref: str | None = None,
    max_steps: int = 5,
    reasoning_effort: ReasoningEffort | None = None,
    explore_reasoning_effort: ExploreEffort = "auto",
    time_budget_seconds: float = 135.0,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
    include_reasoning: bool = False,
) -> str:
    """Run a synchronous agentic read-only code review using a CLIProxy model.

    Automatically uses split-effort when `reasoning_effort` is `high`/`xhigh` and
    `explore_reasoning_effort="auto"`: fast `low`-effort tool exploration followed by a deep
    `high`/`xhigh` final synthesis turn, plus a soft `time_budget_seconds` (default 135s) so it
    finishes cleanly within Antigravity's 3-minute MCP tool timeout.

    For huge repositories or full-`high`/`xhigh` reviews that need >3 minutes or >5 steps, use
    `start_review_code` + `get_review_result` instead.

    Args:
        workspace_dir: Absolute path to the repository/workspace root to review.
        focus: Optional review instructions or areas of concern (e.g. "check concurrency & error handling").
        model: Target model ID (e.g. "gpt-6.3-astra", "claude-opus-5-5"). Uses CLIPROXY_DEFAULT_MODEL if omitted.
        file_paths: Optional relative file paths to pre-load into the initial review context.
        include_git_diff: Whether to automatically include `git status` and `git diff` (default: true).
        staged_only: When `include_git_diff` is true, inspect only staged changes (`git diff --cached`).
        git_ref: Optional git ref/range for diff (e.g. "HEAD~1", "main...HEAD").
        max_steps: Maximum tool-calling exploration rounds (default: 5, max: 20).
        reasoning_effort: Final review reasoning effort ("off", "low", "medium", "high", "xhigh"). Uses saved preference if omitted.
        explore_reasoning_effort: Reasoning effort during file-lookup turns ("auto" uses "low" when final effort is high/xhigh).
        time_budget_seconds: Soft total time budget in seconds before wrapping up exploration (default: 135s).
        protocol: API protocol override ("auto" uses saved/inferred model preference).
        include_reasoning: Whether to include reasoning/thinking output in the final report.
    """
    sandbox = WorkspaceSandbox(workspace_dir)
    config, env_config, prefs, resolved = await _resolve_runtime_context()
    target_model, resolved_protocol, resolved_effort, resolved_max_tokens = _resolve_call_options(
        model,
        config,
        prefs,
        protocol=protocol,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
    )
    resolved_explore = _resolve_explore_effort(resolved_effort, explore_reasoning_effort)
    review_prompt = await asyncio.to_thread(
        _build_review_prompt,
        sandbox,
        focus=focus,
        file_paths=file_paths,
        include_git_diff=include_git_diff,
        staged_only=staged_only,
        git_ref=git_ref,
    )

    job = _review_jobs.register_sync(
        model=target_model,
        protocol=resolved_protocol,
        workspace_dir=str(sandbox.root),
        explore_effort=resolved_explore or "off",
        final_effort=resolved_effort or "off",
        max_steps=max_steps,
        focus=(focus or "").strip()[:160],
    )

    async def _run_agentic(client: CLIProxyClient) -> AgenticResponse:
        return await client.agentic_chat(
            review_prompt,
            tools=READONLY_TOOL_SPECS,
            tool_executor=sandbox.execute_tool,
            model=target_model,
            system_prompt=REVIEW_SYSTEM_PROMPT,
            max_tokens=resolved_max_tokens,
            reasoning_effort=resolved_effort,
            explore_reasoning_effort=resolved_explore,
            protocol=resolved_protocol,
            max_steps=max_steps,
            time_budget_seconds=time_budget_seconds,
            on_progress=job.update_progress,
            on_chunk=job.append_chunk,
        )

    try:
        try:
            resp = await _run_agentic(CLIProxyClient(config))
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if resolved.source != "auto_lan":
                raise
            fallback_config, _ = _connection_resolver.mark_auto_lan_failed(
                env_config,
                prefs.connection,
                reason="內網連線失敗，已自動切換外網",
            )
            if job.current_step > 1 or job.tool_trace:
                raise
            resp = await _run_agentic(CLIProxyClient(fallback_config))
        formatted = _format_agentic_response(resp, include_reasoning=include_reasoning)
        job.finish_success(formatted)
        return formatted
    except asyncio.CancelledError:
        job.finish_cancelled()
        raise
    except Exception as exc:
        job.finish_error(str(exc))
        raise


@mcp.tool()
async def start_review_code(
    workspace_dir: str,
    focus: str | None = None,
    model: str | None = None,
    file_paths: list[str] | None = None,
    include_git_diff: bool = True,
    staged_only: bool = False,
    git_ref: str | None = None,
    max_steps: int = 8,
    reasoning_effort: ReasoningEffort | None = None,
    explore_reasoning_effort: ExploreEffort = "auto",
    time_budget_seconds: float = 600.0,
    protocol: Literal["auto", "openai", "anthropic"] = "auto",
    include_reasoning: bool = False,
) -> str:
    """Start a long-running background agentic code review that bypasses the 3-minute MCP timeout.

    Returns a `job_id` immediately. Call `get_review_result(job_id, wait_seconds=90)` to wait for
    progress or retrieve the final report. Ideal for large codebases (e.g. C++ cores) with
    `reasoning_effort="high"` / `"xhigh"` and `max_steps=8+`.

    Args:
        workspace_dir: Absolute path to the repository/workspace root to review.
        focus: Optional review instructions or areas of concern.
        model: Target model ID (e.g. "gpt-6.3-astra", "claude-opus-5-5"). Uses CLIPROXY_DEFAULT_MODEL if omitted.
        file_paths: Optional relative file paths to pre-load into the initial review context.
        include_git_diff: Whether to automatically include `git status` and `git diff` (default: true).
        staged_only: When `include_git_diff` is true, inspect only staged changes (`git diff --cached`).
        git_ref: Optional git ref/range for diff (e.g. "HEAD~1", "main...HEAD").
        max_steps: Maximum tool-calling exploration rounds (default: 8, max: 20).
        reasoning_effort: Final review reasoning effort ("off", "low", "medium", "high", "xhigh"). Uses saved preference if omitted.
        explore_reasoning_effort: Effort during lookup turns ("auto" uses "low" when final is high/xhigh; set "high" for full-high every turn).
        time_budget_seconds: Soft time budget in seconds for the background job (default: 600s).
        protocol: API protocol override ("auto" uses saved/inferred model preference).
        include_reasoning: Whether to include reasoning/thinking output in the final report.
    """
    sandbox = WorkspaceSandbox(workspace_dir)
    config, env_config, prefs, resolved = await _resolve_runtime_context()
    target_model, resolved_protocol, resolved_effort, resolved_max_tokens = _resolve_call_options(
        model,
        config,
        prefs,
        protocol=protocol,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
    )
    resolved_explore = _resolve_explore_effort(resolved_effort, explore_reasoning_effort)
    review_prompt = await asyncio.to_thread(
        _build_review_prompt,
        sandbox,
        focus=focus,
        file_paths=file_paths,
        include_git_diff=include_git_diff,
        staged_only=staged_only,
        git_ref=git_ref,
    )

    async def _runner(job: ReviewJob) -> str:
        async def _run_agentic(client: CLIProxyClient) -> AgenticResponse:
            return await client.agentic_chat(
                review_prompt,
                tools=READONLY_TOOL_SPECS,
                tool_executor=sandbox.execute_tool,
                model=target_model,
                system_prompt=REVIEW_SYSTEM_PROMPT,
                max_tokens=resolved_max_tokens,
                reasoning_effort=resolved_effort,
                explore_reasoning_effort=resolved_explore,
                protocol=resolved_protocol,
                max_steps=max_steps,
                time_budget_seconds=time_budget_seconds,
                on_progress=job.update_progress,
                on_chunk=job.append_chunk,
            )

        try:
            resp = await _run_agentic(CLIProxyClient(config))
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if resolved.source != "auto_lan":
                raise
            fallback_config, _ = _connection_resolver.mark_auto_lan_failed(
                env_config,
                prefs.connection,
                reason="內網連線失敗，已自動切換外網",
            )
            if job.current_step > 1 or job.tool_trace:
                raise
            resp = await _run_agentic(CLIProxyClient(fallback_config))
        return _format_agentic_response(resp, include_reasoning=include_reasoning)

    job = _review_jobs.start(
        _runner,
        model=target_model,
        protocol=resolved_protocol,
        workspace_dir=str(sandbox.root),
        explore_effort=resolved_explore or "off",
        final_effort=resolved_effort or "off",
        max_steps=max_steps,
        focus=(focus or "").strip()[:160],
    )
    effort_desc = (
        f"{job.explore_effort} -> {job.final_effort}"
        if job.explore_effort != job.final_effort
        else job.final_effort
    )
    return (
        f"Started background code review job `{job.job_id}`.\n"
        f"- Model: `{job.model}` ({job.protocol})\n"
        f"- Effort: `{effort_desc}` | Max Steps: {job.max_steps} | Budget: {int(time_budget_seconds)}s\n"
        f"- Workspace: `{job.workspace_dir}`\n\n"
        f"Call `get_review_result(job_id=\"{job.job_id}\", wait_seconds=90)` to wait for completion or check progress."
    )


@mcp.tool()
async def get_review_result(
    job_id: str,
    wait_seconds: int = 90,
    cancel: bool = False,
) -> str:
    """Wait for or fetch the result of a background review started with `start_review_code`.

    Waits up to `wait_seconds` (capped at 120s so it never hits the 3-minute MCP timeout).
    If the job is still running, returns live progress so you can call this tool again.

    Args:
        job_id: The job ID returned by `start_review_code`.
        wait_seconds: Seconds to wait for completion before returning current status (0-120, default: 90).
        cancel: If true, cancel the running background job instead of waiting.
    """
    if cancel:
        job = _review_jobs.cancel(job_id)
        if job is None:
            raise CLIProxyError(f"Review job not found: {job_id!r}")
        return f"Review job `{job.job_id}` cancelled after {job.elapsed_seconds:.1f}s."

    job = await _review_jobs.wait(job_id, wait_seconds=wait_seconds)
    if job is None:
        raise CLIProxyError(f"Review job not found: {job_id!r}")

    if job.status == "completed":
        return job.result_text or "(empty review)"

    if job.status == "failed":
        return (
            f"Review job `{job.job_id}` FAILED after {job.elapsed_seconds:.1f}s.\n"
            f"Error: {job.error or 'unknown error'}"
        )

    if job.status == "cancelled":
        return f"Review job `{job.job_id}` was cancelled after {job.elapsed_seconds:.1f}s."

    trace_preview = (
        "\n".join(f"- `{item}`" for item in job.tool_trace[-10:])
        if job.tool_trace
        else "- (no tool calls yet)"
    )
    return (
        f"Review job `{job.job_id}` is still RUNNING ({job.elapsed_seconds:.1f}s elapsed).\n"
        f"- Model: `{job.model}` ({job.protocol}) | Phase: `{job.phase}` | Step: {job.current_step}/{job.max_steps}\n"
        f"- Tools inspected so far ({len(job.tool_trace)}):\n{trace_preview}\n\n"
        f"Call `get_review_result(job_id=\"{job.job_id}\", wait_seconds=90)` again to continue waiting."
    )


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
    config, env_config, prefs, resolved = await _resolve_runtime_context()
    target_model, resolved_protocol, resolved_effort, resolved_max_tokens = _resolve_call_options(
        model,
        config,
        prefs,
        protocol=protocol,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
    )
    effort_label = resolved_effort or "off"
    last_user_msg = ""
    for msg in reversed(messages):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            last_user_msg = msg["content"]
            break
    job = _review_jobs.register_sync(
        model=target_model,
        protocol=resolved_protocol,
        workspace_dir="",
        explore_effort=effort_label,
        final_effort=effort_label,
        max_steps=1,
        focus=_preview_prompt(last_user_msg or f"{len(messages)} 則對話訊息"),
        job_type="chat",
        enforce_capacity=False,
    )
    job.update_progress(1, "streaming", [])

    try:
        resp, _ = await _run_with_auto_fallback(
            config,
            env_config,
            prefs,
            resolved,
            lambda c: c.chat(
                messages,
                model=target_model,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=resolved_max_tokens,
                reasoning_effort=resolved_effort,
                protocol=resolved_protocol,
                on_chunk=job.append_chunk,
            ),
        )
        formatted = _format_response(resp, include_reasoning=include_reasoning)
        job.finish_success(formatted)
        return formatted
    except asyncio.CancelledError:
        job.finish_cancelled()
        raise
    except Exception as exc:
        job.finish_error(str(exc))
        raise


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
async def app_get_state(force_probe: bool = False) -> CallToolResult:
    """App-only tool: reload available models, connection state, metadata, and saved preferences."""
    state = await _load_playground_state(force_probe=force_probe)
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
    saved = await asyncio.to_thread(store.update_model_prefs, pinned_models, model_settings)
    payload = {"preferences": saved.to_dict()}
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_save_connection(
    mode: Literal["env", "manual", "auto"],
    endpoints: list[dict[str, Any]],
    active_endpoint_id: str | None = None,
    auto_lan_endpoint_id: str | None = None,
) -> CallToolResult:
    """App-only tool: persist CLIProxy endpoint profiles & mode, then reload live models."""
    try:
        conn_prefs = ConnectionPreferences.from_dict(
            {
                "mode": mode,
                "endpoints": endpoints,
                "active_endpoint_id": active_endpoint_id,
                "auto_lan_endpoint_id": auto_lan_endpoint_id,
            },
            strict=True,
        )
    except ValueError as exc:
        raise CLIProxyError(str(exc)) from exc

    store = _get_prefs_store()
    await asyncio.to_thread(store.update_connection, conn_prefs)
    _connection_resolver.invalidate()
    state = await _load_playground_state(force_probe=True)
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(state, ensure_ascii=False))],
        structured_content=state,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_test_endpoint(base_url: str) -> CallToolResult:
    """App-only tool: probe a candidate CLIProxy base URL using the server's configured API key."""
    api_key = os.environ.get("CLIPROXY_API_KEY", "").strip()
    result = await probe_endpoint(base_url, api_key=api_key)
    payload = result.to_dict()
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


@mcp.tool(meta=APP_ONLY_META)
async def app_list_jobs() -> CallToolResult:
    """App-only tool: return lightweight job summaries and revision for the Live Monitor tab."""
    payload = {
        "jobs": [j.to_list_item_dict() for j in _review_jobs.list_jobs()],
        "jobs_revision": _review_jobs.revision,
    }
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_get_job(job_id: str) -> CallToolResult:
    """App-only tool: return full live reasoning, output, and result for a single review job."""
    job = _review_jobs.get(job_id)
    if job is None:
        raise CLIProxyError(f"Review job not found: {job_id!r}")
    payload = {
        "job": job.to_detail_dict(),
        "jobs_revision": _review_jobs.revision,
    }
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_cancel_job(job_id: str) -> CallToolResult:
    """App-only tool: cancel a running review job from the Live Monitor UI."""
    job = _review_jobs.cancel(job_id)
    if job is None:
        raise CLIProxyError(f"Review job not found: {job_id!r}")
    payload = {
        "jobs": [j.to_list_item_dict() for j in _review_jobs.list_jobs()],
        "jobs_revision": _review_jobs.revision,
    }
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


@mcp.tool(title="Generate Image (CLIProxy)", meta=INLINE_META)
async def generate_image(
    prompt: str,
    model: str | None = None,
    size: ImageSize = "auto",
    quality: ImageQuality = "medium",
    background: ImageBackground = "auto",
    output_format: ImageFormat = "png",
    n: int = 1,
    output_path: str | None = None,
    overwrite: bool = False,
) -> CallToolResult:
    """Generate image(s) using an image model on your CLIProxy (e.g. `gpt-image-2.6`) and save to disk.

    Args:
        prompt: Detailed description of the image to generate.
        model: Image model ID (e.g. "gpt-image-2.6", "gpt-image-2.6-flare"). Defaults to CLIPROXY_DEFAULT_IMAGE_MODEL or "gpt-image-2.6".
        size: Output dimensions ("auto", "1024x1024", "1536x1024", "1024x1536").
        quality: Generation quality ("auto", "low", "medium", "high").
        background: Background mode ("auto", "transparent", "opaque"). Use "transparent" with png/webp for icons/stickers.
        output_format: Output file format ("png", "jpeg", "webp").
        n: Number of images to generate (1-4, default: 1).
        output_path: Optional image file path (.png/.jpg/.webp) or directory to save into. Defaults to `~/.gemini/config/cliproxy_images/`.
        overwrite: Allow overwriting an existing file at `output_path` (default: false for safety).
    """
    active_config, env_config, prefs, resolved = await _resolve_runtime_context()
    start = time.perf_counter()
    resp, _ = await _run_with_auto_fallback(
        active_config,
        env_config,
        prefs,
        resolved,
        lambda c: c.generate_image(
            prompt,
            model=model,
            size=size,
            quality=quality,
            background=background,
            output_format=output_format,
            n=n,
        ),
    )
    elapsed = time.perf_counter() - start
    saved_items = await asyncio.to_thread(
        _save_and_register_images,
        resp,
        prompt=prompt,
        output_path=output_path,
        overwrite=overwrite,
        elapsed=elapsed,
    )
    summary = _format_image_summary(saved_items, action="Generated Image", model=resp.model, elapsed=elapsed)
    return CallToolResult(
        content=[TextContent(type="text", text=summary)],
        structured_content={
            "mode": "image",
            "action": "generate",
            "prompt": prompt,
            "model": resp.model,
            "elapsed": round(elapsed, 2),
            "images": saved_items,
        },
    )


@mcp.tool(title="Edit Image with References (CLIProxy)", meta=INLINE_META)
async def edit_image(
    prompt: str,
    image_paths: list[str],
    mask_path: str | None = None,
    model: str | None = None,
    size: ImageSize = "auto",
    quality: ImageQuality = "medium",
    background: ImageBackground = "auto",
    output_format: ImageFormat = "png",
    input_fidelity: Literal["low", "high"] | None = None,
    n: int = 1,
    output_path: str | None = None,
    overwrite: bool = False,
) -> CallToolResult:
    """Edit or restyle local reference image(s) using a CLIProxy image model (e.g. `gpt-image-2.6`).

    Pass one or more local image paths as visual references (for example, changing backgrounds,
    combining assets, restyling UI mockups, or editing a character while keeping identity).

    Args:
        prompt: Instructions describing how to transform or combine the reference image(s).
        image_paths: One or more local file paths to validated PNG/JPEG/WebP reference images.
        mask_path: Optional path to a PNG mask with transparent areas indicating regions to edit.
        model: Image model ID (e.g. "gpt-image-2.6"). Defaults to CLIPROXY_DEFAULT_IMAGE_MODEL or "gpt-image-2.6".
        size: Output dimensions ("auto", "1024x1024", "1536x1024", "1024x1536").
        quality: Output quality ("auto", "low", "medium", "high").
        background: Background mode ("auto", "transparent", "opaque").
        output_format: Output file format ("png", "jpeg", "webp").
        input_fidelity: Optional fidelity to reference details ("low" or "high").
        n: Number of variations to generate (1-4, default: 1).
        output_path: Optional image file path (.png/.jpg/.webp) or directory to save into.
        overwrite: Allow overwriting an existing file at `output_path` (default: false for safety).
    """
    references, mask_tuple = await asyncio.to_thread(
        load_reference_files,
        image_paths,
        mask_path=mask_path,
    )

    active_config, env_config, prefs, resolved = await _resolve_runtime_context()
    start = time.perf_counter()
    resp, _ = await _run_with_auto_fallback(
        active_config,
        env_config,
        prefs,
        resolved,
        lambda c: c.edit_image(
            prompt,
            references,
            mask=mask_tuple,
            model=model,
            size=size,
            quality=quality,
            background=background,
            output_format=output_format,
            input_fidelity=input_fidelity,
            n=n,
        ),
    )
    elapsed = time.perf_counter() - start
    saved_items = await asyncio.to_thread(
        _save_and_register_images,
        resp,
        prompt=prompt,
        output_path=output_path,
        overwrite=overwrite,
        elapsed=elapsed,
    )
    summary = _format_image_summary(saved_items, action="Edited Image", model=resp.model, elapsed=elapsed)
    return CallToolResult(
        content=[TextContent(type="text", text=summary)],
        structured_content={
            "mode": "image",
            "action": "edit",
            "prompt": prompt,
            "model": resp.model,
            "elapsed": round(elapsed, 2),
            "images": saved_items,
        },
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_generate_image(
    prompt: str,
    model: str | None = None,
    size: ImageSize = "auto",
    quality: ImageQuality = "medium",
    background: ImageBackground = "auto",
    output_format: ImageFormat = "png",
    n: int = 1,
    output_path: str | None = None,
    overwrite: bool = False,
) -> CallToolResult:
    """App-only tool: generate image(s) from the Image Studio tab."""
    active_config, env_config, prefs, resolved = await _resolve_runtime_context()
    start = time.perf_counter()
    resp, _ = await _run_with_auto_fallback(
        active_config,
        env_config,
        prefs,
        resolved,
        lambda c: c.generate_image(
            prompt,
            model=model,
            size=size,
            quality=quality,
            background=background,
            output_format=output_format,
            n=n,
        ),
    )
    elapsed = time.perf_counter() - start
    saved_items = await asyncio.to_thread(
        _save_and_register_images,
        resp,
        prompt=prompt,
        output_path=output_path,
        overwrite=overwrite,
        elapsed=elapsed,
    )
    payload = {
        "mode": "image",
        "action": "generate",
        "prompt": prompt,
        "model": resp.model,
        "elapsed": round(elapsed, 2),
        "images": saved_items,
    }
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_edit_image(
    prompt: str,
    reference_data_urls: list[dict[str, str]] | None = None,
    reference_image_ids: list[str] | None = None,
    model: str | None = None,
    size: ImageSize = "auto",
    quality: ImageQuality = "medium",
    background: ImageBackground = "auto",
    output_format: ImageFormat = "png",
    input_fidelity: Literal["low", "high"] | None = None,
    n: int = 1,
    output_path: str | None = None,
    overwrite: bool = False,
) -> CallToolResult:
    """App-only tool: edit image(s) using uploaded data URLs and/or previously generated image IDs."""
    total_refs = len(reference_image_ids or []) + len(reference_data_urls or [])
    if total_refs == 0:
        raise CLIProxyError("Please attach at least one reference image.")
    if total_refs > MAX_REFERENCE_IMAGES:
        raise CLIProxyError(
            f"Too many reference images ({total_refs}); maximum is {MAX_REFERENCE_IMAGES}."
        )

    def _gather_refs() -> list[tuple[str, bytes, str]]:
        refs: list[tuple[str, bytes, str]] = []
        total_bytes = 0
        for img_id in reference_image_ids or []:
            p, data, mime = _image_registry.read_verified_bytes(img_id)
            total_bytes += len(data)
            if total_bytes > MAX_TOTAL_IMAGE_BYTES:
                raise CLIProxyError(
                    f"Total reference image payload exceeds {MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MiB."
                )
            refs.append((p.name, data, mime))

        for item in reference_data_urls or []:
            fname, data, mime = decode_data_url_image(
                str(item.get("name") or "reference.png"),
                str(item.get("data_url") or ""),
            )
            total_bytes += len(data)
            if total_bytes > MAX_TOTAL_IMAGE_BYTES:
                raise CLIProxyError(
                    f"Total reference image payload exceeds {MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MiB."
                )
            refs.append((fname, data, mime))
        return refs

    references = await asyncio.to_thread(_gather_refs)

    active_config, env_config, prefs, resolved = await _resolve_runtime_context()
    start = time.perf_counter()
    resp, _ = await _run_with_auto_fallback(
        active_config,
        env_config,
        prefs,
        resolved,
        lambda c: c.edit_image(
            prompt,
            references,
            model=model,
            size=size,
            quality=quality,
            background=background,
            output_format=output_format,
            input_fidelity=input_fidelity,
            n=n,
        ),
    )
    elapsed = time.perf_counter() - start
    saved_items = await asyncio.to_thread(
        _save_and_register_images,
        resp,
        prompt=prompt,
        output_path=output_path,
        overwrite=overwrite,
        elapsed=elapsed,
    )
    payload = {
        "mode": "image",
        "action": "edit",
        "prompt": prompt,
        "model": resp.model,
        "elapsed": round(elapsed, 2),
        "images": saved_items,
    }
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_read_image(image_id: str) -> CallToolResult:
    """App-only tool: return a hash-verified base64 data URL preview for a generated image."""
    payload = await asyncio.to_thread(_image_registry.read_data_url, image_id)
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
