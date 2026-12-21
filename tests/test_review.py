"""Unit tests for WorkspaceSandbox and multi-step agentic review loops."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from cliproxy_mcp.client import CLIProxyClient, CLIProxyConfig
from cliproxy_mcp.workspace import READONLY_TOOL_SPECS, WorkspaceSandbox, WorkspaceSandboxError


def test_workspace_sandbox_operations_and_security(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.js").write_text("const add = 1;\n", encoding="utf-8")

    sandbox = WorkspaceSandbox(tmp_path)

    listed = sandbox.list_files()
    assert "src/app.py" in listed
    assert "node_modules" not in listed

    content = sandbox.read_file("src/app.py", start_line=1, end_line=2)
    assert "1: def add(a: int, b: int) -> int:" in content
    assert "2:     return a + b" in content

    search_hit = sandbox.search_code("def add")
    assert "src/app.py:1:" in search_hit
    assert "ignored.js" not in search_hit

    with pytest.raises(WorkspaceSandboxError, match="outside workspace root"):
        sandbox.read_file("../outside.txt")


async def test_agentic_openai_tool_loop(tmp_path: Path) -> None:
    (tmp_path / "math_utils.py").write_text(
        "def divide(a, b):\n    return a / b\n",
        encoding="utf-8",
    )
    sandbox = WorkspaceSandbox(tmp_path)
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)

        if turn == 1:
            assert any(t["function"]["name"] == "read_file" for t in body["tools"])
            return httpx.Response(
                200,
                json={
                    "model": "gpt-6.3-astra",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "math_utils.py"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                },
            )

        # Turn 2: verify tool output was passed back
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "return a / b" in tool_msgs[0]["content"]
        return httpx.Response(
            200,
            json={
                "model": "gpt-6.3-astra",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "High: `math_utils.py:2` lacks zero-division check.",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 150, "completion_tokens": 30},
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.agentic_chat(
        "Review math_utils.py",
        tools=READONLY_TOOL_SPECS,
        tool_executor=sandbox.execute_tool,
        model="gpt-6.3-astra",
        protocol="openai",
        max_steps=4,
    )
    assert resp.steps == 2
    assert resp.tool_trace == ["read_file(math_utils.py)"]
    assert "zero-division" in resp.content
    assert resp.usage == {"input_tokens": 250, "output_tokens": 50, "total_tokens": 300}


async def test_agentic_anthropic_tool_loop_preserves_thinking(tmp_path: Path) -> None:
    (tmp_path / "auth.py").write_text("TOKEN = 'hardcoded'\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(tmp_path)
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)

        if turn == 1:
            assert any(t["name"] == "search_code" for t in body["tools"])
            assert body["thinking"] == {"type": "enabled", "budget_tokens": 6000}
            return httpx.Response(
                200,
                json={
                    "model": "claude-opus-5-5",
                    "content": [
                        {"type": "thinking", "thinking": "Let me search for TOKEN."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "search_code",
                            "input": {"query": "TOKEN"},
                        },
                    ],
                    "usage": {"input_tokens": 80, "output_tokens": 40},
                },
            )

        # Turn 2: verify thinking block preserved and tool_result attached
        assistant_blocks = body["messages"][1]["content"]
        assert any(b.get("type") == "thinking" for b in assistant_blocks)
        user_blocks = body["messages"][2]["content"]
        assert user_blocks[0]["type"] == "tool_result"
        assert "auth.py:1:" in user_blocks[0]["content"]
        return httpx.Response(
            200,
            json={
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "text", "text": "Critical: hardcoded token in `auth.py:1`."},
                ],
                "usage": {"input_tokens": 120, "output_tokens": 25},
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.agentic_chat(
        "Check auth security",
        tools=READONLY_TOOL_SPECS,
        tool_executor=sandbox.execute_tool,
        model="claude-opus-5-5",
        protocol="anthropic",
        reasoning_effort="medium",
        max_steps=4,
    )
    assert resp.steps == 2
    assert resp.tool_trace == ["search_code('TOKEN')"]
    assert "hardcoded token" in resp.content
    assert resp.reasoning == "Let me search for TOKEN."
    assert resp.usage == {"input_tokens": 200, "output_tokens": 65, "total_tokens": 265}


async def test_split_effort_openai_low_explore_high_final(tmp_path: Path) -> None:
    (tmp_path / "core.cpp").write_text("int* ptr = nullptr; *ptr = 1;\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(tmp_path)
    seen_turns: list[tuple[str | None, bool]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_turns.append((body.get("reasoning_effort"), "tools" in body))
        turn = len(seen_turns)

        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "model": "gpt-6.3-astra",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "core.cpp"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                },
            )
        if turn == 2:
            return httpx.Response(
                200,
                json={
                    "model": "gpt-6.3-astra",
                    "choices": [{"message": {"role": "assistant", "content": "READY_FOR_FINAL_REVIEW"}}],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "gpt-6.3-astra",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Critical: null pointer dereference at `core.cpp:1`.",
                        }
                    }
                ],
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.agentic_chat(
        "Review core.cpp",
        tools=READONLY_TOOL_SPECS,
        tool_executor=sandbox.execute_tool,
        model="gpt-6.3-astra",
        protocol="openai",
        reasoning_effort="high",
        explore_reasoning_effort="low",
        max_steps=4,
    )
    assert seen_turns == [("low", True), ("low", True), ("high", False)]
    assert resp.explore_effort == "low"
    assert resp.final_effort == "high"
    assert "null pointer" in resp.content


async def test_split_effort_anthropic_low_explore_high_final(tmp_path: Path) -> None:
    (tmp_path / "lock.cpp").write_text("std::mutex m;\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(tmp_path)
    seen_turns: list[tuple[int, bool]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        budget = body["thinking"]["budget_tokens"]
        seen_turns.append((budget, "tools" in body))
        turn = len(seen_turns)

        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "model": "claude-opus-5-5",
                    "content": [
                        {"type": "thinking", "thinking": "Quickly read lock.cpp."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "read_file",
                            "input": {"path": "lock.cpp"},
                        },
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "thinking", "thinking": "Deep review."},
                    {"type": "text", "text": "Verified `lock.cpp`."},
                ],
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.agentic_chat(
        "Review lock.cpp",
        tools=READONLY_TOOL_SPECS,
        tool_executor=sandbox.execute_tool,
        model="claude-opus-5-5",
        protocol="anthropic",
        reasoning_effort="high",
        explore_reasoning_effort="low",
        max_steps=1,
    )
    assert seen_turns == [(2048, True), (12000, False)]
    assert resp.explore_effort == "low"
    assert resp.final_effort == "high"
    assert "Verified `lock.cpp`" in resp.content


async def test_background_review_job_manager_wait_and_cancel() -> None:
    import asyncio

    from cliproxy_mcp.jobs import ReviewJob, ReviewJobManager

    mgr = ReviewJobManager()
    gate = asyncio.Event()

    async def slow_runner(job: ReviewJob) -> str:
        job.update_progress(1, "exploring", ["read_file(main.cpp)"])
        await gate.wait()
        job.update_progress(2, "synthesizing", ["read_file(main.cpp)"])
        return "Final deep review!"

    job = mgr.start(
        slow_runner,
        model="gpt-6.3-astra",
        protocol="openai",
        workspace_dir="/repo",
        explore_effort="low",
        final_effort="high",
        max_steps=5,
    )
    mid = await mgr.wait(job.job_id, wait_seconds=0.05)
    assert mid is not None
    assert mid.status == "running"
    assert mid.tool_trace == ["read_file(main.cpp)"]

    gate.set()
    done = await mgr.wait(job.job_id, wait_seconds=2.0)
    assert done is not None
    assert done.status == "completed"
    assert done.result_text == "Final deep review!"

    # Test cancel on another slow job
    never = asyncio.Event()

    async def stuck_runner(_job: ReviewJob) -> str:
        await never.wait()
        return "never"

    job2 = mgr.start(
        stuck_runner,
        model="gpt-6.3-astra",
        protocol="openai",
        workspace_dir="/repo",
        explore_effort="high",
        final_effort="high",
        max_steps=8,
    )
    cancelled = mgr.cancel(job2.job_id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"


async def test_review_code_tool_registered() -> None:
    from cliproxy_mcp.server import mcp

    tools = {t.name: t for t in await mcp.list_tools()}
    assert {"review_code", "start_review_code", "get_review_result"} <= set(tools)
    assert "workspace_dir" in tools["review_code"].input_schema["required"]
    assert "workspace_dir" in tools["start_review_code"].input_schema["required"]
    assert "job_id" in tools["get_review_result"].input_schema["required"]
