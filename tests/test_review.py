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
        tools_enabled = "tools" in body and body.get("tool_choice") != {"type": "none"}
        seen_turns.append((budget, tools_enabled))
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
        assert body.get("tool_choice") == {"type": "none"}
        assert body["max_tokens"] >= 12000 + 16384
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


async def test_sse_openai_streaming_tool_calls_and_fallback(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("x = 1 / 0\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(tmp_path)
    chunks: list[tuple[str, str]] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content)
        assert body["stream"] is True

        # First call simulates a proxy rejecting stream_options with 400
        if call_count == 1:
            assert "stream_options" in body
            return httpx.Response(400, text="Unknown parameter: stream_options")

        # Second call succeeds without stream_options and streams reasoning + fragmented tool_call
        if call_count == 2:
            assert "stream_options" not in body
            sse = "\n".join(
                [
                    'data: {"model":"gpt-6.3-astra","choices":[{"delta":{"reasoning_content":"Checking "}}]}',
                    'data: {"choices":[{"delta":{"reasoning_content":"calc.py"}}]}',
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_sse_1","type":"function","function":{"name":"read_","arguments":"{\\"pa"}}]}}]}',
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"th\\":\\"calc.py\\"}"}}]}}]}',
                    "data: [DONE]",
                ]
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

        # Third call streams final review + usage
        sse = "\n".join(
            [
                'data: {"model":"gpt-6.3-astra","choices":[{"delta":{"content":"Critical: "}}]}',
                'data: {"choices":[{"delta":{"content":"ZeroDivisionError at calc.py:1"}}]}',
                'data: {"choices":[],"usage":{"prompt_tokens":40,"completion_tokens":12}}',
                "data: [DONE]",
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k", stream=True),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.agentic_chat(
        "Review calc.py",
        tools=READONLY_TOOL_SPECS,
        tool_executor=sandbox.execute_tool,
        model="gpt-6.3-astra",
        protocol="openai",
        max_steps=3,
        on_chunk=lambda kind, text: chunks.append((kind, text)),
    )
    assert resp.tool_trace == ["read_file(calc.py)"]
    assert resp.reasoning == "Checking calc.py"
    assert "ZeroDivisionError" in resp.content
    assert resp.usage == {"input_tokens": 40, "output_tokens": 12, "total_tokens": 52}
    assert ("reasoning", "Checking ") in chunks
    assert ("content", "Critical: ") in chunks


async def test_sse_anthropic_streaming_thinking_signature_and_tool_use(tmp_path: Path) -> None:
    (tmp_path / "sec.py").write_text("SECRET = '123'\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(tmp_path)
    chunks: list[tuple[str, str]] = []
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content)
        assert body["stream"] is True

        if turn == 1:
            sse = "\n".join(
                [
                    'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-opus-5-5","usage":{"input_tokens":55,"output_tokens":0}}}',
                    'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Inspecting sec.py"}}',
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc123"}}',
                    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
                    'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_sse_1","name":"read_file","input":{}}}',
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":"}}',
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\\"sec.py\\"}"}}',
                    'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}',
                    'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":18}}',
                ]
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

        # Verify signed thinking block was faithfully preserved in turn 2 history
        assistant_blocks = body["messages"][1]["content"]
        assert assistant_blocks[0] == {
            "type": "thinking",
            "thinking": "Inspecting sec.py",
            "signature": "sig_abc123",
        }
        sse = "\n".join(
            [
                'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-opus-5-5","usage":{"input_tokens":90,"output_tokens":0}}}',
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"High: hardcoded secret in sec.py:1"}}',
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
                'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":15}}',
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k", stream=True),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.agentic_chat(
        "Audit sec.py",
        tools=READONLY_TOOL_SPECS,
        tool_executor=sandbox.execute_tool,
        model="claude-opus-5-5",
        protocol="anthropic",
        reasoning_effort="medium",
        max_steps=3,
        on_chunk=lambda kind, text: chunks.append((kind, text)),
    )
    assert resp.tool_trace == ["read_file(sec.py)"]
    assert resp.reasoning == "Inspecting sec.py"
    assert "hardcoded secret" in resp.content
    assert resp.usage == {"input_tokens": 145, "output_tokens": 33, "total_tokens": 178}
    assert ("reasoning", "Inspecting sec.py") in chunks


async def test_review_code_tool_registered() -> None:
    from cliproxy_mcp.server import mcp

    tools = {t.name: t for t in await mcp.list_tools()}
    assert {
        "review_code",
        "start_review_code",
        "get_review_result",
        "app_list_jobs",
        "app_get_job",
        "app_cancel_job",
    } <= set(tools)
    assert "workspace_dir" in tools["review_code"].input_schema["required"]
    assert "workspace_dir" in tools["start_review_code"].input_schema["required"]
    assert "job_id" in tools["get_review_result"].input_schema["required"]
    assert tools["app_list_jobs"].meta["ui"]["visibility"] == ["app"]
    assert tools["app_cancel_job"].meta["ui"]["visibility"] == ["app"]


async def test_chat_streaming_on_chunk_openai_and_anthropic() -> None:
    openai_chunks: list[tuple[str, str]] = []
    anthropic_chunks: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        if request.url.path == "/v1/chat/completions":
            sse = "\n".join(
                [
                    'data: {"model":"gpt-6.3-astra","choices":[{"delta":{"reasoning_content":"Thinking..."}}]}',
                    'data: {"model":"gpt-6.3-astra","choices":[{"delta":{"content":"Hello "}}]}',
                    'data: {"model":"gpt-6.3-astra","choices":[{"delta":{"content":"Astra!"}}]}',
                    'data: {"model":"gpt-6.3-astra","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}',
                    "data: [DONE]",
                ]
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

        sse = "\n".join(
            [
                'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-fable-5-2","usage":{"input_tokens":12,"output_tokens":0}}}',
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Deep thought"}}',
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
                'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi Fable!"}}',
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}',
                'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":7}}',
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k", stream=True),
        transport=httpx.MockTransport(handler),
    )

    resp_oai = await client.chat(
        [{"role": "user", "content": "hi"}],
        model="gpt-6.3-astra",
        protocol="openai",
        on_chunk=lambda kind, text: openai_chunks.append((kind, text)),
    )
    assert resp_oai.content == "Hello Astra!"
    assert resp_oai.reasoning == "Thinking..."
    assert ("reasoning", "Thinking...") in openai_chunks
    assert ("content", "Astra!") in openai_chunks

    resp_ant = await client.chat(
        [{"role": "user", "content": "hi"}],
        model="claude-fable-5-2",
        protocol="anthropic",
        reasoning_effort="high",
        on_chunk=lambda kind, text: anthropic_chunks.append((kind, text)),
    )
    assert resp_ant.content == "Hi Fable!"
    assert resp_ant.reasoning == "Deep thought"
    assert ("reasoning", "Deep thought") in anthropic_chunks
    assert ("content", "Hi Fable!") in anthropic_chunks


async def test_ask_and_chat_jobs_do_not_consume_review_capacity(tmp_path: Path) -> None:
    from cliproxy_mcp.jobs import ReviewJobManager

    mgr = ReviewJobManager(max_running=1)
    rev = mgr.register_sync(
        model="gpt-6.3-astra",
        protocol="openai",
        workspace_dir=str(tmp_path),
        explore_effort="low",
        final_effort="high",
        max_steps=5,
        job_type="review",
    )
    assert rev.job_type == "review"

    # Second review must be blocked by max_running=1
    with pytest.raises(RuntimeError, match="Maximum concurrent running reviews"):
        mgr.register_sync(
            model="gpt-6.3-astra",
            protocol="openai",
            workspace_dir=str(tmp_path),
            explore_effort="low",
            final_effort="high",
            max_steps=5,
            job_type="review",
        )

    # ask & chat jobs must still register freely for Live Monitor
    ask_job = mgr.register_sync(
        model="claude-fable-5-2",
        protocol="anthropic",
        workspace_dir="",
        explore_effort="high",
        final_effort="high",
        max_steps=1,
        focus="Evaluate plan",
        job_type="ask",
        enforce_capacity=False,
    )
    chat_job = mgr.register_sync(
        model="gpt-6.3-astra",
        protocol="openai",
        workspace_dir="",
        explore_effort="medium",
        final_effort="medium",
        max_steps=1,
        focus="Follow-up",
        job_type="chat",
        enforce_capacity=False,
    )
    assert ask_job.to_list_item_dict()["job_type"] == "ask"
    assert chat_job.to_list_item_dict()["job_type"] == "chat"
    rev.finish_success("done")
    ask_job.finish_success("answer")
    chat_job.finish_success("reply")


async def test_anthropic_empty_synthesis_triggers_recovery_and_counts_cache_tokens(
    tmp_path: Path,
) -> None:
    (tmp_path / "bot.cpp").write_text("void Heal() {}\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(tmp_path)
    turn_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        turn_payloads.append(body)
        turn = len(turn_payloads)

        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "model": "claude-fable-5-2",
                    "usage": {
                        "input_tokens": 10,
                        "cache_read_input_tokens": 5000,
                        "cache_creation_input_tokens": 200,
                        "output_tokens": 100,
                    },
                    "content": [
                        {"type": "thinking", "thinking": "Inspecting bot.cpp", "signature": "s1"},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "read_file",
                            "input": {"path": "bot.cpp"},
                        },
                    ],
                },
            )

        if turn == 2:
            # Simulate thinking exhausting max_tokens and emitting no text block
            assert body.get("tool_choice") == {"type": "none"}
            assert body["thinking"]["budget_tokens"] == 12000
            assert body["max_tokens"] >= 12000 + 16384
            return httpx.Response(
                200,
                json={
                    "model": "claude-fable-5-2",
                    "usage": {"input_tokens": 12, "cache_read_input_tokens": 8000, "output_tokens": 12000},
                    "content": [
                        {"type": "thinking", "thinking": "Exhausted budget...", "signature": "s2"},
                    ],
                },
            )

        # Turn 3: automatic recovery turn disables thinking and gets the report
        assert "thinking" not in body
        assert body.get("tool_choice") == {"type": "none"}
        return httpx.Response(
            200,
            json={
                "model": "claude-fable-5-2",
                "usage": {"input_tokens": 15, "cache_read_input_tokens": 8500, "output_tokens": 400},
                "content": [
                    {"type": "text", "text": "## Recovered Review\nFound issue in bot.cpp:1"},
                ],
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k", stream=False),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.agentic_chat(
        "Audit bot.cpp",
        tools=READONLY_TOOL_SPECS,
        tool_executor=sandbox.execute_tool,
        model="claude-fable-5-2",
        protocol="anthropic",
        reasoning_effort="high",
        explore_reasoning_effort="low",
        max_steps=1,
    )
    assert len(turn_payloads) == 3
    assert "Recovered Review" in resp.content
    assert resp.usage is not None
    # Input tokens now include cached tokens (10+5000+200 + 12+8000 + 15+8500 = 21737)
    assert resp.usage["input_tokens"] == 21737
    assert resp.usage["output_tokens"] == 12500
