"""Security and stability regression tests (P0 & P1 hardening)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
from pathlib import Path

import httpx
import pytest

from cliproxy_mcp.client import CLIProxyClient, CLIProxyConfig, CLIProxyError, GeneratedImage, ImageGenerationResponse
from cliproxy_mcp.images import ImageRegistry, decode_data_url_image, load_reference_files
from cliproxy_mcp.jobs import ReviewJob, ReviewJobManager
from cliproxy_mcp.preferences import Preferences, PreferencesStore
from cliproxy_mcp.workspace import (
    MAX_READ_FILE_BYTES,
    WorkspaceSandbox,
    WorkspaceSandboxError,
)

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def test_search_skips_external_symlink_and_blocks_sensitive_files(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET_VALUE=12345\n", encoding="utf-8")

    (workspace / "ok.py").write_text("VALUE = 'hello'\n", encoding="utf-8")
    (workspace / ".env").write_text("API_KEY=real_secret\n", encoding="utf-8")
    (workspace / ".env.example").write_text("API_KEY=placeholder\n", encoding="utf-8")

    link = workspace / "linked_secret.txt"
    try:
        os.symlink(outside, link)
        symlink_created = True
    except OSError:
        symlink_created = False

    sandbox = WorkspaceSandbox(workspace, allowed_roots=[workspace])

    # .env must be blocked by read_file and skipped by search_code, while .env.example is allowed
    with pytest.raises(WorkspaceSandboxError, match="sensitive file"):
        sandbox.read_file(".env")
    assert "placeholder" in sandbox.read_file(".env.example")
    assert "No matches found" in sandbox.search_code("real_secret")

    if symlink_created:
        assert "No matches found" in sandbox.search_code("TOP_SECRET_VALUE")
        assert "linked_secret.txt" not in sandbox.list_files()


def test_workspace_rejects_unauthorized_root_and_home_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    allowed = tmp_path / "allowed"
    denied = tmp_path / "denied"
    allowed.mkdir()
    denied.mkdir()

    monkeypatch.setenv("CLIPROXY_ALLOWED_WORKSPACE_ROOTS", str(allowed))
    assert WorkspaceSandbox(allowed).root == allowed.resolve()

    with pytest.raises(WorkspaceSandboxError, match="outside CLIPROXY_ALLOWED_WORKSPACE_ROOTS"):
        WorkspaceSandbox(denied)

    monkeypatch.delenv("CLIPROXY_ALLOWED_WORKSPACE_ROOTS", raising=False)
    with pytest.raises(WorkspaceSandboxError, match="home directory"):
        WorkspaceSandbox(Path.home())


def test_git_diff_scoped_to_workspace_subdirectory(tmp_path: Path) -> None:
    repo = tmp_path / "monorepo"
    frontend = repo / "frontend"
    backend = repo / "backend"
    frontend.mkdir(parents=True)
    backend.mkdir(parents=True)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True, capture_output=True)

    (frontend / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (backend / "b.py").write_text("SECRET_BACKEND = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    (frontend / "a.ts").write_text("export const a = 2;\n", encoding="utf-8")
    (backend / "b.py").write_text("SECRET_BACKEND = 999\n", encoding="utf-8")

    sandbox = WorkspaceSandbox(frontend, allowed_roots=[frontend])
    diff = sandbox.git_diff()
    status = sandbox.git_status()

    assert "a.ts" in diff
    assert "SECRET_BACKEND" not in diff
    assert "b.py" not in status


def test_image_plan_a_output_safety_and_hash_registry(tmp_path: Path) -> None:
    registry = ImageRegistry()
    resp = ImageGenerationResponse(
        model="gpt-image-2.6",
        images=[GeneratedImage(data=TINY_PNG, mime_type="image/png")],
    )

    # Reject non-image extension
    with pytest.raises(CLIProxyError, match="non-image output extension"):
        registry.save_and_register(resp, prompt="p", output_path=str(tmp_path / "hack.py"))

    # Save first time succeeds
    out = tmp_path / "icon.png"
    saved = registry.save_and_register(resp, prompt="p", output_path=str(out))
    img_id = saved[0]["image_id"]
    assert out.is_file()

    # Reject accidental overwrite by default
    with pytest.raises(CLIProxyError, match="already exists"):
        registry.save_and_register(resp, prompt="p2", output_path=str(out))

    # Overwriting when explicitly allowed works, and invalidates old image_id integrity check
    other_png = TINY_PNG + b"\x00"  # still starts with PNG header, different hash
    resp2 = ImageGenerationResponse(
        model="gpt-image-2.6",
        images=[GeneratedImage(data=other_png, mime_type="image/png")],
    )
    saved2 = registry.save_and_register(resp2, prompt="p2", output_path=str(out), overwrite=True)
    assert registry.read_data_url(saved2[0]["image_id"])["data_url"].startswith("data:image/png;base64,")
    with pytest.raises(CLIProxyError, match="modified or overwritten"):
        registry.read_data_url(img_id)


def test_image_rejects_non_image_reference_and_bad_data_url(tmp_path: Path) -> None:
    text_file = tmp_path / "secret.png"
    text_file.write_text("NOT A REAL PNG FILE", encoding="utf-8")

    with pytest.raises(CLIProxyError, match="not a valid PNG, JPEG, or WebP"):
        load_reference_files([str(text_file)])

    bad_b64 = base64.b64encode(b"plain text disguised as image").decode("ascii")
    with pytest.raises(CLIProxyError, match="not a valid PNG, JPEG, or WebP"):
        decode_data_url_image("fake.png", f"data:image/png;base64,{bad_b64}")


async def test_image_rejects_untrusted_download_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/images/generations"
        return httpx.Response(
            200,
            json={"model": "gpt-image-2.6", "data": [{"url": "http://169.254.169.254/latest/meta-data/"}]},
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(CLIProxyError, match="untrusted host"):
        await client.generate_image("test")


def test_large_file_read_is_bounded_and_exact_truncation(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("2\n", encoding="utf-8")
    huge = tmp_path / "huge.bin"
    huge.write_bytes(b"a" * (MAX_READ_FILE_BYTES + 1024))

    sandbox = WorkspaceSandbox(tmp_path, allowed_roots=[tmp_path])

    # Exact cap match (2 files, cap=2) must NOT report truncated
    listed_exact = sandbox.list_files(glob_pattern="*.py", max_results=2)
    assert "truncated" not in listed_exact

    # Cap=1 with 2 files MUST report truncated
    listed_trunc = sandbox.list_files(glob_pattern="*.py", max_results=1)
    assert "truncated at 1 files" in listed_trunc

    # Oversized file must be rejected before full read
    huge_res = sandbox.read_file("huge.bin")
    assert "exceeding" in huge_res


async def test_sync_review_cancelled_and_strict_job_pruning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cliproxy_mcp import server

    (tmp_path / "x.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("CLIPROXY_BASE_URL", "http://localhost:8317/v1")

    started = asyncio.Event()

    async def hanging_agentic_chat(self, *args, **kwargs):
        started.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(CLIProxyClient, "agentic_chat", hanging_agentic_chat)

    task = asyncio.create_task(
        server.review_code(workspace_dir=str(tmp_path), model="gpt-6.3-astra", include_git_diff=False)
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    latest = server._review_jobs.list_jobs()[0]
    assert latest.status == "cancelled"

    # Strict pruning and max running concurrency
    mgr = ReviewJobManager(max_retained_finished=2, max_running=1)
    gate = asyncio.Event()

    async def wait_runner(_job: ReviewJob) -> str:
        await gate.wait()
        return "ok"

    j1 = mgr.start(
        wait_runner,
        model="m",
        protocol="openai",
        workspace_dir=str(tmp_path),
        explore_effort="low",
        final_effort="high",
        max_steps=3,
    )
    with pytest.raises(RuntimeError, match="Maximum concurrent running reviews"):
        mgr.start(
            wait_runner,
            model="m",
            protocol="openai",
            workspace_dir=str(tmp_path),
            explore_effort="low",
            final_effort="high",
            max_steps=3,
        )
    gate.set()
    await mgr.wait(j1.job_id, wait_seconds=2.0)

    # Create 3 finished sync jobs -> only 2 most recent should remain immediately after finish
    for _ in range(3):
        sj = mgr.register_sync(
            model="m",
            protocol="openai",
            workspace_dir=str(tmp_path),
            explore_effort="low",
            final_effort="high",
            max_steps=3,
        )
        sj.finish_success("done")
    assert len(mgr.list_jobs(limit=10)) == 2


async def test_compare_models_rejects_too_many_targets() -> None:
    from cliproxy_mcp.server import MAX_COMPARE_TARGETS, compare_models

    models = [f"m-{i}" for i in range(MAX_COMPARE_TARGETS + 1)]
    with pytest.raises(CLIProxyError, match="Too many models requested"):
        await compare_models(prompt="hi", models=models)


def test_preferences_invalid_schema_and_atomic_save(tmp_path: Path) -> None:
    prefs_file = tmp_path / "prefs.json"
    prefs_file.write_text(
        json.dumps(
            {
                "pinned_models": None,
                "model_settings": {
                    "bad": {"protocol": ["unhashable"], "reasoning_effort": {"x": 1}, "max_tokens": True},
                    "good": {"protocol": "anthropic", "reasoning_effort": "high", "max_tokens": 8192},
                },
            }
        ),
        encoding="utf-8",
    )

    store = PreferencesStore(prefs_file)
    loaded = store.load()
    assert loaded.pinned_models == []
    assert "bad" not in loaded.model_settings
    assert loaded.model_settings["good"] == {
        "protocol": "anthropic",
        "reasoning_effort": "high",
        "max_tokens": 8192,
    }

    # Atomic save leaves no .tmp files behind
    store.save(Preferences(pinned_models=["gpt-6.3-astra"], model_settings=loaded.model_settings))
    assert not list(tmp_path.glob("*.tmp"))
    assert store.load().pinned_models == ["gpt-6.3-astra"]


def test_timeout_rejects_non_finite_and_non_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLIPROXY_BASE_URL", "http://localhost:8317/v1")
    for bad in ("0", "-5", "nan", "inf", "-inf"):
        monkeypatch.setenv("CLIPROXY_TIMEOUT", bad)
        with pytest.raises(CLIProxyError, match="finite positive number"):
            CLIProxyConfig.from_env()
