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

    with pytest.raises(CLIProxyError, match="untrusted origin"):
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


def test_allowed_workspace_roots_fail_closed_on_invalid_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_repo = tmp_path / "repo"
    real_repo.mkdir()
    missing = tmp_path / "does_not_exist_typo"
    monkeypatch.setenv("CLIPROXY_ALLOWED_WORKSPACE_ROOTS", str(missing))

    with pytest.raises(WorkspaceSandboxError, match="Failing closed"):
        WorkspaceSandbox(real_repo)

    img = tmp_path / "a.png"
    img.write_bytes(TINY_PNG)
    with pytest.raises(CLIProxyError, match="Failing closed"):
        load_reference_files([str(img)])


def test_git_diff_excludes_tracked_sensitive_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True, capture_output=True)

    (repo / "app.py").write_text("v = 1\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=old\n", encoding="utf-8")
    (repo / ".env.local").write_text("LOCAL_SECRET=old\n", encoding="utf-8")
    (repo / ".env.example").write_text("EXAMPLE=old\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    (repo / "app.py").write_text("v = 2\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=super_secret_new\n", encoding="utf-8")
    (repo / ".env.local").write_text("LOCAL_SECRET=local_secret_new\n", encoding="utf-8")
    (repo / ".env.example").write_text("EXAMPLE=new_placeholder\n", encoding="utf-8")

    sandbox = WorkspaceSandbox(repo, allowed_roots=[repo])
    diff = sandbox.git_diff()
    status = sandbox.git_status()

    assert "app.py" in diff
    assert "new_placeholder" in diff
    assert "super_secret_new" not in diff
    assert "local_secret_new" not in diff
    assert ".env\n" not in status
    assert ".env.local" not in status

    with pytest.raises(WorkspaceSandboxError, match="sensitive file"):
        sandbox.git_diff(paths=[".env"])


def test_git_hard_timeout_even_when_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox = WorkspaceSandbox(tmp_path, allowed_roots=[tmp_path])

    class SilentHangingProc:
        def __init__(self, *args, **kwargs):
            import io

            self.killed = False
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired(cmd=["git"], timeout=timeout or 1)
            return -9

        def kill(self):
            self.killed = True

    monkeypatch.setattr(subprocess, "Popen", SilentHangingProc)
    out = sandbox._run_git(["diff"], timeout_seconds=0.05)
    assert out == "(git command timed out)"


async def test_image_download_origin_port_and_redirect_rejected() -> None:
    # Different port on same hostname must be rejected
    def handler_diff_port(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"model": "gpt-image-2.6", "data": [{"url": "http://localhost:9999/img.png"}]},
        )

    client1 = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler_diff_port),
    )
    with pytest.raises(CLIProxyError, match="untrusted origin"):
        await client1.generate_image("test")

    # Redirect on trusted origin must be rejected
    def handler_redirect(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/images/generations":
            return httpx.Response(
                200,
                json={"model": "gpt-image-2.6", "data": [{"url": "http://localhost:8317/img.png"}]},
            )
        return httpx.Response(302, headers={"location": "http://169.254.169.254/secret"})

    client2 = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler_redirect),
    )
    with pytest.raises(CLIProxyError, match="Refusing redirect"):
        await client2.generate_image("test")


def test_image_batch_prevalidation_ext_mismatch_and_mask_png(tmp_path: Path) -> None:
    registry = ImageRegistry()

    # Extension-MIME mismatch: PNG bytes saved as .jpg must be rejected
    resp_png = ImageGenerationResponse(
        model="gpt-image-2.6",
        images=[GeneratedImage(data=TINY_PNG, mime_type="image/png")],
    )
    with pytest.raises(CLIProxyError, match="does not match generated image format"):
        registry.save_and_register(resp_png, prompt="p", output_path=str(tmp_path / "wrong.jpg"))

    # Multi-image batch where 2nd image is invalid must NOT leave 1st image written on disk
    bad_batch = ImageGenerationResponse(
        model="gpt-image-2.6",
        images=[
            GeneratedImage(data=TINY_PNG, mime_type="image/png"),
            GeneratedImage(data=b"not-a-valid-image-payload", mime_type="image/png"),
        ],
    )
    with pytest.raises(CLIProxyError, match="not a valid PNG"):
        registry.save_and_register(bad_batch, prompt="p", output_path=str(tmp_path / "batch.png"))
    assert not (tmp_path / "batch_1.png").exists()

    # Mask must be PNG (JPEG mask must be rejected)
    ref_png = tmp_path / "ref.png"
    ref_png.write_bytes(TINY_PNG)
    jpeg_mask = tmp_path / "mask.jpg"
    jpeg_mask.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)
    with pytest.raises(CLIProxyError, match="must be a PNG"):
        load_reference_files([str(ref_png)], mask_path=str(jpeg_mask))


async def test_manager_cancel_truly_cancels_sync_review_and_prunes_by_finished_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cliproxy_mcp import server
    from cliproxy_mcp.jobs import _append_capped

    # Exact capped buffer length
    capped = _append_capped("a" * 50, "b" * 50, limit=60)
    assert len(capped) <= 60

    # Sync review cancelled via manager must cancel the real running task!
    (tmp_path / "z.py").write_text("z = 1\n", encoding="utf-8")
    monkeypatch.setenv("CLIPROXY_BASE_URL", "http://localhost:8317/v1")

    started = asyncio.Event()
    cancelled_inside = asyncio.Event()

    async def hanging_chat(self, *args, **kwargs):
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled_inside.set()
            raise

    monkeypatch.setattr(CLIProxyClient, "agentic_chat", hanging_chat)
    sync_task = asyncio.create_task(
        server.review_code(workspace_dir=str(tmp_path), model="gpt-6.3-astra", include_git_diff=False)
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)

    running_job = server._review_jobs.list_jobs()[0]
    assert running_job.status == "running"
    server._review_jobs.cancel(running_job.job_id)

    with pytest.raises(asyncio.CancelledError):
        await sync_task
    assert cancelled_inside.is_set()
    assert running_job.status == "cancelled"

    # Pruning must keep the most recently FINISHED jobs, not most recently created
    mgr = ReviewJobManager(max_retained_finished=2, max_running=5)
    long_job = mgr.register_sync(
        model="m", protocol="openai", workspace_dir=str(tmp_path), explore_effort="low", final_effort="high", max_steps=2
    )
    short1 = mgr.register_sync(
        model="m", protocol="openai", workspace_dir=str(tmp_path), explore_effort="low", final_effort="high", max_steps=2
    )
    short2 = mgr.register_sync(
        model="m", protocol="openai", workspace_dir=str(tmp_path), explore_effort="low", final_effort="high", max_steps=2
    )
    short1.finish_success("s1")
    await asyncio.sleep(0.01)
    short2.finish_success("s2")
    await asyncio.sleep(0.01)
    long_job.finish_success("long")  # created first, finished LAST -> must NOT be evicted!

    remaining_ids = {j.job_id for j in mgr.list_jobs(limit=10)}
    assert long_job.job_id in remaining_ids
    assert short2.job_id in remaining_ids
    assert short1.job_id not in remaining_ids


def test_preferences_non_utf8_and_long_line_read(tmp_path: Path) -> None:
    bad_prefs = tmp_path / "bad_prefs.json"
    bad_prefs.write_bytes(b"\xff\xfe\x00invalid-utf8")
    assert PreferencesStore(bad_prefs).load().pinned_models == []

    long_file = tmp_path / "long.txt"
    long_file.write_text("X" * 40_000 + "\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(tmp_path, allowed_roots=[tmp_path])
    out = sandbox.read_file("long.txt", start_line=1, end_line=1)
    assert "1: XXXX" in out
    assert "truncated by character limit" in out


def test_combined_diff_filters_sensitive_files_and_fails_closed() -> None:
    from cliproxy_mcp.workspace import _filter_sensitive_git_diff

    combined = "\n".join(
        [
            "diff --cc .env.local",
            "index 111,222..333",
            "--- a/.env.local",
            "+++ b/.env.local",
            "++SECRET_CONFLICT=leaked",
            "diff --combined src/app.py",
            "+++ b/src/app.py",
            "++SAFE_CODE=1",
            "diff --unknown-format weird",
            "+SHOULD_BE_DROPPED",
        ]
    )
    filtered = _filter_sensitive_git_diff(combined)
    assert "SECRET_CONFLICT" not in filtered
    assert "SHOULD_BE_DROPPED" not in filtered
    assert "SAFE_CODE=1" in filtered


def test_default_image_dir_rejects_home_dir_and_list_jobs_orders_by_finished_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLIPROXY_IMAGE_DIR", str(Path.home()))
    registry = ImageRegistry()
    resp = ImageGenerationResponse(
        model="gpt-image-2.6",
        images=[GeneratedImage(data=TINY_PNG, mime_type="image/png")],
    )
    with pytest.raises(CLIProxyError, match="Refusing to write images directly"):
        registry.save_and_register(resp, prompt="test")

    # Verify list_jobs places most recently finished job first among finished jobs
    mgr = ReviewJobManager(max_retained_finished=10, max_running=5)
    j_old = mgr.register_sync(
        model="m", protocol="openai", workspace_dir=str(tmp_path), explore_effort="low", final_effort="high", max_steps=1
    )
    j_new = mgr.register_sync(
        model="m", protocol="openai", workspace_dir=str(tmp_path), explore_effort="low", final_effort="high", max_steps=1
    )
    j_new.finish_success("first_done")
    j_old.finish_success("second_done")
    ordered_ids = [j.job_id for j in mgr.list_jobs()]
    assert ordered_ids[0] == j_old.job_id
