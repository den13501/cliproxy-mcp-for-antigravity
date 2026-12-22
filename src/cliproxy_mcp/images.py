"""Image validation, safe atomic output persistence (Plan A), and thread-safe SHA-256 registry."""

from __future__ import annotations

import base64
import hashlib
import os
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from cliproxy_mcp.client import (
    MAX_SINGLE_IMAGE_BYTES,
    MAX_TOTAL_IMAGE_BYTES,
    CLIProxyError,
    ImageGenerationResponse,
    detect_image_mime,
)
from cliproxy_mcp.workspace import (
    WorkspaceSandboxError,
    get_allowed_workspace_roots,
    is_forbidden_root_dir,
    is_path_within,
)

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
EXT_BY_MIME: dict[str, set[str]] = {
    "image/png": {".png"},
    "image/jpeg": {".jpg", ".jpeg"},
    "image/webp": {".webp"},
}
MAX_REFERENCE_IMAGES = 8
MAX_REGISTERED_IMAGES = 50


def default_image_dir() -> Path:
    """Return the default directory for saving generated images."""
    override = os.environ.get("CLIPROXY_IMAGE_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".gemini" / "config" / "cliproxy_images").resolve()


def ext_for_mime(mime_type: str, fallback_format: str = "png") -> str:
    lower = mime_type.lower()
    if "jpeg" in lower or "jpg" in lower:
        return ".jpg"
    if "webp" in lower:
        return ".webp"
    if "png" in lower:
        return ".png"
    fmt = fallback_format.strip().lower().lstrip(".")
    return ".jpg" if fmt in {"jpg", "jpeg"} else f".{fmt or 'png'}"


def _check_path_allowed_for_images(resolved: Path, *, allow_image_dir: bool = True) -> None:
    """Validate path against CLIPROXY_ALLOWED_WORKSPACE_ROOTS (fail-closed) and forbidden roots."""
    if resolved == resolved.parent:
        raise CLIProxyError(f"Refusing to access filesystem root: {resolved}")

    try:
        allowed_roots = get_allowed_workspace_roots()
    except WorkspaceSandboxError as exc:
        raise CLIProxyError(str(exc)) from exc

    if allowed_roots is None:
        return

    candidates = list(allowed_roots)
    if allow_image_dir:
        candidates.append(default_image_dir())

    if not any(is_path_within(resolved, root) for root in candidates):
        raise CLIProxyError(
            f"Access denied: image path {resolved} is outside CLIPROXY_ALLOWED_WORKSPACE_ROOTS "
            f"and CLIPROXY_IMAGE_DIR."
        )


def validate_image_bytes(
    name: str,
    data: bytes,
    *,
    max_bytes: int = MAX_SINGLE_IMAGE_BYTES,
) -> str:
    """Validate image byte length and magic bytes; return detected MIME type."""
    if not data:
        raise CLIProxyError(f"Image {name!r} is empty.")
    if len(data) > max_bytes:
        raise CLIProxyError(
            f"Image {name!r} is {len(data) / (1024 * 1024):.1f} MiB, "
            f"exceeding the {max_bytes // (1024 * 1024)} MiB per-image limit."
        )
    mime = detect_image_mime(data)
    if mime is None:
        raise CLIProxyError(
            f"Rejected {name!r}: file is not a valid PNG, JPEG, or WebP image."
        )
    return mime


def load_reference_files(
    image_paths: list[str],
    *,
    mask_path: str | None = None,
) -> tuple[list[tuple[str, bytes, str]], tuple[str, bytes, str] | None]:
    """Read and strictly validate reference images and optional PNG mask under one total budget."""
    if not image_paths:
        raise CLIProxyError("image_paths cannot be empty.")
    if len(image_paths) > MAX_REFERENCE_IMAGES:
        raise CLIProxyError(
            f"Too many reference images ({len(image_paths)}); maximum is {MAX_REFERENCE_IMAGES}."
        )

    total_bytes = 0

    def _read_one(raw_path: str, *, require_png: bool = False) -> tuple[str, bytes, str]:
        nonlocal total_bytes
        raw_p = Path(raw_path).expanduser()
        if raw_p.is_symlink():
            raise CLIProxyError(f"Refusing symlink image path: {raw_path}")
        resolved = raw_p.resolve()
        _check_path_allowed_for_images(resolved, allow_image_dir=True)
        if not resolved.is_file():
            raise CLIProxyError(f"Reference image not found: {raw_path}")

        fsize = resolved.stat().st_size
        if fsize > MAX_SINGLE_IMAGE_BYTES:
            raise CLIProxyError(
                f"Image {raw_path!r} is {fsize / (1024 * 1024):.1f} MiB, "
                f"exceeding the {MAX_SINGLE_IMAGE_BYTES // (1024 * 1024)} MiB limit."
            )
        total_bytes += fsize
        if total_bytes > MAX_TOTAL_IMAGE_BYTES:
            raise CLIProxyError(
                f"Total reference + mask image payload exceeds {MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MiB."
            )

        data = resolved.read_bytes()
        mime = validate_image_bytes(resolved.name, data)
        if require_png and mime != "image/png":
            raise CLIProxyError(
                f"Mask {raw_path!r} must be a PNG image (detected {mime})."
            )
        return (resolved.name, data, mime)

    loaded = [_read_one(p) for p in image_paths]
    mask_tuple: tuple[str, bytes, str] | None = None
    if mask_path and mask_path.strip():
        mask_tuple = _read_one(mask_path, require_png=True)
    return loaded, mask_tuple


def decode_data_url_image(name: str, data_url: str) -> tuple[str, bytes, str]:
    """Decode and strictly validate a base64 data URL image from the MCP App UI."""
    raw = data_url.strip()
    b64_part = raw
    if raw.startswith("data:"):
        _, sep, body = raw.partition(",")
        if not sep:
            raise CLIProxyError(f"Invalid data URL for reference image {name!r}.")
        b64_part = body

    max_b64_len = int(MAX_SINGLE_IMAGE_BYTES * 4 / 3) + 64
    if len(b64_part) > max_b64_len:
        raise CLIProxyError(
            f"Reference image {name!r} exceeds the {MAX_SINGLE_IMAGE_BYTES // (1024 * 1024)} MiB limit."
        )

    try:
        img_bytes = base64.b64decode(b64_part, validate=True)
    except Exception as exc:
        raise CLIProxyError(f"Invalid base64 image payload for {name!r}: {exc}") from exc

    mime = validate_image_bytes(name or "reference.png", img_bytes)
    return (name or "reference.png", img_bytes, mime)


def _resolve_output_target(
    *,
    output_path: str | None,
    detected_mime: str,
    ext: str,
    timestamp: str,
    image_id: str,
    index: int,
    total: int,
    overwrite: bool,
) -> Path:
    """Resolve and validate an output path under Plan A rules (without creating files yet)."""
    if not output_path or not output_path.strip():
        suffix = f"_{index}" if total > 1 else ""
        base_dir = default_image_dir()
        if is_forbidden_root_dir(base_dir):
            raise CLIProxyError(f"Refusing to write images directly into {base_dir}.")
        _check_path_allowed_for_images(base_dir, allow_image_dir=True)
        return (base_dir / f"{timestamp}_{image_id}{suffix}{ext}").resolve()

    raw_str = output_path.strip()
    raw_target = Path(raw_str).expanduser()

    is_dir_hint = raw_str.endswith(("/", "\\")) or (raw_target.exists() and raw_target.is_dir())
    if is_dir_hint:
        target_dir = raw_target.resolve()
        if is_forbidden_root_dir(target_dir):
            raise CLIProxyError(f"Refusing to write images directly into {target_dir}.")
        _check_path_allowed_for_images(target_dir, allow_image_dir=True)
        return (target_dir / f"{timestamp}_{image_id}{ext}").resolve()

    if not raw_target.suffix:
        raw_target = raw_target.with_suffix(ext)
    else:
        chosen_ext = raw_target.suffix.lower()
        if chosen_ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise CLIProxyError(
                f"Refusing non-image output extension {raw_target.suffix!r}. "
                f"Allowed extensions: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}."
            )
        valid_exts_for_mime = EXT_BY_MIME.get(detected_mime, ALLOWED_IMAGE_EXTENSIONS)
        if chosen_ext not in valid_exts_for_mime:
            raise CLIProxyError(
                f"Output extension {chosen_ext!r} does not match generated image format "
                f"({detected_mime}, expected {'/'.join(sorted(valid_exts_for_mime))})."
            )

    if total > 1:
        raw_target = raw_target.with_name(f"{raw_target.stem}_{index}{raw_target.suffix}")

    if raw_target.is_symlink():
        raise CLIProxyError(f"Refusing to write through symlink output path: {output_path}")

    parent_resolved = raw_target.parent.resolve()
    if is_forbidden_root_dir(parent_resolved):
        raise CLIProxyError(f"Refusing to write images directly into {parent_resolved}.")
    candidate = (parent_resolved / raw_target.name).resolve()
    _check_path_allowed_for_images(candidate, allow_image_dir=True)

    if candidate.exists() and not overwrite:
        raise CLIProxyError(
            f"Output file already exists: {candidate}. "
            "Pass overwrite=True to replace it or choose a different output_path."
        )

    return candidate


def _write_bytes_safely(target: Path, data: bytes, *, overwrite: bool) -> None:
    """Write image bytes safely: exclusive create when overwrite=False, atomic replace when True."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        created = False
        try:
            with target.open("xb") as fh:
                created = True
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        except FileExistsError as exc:
            raise CLIProxyError(
                f"Output file already exists: {target}. "
                "Pass overwrite=True to replace it or choose a different output_path."
            ) from exc
        except Exception:
            if created:
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        return

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.stem}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class ImageRegistry:
    """Thread-safe session-scoped registry of generated images with SHA-256 verification."""

    def __init__(self, max_entries: int = MAX_REGISTERED_IMAGES) -> None:
        self._max_entries = max_entries
        self._records: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()

    def save_and_register(
        self,
        resp: ImageGenerationResponse,
        *,
        prompt: str,
        output_path: str | None = None,
        overwrite: bool = False,
        elapsed: float = 0.0,
    ) -> list[dict[str, Any]]:
        total = len(resp.images)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Serialize disk transaction + pre-validation so concurrent batches never race on paths/rollback
        with self._io_lock:
            # Phase 1: pre-validate entire batch before writing any file to disk
            planned: list[tuple[str, Path, bytes, str, Any]] = []
            total_batch_bytes = 0
            seen_targets: set[Path] = set()

            for idx, img in enumerate(resp.images, start=1):
                detected_mime = validate_image_bytes(f"generated_{idx}", img.data)
                total_batch_bytes += len(img.data)
                if total_batch_bytes > MAX_TOTAL_IMAGE_BYTES:
                    raise CLIProxyError(
                        f"Total generated image batch exceeds {MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MiB."
                    )
                ext = ext_for_mime(detected_mime, resp.output_format)
                image_id = uuid.uuid4().hex[:10]
                target = _resolve_output_target(
                    output_path=output_path,
                    detected_mime=detected_mime,
                    ext=ext,
                    timestamp=timestamp,
                    image_id=image_id,
                    index=idx,
                    total=total,
                    overwrite=overwrite,
                )
                if target in seen_targets:
                    raise CLIProxyError(f"Duplicate output target in batch: {target}")
                seen_targets.add(target)
                planned.append((image_id, target, img.data, detected_mime, img))

            # Phase 2: write all files (rollback only files matching this transaction's hash on error)
            written_new_files: list[tuple[Path, str]] = []
            new_records: list[dict[str, Any]] = []
            try:
                for image_id, target, data, detected_mime, img in planned:
                    existed_before = target.exists()
                    digest = hashlib.sha256(data).hexdigest()
                    _write_bytes_safely(target, data, overwrite=overwrite)
                    if not existed_before:
                        written_new_files.append((target, digest))
                    new_records.append(
                        {
                            "image_id": image_id,
                            "path": str(target),
                            "mime_type": detected_mime,
                            "bytes": len(data),
                            "sha256": digest,
                            "model": resp.model,
                            "size": resp.size,
                            "quality": resp.quality,
                            "background": resp.background,
                            "elapsed": round(elapsed, 2),
                            "prompt": prompt,
                            "revised_prompt": img.revised_prompt,
                        }
                    )
            except Exception:
                for created_path, expected_digest in written_new_files:
                    try:
                        if created_path.is_file():
                            actual = hashlib.sha256(created_path.read_bytes()).hexdigest()
                            if actual == expected_digest:
                                created_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise

            # Phase 3: atomically commit all records to the registry under lock
            with self._lock:
                for rec in new_records:
                    self._records[rec["image_id"]] = rec
                while len(self._records) > self._max_entries:
                    oldest = next(iter(self._records))
                    self._records.pop(oldest, None)

        return [self._public_record(rec) for rec in new_records]

    @staticmethod
    def _public_record(record: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in record.items() if k != "sha256"}

    def recent(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            values = list(self._records.values())
        return [self._public_record(r) for r in reversed(values)][:limit]

    def read_verified_bytes(self, image_id: str) -> tuple[Path, bytes, str]:
        """Read bytes for `image_id` after verifying disk file matches recorded SHA-256."""
        with self._lock:
            rec = self._records.get(image_id.strip())
            rec_copy = dict(rec) if rec is not None else None
        if rec_copy is None:
            raise CLIProxyError(f"Image not found in session registry: {image_id!r}")
        p = Path(rec_copy["path"])
        if p.is_symlink() or not p.is_file():
            raise CLIProxyError(f"Image file missing or invalid on disk: {p}")
        if p.stat().st_size > MAX_SINGLE_IMAGE_BYTES:
            raise CLIProxyError(f"Image file on disk exceeds size limit: {p}")
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != rec_copy["sha256"]:
            raise CLIProxyError(
                f"Image {image_id!r} on disk was modified or overwritten since generation; "
                "refusing to serve stale preview."
            )
        mime = validate_image_bytes(p.name, data)
        return p, data, mime

    def read_data_url(self, image_id: str) -> dict[str, Any]:
        p, data, mime = self.read_verified_bytes(image_id)
        b64 = base64.b64encode(data).decode("ascii")
        return {
            "image_id": image_id,
            "path": str(p),
            "mime_type": mime,
            "data_url": f"data:{mime};base64,{b64}",
        }
