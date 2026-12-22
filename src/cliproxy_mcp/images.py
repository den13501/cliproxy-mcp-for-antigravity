"""Image validation, safe output persistence (Plan A), and hash-verified session registry."""

from __future__ import annotations

import base64
import hashlib
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from cliproxy_mcp.client import CLIProxyError, ImageGenerationResponse
from cliproxy_mcp.workspace import (
    get_allowed_workspace_roots,
    is_forbidden_root_dir,
    is_path_within,
)

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_REFERENCE_IMAGES = 8
MAX_SINGLE_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB
MAX_TOTAL_IMAGE_BYTES = 40 * 1024 * 1024  # 40 MiB
MAX_REGISTERED_IMAGES = 50


def default_image_dir() -> Path:
    """Return the default directory for saving generated images."""
    override = os.environ.get("CLIPROXY_IMAGE_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".gemini" / "config" / "cliproxy_images").resolve()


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
    """Validate path against CLIPROXY_ALLOWED_WORKSPACE_ROOTS (if configured) and forbidden roots."""
    if is_forbidden_root_dir(resolved) or is_forbidden_root_dir(resolved.parent):
        if resolved == resolved.parent:
            raise CLIProxyError(f"Refusing to access filesystem root: {resolved}")

    allowed_roots = get_allowed_workspace_roots()
    if not allowed_roots:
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


def load_reference_files(image_paths: list[str]) -> list[tuple[str, bytes, str]]:
    """Read and strictly validate 1..MAX_REFERENCE_IMAGES local reference images."""
    if not image_paths:
        raise CLIProxyError("image_paths cannot be empty.")
    if len(image_paths) > MAX_REFERENCE_IMAGES:
        raise CLIProxyError(
            f"Too many reference images ({len(image_paths)}); maximum is {MAX_REFERENCE_IMAGES}."
        )

    loaded: list[tuple[str, bytes, str]] = []
    total_bytes = 0
    for raw_path in image_paths:
        raw_p = Path(raw_path).expanduser()
        if raw_p.is_symlink():
            raise CLIProxyError(f"Refusing symlink reference image: {raw_path}")
        resolved = raw_p.resolve()
        _check_path_allowed_for_images(resolved, allow_image_dir=True)
        if not resolved.is_file():
            raise CLIProxyError(f"Reference image not found: {raw_path}")

        fsize = resolved.stat().st_size
        if fsize > MAX_SINGLE_IMAGE_BYTES:
            raise CLIProxyError(
                f"Reference image {raw_path!r} is {fsize / (1024 * 1024):.1f} MiB, "
                f"exceeding the {MAX_SINGLE_IMAGE_BYTES // (1024 * 1024)} MiB limit."
            )
        total_bytes += fsize
        if total_bytes > MAX_TOTAL_IMAGE_BYTES:
            raise CLIProxyError(
                f"Total reference image payload exceeds {MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MiB."
            )

        data = resolved.read_bytes()
        mime = validate_image_bytes(resolved.name, data)
        loaded.append((resolved.name, data, mime))
    return loaded


def decode_data_url_image(name: str, data_url: str) -> tuple[str, bytes, str]:
    """Decode and strictly validate a base64 data URL image from the MCP App UI."""
    raw = data_url.strip()
    b64_part = raw
    if raw.startswith("data:"):
        _, sep, body = raw.partition(",")
        if not sep:
            raise CLIProxyError(f"Invalid data URL for reference image {name!r}.")
        b64_part = body

    # Quick pre-check before allocating full decoded bytes (base64 is ~4/3 of binary size)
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
    ext: str,
    timestamp: str,
    image_id: str,
    index: int,
    total: int,
    overwrite: bool,
) -> Path:
    """Resolve and validate an output path under Plan A rules."""
    if not output_path or not output_path.strip():
        suffix = f"_{index}" if total > 1 else ""
        base_dir = default_image_dir()
        base_dir.mkdir(parents=True, exist_ok=True)
        return (base_dir / f"{timestamp}_{image_id}{suffix}{ext}").resolve()

    raw_str = output_path.strip()
    raw_target = Path(raw_str).expanduser()

    is_dir_hint = raw_str.endswith(("/", "\\")) or (raw_target.exists() and raw_target.is_dir())
    if is_dir_hint:
        target_dir = raw_target.resolve()
        if is_forbidden_root_dir(target_dir):
            raise CLIProxyError(f"Refusing to write images directly into {target_dir}.")
        _check_path_allowed_for_images(target_dir, allow_image_dir=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        return (target_dir / f"{timestamp}_{image_id}{ext}").resolve()

    if not raw_target.suffix:
        raw_target = raw_target.with_suffix(ext)
    elif raw_target.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise CLIProxyError(
            f"Refusing non-image output extension {raw_target.suffix!r}. "
            f"Allowed extensions: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}."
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

    parent_resolved.mkdir(parents=True, exist_ok=True)
    return candidate


class ImageRegistry:
    """Session-scoped registry of generated images with SHA-256 integrity verification."""

    def __init__(self, max_entries: int = MAX_REGISTERED_IMAGES) -> None:
        self._max_entries = max_entries
        self._records: dict[str, dict[str, Any]] = {}

    def save_and_register(
        self,
        resp: ImageGenerationResponse,
        *,
        prompt: str,
        output_path: str | None = None,
        overwrite: bool = False,
        elapsed: float = 0.0,
    ) -> list[dict[str, Any]]:
        saved_items: list[dict[str, Any]] = []
        total = len(resp.images)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for idx, img in enumerate(resp.images, start=1):
            detected_mime = validate_image_bytes(f"generated_{idx}", img.data)
            ext = ext_for_mime(detected_mime, resp.output_format)
            image_id = uuid.uuid4().hex[:10]

            target = _resolve_output_target(
                output_path=output_path,
                ext=ext,
                timestamp=timestamp,
                image_id=image_id,
                index=idx,
                total=total,
                overwrite=overwrite,
            )

            mode = "wb" if overwrite else "xb"
            try:
                with target.open(mode) as fh:
                    fh.write(img.data)
            except FileExistsError as exc:
                raise CLIProxyError(
                    f"Output file already exists: {target}. "
                    "Pass overwrite=True to replace it or choose a different output_path."
                ) from exc

            digest = hashlib.sha256(img.data).hexdigest()
            record = {
                "image_id": image_id,
                "path": str(target),
                "mime_type": detected_mime,
                "bytes": len(img.data),
                "sha256": digest,
                "model": resp.model,
                "size": resp.size,
                "quality": resp.quality,
                "background": resp.background,
                "elapsed": round(elapsed, 2),
                "prompt": prompt,
                "revised_prompt": img.revised_prompt,
            }
            self._records[image_id] = record
            while len(self._records) > self._max_entries:
                oldest = next(iter(self._records))
                self._records.pop(oldest, None)

            saved_items.append(self._public_record(record))

        return saved_items

    @staticmethod
    def _public_record(record: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in record.items() if k != "sha256"}

    def recent(self, limit: int = 12) -> list[dict[str, Any]]:
        return [self._public_record(r) for r in reversed(list(self._records.values()))][:limit]

    def read_verified_bytes(self, image_id: str) -> tuple[Path, bytes, str]:
        """Read bytes for `image_id` after verifying disk file matches recorded SHA-256."""
        rec = self._records.get(image_id.strip())
        if rec is None:
            raise CLIProxyError(f"Image not found in session registry: {image_id!r}")
        p = Path(rec["path"])
        if p.is_symlink() or not p.is_file():
            raise CLIProxyError(f"Image file missing or invalid on disk: {p}")
        if p.stat().st_size > MAX_SINGLE_IMAGE_BYTES:
            raise CLIProxyError(f"Image file on disk exceeds size limit: {p}")
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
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
