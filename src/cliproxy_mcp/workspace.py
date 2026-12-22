"""Read-only workspace sandbox tools for agentic code review."""

from __future__ import annotations

import fnmatch
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "target",
    "out",
}

SENSITIVE_BASENAME_PATTERNS = (
    ".env",
    ".env.*",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.kdbx",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "byok-secrets.json",
)

ALLOWED_ENV_EXAMPLES = {
    ".env.example",
    ".env.sample",
    ".env.template",
    ".env.dist",
}

# Git exclusion pathspecs for definite secret patterns (paired with exact post-filtering)
GIT_SENSITIVE_EXCLUDES = (
    ":(exclude,glob).env",
    ":(exclude,glob)**/.env",
    ":(exclude,glob)*.pem",
    ":(exclude,glob)**/*.pem",
    ":(exclude,glob)*.key",
    ":(exclude,glob)**/*.key",
    ":(exclude,glob)*.p12",
    ":(exclude,glob)**/*.p12",
    ":(exclude,glob)*.pfx",
    ":(exclude,glob)**/*.pfx",
    ":(exclude,glob)*.kdbx",
    ":(exclude,glob)**/*.kdbx",
    ":(exclude,glob)id_rsa",
    ":(exclude,glob)**/id_rsa",
    ":(exclude,glob)id_dsa",
    ":(exclude,glob)**/id_dsa",
    ":(exclude,glob)id_ecdsa",
    ":(exclude,glob)**/id_ecdsa",
    ":(exclude,glob)id_ed25519",
    ":(exclude,glob)**/id_ed25519",
    ":(exclude,glob).npmrc",
    ":(exclude,glob)**/.npmrc",
    ":(exclude,glob).pypirc",
    ":(exclude,glob)**/.pypirc",
    ":(exclude,glob).netrc",
    ":(exclude,glob)**/.netrc",
    ":(exclude,glob)byok-secrets.json",
    ":(exclude,glob)**/byok-secrets.json",
)

MAX_READ_LINES = 400
MAX_READ_CHARS = 32_000
MAX_READ_FILE_BYTES = 4 * 1024 * 1024  # 4 MiB per read_file target
MAX_DIFF_CHARS = 48_000
MAX_SEARCH_FILE_BYTES = 512_000
MAX_SEARCH_FILES = 2_000
MAX_SEARCH_TOTAL_BYTES = 25 * 1024 * 1024  # 25 MiB per search call
MAX_SEARCH_SECONDS = 8.0
DEFAULT_GIT_TIMEOUT_SECONDS = 15.0


READONLY_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": (
            "List files in the workspace (relative paths). "
            "Use this to discover project structure, tests, or related modules."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "subdir": {
                    "type": "string",
                    "description": "Optional relative subdirectory to list (default: workspace root).",
                },
                "glob_pattern": {
                    "type": "string",
                    "description": "Optional filename/path glob filter (e.g. '*.py', '*auth*').",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of paths to return (default: 150).",
                },
            },
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read a text file from the workspace with line numbers. "
            "Use start_line and end_line for large files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file inside the workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based starting line number (default: 1).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-based inclusive ending line number (default: start_line + 399).",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "search_code",
        "description": (
            "Search for a literal text substring across text files in the workspace. "
            "Use this to find callers, symbol definitions, imports, or similar patterns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Literal text substring to search for.",
                },
                "subdir": {
                    "type": "string",
                    "description": "Optional relative subdirectory to restrict the search.",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Whether search is case-sensitive (default: false).",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matching lines to return (default: 50).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "git_diff",
        "description": (
            "Inspect git diff scoped to the workspace directory (sensitive files excluded). "
            "Useful to check uncommitted changes, staged changes, or diff against a specific git ref."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "staged": {
                    "type": "boolean",
                    "description": "If true, inspect staged changes (`git diff --cached`).",
                },
                "ref": {
                    "type": "string",
                    "description": "Optional git ref/range to diff against (e.g. 'HEAD~1', 'main...HEAD').",
                },
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional relative file paths to limit the diff.",
                },
            },
        },
    },
]


class WorkspaceSandboxError(ValueError):
    """Raised when a workspace path is invalid, unauthorized, or escapes the sandbox root."""


def allow_sensitive_files() -> bool:
    raw = os.environ.get("CLIPROXY_ALLOW_SENSITIVE_FILES", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def is_path_within(path: Path, parent: Path) -> bool:
    """Return True if `path` equals or is a descendant of `parent`."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def is_forbidden_root_dir(resolved: Path) -> bool:
    """Reject mounting a filesystem root (e.g. C:\\, /) or the bare user Home directory."""
    if resolved == resolved.parent:
        return True
    try:
        if resolved == Path.home().resolve():
            return True
    except RuntimeError:
        pass
    return False


def get_allowed_workspace_roots() -> list[Path] | None:
    """Parse `CLIPROXY_ALLOWED_WORKSPACE_ROOTS` (fail-closed when set).

    Returns:
        - `None` if `CLIPROXY_ALLOWED_WORKSPACE_ROOTS` is unset or empty.
        - Non-empty list of valid resolved directories if configured.
    Raises:
        WorkspaceSandboxError if the env var is set but resolves to zero valid directories.
    """
    raw = os.environ.get("CLIPROXY_ALLOWED_WORKSPACE_ROOTS")
    if raw is None or not raw.strip():
        return None

    roots: list[Path] = []
    invalid_entries: list[str] = []
    for entry in raw.split(os.pathsep):
        cleaned = entry.strip()
        if not cleaned:
            continue
        p = Path(cleaned).expanduser().resolve()
        if not p.is_dir() or is_forbidden_root_dir(p):
            invalid_entries.append(cleaned)
            continue
        roots.append(p)

    if not roots:
        raise WorkspaceSandboxError(
            "CLIPROXY_ALLOWED_WORKSPACE_ROOTS is configured but contains no valid directories "
            f"(invalid entries: {invalid_entries!r}). Failing closed."
        )
    return roots


def is_sensitive_file(path: Path) -> bool:
    """Return True if `path` matches common secret/credential filenames (unless opted in)."""
    if allow_sensitive_files():
        return False

    name = path.name.lower()
    if name in ALLOWED_ENV_EXAMPLES:
        return False
    for pat in SENSITIVE_BASENAME_PATTERNS:
        if fnmatch.fnmatch(name, pat):
            return True
    parts_lower = {part.lower() for part in path.parts}
    if ".ssh" in parts_lower or ".aws" in parts_lower:
        return True
    return False


def _filter_sensitive_git_diff(diff_text: str) -> str:
    """Remove diff sections belonging to sensitive files (supports --git, --cc, --combined; fail-closed)."""
    if allow_sensitive_files() or not diff_text or diff_text.startswith("("):
        return diff_text

    sections: list[str] = []
    current_lines: list[str] = []
    skip_current = False

    def _check_header(header_line: str) -> bool:
        if header_line.startswith("diff --git "):
            parts = header_line.split(" ")
            if len(parts) < 4:
                return True  # fail-closed on malformed header
            for token in parts[2:]:
                cleaned = token.strip().strip('"')
                if cleaned.startswith(("a/", "b/")):
                    cleaned = cleaned[2:]
                if cleaned and is_sensitive_file(Path(cleaned)):
                    return True
            return False

        if header_line.startswith(("diff --cc ", "diff --combined ")):
            path_part = header_line.split(" ", 2)[2].strip().strip('"')
            if not path_part:
                return True  # fail-closed
            return is_sensitive_file(Path(path_part))

        # Unknown diff header format -> fail-closed
        return True

    for line in diff_text.splitlines():
        if line.startswith("diff --"):
            if current_lines and not skip_current:
                sections.append("\n".join(current_lines))
            current_lines = [line]
            skip_current = _check_header(line)
        else:
            current_lines.append(line)

    if current_lines and not skip_current:
        sections.append("\n".join(current_lines))

    return "\n".join(sections).strip() or "(no output)"


def _filter_sensitive_git_status(status_text: str) -> str:
    """Remove sensitive file entries from `git status --short` output."""
    if allow_sensitive_files() or not status_text or status_text.startswith("("):
        return status_text

    kept: list[str] = []
    for line in status_text.splitlines():
        parts = line.strip().split(None, 1)
        path_part = parts[1].strip() if len(parts) == 2 else ""
        candidates = [p.strip().strip('"') for p in path_part.split("->")]
        if any(c and is_sensitive_file(Path(c)) for c in candidates):
            continue
        kept.append(line)
    return "\n".join(kept).rstrip() or "(no output)"


class WorkspaceSandbox:
    """Read-only file and git inspector locked to a single authorized workspace root directory."""

    def __init__(self, root: str | Path, *, allowed_roots: list[Path] | None = None) -> None:
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise WorkspaceSandboxError(f"Workspace directory does not exist: {root}")
        if is_forbidden_root_dir(resolved):
            raise WorkspaceSandboxError(
                f"Access denied: refusing to mount filesystem root or home directory ({resolved})."
            )

        effective_allowed = (
            allowed_roots if allowed_roots is not None else get_allowed_workspace_roots()
        )
        if effective_allowed is not None:
            if not effective_allowed or not any(
                is_path_within(resolved, allowed) for allowed in effective_allowed
            ):
                raise WorkspaceSandboxError(
                    f"Access denied: workspace {resolved} is outside CLIPROXY_ALLOWED_WORKSPACE_ROOTS."
                )
        self.root = resolved

    def _resolve_safe(self, rel_path: str, *, allow_sensitive: bool = False) -> Path:
        raw = rel_path.strip()
        if not raw:
            return self.root
        candidate = Path(raw)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceSandboxError(
                f"Access denied: path {rel_path!r} is outside workspace root."
            ) from exc

        if not allow_sensitive and resolved != self.root and is_sensitive_file(resolved):
            raise WorkspaceSandboxError(
                f"Access denied: refusing to read sensitive file {self._to_rel(resolved)!r}."
            )
        return resolved

    def _to_rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def list_files(
        self,
        subdir: str = "",
        glob_pattern: str | None = None,
        max_results: int = 150,
    ) -> str:
        base = self._resolve_safe(subdir, allow_sensitive=True)
        if not base.is_dir():
            return f"Error: directory not found: {subdir or '.'}"

        cap = max(1, min(int(max_results or 150), 500))
        results: list[str] = []
        truncated = False

        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in IGNORED_DIRS and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                if full.is_symlink():
                    continue
                try:
                    resolved = self._resolve_safe(self._to_rel(full))
                except WorkspaceSandboxError:
                    continue
                if not resolved.is_file():
                    continue
                rel = self._to_rel(resolved)
                if glob_pattern and not (
                    fnmatch.fnmatch(fname, glob_pattern) or fnmatch.fnmatch(rel, glob_pattern)
                ):
                    continue
                if len(results) >= cap:
                    truncated = True
                    break
                results.append(rel)
            if truncated:
                break

        if not results:
            return "(no matching files)"
        output = "\n".join(results)
        if truncated:
            output += f"\n... (truncated at {cap} files)"
        return output

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> str:
        target = self._resolve_safe(path)
        if not target.is_file():
            return f"Error: file not found: {path}"

        try:
            file_size = target.stat().st_size
        except OSError as exc:
            return f"Error reading {path}: {exc}"

        if file_size > MAX_READ_FILE_BYTES:
            return (
                f"Error: {self._to_rel(target)} is {file_size / (1024 * 1024):.1f} MiB, "
                f"exceeding the {MAX_READ_FILE_BYTES // (1024 * 1024)} MiB single-file read limit."
            )

        start = max(1, int(start_line or 1))
        if end_line is None:
            requested_end = start + MAX_READ_LINES - 1
        else:
            requested_end = min(max(start, int(end_line)), start + MAX_READ_LINES - 1)

        selected: list[str] = []
        total_lines = 0
        char_count = 0
        truncated_by_chars = False

        try:
            with target.open("r", encoding="utf-8", errors="replace") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    total_lines = line_no
                    if line_no < start:
                        continue
                    if line_no > requested_end:
                        continue
                    cleaned = raw_line.rstrip("\r\n")
                    formatted = f"{line_no}: {cleaned}"
                    remaining = MAX_READ_CHARS - char_count
                    if len(formatted) + 1 > remaining:
                        if remaining > 20:
                            selected.append(formatted[: remaining - 1])
                        truncated_by_chars = True
                        break
                    selected.append(formatted)
                    char_count += len(formatted) + 1
        except OSError as exc:
            return f"Error reading {path}: {exc}"

        if start > total_lines:
            return f"{self._to_rel(target)} has only {total_lines} lines (requested start_line={start})."

        actual_end = start + len(selected) - 1 if selected else start
        body = "\n".join(selected)
        if truncated_by_chars:
            body += "\n... (truncated by character limit)"
            header = f"File: {self._to_rel(target)} (lines {start}-{actual_end}+)"
        else:
            header = f"File: {self._to_rel(target)} (lines {start}-{actual_end} of {total_lines})"
        return f"{header}\n{body}"

    def search_code(
        self,
        query: str,
        subdir: str = "",
        case_sensitive: bool = False,
        max_results: int = 50,
    ) -> str:
        """Linear-time literal substring search (safe against ReDoS and symlinks)."""
        if not query or not query.strip():
            return "Error: query cannot be empty."

        base = self._resolve_safe(subdir, allow_sensitive=True)
        if not base.is_dir():
            return f"Error: directory not found: {subdir or '.'}"

        needle = query if case_sensitive else query.lower()
        cap = max(1, min(int(max_results or 50), 200))
        matches: list[str] = []
        truncated = False
        budget_note: str | None = None
        files_scanned = 0
        bytes_scanned = 0
        deadline = time.monotonic() + MAX_SEARCH_SECONDS

        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in IGNORED_DIRS and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                if time.monotonic() >= deadline:
                    budget_note = f"search time budget ({MAX_SEARCH_SECONDS:.0f}s) reached"
                    break
                if files_scanned >= MAX_SEARCH_FILES:
                    budget_note = f"file scan limit ({MAX_SEARCH_FILES} files) reached"
                    break
                if bytes_scanned >= MAX_SEARCH_TOTAL_BYTES:
                    budget_note = f"byte scan limit ({MAX_SEARCH_TOTAL_BYTES // (1024 * 1024)} MiB) reached"
                    break

                full = Path(dirpath) / fname
                if full.is_symlink():
                    continue
                try:
                    target = self._resolve_safe(self._to_rel(full))
                    if not target.is_file():
                        continue
                    fsize = target.stat().st_size
                    if fsize > MAX_SEARCH_FILE_BYTES:
                        continue
                    files_scanned += 1
                    bytes_scanned += fsize
                    raw = target.read_bytes()
                    if b"\x00" in raw[:4096]:
                        continue
                    text = raw.decode("utf-8", errors="ignore")
                except (OSError, WorkspaceSandboxError):
                    continue

                rel = self._to_rel(target)
                for line_no, line in enumerate(text.splitlines(), start=1):
                    haystack = line if case_sensitive else line.lower()
                    if needle in haystack:
                        if len(matches) >= cap:
                            truncated = True
                            break
                        snippet = line.strip()
                        if len(snippet) > 220:
                            snippet = snippet[:220] + "..."
                        matches.append(f"{rel}:{line_no}: {snippet}")
                if truncated:
                    break
            if truncated or budget_note:
                break

        if not matches:
            suffix = f" ({budget_note})" if budget_note else ""
            return f"No matches found for {query!r}{suffix}."
        output = "\n".join(matches)
        if truncated:
            output += f"\n... (truncated at {cap} matches)"
        elif budget_note:
            output += f"\n... (stopped early: {budget_note})"
        return output

    def git_status(self) -> str:
        raw = self._run_git(["status", "--short", "--", "."])
        return _filter_sensitive_git_status(raw)

    def git_diff(
        self,
        staged: bool = False,
        ref: str | None = None,
        paths: list[str] | None = None,
    ) -> str:
        args = ["diff", "--relative"]
        if staged:
            args.append("--cached")
        if ref and ref.strip():
            cleaned_ref = ref.strip()
            if cleaned_ref.startswith("-"):
                return "Error: invalid git ref."
            args.append(cleaned_ref)

        pathspecs: list[str] = []
        if paths:
            for p in paths:
                if not p or not p.strip():
                    continue
                # Enforce sensitive-file policy on explicit git_diff paths too!
                safe = self._resolve_safe(p, allow_sensitive=False)
                rel = self._to_rel(safe)
                pathspecs.append(f":(literal){rel}")

        args.append("--")
        if pathspecs:
            args.extend(pathspecs)
        else:
            args.append(".")

        if not allow_sensitive_files():
            args.extend(GIT_SENSITIVE_EXCLUDES)

        raw = self._run_git(args, max_chars=MAX_DIFF_CHARS)
        return _filter_sensitive_git_diff(raw)

    def _run_git(
        self,
        args: list[str],
        *,
        max_chars: int = MAX_DIFF_CHARS,
        timeout_seconds: float = DEFAULT_GIT_TIMEOUT_SECONDS,
    ) -> str:
        """Run git with concurrent stdout/stderr draining, hard wall-clock timeout, and byte cap."""
        try:
            proc = subprocess.Popen(
                ["git", *args],
                cwd=self.root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError:
            return "(git not installed)"
        except OSError as exc:
            return f"(git error: {exc})"

        assert proc.stdout is not None and proc.stderr is not None
        max_bytes = max_chars * 4
        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        state = {"truncated": False}

        def _drain_stdout() -> None:
            total = 0
            try:
                while True:
                    block = proc.stdout.read(8192)
                    if not block:
                        break
                    if total + len(block) > max_bytes:
                        remaining = max(0, max_bytes - total)
                        if remaining:
                            stdout_chunks.append(block[:remaining])
                        state["truncated"] = True
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        break
                    stdout_chunks.append(block)
                    total += len(block)
            except OSError:
                pass
            finally:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

        def _drain_stderr() -> None:
            total = 0
            stderr_cap = 8192
            try:
                while True:
                    block = proc.stderr.read(4096)
                    if not block:
                        break
                    if total < stderr_cap:
                        stderr_chunks.append(block[: stderr_cap - total])
                        total += len(block)
            except OSError:
                pass
            finally:
                try:
                    proc.stderr.close()
                except OSError:
                    pass

        t_out = threading.Thread(target=_drain_stdout, daemon=True)
        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_out.start()
        t_err.start()

        timed_out = False
        try:
            rc = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            rc = -1

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

        if timed_out:
            return "(git command timed out)"

        stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace").rstrip()
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

        if not state["truncated"] and rc != 0:
            err = stderr_text or f"exit code {rc}"
            return f"(git failed: {err})"

        truncated = state["truncated"]
        if len(stdout_text) > max_chars:
            stdout_text = stdout_text[:max_chars]
            truncated = True
        if truncated:
            stdout_text += "\n... (diff truncated; use read_file or git_diff with specific paths)"
        return stdout_text or "(no output)"

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Dispatch a read-only tool call from a remote LLM."""
        try:
            if name == "list_files":
                return self.list_files(
                    subdir=str(arguments.get("subdir") or ""),
                    glob_pattern=arguments.get("glob_pattern"),
                    max_results=int(arguments.get("max_results") or 150),
                )
            if name == "read_file":
                return self.read_file(
                    path=str(arguments["path"]),
                    start_line=int(arguments.get("start_line") or 1),
                    end_line=arguments.get("end_line"),
                )
            if name == "search_code":
                return self.search_code(
                    query=str(arguments["query"]),
                    subdir=str(arguments.get("subdir") or ""),
                    case_sensitive=bool(arguments.get("case_sensitive", False)),
                    max_results=int(arguments.get("max_results") or 50),
                )
            if name == "git_diff":
                raw_paths = arguments.get("paths")
                paths = [str(p) for p in raw_paths] if isinstance(raw_paths, list) else None
                return self.git_diff(
                    staged=bool(arguments.get("staged", False)),
                    ref=arguments.get("ref"),
                    paths=paths,
                )
            return f"Error: unknown tool {name!r}."
        except Exception as exc:
            return f"Error executing {name}: {exc}"
