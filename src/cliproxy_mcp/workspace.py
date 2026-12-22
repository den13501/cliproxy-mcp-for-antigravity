"""Read-only workspace sandbox tools for agentic code review."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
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

MAX_READ_LINES = 400
MAX_READ_CHARS = 32_000
MAX_READ_FILE_BYTES = 4 * 1024 * 1024  # 4 MiB per read_file target
MAX_DIFF_CHARS = 48_000
MAX_SEARCH_FILE_BYTES = 512_000
MAX_SEARCH_FILES = 2_000
MAX_SEARCH_TOTAL_BYTES = 25 * 1024 * 1024  # 25 MiB per search call
MAX_SEARCH_SECONDS = 8.0
MAX_REGEX_LENGTH = 200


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
            "Search for a substring (or optional regex) across text files in the workspace. "
            "Use this to find callers, symbol definitions, imports, or similar patterns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search text (literal substring by default, or regex when use_regex=true).",
                },
                "subdir": {
                    "type": "string",
                    "description": "Optional relative subdirectory to restrict the search.",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Whether search is case-sensitive (default: false).",
                },
                "use_regex": {
                    "type": "boolean",
                    "description": "Treat query as a regular expression (default: false).",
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
            "Inspect git diff scoped to the workspace directory. Useful to check uncommitted changes, "
            "staged changes, or diff against a specific git ref."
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


def get_allowed_workspace_roots() -> list[Path]:
    """Parse `CLIPROXY_ALLOWED_WORKSPACE_ROOTS` (os.pathsep-separated) into resolved Paths."""
    raw = os.environ.get("CLIPROXY_ALLOWED_WORKSPACE_ROOTS", "").strip()
    if not raw:
        return []
    roots: list[Path] = []
    for entry in raw.split(os.pathsep):
        cleaned = entry.strip()
        if not cleaned:
            continue
        p = Path(cleaned).expanduser().resolve()
        if p.is_dir():
            roots.append(p)
    return roots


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


def is_sensitive_file(path: Path) -> bool:
    """Return True if `path` matches common secret/credential filenames (unless opted in)."""
    allow_raw = os.environ.get("CLIPROXY_ALLOW_SENSITIVE_FILES", "false").strip().lower()
    if allow_raw in {"1", "true", "yes", "on"}:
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

        effective_allowed = allowed_roots if allowed_roots is not None else get_allowed_workspace_roots()
        if effective_allowed and not any(is_path_within(resolved, allowed) for allowed in effective_allowed):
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
                        # Continue counting lines quickly only for reasonably sized files
                        continue
                    cleaned = raw_line.rstrip("\r\n")
                    formatted = f"{line_no}: {cleaned}"
                    if char_count + len(formatted) + 1 > MAX_READ_CHARS:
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
        use_regex: bool = False,
        max_results: int = 50,
    ) -> str:
        if not query or not query.strip():
            return "Error: query cannot be empty."

        base = self._resolve_safe(subdir, allow_sensitive=True)
        if not base.is_dir():
            return f"Error: directory not found: {subdir or '.'}"

        flags = 0 if case_sensitive else re.IGNORECASE
        if use_regex:
            if len(query) > MAX_REGEX_LENGTH:
                return f"Error: regex query exceeds {MAX_REGEX_LENGTH} character limit."
            try:
                pattern = re.compile(query, flags)
            except re.error as exc:
                return f"Error: invalid regex pattern: {exc}"
            matcher = lambda line: pattern.search(line) is not None  # noqa: E731
        else:
            needle = query if case_sensitive else query.lower()
            matcher = (  # noqa: E731
                (lambda line: needle in line)
                if case_sensitive
                else (lambda line: needle in line.lower())
            )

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
                    if matcher(line):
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
        return self._run_git(["status", "--short", "--", "."])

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

        if paths:
            safe_paths = [
                self._to_rel(self._resolve_safe(p, allow_sensitive=True))
                for p in paths
                if p and p.strip()
            ]
            if safe_paths:
                args.append("--")
                args.extend(safe_paths)
            else:
                args.extend(["--", "."])
        else:
            args.extend(["--", "."])

        return self._run_git(args, max_chars=MAX_DIFF_CHARS)

    def _run_git(self, args: list[str], *, max_chars: int = MAX_DIFF_CHARS) -> str:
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
        max_bytes = max_chars * 4  # generous UTF-8 byte ceiling
        chunks: list[bytes] = []
        total_bytes = 0
        truncated = False
        deadline = time.monotonic() + 15.0

        try:
            while True:
                if time.monotonic() > deadline:
                    proc.kill()
                    proc.wait(timeout=2)
                    return "(git command timed out)"
                block = proc.stdout.read(8192)
                if not block:
                    break
                if total_bytes + len(block) > max_bytes:
                    remaining = max(0, max_bytes - total_bytes)
                    if remaining:
                        chunks.append(block[:remaining])
                    truncated = True
                    proc.kill()
                    break
                chunks.append(block)
                total_bytes += len(block)
            stderr_bytes = proc.stderr.read(4096)
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            return "(git command timed out)"
        finally:
            proc.stdout.close()
            proc.stderr.close()

        stdout_text = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not truncated and rc != 0:
            err = stderr_bytes.decode("utf-8", errors="replace").strip() or f"exit code {rc}"
            return f"(git failed: {err})"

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
                    use_regex=bool(arguments.get("use_regex", False)),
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
