"""Read-only workspace sandbox tools for agentic code review."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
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

MAX_READ_LINES = 400
MAX_READ_CHARS = 32_000
MAX_DIFF_CHARS = 48_000
MAX_SEARCH_FILE_BYTES = 512_000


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
            "Search for a substring or regular expression across text files in the workspace. "
            "Use this to find callers, symbol definitions, imports, or similar patterns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search pattern (regex or plain text).",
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
            "Inspect git diff in the workspace. Useful to check uncommitted changes, "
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
    """Raised when a workspace path is invalid or escapes the sandbox root."""


class WorkspaceSandbox:
    """Read-only file and git inspector locked to a single workspace root directory."""

    def __init__(self, root: str | Path) -> None:
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise WorkspaceSandboxError(f"Workspace directory does not exist: {root}")
        self.root = resolved

    def _resolve_safe(self, rel_path: str) -> Path:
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
        return resolved

    def _to_rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def list_files(
        self,
        subdir: str = "",
        glob_pattern: str | None = None,
        max_results: int = 150,
    ) -> str:
        base = self._resolve_safe(subdir)
        if not base.is_dir():
            return f"Error: directory not found: {subdir or '.'}"

        cap = max(1, min(int(max_results or 150), 500))
        results: list[str] = []
        truncated = False

        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                rel = self._to_rel(full)
                if glob_pattern and not (
                    fnmatch.fnmatch(fname, glob_pattern) or fnmatch.fnmatch(rel, glob_pattern)
                ):
                    continue
                results.append(rel)
                if len(results) >= cap:
                    truncated = True
                    break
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
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                text = target.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                return f"Error reading {path}: {exc}"
        except OSError as exc:
            return f"Error reading {path}: {exc}"

        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(start_line or 1))
        if end_line is None:
            end = min(total, start + MAX_READ_LINES - 1)
        else:
            end = min(total, max(start, int(end_line)), start + MAX_READ_LINES - 1)

        if start > total:
            return f"{self._to_rel(target)} has only {total} lines (requested start_line={start})."

        selected = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
        body = "\n".join(selected)
        if len(body) > MAX_READ_CHARS:
            body = body[:MAX_READ_CHARS] + "\n... (truncated by character limit)"

        header = f"File: {self._to_rel(target)} (lines {start}-{end} of {total})"
        return f"{header}\n{body}"

    def search_code(
        self,
        query: str,
        subdir: str = "",
        case_sensitive: bool = False,
        max_results: int = 50,
    ) -> str:
        if not query or not query.strip():
            return "Error: query cannot be empty."

        base = self._resolve_safe(subdir)
        if not base.is_dir():
            return f"Error: directory not found: {subdir or '.'}"

        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            pattern = re.compile(query, flags)
        except re.error:
            pattern = re.compile(re.escape(query), flags)

        cap = max(1, min(int(max_results or 50), 200))
        matches: list[str] = []
        truncated = False

        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                try:
                    if full.stat().st_size > MAX_SEARCH_FILE_BYTES:
                        continue
                    raw = full.read_bytes()
                    if b"\x00" in raw[:4096]:
                        continue
                    text = raw.decode("utf-8", errors="ignore")
                except OSError:
                    continue

                rel = self._to_rel(full)
                for line_no, line in enumerate(text.splitlines(), start=1):
                    if pattern.search(line):
                        snippet = line.strip()
                        if len(snippet) > 220:
                            snippet = snippet[:220] + "..."
                        matches.append(f"{rel}:{line_no}: {snippet}")
                        if len(matches) >= cap:
                            truncated = True
                            break
                if truncated:
                    break
            if truncated:
                break

        if not matches:
            return f"No matches found for {query!r}."
        output = "\n".join(matches)
        if truncated:
            output += f"\n... (truncated at {cap} matches)"
        return output

    def git_status(self) -> str:
        return self._run_git(["status", "--short"])

    def git_diff(
        self,
        staged: bool = False,
        ref: str | None = None,
        paths: list[str] | None = None,
    ) -> str:
        args = ["diff"]
        if staged:
            args.append("--cached")
        if ref and ref.strip():
            cleaned_ref = ref.strip()
            if cleaned_ref.startswith("-"):
                return "Error: invalid git ref."
            args.append(cleaned_ref)
        if paths:
            safe_paths = [self._to_rel(self._resolve_safe(p)) for p in paths if p and p.strip()]
            if safe_paths:
                args.append("--")
                args.extend(safe_paths)

        output = self._run_git(args)
        if len(output) > MAX_DIFF_CHARS:
            output = output[:MAX_DIFF_CHARS] + "\n... (diff truncated; use read_file or git_diff with specific paths)"
        return output

    def _run_git(self, args: list[str]) -> str:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=self.root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=False,
            )
        except FileNotFoundError:
            return "(git not installed)"
        except subprocess.TimeoutExpired:
            return "(git command timed out)"
        except OSError as exc:
            return f"(git error: {exc})"

        if proc.returncode != 0:
            err = proc.stderr.strip() or f"exit code {proc.returncode}"
            return f"(git failed: {err})"
        return proc.stdout.strip() or "(no output)"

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
