"""Agent tools: the five basic tools plus ``compact``.

Adapted from the course's ``s08_compact/tools.py``.  ``compact`` does not
perform compaction itself; it only returns a marker.  The middleware notices
the marker before the next model call, after every tool call in the batch has
finished.
"""

from __future__ import annotations

import glob as _glob
import subprocess
from pathlib import Path

from langchain_core.tools import tool

from .config import COMPACT_MARKER


def make_tools(workdir: Path) -> list:
    root = Path(workdir).resolve()

    def _inside(path: str) -> Path:
        resolved = (root / path).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"path escapes workspace: {path}")
        return resolved

    @tool
    def bash(command: str) -> str:
        """Run a shell command in the workspace and return its combined output."""
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=root,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return "Error: timeout (120s)"
        output = (completed.stdout + completed.stderr).strip()
        return output[:50_000] if output else "(no output)"

    @tool
    def read_file(path: str, limit: int | None = None) -> str:
        """Read a UTF-8 text file, optionally only the first `limit` lines."""
        try:
            lines = _inside(path).read_text(encoding="utf-8").splitlines()
        except (OSError, ValueError) as error:
            return f"Error: {error}"
        if limit is not None and limit < len(lines):
            lines = [*lines[:limit], f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)

    @tool
    def write_file(path: str, content: str) -> str:
        """Write `content` to `path`, creating parent directories."""
        try:
            target = _inside(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except (OSError, ValueError) as error:
            return f"Error: {error}"
        return f"Wrote {len(content)} chars to {path}"

    @tool
    def edit_file(path: str, old_text: str, new_text: str) -> str:
        """Replace the first exact occurrence of `old_text` in `path`."""
        try:
            target = _inside(path)
            text = target.read_text(encoding="utf-8")
        except (OSError, ValueError) as error:
            return f"Error: {error}"
        if old_text not in text:
            return f"Error: text not found in {path}"
        target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"

    @tool("glob")
    def glob_files(pattern: str) -> str:
        """Find files matching a glob pattern; `**` matches recursively."""
        try:
            matches = sorted(
                {
                    match
                    for match in _glob.glob(pattern, root_dir=root, recursive=True)
                    if (root / match).resolve().is_relative_to(root)
                }
            )
        except (OSError, ValueError) as error:
            return f"Error: {error}"
        if not matches:
            return "(no matches)"
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown)

    @tool
    def compact() -> str:
        """Summarize earlier conversation to free context space.

        Call this when a phase is finished and only its conclusions are needed
        later. Any other tools requested in the same turn still run first;
        compaction happens right before the next model call.
        """
        return COMPACT_MARKER

    return [bash, read_file, write_file, edit_file, glob_files, compact]
