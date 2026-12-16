"""Local archives for tool output and message transcripts.

Every removal is preceded by a write to disk.  The caller keeps a short pointer
in the model-visible context, so the full content remains recoverable with the
``read_file`` tool.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Sequence

from langchain_core.messages import BaseMessage

PERSISTED_TAG = "<persisted-output>"


class ArchiveStore:
    """Writes archives inside the agent workspace and recognises own pointers."""

    def __init__(self, workdir: Path, transcript_dir: Path, tool_results_dir: Path) -> None:
        self.workdir = Path(workdir).resolve()
        self.transcript_dir = self._resolve(transcript_dir)
        self.tool_results_dir = self._resolve(tool_results_dir)
        for directory in (self.transcript_dir, self.tool_results_dir):
            if not directory.is_relative_to(self.workdir):
                raise ValueError(
                    f"archive directory must stay inside the workspace so read_file can reach it: {directory}"
                )

    def _resolve(self, path: Path) -> Path:
        candidate = Path(path)
        return (candidate if candidate.is_absolute() else self.workdir / candidate).resolve()

    # ------------------------------------------------------------------ tool output

    def save_tool_result(self, tool_call_id: str, text: str) -> Path:
        """Persist one tool result under a safe, content-addressed file name."""
        self.tool_results_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(tool_call_id)).strip("._")[:100]
        safe = safe or "unknown"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        path = self.tool_results_dir / f"{safe}__{digest}.txt"
        if not path.exists():
            path.write_text(text, encoding="utf-8")
        return path

    def persisted_path(self, text: str) -> str | None:
        """Return the archive path if ``text`` is one of our pointers.

        Only files inside ``tool_results_dir`` are accepted, so a model-generated
        string cannot turn into a pointer to an arbitrary local file.
        """
        if not text.startswith(PERSISTED_TAG):
            return None
        candidate = next(
            (
                line.removeprefix("Full output: ").strip()
                for line in text.splitlines()
                if line.startswith("Full output: ")
            ),
            None,
        )
        if not candidate:
            return None
        raw = Path(candidate)
        if not raw.is_absolute():
            raw = self.workdir / raw
        try:
            resolved = raw.resolve()
        except OSError:
            return None
        if not resolved.is_relative_to(self.tool_results_dir) or not resolved.is_file():
            return None
        return str(resolved)

    def preview(self, tool_call_id: str, text: str, preview_chars: int) -> str:
        """Replace a full tool result with a recoverable path plus a preview.

        Idempotent: if ``text`` already contains one of our pointers, the
        original file is reused instead of writing a file containing a pointer.
        """
        existing = self.persisted_path(text)
        if existing:
            path = Path(existing)
            try:
                body = path.read_text(encoding="utf-8")
            except OSError:
                body = text
        else:
            path = self.save_tool_result(tool_call_id, text)
            body = text
        return (
            f"{PERSISTED_TAG}\n"
            f"Full output: {path}\n"
            f"Original size: {len(body)} chars\n"
            f"Preview (first {preview_chars} chars):\n"
            f"{body[:preview_chars]}\n"
            f"</persisted-output>"
        )

    # ------------------------------------------------------------------ messages

    @staticmethod
    def messages_text(messages: Sequence[BaseMessage]) -> str:
        """JSONL representation used for on-disk message archives."""
        return "\n".join(
            json.dumps(message.model_dump(), default=str, ensure_ascii=False)
            for message in messages
        )

    def write_messages(self, messages: Sequence[BaseMessage], label: str = "transcript") -> Path:
        """Write a message sequence to a new JSONL archive and return its path."""
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        safe_label = re.sub(r"[^A-Za-z0-9._-]", "_", label) or "transcript"
        path = self.transcript_dir / f"{safe_label}_{uuid.uuid4().hex}.jsonl"
        payload = self.messages_text(messages)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
            if payload:
                handle.write("\n")
        return path

    def conversation_text(self, messages: Sequence[BaseMessage], limit: int) -> str:
        """Serialise messages for the summary model, clipping the middle if needed."""
        payload = json.dumps(
            [message.model_dump() for message in messages],
            default=str,
            ensure_ascii=False,
        )
        if len(payload) <= limit:
            return payload
        head = max(0, limit // 4)
        tail = max(0, limit - head)
        return (
            payload[:head]
            + "\n...[middle omitted; the full transcript is on disk]...\n"
            + payload[-tail:]
        )
