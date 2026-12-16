"""Thresholds for the context-management pipeline.

Everything except ``context_trigger_ratio`` is measured in characters, matching
the model of the course project.  In particular this is *not* a tokenizer:
``context_char_limit`` should be set to an approximation of the model's context
window expressed in characters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# The `compact` tool returns this marker.  The middleware recognises it on the
# next before_model call, once the whole batch of tool calls has finished.
COMPACT_MARKER = "[compact-requested]"


@dataclass(frozen=True)
class CompactConfig:
    # Step 1: any single tool message longer than this is persisted.
    tool_result_char_limit: int = 50
    # Steps 1, 2 and 3 use the same preview size.
    preview_chars: int = 5

    # Step 2: archive the middle once there are more than this many messages.
    snip_trigger_messages: int = 5
    snip_head_messages: int = 1
    snip_tail_messages: int = 2

    # Step 3: trigger when the estimated message context exceeds this ratio of
    # `context_char_limit`; persist tool messages until it is back below it.
    context_char_limit: int = 200
    context_trigger_ratio: float = 0.8

    # Step 4: one extra model call to summarise what is left.
    summary_input_char_limit: int = 1000

    # Reactive fallback (matching the "prompt_too_long" branch in the diagram):
    # retry once with a recent suffix and a fresh summary.
    reactive_keep_recent_messages: int = 5
    reactive_max_retries: int = 1

    # Archives are stored inside the workspace so the read_file tool can reach
    # them.  Paths may be absolute or relative to the workspace.
    transcript_dir: Path = Path(".context_archive") / "transcripts"
    tool_results_dir: Path = Path(".context_archive") / "tool_results"

    @property
    def context_trigger_chars(self) -> int:
        """Message-size threshold for steps 3 and 4 (strictly greater than)."""
        return int(self.context_char_limit * self.context_trigger_ratio)

    def validate(self) -> None:
        if self.tool_result_char_limit <= 0:
            raise ValueError("tool_result_char_limit must be positive")
        if self.preview_chars < 0:
            raise ValueError("preview_chars cannot be negative")
        if self.snip_head_messages < 0 or self.snip_tail_messages < 1:
            raise ValueError("snip_head_messages must be >= 0 and snip_tail_messages >= 1")
        if self.snip_trigger_messages <= (
            self.snip_head_messages + self.snip_tail_messages
        ):
            raise ValueError(
                "snip_trigger_messages must be greater than "
                "snip_head_messages + snip_tail_messages"
            )
        if self.context_char_limit <= 0:
            raise ValueError("context_char_limit must be positive")
        if not 0 < self.context_trigger_ratio <= 1:
            raise ValueError("context_trigger_ratio must be in (0, 1]")
        if self.summary_input_char_limit < 1_000:
            raise ValueError("summary_input_char_limit must be at least 1000")
        if self.reactive_keep_recent_messages < 1:
            raise ValueError("reactive_keep_recent_messages must be at least 1")
        if self.reactive_max_retries < 0:
            raise ValueError("reactive_max_retries cannot be negative")
