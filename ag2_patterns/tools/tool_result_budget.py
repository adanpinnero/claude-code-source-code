"""
Tool Result Budget
==================
Gestión del presupuesto de tamaño de resultados de herramientas.

Fuente original (TypeScript):
  - src/utils/toolResultStorage.ts — applyToolResultBudget, ContentReplacementState
  - src/Tool.ts                   — maxResultSizeChars field

En Claude Code:
  - Cada tool tiene `maxResultSizeChars` (default: 100k chars).
  - Si el resultado supera ese límite, se guarda en disco y se inyecta
    una referencia compacta en el historial en lugar del contenido completo.
  - `ContentReplacementState` rastrea qué resultados fueron reemplazados
    para poder reconstruirlos si el usuario los solicita.
  - Esto es crítico para evitar que el contexto se llene con outputs grandes
    de tools como BashTool (build logs, test output, etc.)

Patrón de referencia:
  - El modelo recibe: "[Large output saved to disk: /tmp/tool_result_abc123.txt (45,230 chars)]"
  - Si el modelo necesita más, puede leer el fichero con FileReadTool.

En AG2 esto se aplica como post-hook del ToolExecutor.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Constants (mirrors toolResultStorage.ts)
# ---------------------------------------------------------------------------

DEFAULT_MAX_RESULT_CHARS = 100_000   # chars before spilling to disk
RESULT_REFERENCE_TEMPLATE = "[Large output ({size:,} chars) saved to: {path}]\n\nPreview:\n{preview}"
PREVIEW_CHARS = 500                  # chars shown in the inline reference


# ---------------------------------------------------------------------------
# Content replacement state (mirrors ContentReplacementState in Tool.ts)
# ---------------------------------------------------------------------------

@dataclass
class ResultReplacement:
    """Tracks a single tool result that was replaced with a disk reference."""
    tool_use_id: str
    tool_name: str
    original_size: int
    disk_path: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class ContentReplacementState:
    """
    Tracks all tool results spilled to disk in this session.
    Mirrors ContentReplacementState from toolResultStorage.ts.
    Passed through ToolUseContext so it's shared across all tool calls.
    """
    replacements: dict[str, ResultReplacement] = field(default_factory=dict)
    # Directory for spilled results
    storage_dir: str = field(default_factory=lambda: tempfile.mkdtemp(prefix="ag2_tool_results_"))

    def record(self, replacement: ResultReplacement) -> None:
        self.replacements[replacement.tool_use_id] = replacement

    def get(self, tool_use_id: str) -> ResultReplacement | None:
        return self.replacements.get(tool_use_id)

    def cleanup(self) -> None:
        """Remove all spilled result files from disk."""
        for r in self.replacements.values():
            try:
                os.unlink(r.disk_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Tool result budget enforcer
# ---------------------------------------------------------------------------

class ToolResultBudget:
    """
    Enforces per-tool maxResultSizeChars limits.

    When a tool's output exceeds its budget:
      1. Write full output to a temp file.
      2. Replace output with a compact reference + preview.
      3. Record replacement in ContentReplacementState.

    The model can still read the full output via read_file if needed.

    Usage:
        budget = ToolResultBudget(state)
        output = budget.apply("bash", "tu_001", raw_output, max_chars=100_000)
        # output is either raw_output (small) or a disk reference (large)
    """

    def __init__(self, state: ContentReplacementState | None = None) -> None:
        self.state = state or ContentReplacementState()

    def apply(
        self,
        tool_name: str,
        tool_use_id: str,
        output: str,
        max_chars: int = DEFAULT_MAX_RESULT_CHARS,
    ) -> str:
        """
        Apply the result budget.
        Returns the original output if within budget, else a disk reference.
        Mirrors applyToolResultBudget() in toolResultStorage.ts.
        """
        if len(output) <= max_chars:
            return output

        # Write to disk
        disk_path = self._write_to_disk(tool_name, tool_use_id, output)

        # Record replacement
        self.state.record(ResultReplacement(
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            original_size=len(output),
            disk_path=disk_path,
        ))

        # Return compact reference
        preview = output[:PREVIEW_CHARS]
        if len(output) > PREVIEW_CHARS:
            preview += "..."

        return RESULT_REFERENCE_TEMPLATE.format(
            size=len(output),
            path=disk_path,
            preview=preview,
        )

    def _write_to_disk(
        self,
        tool_name: str,
        tool_use_id: str,
        content: str,
    ) -> str:
        """Write content to a temp file, return the path."""
        storage_dir = Path(self.state.storage_dir)
        storage_dir.mkdir(parents=True, exist_ok=True)

        # Stable filename based on tool_use_id
        safe_id = tool_use_id.replace("/", "_").replace("\\", "_")[:32]
        filename = f"{tool_name}_{safe_id}.txt"
        path = storage_dir / filename

        path.write_text(content, encoding="utf-8")
        return str(path)

    def restore(self, tool_use_id: str) -> str | None:
        """
        Restore original content for a replaced result.
        Returns None if the result was not replaced or file was deleted.
        """
        replacement = self.state.get(tool_use_id)
        if not replacement:
            return None
        try:
            return Path(replacement.disk_path).read_text(encoding="utf-8")
        except OSError:
            return None

    def get_all_spilled(self) -> list[ResultReplacement]:
        return list(self.state.replacements.values())

    def summary(self) -> str:
        total = len(self.state.replacements)
        if total == 0:
            return "No tool results spilled to disk."
        total_bytes = sum(r.original_size for r in self.state.replacements.values())
        return f"{total} tool result(s) spilled to disk ({total_bytes:,} chars total)"


# ---------------------------------------------------------------------------
# Compact message history: strip spilled tool results (for context window)
# ---------------------------------------------------------------------------

def apply_budget_to_messages(
    messages: list[dict[str, Any]],
    max_tool_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
    state: ContentReplacementState | None = None,
) -> tuple[list[dict[str, Any]], ContentReplacementState]:
    """
    Walk the message history and apply the result budget to all tool results.
    Returns (modified_messages, state_with_replacements).

    This mirrors the queryLoop step where applyToolResultBudget is called
    before each API request to keep the context window bounded.
    """
    effective_state = state or ContentReplacementState()
    budget = ToolResultBudget(effective_state)
    result_messages = []

    for msg in messages:
        # OpenAI-style tool result message
        if msg.get("role") == "tool":
            content = msg.get("content", "")
            tool_call_id = msg.get("tool_call_id", "")
            tool_name = msg.get("name", "tool")
            if isinstance(content, str) and len(content) > max_tool_result_chars:
                new_content = budget.apply(tool_name, tool_call_id, content, max_tool_result_chars)
                msg = {**msg, "content": new_content}

        # Anthropic-style content block
        elif msg.get("role") == "user":
            content = msg.get("content", [])
            if isinstance(content, list):
                new_blocks = []
                for block in content:
                    if (
                        isinstance(block, dict)
                        and block.get("type") == "tool_result"
                    ):
                        tool_content = block.get("content", "")
                        tool_use_id = block.get("tool_use_id", "")
                        if isinstance(tool_content, str) and len(tool_content) > max_tool_result_chars:
                            new_content = budget.apply("tool", tool_use_id, tool_content, max_tool_result_chars)
                            block = {**block, "content": new_content}
                    new_blocks.append(block)
                if new_blocks != content:
                    msg = {**msg, "content": new_blocks}

        result_messages.append(msg)

    return result_messages, effective_state


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    state = ContentReplacementState(storage_dir=tempfile.mkdtemp())
    budget = ToolResultBudget(state)

    # Small result — passes through unchanged
    small = "file1.py\nfile2.py\n"
    result = budget.apply("glob", "tu_001", small, max_chars=1000)
    print(f"Small result (unchanged): {result!r}")

    # Large result — spilled to disk
    large = "x" * 200_000
    result = budget.apply("bash", "tu_002", large, max_chars=100_000)
    print(f"\nLarge result (reference):")
    print(result[:300])
    print(f"\n{budget.summary()}")

    # Restore
    restored = budget.restore("tu_002")
    print(f"\nRestored size: {len(restored):,} chars" if restored else "Not found")

    state.cleanup()
    print("Cleanup complete.")
