"""
Conversation Memory
===================
Memoria de conversación persistente y resumen entre sesiones.

Fuente original (TypeScript):
  - src/memdir/memdir.ts         — loadMemoryPrompt(), memoria en MEMORY.md
  - src/memdir/paths.ts          — getMemoryPath()
  - src/memdir/memoryTypes.ts    — tipos de memoria
  - src/services/compact/sessionMemoryCompact.ts — compactación de memoria
  - src/assistant/sessionHistory.ts — historial de sesiones

Patrones extraídos:
  1. Memoria en fichero Markdown (MEMORY.md) — leer al inicio, actualizar al final.
  2. Extracción de "memorias" clave de la conversación con un LLM.
  3. Compactación periódica para evitar que MEMORY.md crezca sin límite.
  4. Tipos de memoria: ephemeral (esta sesión) | persistent (cross-sesión).
  5. TranscriptStorage: guardar el historial completo de mensajes en disco.

En AG2 esto se traduce a:
  - TeachabilityMixin equivalente: el agente lee/escribe su propio memory file.
  - register_hook("process_all_messages_before_reply") para inyectar memoria.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Memory entry types (mirrors memoryTypes.ts)
# ---------------------------------------------------------------------------

@dataclass
class MemoryEntry:
    """A single piece of stored knowledge."""
    content: str
    timestamp: float = field(default_factory=time.time)
    session_id: str = ""
    memory_type: str = "persistent"  # "persistent" | "ephemeral"
    tags: list[str] = field(default_factory=list)

    def to_markdown_line(self) -> str:
        date = datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d")
        tags_str = f" [{', '.join(self.tags)}]" if self.tags else ""
        return f"- {date}{tags_str}: {self.content}"

    @classmethod
    def from_markdown_line(cls, line: str) -> "MemoryEntry | None":
        # Format: "- YYYY-MM-DD [tag1, tag2]: content"  or  "- YYYY-MM-DD: content"
        m = re.match(r"^-\s+(\d{4}-\d{2}-\d{2})(?:\s+\[([^\]]+)\])?\s*:\s*(.+)$", line.strip())
        if not m:
            return None
        date_str, tags_str, content = m.group(1), m.group(2), m.group(3)
        try:
            ts = datetime.strptime(date_str, "%Y-%m-%d").timestamp()
        except ValueError:
            ts = time.time()
        tags = [t.strip() for t in tags_str.split(",")] if tags_str else []
        return cls(content=content, timestamp=ts, tags=tags)


# ---------------------------------------------------------------------------
# Memory file manager
# ---------------------------------------------------------------------------

class MemoryFile:
    """
    Manages a MEMORY.md file for persistent agent memory.

    Mirrors the MEMORY.md pattern from memdir.ts:
      - File is read at session start and injected into system prompt.
      - Agent can write to it using standard file write tools.
      - On session end, new memories are appended.

    Usage:
        mem = MemoryFile("/home/user/.agent_memory.md")
        # Inject into system prompt:
        prompt += "\n\n## Your memory\n" + mem.load_prompt()
        # After session, append new entries:
        mem.append(MemoryEntry("User prefers pytest over unittest"))
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_prompt(self) -> str:
        """
        Load memory file contents for injection into system prompt.
        Mirrors loadMemoryPrompt() from memdir.ts.
        """
        if not self.path.exists():
            return "(No memory yet. Write important facts to MEMORY.md as you learn them.)"
        content = self.path.read_text(encoding="utf-8").strip()
        if not content:
            return "(Memory file is empty.)"
        return content

    def load_entries(self) -> list[MemoryEntry]:
        if not self.path.exists():
            return []
        entries = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            entry = MemoryEntry.from_markdown_line(line)
            if entry:
                entries.append(entry)
        return entries

    def append(self, entry: MemoryEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            if self.path.stat().st_size > 0 if self.path.exists() else False:
                pass  # file exists, just append
            f.write(entry.to_markdown_line() + "\n")

    def append_many(self, entries: list[MemoryEntry]) -> None:
        for entry in entries:
            self.append(entry)

    def compact(
        self,
        max_entries: int = 100,
        keep_recent_days: int = 30,
    ) -> int:
        """
        Remove old/stale entries to keep the file manageable.
        Mirrors sessionMemoryCompact.ts.
        Returns number of entries removed.
        """
        entries = self.load_entries()
        if len(entries) <= max_entries:
            return 0

        cutoff = time.time() - keep_recent_days * 86400
        kept = [e for e in entries if e.timestamp >= cutoff]

        # If still too many, keep most recent
        if len(kept) > max_entries:
            kept = sorted(kept, key=lambda e: e.timestamp, reverse=True)[:max_entries]

        removed = len(entries) - len(kept)
        if removed > 0:
            self._rewrite(kept)
        return removed

    def _rewrite(self, entries: list[MemoryEntry]) -> None:
        sorted_entries = sorted(entries, key=lambda e: e.timestamp)
        lines = [e.to_markdown_line() for e in sorted_entries]
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Memory extractor (uses LLM)
# ---------------------------------------------------------------------------

class MemoryExtractor:
    """
    Extracts key facts from a conversation to store in MEMORY.md.

    Mirrors extractMemories/ in Claude Code, which uses a separate
    LLM call to identify what's worth remembering from a session.
    """

    EXTRACTION_PROMPT = """\
You are a memory extraction assistant. Given a conversation transcript, \
identify the most important facts that should be remembered for future sessions.

Focus on:
- User preferences and coding style
- Project structure and conventions
- Key decisions made and their rationale
- Recurring patterns or requirements
- Important constraints or gotchas

Output ONLY a JSON array of strings, each a concise fact:
["fact 1", "fact 2", ...]

If nothing is worth remembering, output: []"""

    def __init__(self, llm_config: dict[str, Any] | None = None) -> None:
        self.llm_config = llm_config

    def extract(
        self,
        messages: list[dict[str, Any]],
        session_id: str = "",
    ) -> list[MemoryEntry]:
        """Extract memorable facts from a conversation history."""
        if not self.llm_config:
            return self._heuristic_extract(messages, session_id)

        try:
            return self._llm_extract(messages, session_id)
        except Exception as e:
            logger.warning("LLM memory extraction failed: %s", e)
            return self._heuristic_extract(messages, session_id)

    def _llm_extract(
        self,
        messages: list[dict[str, Any]],
        session_id: str,
    ) -> list[MemoryEntry]:
        from autogen import AssistantAgent, UserProxyAgent  # type: ignore

        extractor = AssistantAgent(
            name="memory_extractor",
            llm_config=self.llm_config,
            system_message=self.EXTRACTION_PROMPT,
            human_input_mode="NEVER",
            max_consecutive_auto_reply=1,
        )
        proxy = UserProxyAgent(
            name="extract_proxy",
            human_input_mode="NEVER",
            code_execution_config=False,
            max_consecutive_auto_reply=0,
        )

        transcript = _messages_to_text(messages)
        proxy.initiate_chat(extractor, message=f"Extract memories:\n\n{transcript}", max_turns=1)

        response = extractor.last_message()
        content = response.get("content", "[]") if response else "[]"

        # Parse JSON array
        facts = _extract_json_list(content)
        return [
            MemoryEntry(
                content=fact,
                session_id=session_id,
                memory_type="persistent",
            )
            for fact in facts
            if fact.strip()
        ]

    @staticmethod
    def _heuristic_extract(
        messages: list[dict[str, Any]],
        session_id: str,
    ) -> list[MemoryEntry]:
        """Simple heuristic: extract explicit user statements about preferences."""
        entries: list[MemoryEntry] = []
        preference_patterns = [
            r"(?:i prefer|always use|never use|i want|please always|use .+ for)",
            r"(?:the project uses|we use|our convention is|the style is)",
        ]
        combined = re.compile("|".join(preference_patterns), re.IGNORECASE)

        for msg in messages:
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
            if combined.search(content):
                entries.append(MemoryEntry(
                    content=content[:200],
                    session_id=session_id,
                    memory_type="persistent",
                    tags=["preference"],
                ))
        return entries


# ---------------------------------------------------------------------------
# Transcript storage (mirrors sessionStorage.ts)
# ---------------------------------------------------------------------------

class TranscriptStorage:
    """
    Saves full conversation transcripts to disk for debugging and replay.
    Mirrors recordTranscript() / flushSessionStorage() in sessionStorage.ts.
    """

    def __init__(self, transcript_dir: str | Path = "/tmp/ag2_transcripts") -> None:
        self.transcript_dir = Path(transcript_dir)
        self.transcript_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save a conversation transcript to a JSONL file."""
        path = self.transcript_dir / f"{session_id}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            if metadata:
                f.write(json.dumps({"type": "metadata", **metadata}) + "\n")
            for msg in messages:
                f.write(json.dumps(msg) + "\n")
        return path

    def load(self, session_id: str) -> list[dict[str, Any]]:
        """Load a saved transcript."""
        path = self.transcript_dir / f"{session_id}.jsonl"
        if not path.exists():
            return []
        messages = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    msg = json.loads(line)
                    if msg.get("type") != "metadata":
                        messages.append(msg)
                except json.JSONDecodeError:
                    continue
        return messages

    def list_sessions(self) -> list[str]:
        return [p.stem for p in sorted(self.transcript_dir.glob("*.jsonl"))]


# ---------------------------------------------------------------------------
# Unified ConversationMemory (combines all the above)
# ---------------------------------------------------------------------------

class ConversationMemory:
    """
    High-level interface combining MemoryFile + MemoryExtractor + TranscriptStorage.

    Usage:
        mem = ConversationMemory(
            memory_path="/home/user/.agent_memory.md",
            transcript_dir="/home/user/.ag2_transcripts",
        )
        # At session start:
        system_prompt += "\n\n## Memory\n" + mem.load_for_prompt()
        # At session end:
        mem.save_session(session_id, messages, extract_memories=True)
    """

    def __init__(
        self,
        memory_path: str | None = None,
        transcript_dir: str | None = None,
        llm_config: dict[str, Any] | None = None,
    ) -> None:
        self._memory_file = MemoryFile(memory_path or os.path.expanduser("~/.ag2_memory.md"))
        self._transcript = TranscriptStorage(transcript_dir or "/tmp/ag2_transcripts")
        self._extractor = MemoryExtractor(llm_config)

    def load_for_prompt(self) -> str:
        """Get memory content to inject into system prompt."""
        return self._memory_file.load_prompt()

    def save_session(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        extract_memories: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Save transcript and optionally extract new memories."""
        self._transcript.save(session_id, messages, metadata)
        if extract_memories:
            new_entries = self._extractor.extract(messages, session_id)
            if new_entries:
                self._memory_file.append_many(new_entries)
                logger.info("Saved %d new memory entries", len(new_entries))

    def compact(self) -> int:
        return self._memory_file.compact()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _messages_to_text(messages: list[dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "?").upper()
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
        parts.append(f"{role}: {str(content)[:500]}")
    return "\n\n".join(parts)


def _extract_json_list(text: str) -> list[str]:
    text = text.strip()
    # Direct parse
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return [str(x) for x in result]
    except json.JSONDecodeError:
        pass
    # From code block
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text):
        try:
            result = json.loads(m.group(1))
            if isinstance(result, list):
                return [str(x) for x in result]
        except json.JSONDecodeError:
            continue
    return []


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        mem_path = os.path.join(tmpdir, "MEMORY.md")
        transcript_dir = os.path.join(tmpdir, "transcripts")

        mem = ConversationMemory(memory_path=mem_path, transcript_dir=transcript_dir)

        # Simulate adding memories manually
        mf = MemoryFile(mem_path)
        mf.append(MemoryEntry("User prefers pytest for testing", tags=["preference"]))
        mf.append(MemoryEntry("Project uses FastAPI + PostgreSQL", tags=["project"]))
        mf.append(MemoryEntry("Always add type hints to new functions", tags=["style"]))

        print("=== Memory for prompt ===")
        print(mem.load_for_prompt())

        # Simulate saving a session
        messages = [
            {"role": "user", "content": "Rewrite utils.py with better error handling"},
            {"role": "assistant", "content": "I'll refactor utils.py now..."},
            {"role": "user", "content": "I prefer raising specific exceptions over generic ones"},
        ]
        mem.save_session("sess_001", messages, extract_memories=False)
        print(f"\nSessions: {mem._transcript.list_sessions()}")
