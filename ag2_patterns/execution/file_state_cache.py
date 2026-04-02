"""
File State Cache
================
Caché de estados de archivos por sesión de agente.

Fuente original (TypeScript):
  - src/utils/fileStateCache.ts  — FileStateCache, FileState
  - src/tools/FileReadTool.ts    — integración con cache en readFile()
  - src/tools/FileWriteTool.ts   — integración con cache en writeFile()

Patrones clave:
  1. Registro de cada archivo leído/escrito en la sesión.
  2. Detección de archivos "stale" (modificados externamente desde la última lectura).
  3. Resumen de contexto para el system prompt (qué archivos se han leído/modificado).
  4. Permite al agente saber qué archivos ya conoce vs. cuáles necesita re-leer.

Usage:
    cache = FileStateCache()

    # After reading a file:
    cache.record_read("/home/user/project/main.py", content)

    # After writing a file:
    cache.record_write("/home/user/project/main.py", new_content)

    # Check before re-reading:
    if cache.is_stale("/home/user/project/main.py"):
        content = Path(path).read_text()
        cache.record_read(path, content)

    # Inject into system prompt:
    system_prompt += cache.to_context_summary()
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FileState:
    """
    State of a single file as seen by the agent.
    Mirrors FileState in src/utils/fileStateCache.ts.
    """
    path: str
    content: str
    read_at: float                # UNIX timestamp when agent read this
    mtime_at_read: float          # file mtime when agent read it
    write_count: int = 0          # how many times agent has written this file
    last_written_at: float | None = None

    @property
    def is_agent_authored(self) -> bool:
        """True if the agent has written to this file at least once."""
        return self.write_count > 0

    def current_mtime(self) -> float:
        """Current mtime of the file on disk."""
        try:
            return os.path.getmtime(self.path)
        except OSError:
            return 0.0

    def is_stale(self) -> bool:
        """
        True if the file has been modified externally since the agent last read it.
        Mirrors fileStateCache.isStale() — compares mtime, not content hash.
        """
        current = self.current_mtime()
        if current == 0.0:
            return False  # file deleted — not considered stale
        return current > self.mtime_at_read + 0.001  # 1ms tolerance

    def summary(self) -> str:
        mode = "written" if self.is_agent_authored else "read"
        stale = " [STALE]" if self.is_stale() else ""
        size = len(self.content)
        return f"  {mode}: {self.path} ({size:,} chars){stale}"


# ---------------------------------------------------------------------------
# File state cache
# ---------------------------------------------------------------------------

class FileStateCache:
    """
    Session-scoped cache of file states.

    Mirrors src/utils/fileStateCache.ts:
      - record_read(path, content): store content + mtime snapshot
      - record_write(path, content): update content + increment write_count
      - get(path): retrieve FileState or None
      - is_stale(path): check if externally modified
      - stale_files(): list all stale files
      - to_context_summary(): for system prompt injection
      - invalidate(path): remove from cache

    Integration with tools:
        read_file: calls cache.record_read(path, content) after reading
        write_file: calls cache.record_write(path, content) after writing
        str_replace: calls cache.record_write(path, new_content) after edit
    """

    def __init__(self) -> None:
        self._states: dict[str, FileState] = {}

    def record_read(self, path: str, content: str) -> FileState:
        """Record that the agent read a file. Updates existing state if present."""
        abs_path = str(Path(path).resolve())
        try:
            mtime = os.path.getmtime(abs_path)
        except OSError:
            mtime = 0.0

        existing = self._states.get(abs_path)
        if existing:
            existing.content = content
            existing.read_at = time.time()
            existing.mtime_at_read = mtime
        else:
            self._states[abs_path] = FileState(
                path=abs_path,
                content=content,
                read_at=time.time(),
                mtime_at_read=mtime,
            )
        return self._states[abs_path]

    def record_write(self, path: str, content: str) -> FileState:
        """Record that the agent wrote/modified a file."""
        abs_path = str(Path(path).resolve())
        try:
            mtime = os.path.getmtime(abs_path)
        except OSError:
            mtime = time.time()

        existing = self._states.get(abs_path)
        if existing:
            existing.content = content
            existing.mtime_at_read = mtime
            existing.write_count += 1
            existing.last_written_at = time.time()
        else:
            self._states[abs_path] = FileState(
                path=abs_path,
                content=content,
                read_at=time.time(),
                mtime_at_read=mtime,
                write_count=1,
                last_written_at=time.time(),
            )
        return self._states[abs_path]

    def get(self, path: str) -> FileState | None:
        abs_path = str(Path(path).resolve())
        return self._states.get(abs_path)

    def is_stale(self, path: str) -> bool:
        """True if the file has been modified externally since last read."""
        state = self.get(path)
        return state.is_stale() if state else False

    def stale_files(self) -> list[FileState]:
        """Return all file states that are stale."""
        return [s for s in self._states.values() if s.is_stale()]

    def invalidate(self, path: str) -> bool:
        abs_path = str(Path(path).resolve())
        if abs_path in self._states:
            del self._states[abs_path]
            return True
        return False

    def clear(self) -> None:
        self._states.clear()

    @property
    def file_count(self) -> int:
        return len(self._states)

    def all_paths(self) -> list[str]:
        return list(self._states.keys())

    def to_context_summary(self, max_files: int = 20) -> str:
        """
        Build a context summary for injection into the system prompt.
        Mirrors fileStateCache.toContextSummary() from the TypeScript source.
        Shows which files the agent knows about, flagging stale ones.
        """
        if not self._states:
            return ""

        states = sorted(self._states.values(), key=lambda s: s.read_at, reverse=True)
        lines = [f"## Files in agent context ({len(states)} files):"]

        read_only = [s for s in states if not s.is_agent_authored]
        written   = [s for s in states if s.is_agent_authored]

        if written:
            lines.append("### Modified by agent:")
            for s in written[:max_files]:
                lines.append(s.summary())

        if read_only:
            lines.append("### Read by agent:")
            for s in read_only[:max_files - len(written)]:
                lines.append(s.summary())

        stale = self.stale_files()
        if stale:
            lines.append(f"\n⚠ {len(stale)} file(s) may be stale (modified externally):")
            for s in stale[:5]:
                lines.append(f"  - {s.path}")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"FileStateCache({len(self._states)} files)"


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    print("=== FileStateCache Demo ===\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = FileStateCache()
        test_file = Path(tmpdir) / "main.py"
        test_file.write_text("def main():\n    pass\n", encoding="utf-8")

        # Record read
        content = test_file.read_text()
        cache.record_read(str(test_file), content)
        assert not cache.is_stale(str(test_file))
        print(f"After read: stale={cache.is_stale(str(test_file))} ✓")

        # Modify externally (simulate external change)
        import time as _t
        _t.sleep(0.01)  # ensure mtime changes
        test_file.write_text("def main():\n    print('changed')\n", encoding="utf-8")
        assert cache.is_stale(str(test_file))
        print(f"After external write: stale={cache.is_stale(str(test_file))} ✓")

        # Record write (agent wrote the file)
        cache.record_write(str(test_file), "def main():\n    print('by agent')\n")
        assert not cache.is_stale(str(test_file))
        state = cache.get(str(test_file))
        assert state.is_agent_authored
        assert state.write_count == 1
        print(f"After agent write: write_count={state.write_count}, stale={cache.is_stale(str(test_file))} ✓")

        # Context summary
        summary = cache.to_context_summary()
        assert "Modified by agent" in summary
        print(f"\nContext summary:\n{summary}")

        # Invalidate
        cache.invalidate(str(test_file))
        assert cache.file_count == 0
        print(f"\nAfter invalidate: file_count={cache.file_count} ✓")

    print("\n✓ FileStateCache demo complete")
