"""
State Manager
=============
Gestión del estado de sesión persistente entre turnos de conversación.

Fuente original (TypeScript):
  - src/state/AppState.ts          — AppState, AppStateStore
  - src/state/AppStateStore.ts     — estado inmutable con setAppState
  - src/bootstrap/state.ts         — getSessionId, estado global
  - src/utils/fileHistory.ts       — FileHistoryState, snapshots de ficheros
  - src/utils/fileStateCache.ts    — FileStateCache para leer ficheros
  - src/utils/sessionStorage.ts    — flushSessionStorage, recordTranscript

Patrones extraídos:
  1. Estado inmutable: cada mutación produce un nuevo estado (no in-place).
  2. Tracking de ficheros modificados: snapshots antes/después de cada edición.
  3. Historial de comandos ejecutados.
  4. Persistencia opcional en disco (JSON).
  5. Snapshot + restore para roll-back.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

@dataclass
class FileSnapshot:
    """
    Snapshot of a file at a point in time.
    Mirrors FileHistoryState in fileHistory.ts.
    """
    path: str
    content: str
    timestamp: float = field(default_factory=time.time)
    operation: str = "read"   # "read" | "write" | "edit" | "delete"


@dataclass
class CommandRecord:
    """Record of an executed shell command."""
    command: str
    output: str
    returncode: int
    timestamp: float = field(default_factory=time.time)
    tool_use_id: str = ""


@dataclass
class DecisionRecord:
    """A decision made by the agent."""
    description: str
    reasoning: str = ""
    timestamp: float = field(default_factory=time.time)
    turn: int = 0


@dataclass
class SessionState:
    """
    Complete state of an agent session.
    Mirrors AppState in AppState.ts (orchestration-relevant fields only).
    """
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    cwd: str = field(default_factory=os.getcwd)
    turn: int = 0
    start_time: float = field(default_factory=time.time)

    # Tracking (mirrors AppState's task/file tracking)
    modified_files: dict[str, FileSnapshot] = field(default_factory=dict)
    commands_run: list[CommandRecord] = field(default_factory=list)
    decisions: list[DecisionRecord] = field(default_factory=list)
    tool_calls_count: int = 0
    error_count: int = 0

    # Metadata
    model: str = ""
    total_input_tokens: int = 0
    total_output_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        # Reconstruct nested dataclasses
        modified_files = {
            k: FileSnapshot(**v) if isinstance(v, dict) else v
            for k, v in data.get("modified_files", {}).items()
        }
        commands_run = [
            CommandRecord(**c) if isinstance(c, dict) else c
            for c in data.get("commands_run", [])
        ]
        decisions = [
            DecisionRecord(**d) if isinstance(d, dict) else d
            for d in data.get("decisions", [])
        ]
        return cls(
            session_id=data.get("session_id", ""),
            cwd=data.get("cwd", ""),
            turn=data.get("turn", 0),
            start_time=data.get("start_time", time.time()),
            modified_files=modified_files,
            commands_run=commands_run,
            decisions=decisions,
            tool_calls_count=data.get("tool_calls_count", 0),
            error_count=data.get("error_count", 0),
            model=data.get("model", ""),
            total_input_tokens=data.get("total_input_tokens", 0),
            total_output_tokens=data.get("total_output_tokens", 0),
        )


# ---------------------------------------------------------------------------
# State manager
# ---------------------------------------------------------------------------

class StateManager:
    """
    Manages session state with immutable updates and optional disk persistence.

    Mirrors the AppStateStore pattern in AppStateStore.ts:
      - State is never mutated directly.
      - All updates go through set_state(fn) which creates a new state.
      - Optional subscribers are notified on each change.

    Usage:
        manager = StateManager(persist_path="/tmp/session_state.json")
        manager.set_state(lambda s: s.turn + 1)  # wrong — use helpers

        manager.record_file_write("/path/to/file.py", "content here")
        manager.record_command("git commit -m 'fix'", "ok", 0)
        manager.next_turn()
        print(manager.state.turn)
    """

    def __init__(
        self,
        initial_state: SessionState | None = None,
        persist_path: str | None = None,
        on_change: Callable[[SessionState], None] | None = None,
    ) -> None:
        self._state = initial_state or SessionState()
        self._persist_path = Path(persist_path) if persist_path else None
        self._on_change = on_change
        self._snapshots: list[SessionState] = []  # for rollback

        if self._persist_path and self._persist_path.exists():
            self._load()

    @property
    def state(self) -> SessionState:
        return self._state

    # ------------------------------------------------------------------
    # Core mutation (immutable update pattern)
    # ------------------------------------------------------------------

    def set_state(self, updater: Callable[[SessionState], SessionState]) -> None:
        """
        Apply an updater function that receives the current state and returns
        a new state. Mirrors setAppState in AppStateStore.ts.
        """
        new_state = updater(deepcopy(self._state))
        self._state = new_state
        if self._on_change:
            self._on_change(self._state)
        if self._persist_path:
            self._save()

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def next_turn(self) -> None:
        def updater(s: SessionState) -> SessionState:
            s.turn += 1
            return s
        self.set_state(updater)

    def record_file_read(self, path: str, content: str) -> None:
        def updater(s: SessionState) -> SessionState:
            s.modified_files[path] = FileSnapshot(path=path, content=content, operation="read")
            s.tool_calls_count += 1
            return s
        self.set_state(updater)

    def record_file_write(self, path: str, content: str) -> None:
        def updater(s: SessionState) -> SessionState:
            s.modified_files[path] = FileSnapshot(path=path, content=content, operation="write")
            s.tool_calls_count += 1
            return s
        self.set_state(updater)

    def record_command(
        self,
        command: str,
        output: str,
        returncode: int,
        tool_use_id: str = "",
    ) -> None:
        def updater(s: SessionState) -> SessionState:
            s.commands_run.append(CommandRecord(
                command=command,
                output=output,
                returncode=returncode,
                tool_use_id=tool_use_id,
            ))
            s.tool_calls_count += 1
            if returncode != 0:
                s.error_count += 1
            return s
        self.set_state(updater)

    def record_decision(self, description: str, reasoning: str = "") -> None:
        def updater(s: SessionState) -> SessionState:
            s.decisions.append(DecisionRecord(
                description=description,
                reasoning=reasoning,
                turn=s.turn,
            ))
            return s
        self.set_state(updater)

    def record_token_usage(self, input_tokens: int, output_tokens: int) -> None:
        def updater(s: SessionState) -> SessionState:
            s.total_input_tokens += input_tokens
            s.total_output_tokens += output_tokens
            return s
        self.set_state(updater)

    # ------------------------------------------------------------------
    # Snapshot / restore
    # ------------------------------------------------------------------

    def snapshot(self) -> str:
        """Take a snapshot and return its index as string."""
        self._snapshots.append(deepcopy(self._state))
        return str(len(self._snapshots) - 1)

    def restore(self, snapshot_index: int = -1) -> None:
        """Restore from a previous snapshot."""
        if self._snapshots:
            self._state = deepcopy(self._snapshots[snapshot_index])

    # ------------------------------------------------------------------
    # Summaries (useful for memory injection)
    # ------------------------------------------------------------------

    def to_context_summary(self) -> str:
        """
        Human-readable summary of session state for injection into prompts.
        """
        s = self._state
        parts = [
            f"Session: {s.session_id} | Turn: {s.turn} | CWD: {s.cwd}",
        ]
        if s.modified_files:
            files = ", ".join(sorted(s.modified_files.keys()))
            parts.append(f"Files touched: {files}")
        if s.commands_run:
            recent = s.commands_run[-3:]
            cmds = " | ".join(f"`{r.command[:40]}`→{'ok' if r.returncode == 0 else 'fail'}" for r in recent)
            parts.append(f"Recent commands: {cmds}")
        if s.decisions:
            recent_d = s.decisions[-2:]
            parts.append("Decisions: " + "; ".join(d.description[:60] for d in recent_d))
        parts.append(
            f"Tokens: {s.total_input_tokens:,} in / {s.total_output_tokens:,} out | "
            f"Tools: {s.tool_calls_count} | Errors: {s.error_count}"
        )
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self) -> None:
        if self._persist_path:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._persist_path, "w") as f:
                json.dump(self._state.to_dict(), f, indent=2)

    def _load(self) -> None:
        if self._persist_path and self._persist_path.exists():
            try:
                with open(self._persist_path) as f:
                    data = json.load(f)
                self._state = SessionState.from_dict(data)
            except Exception:
                pass  # start fresh on load error


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mgr = StateManager()

    mgr.record_file_read("/src/main.py", "def main(): ...")
    mgr.record_command("python -m pytest", "5 passed", 0)
    mgr.record_file_write("/src/utils.py", "def helper(): ...")
    mgr.record_decision("Refactor helper to utils module", "Better separation of concerns")
    mgr.record_token_usage(1500, 250)
    mgr.next_turn()

    print("State summary:")
    print(mgr.to_context_summary())
    print(f"\nTurn: {mgr.state.turn}")
    print(f"Files: {list(mgr.state.modified_files.keys())}")

    # Snapshot/restore
    snap_id = mgr.snapshot()
    mgr.record_command("git push", "error", 1)
    print(f"\nBefore restore - errors: {mgr.state.error_count}")
    mgr.restore()
    print(f"After restore  - errors: {mgr.state.error_count}")
