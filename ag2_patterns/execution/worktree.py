"""
Git Worktree Manager
====================
Crea y gestiona git worktrees aislados para ejecución segura.

Fuente original (TypeScript):
  - src/tools/EnterWorktreeTool.ts  — EnterWorktreeTool
  - src/tools/ExitWorktreeTool.ts   — ExitWorktreeTool
  - src/utils/worktree.ts           — worktree utilities

Patrones clave:
  1. `git worktree add` crea una copia aislada del repo en un directorio temporal.
  2. El agente trabaja en el worktree (sin afectar la rama principal).
  3. Al salir, el worktree se limpia con `git worktree remove`.
  4. Soporta tanto branches existentes como nuevas ramas temporales.
  5. Útil para: probar cambios peligrosos, ejecutar tests en paralelo,
     aislar modificaciones experimentales.

Usage:
    manager = WorktreeManager(repo_cwd="/home/user/project")
    session = manager.create(new_branch="feat/experiment")
    # Work in session.worktree_path ...
    manager.cleanup(session)

    # Or via registry tools:
    register_worktree_tools(registry, manager)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..tools.schemas import ToolDefinition, ToolInputJSONSchema
from ..tools.tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class WorktreeSession:
    """
    Represents an active git worktree session.
    Mirrors the worktree state tracked in EnterWorktreeTool.ts.
    """
    session_id: str
    original_cwd: str
    worktree_path: str
    branch: str
    is_new_branch: bool
    created_at: float

    def summary(self) -> str:
        return (
            f"Worktree session {self.session_id}: "
            f"branch={self.branch!r} "
            f"path={self.worktree_path}"
        )


# ---------------------------------------------------------------------------
# Worktree manager
# ---------------------------------------------------------------------------

class WorktreeManager:
    """
    Manages git worktree creation and cleanup.

    Mirrors EnterWorktreeTool + ExitWorktreeTool from Claude Code:
      - create(): `git worktree add <path> [<branch>]`
      - cleanup(): `git worktree remove --force <path>`

    Requirements: git >= 2.5 (worktree support)

    Usage:
        mgr = WorktreeManager(repo_cwd=".")
        session = mgr.create()       # new temp branch
        # ... work in session.worktree_path ...
        mgr.cleanup(session)
    """

    def __init__(self, repo_cwd: str = ".") -> None:
        self.repo_cwd = str(Path(repo_cwd).resolve())
        self._sessions: dict[str, WorktreeSession] = {}

    def _git(self, *args: str, cwd: str | None = None) -> str:
        """Run a git command and return stdout. Raises on error."""
        result = subprocess.run(
            ["git", *args],
            cwd=cwd or self.repo_cwd,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
        return result.stdout.strip()

    def _is_git_repo(self) -> bool:
        try:
            self._git("rev-parse", "--git-dir")
            return True
        except Exception:
            return False

    def create(
        self,
        base_branch: str | None = None,
        new_branch: str | None = None,
        worktree_dir: str | None = None,
    ) -> WorktreeSession:
        """
        Create a new git worktree.

        Args:
            base_branch: branch to base the worktree on (default: current branch)
            new_branch: name for a new branch (created from base_branch)
                        if None, uses base_branch directly
            worktree_dir: where to place the worktree (default: system temp dir)

        Returns:
            WorktreeSession with worktree_path and branch name.
        """
        if not self._is_git_repo():
            raise RuntimeError(f"Not a git repository: {self.repo_cwd}")

        # Determine branch
        current = self._git("rev-parse", "--abbrev-ref", "HEAD")
        base = base_branch or current

        session_id = str(uuid.uuid4())[:8]
        branch = new_branch or f"ag2-worktree-{session_id}"
        is_new = new_branch is not None or base_branch is None

        # Determine worktree path
        wt_path = worktree_dir or tempfile.mkdtemp(prefix=f"ag2-wt-{session_id}-")

        # Create worktree
        if is_new:
            self._git("worktree", "add", "-b", branch, wt_path, base)
        else:
            self._git("worktree", "add", wt_path, branch)

        session = WorktreeSession(
            session_id=session_id,
            original_cwd=self.repo_cwd,
            worktree_path=wt_path,
            branch=branch,
            is_new_branch=is_new,
            created_at=time.time(),
        )
        self._sessions[session_id] = session
        return session

    def cleanup(self, session: WorktreeSession | str) -> str:
        """
        Remove a git worktree and optionally delete its branch.
        Mirrors ExitWorktreeTool.ts cleanup logic.
        """
        if isinstance(session, str):
            session = self._sessions.get(session)
            if not session:
                return f"Session {session!r} not found"

        # Remove worktree
        try:
            self._git("worktree", "remove", "--force", session.worktree_path)
        except RuntimeError:
            # Fallback: remove directory manually
            if Path(session.worktree_path).exists():
                shutil.rmtree(session.worktree_path, ignore_errors=True)

        # Delete temp branch
        if session.is_new_branch:
            try:
                self._git("branch", "-D", session.branch)
            except RuntimeError:
                pass  # branch may not exist if worktree was never committed

        self._sessions.pop(session.session_id, None)
        return f"Worktree {session.worktree_path!r} removed (branch={session.branch!r})"

    def list_worktrees(self) -> list[str]:
        """List all git worktrees (including the main one)."""
        try:
            return self._git("worktree", "list").splitlines()
        except Exception:
            return []

    def active_sessions(self) -> list[WorktreeSession]:
        return list(self._sessions.values())


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

WORKTREE_ENTER_SCHEMA = ToolInputJSONSchema(
    properties={
        "new_branch":   {"type": "string", "description": "Name for the new branch (auto-generated if omitted)"},
        "base_branch":  {"type": "string", "description": "Branch to base the worktree on (default: current branch)"},
    },
).to_json_schema()

WORKTREE_EXIT_SCHEMA = ToolInputJSONSchema(
    properties={
        "session_id": {"type": "string", "description": "Worktree session ID to exit and clean up"},
    },
    required=["session_id"],
).to_json_schema()


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def register_worktree_tools(
    registry: ToolRegistry,
    manager: WorktreeManager | None = None,
    cwd: str = ".",
) -> WorktreeManager:
    """
    Register worktree_enter and worktree_exit tools.
    Returns the WorktreeManager instance.
    """
    manager = manager or WorktreeManager(repo_cwd=cwd)
    existing = set(registry.list_names())

    if "worktree_enter" not in existing:
        def worktree_enter(new_branch: str = "", base_branch: str = "") -> str:
            try:
                session = manager.create(
                    base_branch=base_branch or None,
                    new_branch=new_branch or None,
                )
                return (
                    f"Entered worktree: {session.worktree_path}\n"
                    f"Branch: {session.branch}\n"
                    f"Session ID: {session.session_id}\n"
                    "Use worktree_exit with this session_id when done."
                )
            except RuntimeError as exc:
                return f"Error: {exc}"

        registry.add(ToolDefinition(
            name="worktree_enter",
            description=(
                "Create an isolated git worktree for safe experimentation. "
                "Returns a session_id. Use worktree_exit when done."
            ),
            parameters=WORKTREE_ENTER_SCHEMA,
            handler=worktree_enter,
            is_read_only=False,
            tags=["git", "worktree"],
        ))

    if "worktree_exit" not in existing:
        def worktree_exit(session_id: str) -> str:
            return manager.cleanup(session_id)

        registry.add(ToolDefinition(
            name="worktree_exit",
            description="Remove a git worktree session created by worktree_enter.",
            parameters=WORKTREE_EXIT_SCHEMA,
            handler=worktree_exit,
            is_read_only=False,
            tags=["git", "worktree"],
        ))

    return manager


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent))

    from ag2_patterns.tools.tool_registry import ToolRegistry
    from ag2_patterns.tools.tool_executor import ToolExecutor

    print("=== WorktreeManager Demo ===\n")

    # Find a git repo to test with
    cwd = str(Path(__file__).parent.parent.parent)
    manager = WorktreeManager(repo_cwd=cwd)

    if not manager._is_git_repo():
        print(f"Skipping worktree test — {cwd} is not a git repo")
    else:
        # List current worktrees
        wts = manager.list_worktrees()
        print(f"Current worktrees ({len(wts)}):")
        for wt in wts:
            print(f"  {wt}")

        # Register tools
        registry = ToolRegistry()
        register_worktree_tools(registry, manager=manager, cwd=cwd)
        executor = ToolExecutor(registry)

        # Enter worktree
        r_enter = executor.execute("worktree_enter", {"new_branch": "ag2-demo-test"})
        print(f"\nworktree_enter:\n{r_enter.content}")

        if not r_enter.is_error:
            # Extract session_id
            for line in r_enter.content.splitlines():
                if "Session ID:" in line:
                    session_id = line.split(":")[-1].strip()
                    break
            else:
                session_id = list(manager._sessions.keys())[0]

            # Exit worktree
            r_exit = executor.execute("worktree_exit", {"session_id": session_id})
            print(f"worktree_exit: {r_exit.content}")
            assert not r_exit.is_error

        print("\n✓ WorktreeManager demo complete")

    # WorktreeSession dataclass
    s = WorktreeSession("s1", "/orig", "/wt", "main", False, time.time())
    assert s.summary().startswith("Worktree session")
    print("✓ WorktreeSession dataclass OK")
