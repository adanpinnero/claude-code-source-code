"""
Task Manager
============
Gestión de tareas de agente en memoria (session-scoped).

Fuente original (TypeScript):
  - src/Task.ts                  — Task definition, TaskStatus
  - src/tools/TaskCreateTool.ts  — task_create
  - src/tools/TaskGetTool.ts     — task_get
  - src/tools/TaskListTool.ts    — task_list
  - src/tools/TaskUpdateTool.ts  — task_update
  - src/tools/TaskOutputTool.ts  — task_output
  - src/tools/TaskStopTool.ts    — task_stop (stop a running task by ID)

Patrones clave:
  - Tareas tienen ID único, título, descripción, estado y output acumulado.
  - TaskStatus: pending → running → completed | failed | killed
  - Los agentes pueden crear tareas, marcarlas en progreso, y acumular output.
  - TaskStore es un singleton por sesión (como el estado en Claude Code).
  - Mirrors the V2 task system used in multi-agent coordination.

Usage:
    store = TaskStore()
    register_task_tools(registry, store)
    executor = ToolExecutor(registry)
    r = executor.execute("task_create", {"title": "Analyze code", "description": "..."})
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .schemas import ToolDefinition, ToolInputJSONSchema
from .tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Task status (mirrors TaskStatus in Task.ts)
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"
    KILLED    = "killed"


def is_terminal(status: TaskStatus) -> bool:
    return status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.KILLED)


# ---------------------------------------------------------------------------
# Task data model
# ---------------------------------------------------------------------------

@dataclass
class AgentTask:
    """
    A single task managed by the agent.
    Mirrors the Task interface in src/Task.ts.
    """
    id: str
    title: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    output: str = ""
    error: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "output": self.output[:500] if len(self.output) > 500 else self.output,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def summary(self) -> str:
        icon = {"pending": "○", "running": "→", "completed": "✓", "failed": "✗", "killed": "⊘"}.get(
            self.status.value, "?"
        )
        out_preview = f" | output: {self.output[:80]}..." if self.output else ""
        return f"{icon} [{self.id}] {self.title} ({self.status.value}){out_preview}"


# ---------------------------------------------------------------------------
# Task store
# ---------------------------------------------------------------------------

class TaskStore:
    """
    In-memory task store for the agent session.
    Mirrors the task state management in src/Task.ts.

    Usage:
        store = TaskStore()
        task = store.create("Analyze repo", "Read all Python files and summarize")
        store.update(task.id, status=TaskStatus.RUNNING)
        store.append_output(task.id, "Found 42 Python files.\n")
        store.update(task.id, status=TaskStatus.COMPLETED)
        print(store.get(task.id).summary())
    """

    def __init__(self) -> None:
        self._tasks: dict[str, AgentTask] = {}

    def create(
        self,
        title: str,
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AgentTask:
        """Create a new task and return it."""
        task = AgentTask(
            id=str(uuid.uuid4())[:8],
            title=title,
            description=description,
            metadata=metadata or {},
        )
        self._tasks[task.id] = task
        return task

    def get(self, task_id: str) -> AgentTask | None:
        return self._tasks.get(task_id)

    def list(self, status_filter: TaskStatus | None = None) -> list[AgentTask]:
        tasks = list(self._tasks.values())
        if status_filter:
            tasks = [t for t in tasks if t.status == status_filter]
        return sorted(tasks, key=lambda t: t.created_at)

    def update(
        self,
        task_id: str,
        status: TaskStatus | None = None,
        output: str | None = None,
        error: str | None = None,
    ) -> AgentTask:
        """Update a task's status and/or replace its output."""
        task = self._tasks.get(task_id)
        if not task:
            raise KeyError(f"Task {task_id!r} not found")
        if status is not None:
            task.status = status
        if output is not None:
            task.output = output
        if error is not None:
            task.error = error
        task.updated_at = time.time()
        return task

    def append_output(self, task_id: str, chunk: str) -> None:
        """Append a chunk to a task's output (streaming updates)."""
        task = self._tasks.get(task_id)
        if task:
            task.output += chunk
            task.updated_at = time.time()

    def stop(self, task_id: str) -> str:
        """Kill a running task (mirrors TaskStopTool)."""
        task = self._tasks.get(task_id)
        if not task:
            return f"Task {task_id!r} not found"
        if is_terminal(task.status):
            return f"Task {task_id!r} already in terminal state: {task.status.value}"
        task.status = TaskStatus.KILLED
        task.updated_at = time.time()
        return f"Task {task_id!r} killed."

    def clear(self) -> None:
        self._tasks.clear()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

TASK_CREATE_SCHEMA = ToolInputJSONSchema(
    properties={
        "title":       {"type": "string", "description": "Short task title"},
        "description": {"type": "string", "description": "Detailed task description"},
    },
    required=["title"],
).to_json_schema()

TASK_GET_SCHEMA = ToolInputJSONSchema(
    properties={
        "task_id": {"type": "string", "description": "Task ID to retrieve"},
    },
    required=["task_id"],
).to_json_schema()

TASK_LIST_SCHEMA = ToolInputJSONSchema(
    properties={
        "status": {
            "type": "string",
            "description": "Filter by status: pending / running / completed / failed / killed",
        },
    },
).to_json_schema()

TASK_UPDATE_SCHEMA = ToolInputJSONSchema(
    properties={
        "task_id": {"type": "string", "description": "Task ID to update"},
        "status":  {
            "type": "string",
            "description": "New status: pending / running / completed / failed / killed",
        },
        "output":  {"type": "string", "description": "Replace task output with this value"},
    },
    required=["task_id"],
).to_json_schema()

TASK_OUTPUT_SCHEMA = ToolInputJSONSchema(
    properties={
        "task_id": {"type": "string", "description": "Task ID to get output for"},
    },
    required=["task_id"],
).to_json_schema()

TASK_STOP_SCHEMA = ToolInputJSONSchema(
    properties={
        "task_id": {"type": "string", "description": "Task ID to stop/kill"},
    },
    required=["task_id"],
).to_json_schema()


# ---------------------------------------------------------------------------
# Tool handler implementations
# ---------------------------------------------------------------------------

def _make_task_create(store: TaskStore):
    def task_create(title: str, description: str = "") -> str:
        task = store.create(title, description)
        return f"Created task {task.id!r}: {task.title} (status=pending)"
    return task_create


def _make_task_get(store: TaskStore):
    def task_get(task_id: str) -> str:
        task = store.get(task_id)
        if not task:
            return f"Error: Task {task_id!r} not found"
        import json as _json
        return _json.dumps(task.to_dict(), indent=2)
    return task_get


def _make_task_list(store: TaskStore):
    def task_list(status: str = "") -> str:
        filter_status = TaskStatus(status) if status else None
        tasks = store.list(filter_status)
        if not tasks:
            return f"No tasks{f' with status={status!r}' if status else ''}."
        return "\n".join(t.summary() for t in tasks)
    return task_list


def _make_task_update(store: TaskStore):
    def task_update(task_id: str, status: str = "", output: str | None = None) -> str:
        try:
            new_status = TaskStatus(status) if status else None
            task = store.update(task_id, status=new_status, output=output)
            return f"Updated task {task_id!r}: {task.summary()}"
        except (KeyError, ValueError) as exc:
            return f"Error: {exc}"
    return task_update


def _make_task_output(store: TaskStore):
    def task_output(task_id: str) -> str:
        task = store.get(task_id)
        if not task:
            return f"Error: Task {task_id!r} not found"
        return task.output or f"(task {task_id!r} has no output yet)"
    return task_output


def _make_task_stop(store: TaskStore):
    def task_stop(task_id: str) -> str:
        return store.stop(task_id)
    return task_stop


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def register_task_tools(
    registry: ToolRegistry,
    store: TaskStore | None = None,
) -> TaskStore:
    """
    Register all 6 task management tools on the given registry.
    Returns the TaskStore instance (creates one if not provided).
    """
    store = store or TaskStore()
    existing = set(registry.list_names())

    if "task_create" not in existing:
        registry.add(ToolDefinition(
            name="task_create",
            description="Create a new task. Returns the task ID.",
            parameters=TASK_CREATE_SCHEMA,
            handler=_make_task_create(store),
            is_read_only=False,
            tags=["task", "orchestration"],
        ))

    if "task_get" not in existing:
        registry.add(ToolDefinition(
            name="task_get",
            description="Get a task by ID. Returns its title, status, and output.",
            parameters=TASK_GET_SCHEMA,
            handler=_make_task_get(store),
            is_read_only=True,
            tags=["task"],
        ))

    if "task_list" not in existing:
        registry.add(ToolDefinition(
            name="task_list",
            description="List all tasks, optionally filtered by status.",
            parameters=TASK_LIST_SCHEMA,
            handler=_make_task_list(store),
            is_read_only=True,
            tags=["task"],
        ))

    if "task_update" not in existing:
        registry.add(ToolDefinition(
            name="task_update",
            description="Update a task's status and/or output.",
            parameters=TASK_UPDATE_SCHEMA,
            handler=_make_task_update(store),
            is_read_only=False,
            tags=["task"],
        ))

    if "task_output" not in existing:
        registry.add(ToolDefinition(
            name="task_output",
            description="Get the full output of a task.",
            parameters=TASK_OUTPUT_SCHEMA,
            handler=_make_task_output(store),
            is_read_only=True,
            tags=["task"],
        ))

    if "task_stop" not in existing:
        registry.add(ToolDefinition(
            name="task_stop",
            description="Stop (kill) a running task by ID.",
            parameters=TASK_STOP_SCHEMA,
            handler=_make_task_stop(store),
            is_read_only=False,
            tags=["task"],
        ))

    return store


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent))

    from ag2_patterns.tools.tool_registry import ToolRegistry
    from ag2_patterns.tools.tool_executor import ToolExecutor

    print("=== Task Manager Demo ===\n")

    registry = ToolRegistry()
    store = register_task_tools(registry)
    executor = ToolExecutor(registry)

    # Create tasks
    r1 = executor.execute("task_create", {"title": "Analyze codebase", "description": "Read all files"})
    print(f"Create: {r1.content}")
    task_id = r1.content.split("'")[1]

    # List
    r2 = executor.execute("task_list", {})
    print(f"List: {r2.content}")

    # Update status
    r3 = executor.execute("task_update", {"task_id": task_id, "status": "running"})
    print(f"Update: {r3.content}")

    # Append output manually
    store.append_output(task_id, "Found 42 Python files\n")
    store.append_output(task_id, "Found 3 config files\n")

    # Get output
    r4 = executor.execute("task_output", {"task_id": task_id})
    print(f"Output:\n{r4.content}")

    # Complete
    r5 = executor.execute("task_update", {"task_id": task_id, "status": "completed"})
    print(f"Complete: {r5.content}")

    # Get
    r6 = executor.execute("task_get", {"task_id": task_id})
    print(f"Get: {r6.content}")

    # Stop a running task
    r7 = executor.execute("task_create", {"title": "Background job"})
    bg_id = r7.content.split("'")[1]
    executor.execute("task_update", {"task_id": bg_id, "status": "running"})
    r8 = executor.execute("task_stop", {"task_id": bg_id})
    print(f"Stop: {r8.content}")

    assert store.get(bg_id).status == TaskStatus.KILLED
    print("\n✓ All task management operations verified")
