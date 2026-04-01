"""
Dependency Graph
================
Grafo de dependencias entre pasos de una tarea planificada.

Fuente original (TypeScript):
  - src/Task.ts          — TaskType, TaskStatus, isTerminalTaskStatus()
  - src/tasks/           — LocalAgentTask, LocalShellTask, etc.
  - src/QueryEngine.ts   — manejo de sub-tareas y chain tracking

Patrones extraídos:
  1. TaskStatus: pending | running | completed | failed | killed
  2. Orden topológico para ejecutar pasos con dependencias.
  3. Detección de ciclos.
  4. Ejecución paralela de pasos sin dependencias.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator


# ---------------------------------------------------------------------------
# Task status (mirrors TaskStatus in Task.ts)
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


def is_terminal(status: TaskStatus) -> bool:
    """Mirrors isTerminalTaskStatus() in Task.ts."""
    return status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.SKIPPED)


# ---------------------------------------------------------------------------
# Task node
# ---------------------------------------------------------------------------

@dataclass
class TaskNode:
    """A single step in a task plan with its dependencies."""
    id: int | str
    description: str
    task_type: str = "generic"          # bash | file_op | analysis | llm | etc.
    depends_on: list[int | str] = field(default_factory=list)
    estimated_complexity: str = "medium"  # low | medium | high
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str = ""

    @property
    def is_terminal(self) -> bool:
        return is_terminal(self.status)

    @property
    def can_run(self) -> bool:
        return self.status == TaskStatus.PENDING


# ---------------------------------------------------------------------------
# Dependency graph
# ---------------------------------------------------------------------------

class DependencyGraph:
    """
    DAG of task steps with topological ordering and parallel execution support.

    Mirrors the task graph implicit in Claude Code's task orchestration,
    made explicit here for AG2 multi-agent pipelines.

    Usage:
        graph = DependencyGraph()
        graph.add(TaskNode(1, "Read source files", task_type="file_op"))
        graph.add(TaskNode(2, "Analyze code", depends_on=[1], task_type="llm"))
        graph.add(TaskNode(3, "Run tests", depends_on=[1], task_type="bash"))
        graph.add(TaskNode(4, "Write report", depends_on=[2, 3], task_type="llm"))

        for batch in graph.ready_batches():
            # Execute all tasks in `batch` in parallel
            for task in batch:
                execute(task)
                graph.mark_completed(task.id)
    """

    def __init__(self) -> None:
        self._nodes: dict[int | str, TaskNode] = {}

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def add(self, node: TaskNode) -> None:
        self._nodes[node.id] = node

    def add_many(self, nodes: list[TaskNode]) -> None:
        for node in nodes:
            self.add(node)

    def from_plan_dict(self, plan: dict[str, Any]) -> "DependencyGraph":
        """
        Build graph from a planner JSON output dict.
        Expected format: {"steps": [{"id": 1, "description": ..., "depends_on": [...]}]}
        """
        for step in plan.get("steps", []):
            self.add(TaskNode(
                id=step["id"],
                description=step["description"],
                task_type=step.get("type", "generic"),
                depends_on=step.get("depends_on", []),
                estimated_complexity=step.get("estimated_complexity", "medium"),
            ))
        return self

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> list[str]:
        """
        Check for:
          - Missing dependencies (reference to non-existent node)
          - Cycles
        Returns list of error strings (empty = valid).
        """
        errors: list[str] = []
        for node in self._nodes.values():
            for dep in node.depends_on:
                if dep not in self._nodes:
                    errors.append(f"Node {node.id} depends on {dep} which does not exist")
        if self._has_cycle():
            errors.append("Dependency graph contains a cycle")
        return errors

    def _has_cycle(self) -> bool:
        visited: set = set()
        rec_stack: set = set()

        def dfs(node_id: int | str) -> bool:
            visited.add(node_id)
            rec_stack.add(node_id)
            node = self._nodes[node_id]
            for dep in node.depends_on:
                if dep not in visited:
                    if dfs(dep):
                        return True
                elif dep in rec_stack:
                    return True
            rec_stack.discard(node_id)
            return False

        for nid in self._nodes:
            if nid not in visited:
                if dfs(nid):
                    return True
        return False

    # ------------------------------------------------------------------
    # Execution order
    # ------------------------------------------------------------------

    def topological_order(self) -> list[TaskNode]:
        """
        Returns nodes in topological order (dependencies first).
        Raises ValueError on cycles.
        """
        in_degree: dict[int | str, int] = {nid: 0 for nid in self._nodes}
        for node in self._nodes.values():
            for dep in node.depends_on:
                if dep in in_degree:
                    in_degree[node.id] = in_degree.get(node.id, 0) + 1

        queue = deque(nid for nid, deg in in_degree.items() if deg == 0)
        order: list[TaskNode] = []

        # Rebuild in_degree based on reverse edges
        rev_deps: dict[int | str, list[int | str]] = {nid: [] for nid in self._nodes}
        for node in self._nodes.values():
            for dep in node.depends_on:
                rev_deps[dep].append(node.id)

        in_degree = {nid: len(n.depends_on) for nid, n in self._nodes.items()}
        queue = deque(nid for nid, deg in in_degree.items() if deg == 0)

        while queue:
            nid = queue.popleft()
            order.append(self._nodes[nid])
            for dependent in rev_deps[nid]:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    queue.append(dependent)

        if len(order) != len(self._nodes):
            raise ValueError("Cycle detected in dependency graph")
        return order

    def ready_batches(self) -> Iterator[list[TaskNode]]:
        """
        Yield batches of nodes that can be executed in parallel.
        Each batch contains nodes whose dependencies are all completed.
        """
        completed: set[int | str] = set()

        while True:
            ready = [
                node for node in self._nodes.values()
                if node.can_run and all(
                    dep in completed or
                    self._nodes.get(dep, TaskNode(dep, "")).status == TaskStatus.COMPLETED
                    for dep in node.depends_on
                )
            ]
            if not ready:
                break
            yield ready
            # Advance completed set (caller is responsible for marking nodes)
            newly_completed = {
                nid for nid, node in self._nodes.items()
                if is_terminal(node.status) and nid not in completed
            }
            if not newly_completed:
                break  # no progress — avoid infinite loop
            completed |= newly_completed

    # ------------------------------------------------------------------
    # Status updates
    # ------------------------------------------------------------------

    def mark_running(self, node_id: int | str) -> None:
        if node_id in self._nodes:
            self._nodes[node_id].status = TaskStatus.RUNNING

    def mark_completed(self, node_id: int | str, result: Any = None) -> None:
        if node_id in self._nodes:
            node = self._nodes[node_id]
            node.status = TaskStatus.COMPLETED
            node.result = result

    def mark_failed(self, node_id: int | str, error: str = "") -> None:
        if node_id in self._nodes:
            node = self._nodes[node_id]
            node.status = TaskStatus.FAILED
            node.error = error

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def pending_nodes(self) -> list[TaskNode]:
        return [n for n in self._nodes.values() if n.status == TaskStatus.PENDING]

    def failed_nodes(self) -> list[TaskNode]:
        return [n for n in self._nodes.values() if n.status == TaskStatus.FAILED]

    def all_completed(self) -> bool:
        return all(is_terminal(n.status) for n in self._nodes.values())

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for node in self._nodes.values():
            counts[node.status.value] = counts.get(node.status.value, 0) + 1
        return {"total": len(self._nodes), "by_status": counts}


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    graph = DependencyGraph()
    graph.add_many([
        TaskNode(1, "Clone repository", task_type="bash"),
        TaskNode(2, "Install dependencies", task_type="bash", depends_on=[1]),
        TaskNode(3, "Run linter", task_type="bash", depends_on=[2]),
        TaskNode(4, "Run tests", task_type="bash", depends_on=[2]),
        TaskNode(5, "Build docs", task_type="bash", depends_on=[2]),
        TaskNode(6, "Generate report", task_type="llm", depends_on=[3, 4, 5]),
    ])

    errors = graph.validate()
    print(f"Validation errors: {errors}")

    print("\nTopological order:")
    for node in graph.topological_order():
        print(f"  [{node.id}] {node.description}")

    print("\nExecution batches (parallel groups):")
    for i, batch in enumerate(graph.ready_batches(), 1):
        print(f"  Batch {i}: {[n.description for n in batch]}")
        for node in batch:
            graph.mark_completed(node.id, result=f"done_{node.id}")

    print(f"\nAll completed: {graph.all_completed()}")
    print(f"Summary: {graph.summary()}")
