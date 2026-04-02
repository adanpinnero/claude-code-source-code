"""
Task Planner
============
Descomposición de tareas complejas en subtareas usando AG2.

Fuente original (TypeScript):
  - src/Task.ts                      — TaskType, TaskStatus, generateTaskId()
  - src/tasks/LocalAgentTask/        — subtask agent lifecycle
  - src/QueryEngine.ts               — QueryChainTracking, depth management
  - src/utils/task/framework.ts      — task execution framework

Patrones extraídos:
  1. El agente "planner" descompone una tarea en un JSON de pasos.
  2. Cada paso tiene: id, descripción, tipo, dependencias, complejidad.
  3. Control de profundidad de anidamiento (evitar loops infinitos).
  4. QueryChainTracking: chainId + depth para trazar la ejecución.
  5. Integración con DependencyGraph para ejecución ordenada.
  6. Soporte para GroupChat de AG2 (planner → executor → reviewer).
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .dependency_graph import DependencyGraph, TaskNode, TaskStatus

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chain tracking (mirrors QueryChainTracking in Tool.ts)
# ---------------------------------------------------------------------------

@dataclass
class ChainTracking:
    """
    Tracks the execution chain depth to prevent infinite recursion.
    Mirrors QueryChainTracking: {chainId, depth} in QueryEngine.ts.
    """
    chain_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    depth: int = 0
    max_depth: int = 5

    def descend(self) -> "ChainTracking":
        if self.depth >= self.max_depth:
            raise RecursionError(
                f"Max agent chain depth ({self.max_depth}) exceeded. "
                "Possible recursive task decomposition loop."
            )
        return ChainTracking(
            chain_id=self.chain_id,
            depth=self.depth + 1,
            max_depth=self.max_depth,
        )


# ---------------------------------------------------------------------------
# Task planner result
# ---------------------------------------------------------------------------

@dataclass
class PlanResult:
    """Result of task planning."""
    goal: str
    graph: DependencyGraph
    raw_plan: dict[str, Any] = field(default_factory=dict)
    chain: ChainTracking = field(default_factory=ChainTracking)


# ---------------------------------------------------------------------------
# Planner agent (AG2-based)
# ---------------------------------------------------------------------------

class TaskPlanner:
    """
    Uses an AG2 LLM agent to decompose complex tasks into a dependency graph.

    The planner produces a JSON plan, which is then parsed into a
    DependencyGraph for ordered execution.

    Usage:
        planner = TaskPlanner(llm_config=llm_config)
        plan = planner.plan("Build a REST API for a todo list app")
        for batch in plan.graph.ready_batches():
            for task in batch:
                execute(task)
                plan.graph.mark_completed(task.id)
    """

    PLANNER_SYSTEM_PROMPT = """You are an expert task planner for software engineering projects.

Given a complex goal, decompose it into concrete, executable steps.
Each step must be small enough to complete in a single tool call or LLM response.

Output a JSON object with this EXACT structure:
{
  "goal": "<the original goal>",
  "steps": [
    {
      "id": <integer>,
      "description": "<clear description of what to do>",
      "type": "<bash|file_read|file_write|llm_analysis|llm_generate|search|test>",
      "depends_on": [<list of step ids that must complete first>],
      "estimated_complexity": "<low|medium|high>"
    }
  ]
}

Rules:
- Steps must be concrete and actionable
- depends_on must only reference IDs of earlier steps
- Parallel steps (no shared dependencies) will be executed concurrently
- Maximum 20 steps per plan
- Output ONLY valid JSON, no explanation text"""

    def __init__(
        self,
        llm_config: dict[str, Any] | None = None,
        max_steps: int = 20,
        max_depth: int = 5,
    ) -> None:
        self.llm_config = llm_config
        self.max_steps = max_steps
        self.max_depth = max_depth

    def plan(
        self,
        goal: str,
        context: str = "",
        chain: ChainTracking | None = None,
    ) -> PlanResult:
        """
        Decompose `goal` into a DependencyGraph of steps.
        Uses LLM if llm_config provided, else returns a minimal fallback plan.
        """
        tracking = chain or ChainTracking(max_depth=self.max_depth)

        if self.llm_config:
            raw_plan = self._plan_with_llm(goal, context)
        else:
            raw_plan = self._fallback_plan(goal)

        graph = DependencyGraph().from_plan_dict(raw_plan)
        errors = graph.validate()
        if errors:
            logger.warning("Plan validation errors: %s", errors)
            # Fallback to linear plan on validation failure
            raw_plan = self._fallback_plan(goal)
            graph = DependencyGraph().from_plan_dict(raw_plan)

        return PlanResult(goal=goal, graph=graph, raw_plan=raw_plan, chain=tracking)

    def _plan_with_llm(self, goal: str, context: str) -> dict[str, Any]:
        try:
            from autogen import AssistantAgent, UserProxyAgent  # type: ignore

            planner_agent = AssistantAgent(
                name="task_planner",
                llm_config=self.llm_config,
                system_message=self.PLANNER_SYSTEM_PROMPT,
                human_input_mode="NEVER",
                max_consecutive_auto_reply=1,
            )
            proxy = UserProxyAgent(
                name="planning_proxy",
                human_input_mode="NEVER",
                code_execution_config=False,
                max_consecutive_auto_reply=0,
            )

            prompt = f"Goal: {goal}"
            if context:
                prompt += f"\n\nContext:\n{context}"
            prompt += f"\n\nMaximum steps: {self.max_steps}"

            proxy.initiate_chat(planner_agent, message=prompt, max_turns=1)
            response = planner_agent.last_message()
            content = response.get("content", "") if response else ""

            # Try to parse JSON from response
            plan = _extract_json_from_response(content)
            if plan and "steps" in plan:
                return plan

        except Exception as e:
            logger.error("LLM planning failed: %s", e)

        return self._fallback_plan(goal)

    @staticmethod
    def _fallback_plan(goal: str) -> dict[str, Any]:
        """Minimal linear plan when LLM is unavailable."""
        return {
            "goal": goal,
            "steps": [
                {
                    "id": 1,
                    "description": f"Analyze the task: {goal}",
                    "type": "llm_analysis",
                    "depends_on": [],
                    "estimated_complexity": "medium",
                },
                {
                    "id": 2,
                    "description": "Execute the main task",
                    "type": "llm_generate",
                    "depends_on": [1],
                    "estimated_complexity": "high",
                },
                {
                    "id": 3,
                    "description": "Verify and review results",
                    "type": "llm_analysis",
                    "depends_on": [2],
                    "estimated_complexity": "low",
                },
            ],
        }


# ---------------------------------------------------------------------------
# Sequential task executor (simple AG2 loop)
# ---------------------------------------------------------------------------

class SequentialTaskExecutor:
    """
    Executes a task plan step by step, dispatching to appropriate handlers.

    Mirrors the task execution loop in Claude Code's QueryEngine,
    adapted for AG2's agent-based architecture.
    """

    def __init__(
        self,
        handlers: dict[str, Callable[[TaskNode, dict[str, Any]], Any]] | None = None,
        on_step_start: Callable[[TaskNode], None] | None = None,
        on_step_done: Callable[[TaskNode, Any], None] | None = None,
        on_step_failed: Callable[[TaskNode, str], None] | None = None,
        stop_on_failure: bool = True,
    ) -> None:
        self.handlers = handlers or {}
        self.on_step_start = on_step_start
        self.on_step_done = on_step_done
        self.on_step_failed = on_step_failed
        self.stop_on_failure = stop_on_failure
        self._context: dict[str, Any] = {}  # shared context across steps

    def execute_plan(self, plan: PlanResult) -> dict[str, Any]:
        """
        Execute all steps in the plan respecting dependency order.
        Returns {step_id: result} dict.
        """
        results: dict[Any, Any] = {}
        graph = plan.graph

        for batch in graph.ready_batches():
            for node in batch:
                result = self._execute_step(node, graph)
                results[node.id] = result
                if node.status == TaskStatus.FAILED and self.stop_on_failure:
                    logger.warning("Stopping execution due to failure at step %s", node.id)
                    return results

        return results

    def _execute_step(self, node: TaskNode, graph: DependencyGraph) -> Any:
        graph.mark_running(node.id)
        if self.on_step_start:
            self.on_step_start(node)

        handler = self.handlers.get(node.task_type) or self.handlers.get("default")
        try:
            if handler:
                result = handler(node, self._context)
            else:
                result = f"[No handler for type '{node.task_type}'] — step: {node.description}"
            graph.mark_completed(node.id, result=result)
            if self.on_step_done:
                self.on_step_done(node, result)
            return result
        except Exception as e:
            error_msg = str(e)
            graph.mark_failed(node.id, error=error_msg)
            if self.on_step_failed:
                self.on_step_failed(node, error_msg)
            return None


# ---------------------------------------------------------------------------
# AG2 GroupChat-based multi-agent planner
# ---------------------------------------------------------------------------

def build_planning_group_chat(
    llm_config: dict[str, Any],
    max_round: int = 20,
) -> Any:
    """
    Build an AG2 GroupChat with planner + executor + reviewer agents.
    Returns (group_chat, manager) tuple.

    Pattern from Claude Code: coordinator dispatches to specialized agents.
    """
    try:
        from autogen import AssistantAgent, GroupChat, GroupChatManager, UserProxyAgent  # type: ignore
    except ImportError:
        raise ImportError("pyautogen is required. Install with: pip install pyautogen")

    from ..prompts.templates import PLANNER_SYSTEM_PROMPT, REVIEWER_SYSTEM_PROMPT

    planner = AssistantAgent(
        name="Planner",
        llm_config=llm_config,
        system_message=PLANNER_SYSTEM_PROMPT,
    )

    coder = AssistantAgent(
        name="Coder",
        llm_config=llm_config,
        system_message=(
            "You are an expert programmer. "
            "Implement the plan step by step. "
            "Write complete, working code. "
            "Test your implementation mentally before submitting."
        ),
    )

    reviewer = AssistantAgent(
        name="Reviewer",
        llm_config=llm_config,
        system_message=REVIEWER_SYSTEM_PROMPT,
    )

    user_proxy = UserProxyAgent(
        name="User",
        human_input_mode="NEVER",
        code_execution_config=False,
        max_consecutive_auto_reply=0,
    )

    group_chat = GroupChat(
        agents=[user_proxy, planner, coder, reviewer],
        messages=[],
        max_round=max_round,
        speaker_selection_method="round_robin",
    )
    manager = GroupChatManager(groupchat=group_chat, llm_config=llm_config)

    return group_chat, manager, user_proxy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_json_from_response(text: str) -> dict[str, Any] | None:
    import re
    # Try direct parse
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try JSON from markdown code blocks
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text):
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
    return None


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Demo without LLM (fallback plan)
    planner = TaskPlanner()
    plan = planner.plan("Build a REST API for a todo list application")

    print(f"Goal: {plan.goal}")
    print(f"Steps: {len(plan.raw_plan['steps'])}")
    for step in plan.raw_plan["steps"]:
        print(f"  [{step['id']}] ({step['type']}) {step['description']}")

    # Execute with dummy handlers
    def dummy_handler(node: TaskNode, ctx: dict) -> str:
        print(f"  Executing: {node.description}")
        return f"result_of_{node.id}"

    executor = SequentialTaskExecutor(
        handlers={"default": dummy_handler},
        on_step_start=lambda n: print(f"\n→ Starting: {n.description}"),
        on_step_done=lambda n, r: print(f"✓ Done: {n.description} → {r}"),
    )

    print("\n--- Execution ---")
    results = executor.execute_plan(plan)
    print(f"\nCompleted: {plan.graph.all_completed()}")
    print(f"Summary: {plan.graph.summary()}")

    # Chain tracking demo
    chain = ChainTracking(max_depth=3)
    c2 = chain.descend()
    print(f"\nChain depth: {chain.depth} → {c2.depth}")
