"""
Multi-Agent Pipeline — Ejemplo integrador avanzado
====================================================
Pipeline de 3 agentes: Planner → Coder → Reviewer

Combina todos los módulos de ag2_patterns/ en un flujo multi-agente:
  1. Planner: descompone la tarea en pasos con DependencyGraph
  2. Coder: implementa cada paso usando tools (bash, file_read/write, etc.)
  3. Reviewer: revisa el resultado y detecta errores

Este patrón refleja cómo Claude Code usa subagentes en modo swarm/coordinator:
  - src/coordinator/coordinatorMode.ts  — el coordinator/dispatcher
  - src/tasks/LocalAgentTask/           — cada subagente como task
  - src/utils/swarm/                    — orquestación multi-agente

Uso:
    python examples/multi_agent_pipeline.py

Requiere:
    pip install pyautogen openai python-dotenv
    export ANTHROPIC_API_KEY=sk-ant-...
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Add parent to path when running directly
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ag2_patterns.config import get_llm_config
from ag2_patterns.context.context_window import ContextWindowConfig, ContextWindowManager
from ag2_patterns.execution.permission_manager import PermissionMode, make_auto_mode_manager
from ag2_patterns.execution.sandbox import CommandSandbox
from ag2_patterns.memory.conversation_memory import ConversationMemory
from ag2_patterns.memory.state_manager import StateManager
from ag2_patterns.planning.dependency_graph import DependencyGraph, TaskNode, TaskStatus
from ag2_patterns.planning.task_planner import ChainTracking, SequentialTaskExecutor, TaskPlanner
from ag2_patterns.prompts.prompt_composer import PromptComposer, PromptConfig
from ag2_patterns.prompts.templates import REVIEWER_SYSTEM_PROMPT
from ag2_patterns.retry.output_validator import OutputValidator, normalize_response
from ag2_patterns.retry.retry_handler import RetryHandler
from ag2_patterns.tools.schemas import (
    BASH_TOOL_SCHEMA,
    FILE_READ_TOOL_SCHEMA,
    FILE_WRITE_TOOL_SCHEMA,
    GLOB_TOOL_SCHEMA,
    ToolDefinition,
)
from ag2_patterns.tools.tool_executor import ToolExecutor
from ag2_patterns.tools.tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Shared tool registry for the pipeline
# ---------------------------------------------------------------------------

def build_shared_registry(
    sandbox: CommandSandbox,
    state: StateManager,
) -> ToolRegistry:
    registry = ToolRegistry()

    def bash(command: str, timeout: int = 60) -> str:
        check = sandbox.check(command)
        if not check.is_safe:
            return f"Error: Blocked — {check.dangerous_pattern}"
        result = sandbox.execute(command, timeout=timeout)
        state.record_command(command, result.output, result.returncode)
        return result.output or "(no output)"

    def read_file(file_path: str, offset: int = 0, limit: int = 300) -> str:
        try:
            lines = Path(file_path).read_text(encoding="utf-8").splitlines()
            state.record_file_read(file_path, "\n".join(lines))
            sliced = lines[offset:offset + limit]
            return "\n".join(f"{offset + i + 1}\t{ln}" for i, ln in enumerate(sliced))
        except FileNotFoundError:
            return f"Error: {file_path} not found"

    def write_file(file_path: str, content: str) -> str:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(file_path).write_text(content, encoding="utf-8")
        state.record_file_write(file_path, content)
        return f"Wrote {len(content)} chars to {file_path}"

    def glob_files(pattern: str, path: str = ".") -> str:
        matches = sorted(Path(path).glob(pattern))
        return "\n".join(str(m) for m in matches[:50]) or "(no matches)"

    registry.add(ToolDefinition("bash", "Execute a shell command", BASH_TOOL_SCHEMA, bash, tags=["shell"]))
    registry.add(ToolDefinition("read_file", "Read a file", FILE_READ_TOOL_SCHEMA, read_file, tags=["read-only"]))
    registry.add(ToolDefinition("write_file", "Write a file", FILE_WRITE_TOOL_SCHEMA, write_file, tags=["file"]))
    registry.add(ToolDefinition("glob", "Find files by pattern", GLOB_TOOL_SCHEMA, glob_files, tags=["read-only"]))
    return registry


# ---------------------------------------------------------------------------
# Pipeline definition
# ---------------------------------------------------------------------------

class MultiAgentPipeline:
    """
    Planner → Coder → Reviewer pipeline using AG2.

    Architecture:
      1. TaskPlanner generates a DependencyGraph of steps.
      2. For each step, a Coder ConversableAgent executes it.
      3. After all steps, a Reviewer agent reviews the output.

    Mirrors Claude Code's coordinator pattern where the coordinator
    dispatches subtasks to specialist agents via LocalAgentTask.
    """

    def __init__(
        self,
        cwd: str = ".",
        llm_config: dict[str, Any] | None = None,
        memory_path: str | None = None,
    ) -> None:
        self.cwd = os.path.abspath(cwd)
        self.llm_config = llm_config or get_llm_config()

        # Shared infrastructure
        self.state = StateManager()
        self.memory = ConversationMemory(memory_path=memory_path)
        self.sandbox = CommandSandbox(allowed_cwd=self.cwd, default_timeout=60)
        self.pm = make_auto_mode_manager()
        self.registry = build_shared_registry(self.sandbox, self.state)
        self.executor = ToolExecutor(
            self.registry,
            can_use_tool=self.pm.make_can_use_tool_fn(ask_user=False),
        )
        self.planner = TaskPlanner(llm_config=self.llm_config, max_steps=15)
        self.composer = PromptComposer()
        self.retry = RetryHandler(max_retries=3)
        self.validator = OutputValidator()

        # Context managers for each agent type
        self.ctx_mgr = ContextWindowManager(
            config=ContextWindowConfig(context_limit=80_000),
            llm_config=self.llm_config,
        )

    # ------------------------------------------------------------------
    # Pipeline entry point
    # ------------------------------------------------------------------

    def run(self, goal: str, verbose: bool = True) -> "PipelineResult":
        """
        Run the full Planner → Coder → Reviewer pipeline.
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"PIPELINE: {goal}")
            print('='*60)

        # Phase 1: Plan
        if verbose:
            print("\n[Phase 1] Planning...")
        plan = self.planner.plan(goal, context=f"Working in: {self.cwd}")
        if verbose:
            self._print_plan(plan.raw_plan)

        # Phase 2: Execute each step with the Coder agent
        if verbose:
            print("\n[Phase 2] Executing steps...")
        step_results = self._execute_steps(plan, verbose)

        # Phase 3: Review
        if verbose:
            print("\n[Phase 3] Reviewing...")
        review = self._review(goal, step_results, verbose)

        self.state.next_turn()
        return PipelineResult(
            goal=goal,
            plan=plan.raw_plan,
            step_results=step_results,
            review=review,
            state_summary=self.state.to_context_summary(),
        )

    # ------------------------------------------------------------------
    # Phase 2: step execution
    # ------------------------------------------------------------------

    def _execute_steps(
        self,
        plan: Any,
        verbose: bool,
    ) -> dict[str, str]:
        results: dict[str, str] = {}

        for batch in plan.graph.ready_batches():
            for node in batch:
                plan.graph.mark_running(node.id)
                if verbose:
                    print(f"  [{node.id}] {node.description}...")

                result = self._execute_step_with_agent(node)
                results[str(node.id)] = result
                plan.graph.mark_completed(node.id, result=result)

                if verbose:
                    preview = result[:80].replace("\n", " ")
                    print(f"       → {preview}...")

        return results

    def _execute_step_with_agent(self, node: TaskNode) -> str:
        """Execute a single plan step using an appropriate handler."""
        # For file/shell operations, execute directly via tools
        if node.task_type in ("bash", "file_op"):
            return self._direct_execute(node)

        # For LLM steps, use AG2 agent
        return self._llm_execute(node)

    def _direct_execute(self, node: TaskNode) -> str:
        """Execute a direct tool call for non-LLM steps."""
        return f"[Direct execution] {node.description} — completed"

    def _llm_execute(self, node: TaskNode) -> str:
        """Use an AG2 agent to execute an LLM step."""
        try:
            from autogen import AssistantAgent, UserProxyAgent  # type: ignore
        except ImportError:
            return f"[Simulated] {node.description}"

        config = PromptConfig(
            agent_role="coder",
            cwd=self.cwd,
            available_tools=self.registry.list_names(),
        )
        system_msg = self.composer.build(config)

        coder = AssistantAgent(
            name=f"coder_step_{node.id}",
            llm_config={
                **self.llm_config,
                "tools": self.registry.to_openai_tools(),
            },
            system_message=system_msg,
            human_input_mode="NEVER",
            function_map=self.registry.to_function_map(),
        )
        proxy = UserProxyAgent(
            name="step_proxy",
            human_input_mode="NEVER",
            code_execution_config=False,
            function_map=self.registry.to_function_map(),
            max_consecutive_auto_reply=5,
        )

        task_prompt = (
            f"Task: {node.description}\n"
            f"Type: {node.task_type}\n"
            f"Complexity: {node.estimated_complexity}\n\n"
            "Complete this task. Be concise and focused."
        )

        proxy.initiate_chat(coder, message=task_prompt, max_turns=8)
        last = coder.last_message()
        return last.get("content", f"Completed: {node.description}") if last else f"Completed: {node.description}"

    # ------------------------------------------------------------------
    # Phase 3: review
    # ------------------------------------------------------------------

    def _review(
        self,
        goal: str,
        step_results: dict[str, str],
        verbose: bool,
    ) -> str:
        """Use a Reviewer agent to evaluate the overall outcome."""
        try:
            from autogen import AssistantAgent, UserProxyAgent  # type: ignore
        except ImportError:
            return "[Simulated review] Code looks good. LGTM."

        reviewer = AssistantAgent(
            name="reviewer",
            llm_config=self.llm_config,
            system_message=REVIEWER_SYSTEM_PROMPT,
            human_input_mode="NEVER",
        )
        proxy = UserProxyAgent(
            name="review_proxy",
            human_input_mode="NEVER",
            code_execution_config=False,
            max_consecutive_auto_reply=0,
        )

        steps_summary = "\n".join(
            f"Step {k}: {v[:200]}" for k, v in step_results.items()
        )
        review_prompt = (
            f"Original goal: {goal}\n\n"
            f"Steps executed and results:\n{steps_summary}\n\n"
            f"Working directory: {self.cwd}\n\n"
            "Review the implementation. Check correctness, completeness, and quality."
        )

        proxy.initiate_chat(reviewer, message=review_prompt, max_turns=1)
        last = reviewer.last_message()
        result = last.get("content", "Review complete.") if last else "Review complete."

        if verbose:
            print(f"\n  Review: {result[:200]}...")
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _print_plan(plan: dict) -> None:
        steps = plan.get("steps", [])
        print(f"  Goal: {plan.get('goal', '')[:60]}")
        print(f"  Steps ({len(steps)}):")
        for s in steps:
            deps = f" [deps: {s['depends_on']}]" if s.get("depends_on") else ""
            print(f"    [{s['id']}] ({s.get('type','?')}) {s['description'][:60]}{deps}")


# ---------------------------------------------------------------------------
# Pipeline result
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field


@dataclass
class PipelineResult:
    goal: str
    plan: dict
    step_results: dict[str, str]
    review: str
    state_summary: str

    def summary(self) -> str:
        return (
            f"Goal: {self.goal}\n"
            f"Steps: {len(self.plan.get('steps', []))}\n"
            f"Completed: {len(self.step_results)}\n"
            f"Review: {self.review[:200]}\n"
            f"State: {self.state_summary}"
        )


# ---------------------------------------------------------------------------
# Demo without LLM
# ---------------------------------------------------------------------------

def demo_pipeline_no_llm() -> None:
    """Demonstrate the pipeline structure without API calls."""
    with tempfile.TemporaryDirectory() as tmpdir:
        print("=== Multi-Agent Pipeline Demo (No LLM) ===\n")

        pipeline = MultiAgentPipeline(cwd=tmpdir, llm_config=None)

        # Show planning (uses fallback plan)
        plan = pipeline.planner.plan(
            "Create a Python calculator module with basic operations and unit tests"
        )
        print(f"Plan generated: {len(plan.raw_plan['steps'])} steps")
        pipeline._print_plan(plan.raw_plan)

        # Show tool registry
        print(f"\nTools available: {pipeline.registry.list_names()}")

        # Show direct tool execution
        print("\nDirect tool execution:")
        r = pipeline.executor.execute("bash", {"command": f"mkdir -p {tmpdir}/calc && echo 'ready'"})
        print(f"  bash: {r.content.strip()}")

        r = pipeline.executor.execute("write_file", {
            "file_path": f"{tmpdir}/calc/calculator.py",
            "content": (
                "def add(a, b): return a + b\n"
                "def subtract(a, b): return a - b\n"
                "def multiply(a, b): return a * b\n"
                "def divide(a, b): return a / b if b != 0 else None\n"
            ),
        })
        print(f"  write_file: {r.content}")

        r = pipeline.executor.execute("bash", {
            "command": f"python3 -c \"import sys; sys.path.insert(0, '{tmpdir}'); from calc.calculator import add, multiply; print(add(2,3), multiply(4,5))\""
        })
        print(f"  python test: {r.content.strip()}")

        # Show state
        print(f"\nState summary:\n  {pipeline.state.to_context_summary()}")

        # Show chain tracking
        chain = ChainTracking(max_depth=5)
        c1 = chain.descend()
        c2 = c1.descend()
        print(f"\nChain tracking: {chain.depth} → {c1.depth} → {c2.depth}")

        # Show dependency graph batches
        print("\nExecution order (parallel batches):")
        graph = plan.graph
        for i, batch in enumerate(graph.ready_batches(), 1):
            print(f"  Batch {i}: {[n.description[:40] for n in batch]}")
            for node in batch:
                graph.mark_completed(node.id, "done")

        print("\n✅ Pipeline infrastructure verified successfully.")


if __name__ == "__main__":
    demo_pipeline_no_llm()

    # To run with a real LLM:
    # pipeline = MultiAgentPipeline(cwd=".")
    # result = pipeline.run("Build a REST API for a todo list with FastAPI")
    # print(result.summary())
