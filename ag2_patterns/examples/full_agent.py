"""
Full Agent — Comprehensive AG2 Patterns Demo
=============================================
Wires every module in ag2_patterns/ together into a single, runnable agent.

Fuente original (TypeScript):
  - src/QueryEngine.ts        — submitMessage() + tool execution loop
  - src/services/            — tool orchestration, compact, retry, permissions
  - src/utils/systemPrompt.ts — buildEffectiveSystemPrompt()
  - src/tools/               — ALL standard tools (bash, edit, glob, grep, web, todo, ...)
  - src/cost-tracker.ts      — token cost tracking
  - src/services/mcp/        — MCP server integration

Demonstrates (no API key required for demo_without_llm()):
   1. _partition_tool_calls()    — safe/unsafe tool batching
   2. AutoCompactCircuitBreaker  — failure-tolerant compaction
   3. ContextWindowConfig         — effective/compact/blocking thresholds
   4. get_git_context()           — dynamic git context in system prompt
   5. get_claude_md_context()     — CLAUDE.md injection in system prompt
   6. StateManager + ConversationMemory — session state and recall
   7. PermissionManager            — tool permission deny
   8. ToolResultBudget             — large-output spill detection
   9. DependencyGraph              — topological task scheduling
  10. str_replace / file_insert   — FileEditTool pattern
  11. web_fetch / web_search      — WebFetchTool / WebSearchTool
  12. todo_write                  — TodoWriteTool task list management
  13. notebook_edit               — NotebookEditTool Jupyter editing
  14. QueryLoop                   — main agentic query loop (no-LLM mode)
  15. CostTracker                 — per-turn token cost accounting
  16. StubMCPClient               — MCP tool registration and execution

AG2 integration patterns (used when config_list is provided):
  - OAI_CONFIG_LIST → get_config_list() → ConversableAgent(llm_config=...)
  - function_map=registry.to_function_map() for tool dispatch
  - human_input_mode="NEVER" for autonomous execution
  - agent.register_hook("process_message_before_send",
                        ctx_manager.transform_messages_hook)
  - QueryLoop.register_as_reply_func(agent) — injects loop into AG2 agent

Usage (no LLM required):
    python3 ag2_patterns/examples/full_agent.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Allow running directly: python3 examples/full_agent.py
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ag2_patterns.context.context_window import (
    AutoCompactCircuitBreaker,
    ContextWindowConfig,
    ContextWindowManager,
)
from ag2_patterns.context.cost_tracker import CostTracker, format_cost
from ag2_patterns.execution.permission_manager import (
    PermissionBehavior,
    PermissionMode,
    PermissionResult,
    make_safe_mode_manager,
)
from ag2_patterns.execution.query_loop import (
    LLMAdapter,
    LoopEvent,
    QueryLoop,
    QueryLoopConfig,
    build_query_loop,
)
from ag2_patterns.execution.sandbox import CommandSandbox
from ag2_patterns.memory.conversation_memory import ConversationMemory
from ag2_patterns.memory.state_manager import StateManager
from ag2_patterns.planning.dependency_graph import DependencyGraph, TaskNode, TaskStatus
from ag2_patterns.planning.task_planner import TaskPlanner
from ag2_patterns.prompts.prompt_composer import PromptComposer, PromptConfig
from ag2_patterns.prompts.templates import get_claude_md_context, get_git_context
from ag2_patterns.retry.output_validator import OutputValidator
from ag2_patterns.retry.retry_handler import RetryHandler
from ag2_patterns.tools.builtin_tools import register_all_builtin_tools
from ag2_patterns.tools.mcp_client import StubMCPClient, register_stub_mcp_tools
from ag2_patterns.tools.task_manager import TaskStore, register_task_tools
from ag2_patterns.tools.lsp_client import register_lsp_tools
from ag2_patterns.execution.file_state_cache import FileStateCache
from ag2_patterns.execution.worktree import WorktreeManager, register_worktree_tools
from ag2_patterns.execution.config_manager import ConfigManager, register_config_tools
from ag2_patterns.execution.plan_mode import PlanModeManager, register_plan_mode_tools
from ag2_patterns.tools.schemas import (
    BASH_TOOL_SCHEMA,
    FILE_READ_TOOL_SCHEMA,
    FILE_WRITE_TOOL_SCHEMA,
    GLOB_TOOL_SCHEMA,
    GREP_TOOL_SCHEMA,
    ToolDefinition,
)
from ag2_patterns.tools.tool_executor import ToolExecutor, _partition_tool_calls
from ag2_patterns.tools.tool_hooks import ToolHookRegistry, HookDecision, PreHookResult, PostHookResult
from ag2_patterns.tools.tool_registry import ToolRegistry
from ag2_patterns.tools.tool_result_budget import ToolResultBudget


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------

def _build_tools(registry: ToolRegistry, state: StateManager, sandbox: CommandSandbox) -> None:
    """
    Register 5 tools on the given registry.
    read-only tools automatically get is_concurrency_safe=True via __post_init__.
    """

    def bash(command: str, timeout: int = 30) -> str:
        check = sandbox.check(command)
        if not check.is_safe:
            return f"Error: Command blocked — {check.dangerous_pattern}"
        result = sandbox.execute(command, timeout=timeout)
        output = (result.stdout or "") + (result.stderr or "")
        state.record_command(command, output, result.returncode)
        return output or "(no output)"

    def read_file(file_path: str, offset: int = 0, limit: int = 200) -> str:
        try:
            lines = Path(file_path).read_text(encoding="utf-8").splitlines()
            state.record_file_read(file_path, "\n".join(lines))
            sliced = lines[offset:offset + limit]
            return "\n".join(f"{offset + i + 1}\t{line}" for i, line in enumerate(sliced))
        except FileNotFoundError:
            return f"Error: File not found: {file_path}"
        except Exception as exc:
            return f"Error reading {file_path}: {exc}"

    def write_file(file_path: str, content: str) -> str:
        try:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            Path(file_path).write_text(content, encoding="utf-8")
            state.record_file_write(file_path, content)
            return f"Wrote {len(content)} chars to {file_path}"
        except Exception as exc:
            return f"Error writing {file_path}: {exc}"

    def glob_files(pattern: str, path: str = ".") -> str:
        import glob as _glob
        base = Path(path)
        matches = sorted(base.glob(pattern))
        return "\n".join(str(m) for m in matches[:50]) or "(no matches)"

    def grep_search(pattern: str, path: str = ".", glob: str = "**/*") -> str:
        try:
            result = subprocess.run(
                ["grep", "-rn", "--include", glob, pattern, path],
                capture_output=True, text=True, timeout=15,
            )
            return result.stdout[:3000] or "(no matches)"
        except Exception as exc:
            return f"grep error: {exc}"

    # bash: destructive, requires_confirmation, NOT read-only → not concurrency_safe
    registry.add(ToolDefinition(
        name="bash",
        description="Execute a shell command",
        parameters=BASH_TOOL_SCHEMA,
        handler=bash,
        is_read_only=False,
        is_destructive=True,
        requires_confirmation=True,
        tags=["shell"],
    ))
    # read_file: read-only → is_concurrency_safe auto-set to True by __post_init__
    registry.add(ToolDefinition(
        name="read_file",
        description="Read a file from disk",
        parameters=FILE_READ_TOOL_SCHEMA,
        handler=read_file,
        is_read_only=True,
        tags=["file", "read-only"],
    ))
    registry.add(ToolDefinition(
        name="write_file",
        description="Write content to a file",
        parameters=FILE_WRITE_TOOL_SCHEMA,
        handler=write_file,
        is_read_only=False,
        tags=["file"],
    ))
    # glob_files: read-only → concurrency_safe
    registry.add(ToolDefinition(
        name="glob_files",
        description="Find files matching a glob pattern",
        parameters=GLOB_TOOL_SCHEMA,
        handler=glob_files,
        is_read_only=True,
        tags=["file", "read-only"],
    ))
    # grep_search: read-only → concurrency_safe
    registry.add(ToolDefinition(
        name="grep_search",
        description="Search file contents with a regex pattern",
        parameters=GREP_TOOL_SCHEMA,
        handler=grep_search,
        is_read_only=True,
        tags=["file", "read-only"],
    ))


# ---------------------------------------------------------------------------
# FullAgent
# ---------------------------------------------------------------------------

class FullAgent:
    """
    A comprehensive agent that wires all ag2_patterns modules together.

    - context/   ContextWindowManager + AutoCompactCircuitBreaker
    - tools/     ToolRegistry + ToolHookRegistry + ToolResultBudget + ToolExecutor
    - execution/ PermissionManager + CommandSandbox
    - memory/    StateManager + ConversationMemory
    - prompts/   PromptComposer (with git + CLAUDE.md dynamic context)
    - retry/     RetryHandler + OutputValidator
    - planning/  TaskPlanner + DependencyGraph

    chat() and execute_plan() require an LLM config_list.
    All other methods work without one.
    """

    def __init__(
        self,
        cwd: str = ".",
        config_list: list[dict[str, Any]] | None = None,
    ) -> None:
        self.cwd = os.path.abspath(cwd)
        self.llm_config = {"config_list": config_list} if config_list else None

        # memory/
        self.state = StateManager()
        self.memory = ConversationMemory()

        # execution/
        self.sandbox = CommandSandbox(allowed_cwd=self.cwd, default_timeout=60)
        self.permission_mgr = make_safe_mode_manager()

        # tools/
        self.registry = ToolRegistry()
        _build_tools(self.registry, self.state, self.sandbox)
        # Register ALL built-in tools (str_replace, web_fetch, web_search, todo_write, notebook_edit, agent)
        register_all_builtin_tools(self.registry, allowed_cwd=self.cwd, llm_config=self.llm_config)

        # cost tracking
        self.cost_tracker = CostTracker()

        # Audit hook: log every tool call
        self.hooks = ToolHookRegistry()

        def _audit_pre(tool_name: str, input_data: dict[str, Any]) -> PreHookResult:
            # No-op audit: just continue
            return PreHookResult(decision=HookDecision.CONTINUE)

        def _size_post(tool_name: str, input_data: dict[str, Any], output: str) -> PostHookResult:
            return PostHookResult()

        self.hooks.add_pre(_audit_pre)   # global (no tool_name = applies to all tools)
        self.hooks.add_post(_size_post)  # global

        self.result_budget = ToolResultBudget()

        self.executor = ToolExecutor(
            registry=self.registry,
            can_use_tool=self.permission_mgr.make_can_use_tool_fn(ask_user=False),
            hooks=self.hooks,
            result_budget=self.result_budget,
        )

        # context/
        ctx_config = ContextWindowConfig(
            context_limit=200_000,
            compact_threshold_pct=80.0,
            keep_last_n_messages=10,
        )
        self.ctx_mgr = ContextWindowManager(
            config=ctx_config,
            llm_config=self.llm_config,
        )

        # retry/
        self.retry = RetryHandler(max_retries=5)
        self.validator = OutputValidator()

        # prompts/
        self.composer = PromptComposer()

        # planning/
        self.planner = TaskPlanner(llm_config=self.llm_config)

        # execution/ — query loop (mirrors QueryEngine.runQuery)
        self.query_loop = build_query_loop(
            registry=self.registry,
            llm_config=self.llm_config,
            system_prompt=self.system_prompt() if self.llm_config else "",
            config=QueryLoopConfig(context_limit=200_000, max_turns=50),
            hooks=self.hooks,
            result_budget=self.result_budget,
        )

    def system_prompt(self) -> str:
        """
        Build the effective system prompt including dynamic git + CLAUDE.md context.
        Mirrors buildEffectiveSystemPrompt() from systemPrompt.ts.
        """
        config = PromptConfig(
            agent_role="coder",
            cwd=self.cwd,
            available_tools=self.registry.list_names(),
        )
        return self.composer.build(config)

    def chat(self, message: str, max_turns: int = 20) -> str:
        """
        Run the agent on a task using AG2's ConversableAgent.
        Requires a config_list with a valid LLM configuration.

        AG2 wiring:
          - function_map=registry.to_function_map() dispatches tool calls
          - transform_messages_hook triggers auto-compact when context is full
          - human_input_mode="NEVER" for autonomous execution
        """
        if not self.llm_config:
            return (
                "[No LLM config — run with config_list to use this method]\n"
                f"System prompt preview:\n{self.system_prompt()[:300]}..."
            )

        try:
            from autogen import AssistantAgent, UserProxyAgent  # type: ignore
        except ImportError:
            return "[autogen not installed — pip install pyautogen]"

        assistant = AssistantAgent(
            name="full_agent",
            llm_config={
                **self.llm_config,
                "tools": self.registry.to_openai_tools(),
            },
            system_message=self.system_prompt(),
            human_input_mode="NEVER",
            function_map=self.registry.to_function_map(),
        )
        # Register context window hook
        assistant.register_hook(
            "process_message_before_send",
            self.ctx_mgr.transform_messages_hook,
        )

        user_proxy = UserProxyAgent(
            name="user",
            human_input_mode="NEVER",
            code_execution_config=False,
            function_map=self.registry.to_function_map(),
            max_consecutive_auto_reply=max_turns,
        )
        user_proxy.initiate_chat(assistant, message=message, max_turns=max_turns)
        self.state.next_turn()

        last = assistant.last_message()
        return last.get("content", "") if last else ""

    def execute_plan(self, goal: str) -> dict[str, Any]:
        """
        Use TaskPlanner to decompose goal into steps, then DependencyGraph to
        schedule and execute them in topological order.
        Requires a config_list with a valid LLM configuration.
        """
        if not self.llm_config:
            return {"error": "No LLM config provided — set config_list in __init__"}

        plan = self.planner.plan(goal)
        graph = DependencyGraph()
        for step in plan.get("steps", []):
            graph.add(TaskNode(
                id=step["id"],
                description=step["description"],
                task_type=step.get("type", "generic"),
                depends_on=step.get("depends_on", []),
                estimated_complexity=step.get("estimated_complexity", "medium"),
            ))

        results: dict[str, Any] = {}
        while True:
            ready = graph.ready_batches()
            if not ready:
                break
            for node in ready:
                node.status = TaskStatus.RUNNING
                try:
                    response = self.chat(node.description)
                    node.result = response
                    node.status = TaskStatus.COMPLETED
                    results[str(node.id)] = response
                except Exception as exc:
                    node.error = str(exc)
                    node.status = TaskStatus.FAILED
                    results[str(node.id)] = f"FAILED: {exc}"

        return {"goal": goal, "steps": results}


# ---------------------------------------------------------------------------
# Demo (no API key required)
# ---------------------------------------------------------------------------

def demo_without_llm() -> None:
    """
    Exercises all modules without making any LLM calls.
    Run with: python3 ag2_patterns/examples/full_agent.py
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        print("=" * 60)
        print("AG2 Patterns — Full Agent Demo (no API key required)")
        print("=" * 60)

        agent = FullAgent(cwd=tmpdir, config_list=None)

        # ----------------------------------------------------------------
        # 1. System prompt with dynamic git + CLAUDE.md context
        # ----------------------------------------------------------------
        prompt = agent.system_prompt()
        print(f"\n[1] system_prompt(): {len(prompt)} chars")
        # Show git context section if present
        cwd = os.path.abspath(".")
        git_ctx = get_git_context(cwd)
        claude_md = get_claude_md_context(cwd)
        print(f"    get_git_context() → {len(git_ctx)} chars"
              f" ({'found' if git_ctx else 'no git repo'})")
        print(f"    get_claude_md_context() → {len(claude_md)} chars"
              f" ({'found' if claude_md else 'none found'})")

        # ----------------------------------------------------------------
        # 2. _partition_tool_calls() — mixed safe/unsafe batch
        # ----------------------------------------------------------------
        print("\n[2] _partition_tool_calls():")
        calls = [
            {"name": "glob_files", "input": {"pattern": "*.py"}, "id": "t1"},   # safe
            {"name": "grep_search", "input": {"pattern": "def "}, "id": "t2"},  # safe
            {"name": "bash",        "input": {"command": "echo hi"}, "id": "t3"},  # unsafe
            {"name": "read_file",   "input": {"file_path": "/tmp/x"}, "id": "t4"},  # safe
        ]
        batches = _partition_tool_calls(agent.registry, calls)
        for i, (is_parallel, batch_calls) in enumerate(batches):
            names = [c["name"] for c in batch_calls]
            print(f"    Batch {i + 1}: parallel={is_parallel}, tools={names}")
        assert len(batches) == 3, f"Expected 3 batches, got {len(batches)}"
        assert batches[0] == (True,  [calls[0], calls[1]])
        assert batches[1] == (False, [calls[2]])
        assert batches[2] == (True,  [calls[3]])
        print("    ✓ partition correct")

        # ----------------------------------------------------------------
        # 3. AutoCompactCircuitBreaker — simulate 3 failures → open breaker
        # ----------------------------------------------------------------
        print("\n[3] AutoCompactCircuitBreaker:")
        cb = AutoCompactCircuitBreaker(max_consecutive_failures=3)
        assert not cb.should_skip()
        cb.record_failure(); cb.record_failure(); cb.record_failure()
        assert cb.should_skip(), "Breaker should be open after 3 failures"
        assert cb.total_failures == 3
        cb.record_success()
        assert not cb.should_skip(), "Breaker should reset after success"
        assert cb.total_compactions == 1
        print("    ✓ circuit breaker open/close works correctly")

        # Also verify it's wired into ContextWindowManager
        assert hasattr(agent.ctx_mgr, "circuit_breaker")
        stats = agent.ctx_mgr.stats()
        assert "circuit_breaker" in stats
        print(f"    ✓ ContextWindowManager.stats() includes circuit_breaker: "
              f"{stats['circuit_breaker']}")

        # ----------------------------------------------------------------
        # 4. ContextWindowConfig threshold triplet
        # ----------------------------------------------------------------
        print("\n[4] ContextWindowConfig thresholds:")
        cfg = ContextWindowConfig(context_limit=200_000)
        print(f"    context_limit            = {cfg.context_limit:,}")
        print(f"    effective_context_window = {cfg.effective_context_window:,}")
        print(f"    auto_compact_threshold   = {cfg.auto_compact_threshold:,}")
        print(f"    blocking_limit           = {cfg.blocking_limit:,}")
        assert cfg.effective_context_window == 180_000
        assert cfg.auto_compact_threshold   == 167_000
        assert cfg.blocking_limit           == 177_000
        print("    ✓ threshold values correct")

        # ----------------------------------------------------------------
        # 5. StateManager snapshot + ConversationMemory add/recall
        # ----------------------------------------------------------------
        print("\n[5] StateManager + ConversationMemory:")
        agent.state.record_command("ls -la", "total 0\n", 0)
        agent.state.record_file_read("/tmp/test.py", "print('hello')")
        summary = agent.state.to_context_summary()
        assert "ls -la" in summary or len(summary) > 0
        print(f"    state.to_context_summary(): {len(summary)} chars ✓")

        # Inject a memory entry directly via the internal MemoryFile
        from ag2_patterns.memory.conversation_memory import MemoryEntry
        agent.memory._memory_file.append(
            MemoryEntry(content="The project uses pytest for testing.")
        )
        recalled = agent.memory.load_for_prompt()
        assert "pytest" in recalled
        print(f"    memory.append() + load_for_prompt(): '{recalled.strip()[:60]}...' ✓")

        # ----------------------------------------------------------------
        # 6. Permission deny — custom can_use_tool blocks bash
        # ----------------------------------------------------------------
        print("\n[6] Permission deny:")
        from ag2_patterns.tools.tool_executor import ToolExecutor, PermissionResult, PermissionBehavior

        def deny_bash(tool_name: str, input_data: dict[str, Any]) -> PermissionResult:
            if tool_name == "bash":
                return PermissionResult(
                    behavior=PermissionBehavior.DENY,
                    message="bash is blocked in this context",
                )
            return PermissionResult(behavior=PermissionBehavior.ALLOW)

        restricted_executor = ToolExecutor(
            registry=agent.registry,
            can_use_tool=deny_bash,
        )
        r = restricted_executor.execute("bash", {"command": "echo hello"}, "tu_deny_01")
        assert r.is_error and r.permission_denied, "bash should be denied"
        print(f"    bash denied: '{r.content}' ✓")

        r2 = restricted_executor.execute("glob_files", {"pattern": "*.py", "path": tmpdir}, "tu_allow_01")
        assert not r2.permission_denied, "glob_files should be allowed"
        print(f"    glob_files allowed: ✓")

        # ----------------------------------------------------------------
        # 7. ToolResultBudget spill — content >100k chars → reference
        # ----------------------------------------------------------------
        print("\n[7] ToolResultBudget spill:")
        budget = ToolResultBudget()
        large_output = "x" * 150_000
        spilled = budget.apply("bash", "tu_spill_01", large_output, max_chars=100_000)
        assert len(spilled) < len(large_output), "Output should be replaced with reference"
        assert "saved" in spilled.lower() or "large" in spilled.lower() or len(spilled) < 5_000
        print(f"    150k chars → {len(spilled)} char reference ✓")

        # ----------------------------------------------------------------
        # 8. DependencyGraph ready_batches() walkthrough
        # ----------------------------------------------------------------
        print("\n[8] DependencyGraph ready_batches():")
        graph = DependencyGraph()
        graph.add(TaskNode(id=1, description="Setup env",    task_type="shell",   depends_on=[]))
        graph.add(TaskNode(id=2, description="Install deps", task_type="shell",   depends_on=[1]))
        graph.add(TaskNode(id=3, description="Run linter",   task_type="shell",   depends_on=[1]))
        graph.add(TaskNode(id=4, description="Run tests",    task_type="shell",   depends_on=[2, 3]))

        gen = graph.ready_batches()

        batch1 = next(gen)
        ids1 = [n.id for n in batch1]
        assert ids1 == [1], f"Expected [1], got {ids1}"
        print(f"    Batch 1 (no deps): {ids1}")
        for n in batch1:
            n.status = TaskStatus.COMPLETED

        batch2 = next(gen)
        ids2 = sorted(n.id for n in batch2)
        assert ids2 == [2, 3], f"Expected [2, 3], got {ids2}"
        print(f"    Batch 2 (dep 1 done): {ids2}")
        for n in batch2:
            n.status = TaskStatus.COMPLETED

        batch3 = next(gen)
        ids3 = [n.id for n in batch3]
        assert ids3 == [4], f"Expected [4], got {ids3}"
        print(f"    Batch 3 (deps 2+3 done): {ids3}")
        for n in batch3:
            n.status = TaskStatus.COMPLETED

        # Generator should be exhausted
        try:
            next(gen)
            assert False, "Generator should be exhausted"
        except StopIteration:
            pass
        print("    ✓ all batches correct")

        # ----------------------------------------------------------------
        # 9. str_replace / file_insert (FileEditTool)
        # ----------------------------------------------------------------
        print("\n[9] str_replace / file_insert (FileEditTool):")
        test_py = Path(tmpdir) / "hello.py"
        test_py.write_text("def greet():\n    print('hello')\n", encoding="utf-8")

        edit_exec = ToolExecutor(agent.registry)
        r_edit = edit_exec.execute("str_replace", {
            "file_path": str(test_py),
            "old_str": "print('hello')",
            "new_str": "print('Hello, AG2!')",
        })
        assert not r_edit.is_error, f"str_replace failed: {r_edit.content}"
        assert "Hello, AG2!" in test_py.read_text()
        print(f"    str_replace: {r_edit.content} ✓")

        r_ins = edit_exec.execute("file_insert", {
            "file_path": str(test_py),
            "insert_line": 0,
            "new_str": "# auto-generated\n",
        })
        assert not r_ins.is_error
        assert test_py.read_text().startswith("# auto-generated")
        print(f"    file_insert: {r_ins.content} ✓")

        # ----------------------------------------------------------------
        # 10. todo_write (TodoWriteTool)
        # ----------------------------------------------------------------
        print("\n[10] todo_write (TodoWriteTool):")
        r_todo = edit_exec.execute("todo_write", {"todos": [
            {"id": "1", "content": "Analyze repo",  "status": "completed",  "priority": "high"},
            {"id": "2", "content": "Write tests",   "status": "in_progress","priority": "medium"},
            {"id": "3", "content": "Deploy",         "status": "pending",    "priority": "low"},
        ]})
        assert not r_todo.is_error
        assert "completed" in r_todo.content.lower() or "✓" in r_todo.content
        print(f"    {r_todo.content.splitlines()[0]} ✓")

        # ----------------------------------------------------------------
        # 11. web_search stub (WebSearchTool)
        # ----------------------------------------------------------------
        print("\n[11] web_search (WebSearchTool stub):")
        r_ws = edit_exec.execute("web_search", {"query": "AG2 AutoGen patterns"})
        # Returns either real results or stub when offline
        assert not r_ws.is_error
        print(f"    web_search returned {len(r_ws.content)} chars ✓")

        # ----------------------------------------------------------------
        # 12. notebook_edit (NotebookEditTool)
        # ----------------------------------------------------------------
        print("\n[12] notebook_edit (NotebookEditTool):")
        import json as _json
        nb_path = Path(tmpdir) / "demo.ipynb"
        nb_path.write_text(_json.dumps({
            "nbformat": 4, "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                {"cell_type": "code", "source": "x = 1", "metadata": {}, "outputs": [], "execution_count": None},
                {"cell_type": "markdown", "source": "# Title", "metadata": {}},
            ],
        }), encoding="utf-8")

        r_nb = edit_exec.execute("notebook_edit", {
            "notebook_path": str(nb_path),
            "cell_number": 0,
            "new_source": "x = 42  # edited by AG2",
            "cell_type": "code",
            "mode": "replace",
        })
        assert not r_nb.is_error, f"notebook_edit failed: {r_nb.content}"
        nb_data = _json.loads(nb_path.read_text())
        assert nb_data["cells"][0]["source"] == "x = 42  # edited by AG2"
        print(f"    notebook_edit: {r_nb.content} ✓")

        # ----------------------------------------------------------------
        # 13. QueryLoop (no-LLM run)
        # ----------------------------------------------------------------
        print("\n[13] QueryLoop (no-LLM tool execution pipeline):")
        loop = build_query_loop(agent.registry)
        tc = [
            {"name": "glob_files",  "input": {"pattern": "*.py", "path": tmpdir}, "id": "ql1"},
            {"name": "todo_write",  "input": {"todos": [
                {"id": "x", "content": "query loop test", "status": "pending", "priority": "high"}
            ]}, "id": "ql2"},
        ]
        loop_events = list(loop.run_iter_nollm(tc))
        results = [e for e in loop_events if e.event_type == "tool_result"]
        assert len(results) == 2, f"Expected 2 results, got {len(results)}"
        assert loop_events[-1].event_type == "done"
        print(f"    QueryLoop emitted {len(loop_events)} events, {len(results)} tool results ✓")

        # Verify config
        cfg = QueryLoopConfig(context_limit=200_000)
        assert cfg.max_turns == 50
        assert cfg.max_chain_depth == 5
        print(f"    QueryLoopConfig: max_turns={cfg.max_turns}, depth={cfg.max_chain_depth} ✓")

        # ----------------------------------------------------------------
        # 14. CostTracker (cost-tracker.ts)
        # ----------------------------------------------------------------
        print("\n[14] CostTracker (token cost tracking):")
        tracker = CostTracker()
        t1 = tracker.track("claude-sonnet-4-6", input_tokens=5000, output_tokens=400, duration_ms=1200)
        t2 = tracker.track("claude-sonnet-4-6", input_tokens=3000, output_tokens=200, duration_ms=800)
        assert tracker.turn_count == 2
        assert tracker.total_input_tokens == 8000
        assert tracker.total_cost_usd > 0
        print(f"    {tracker.format_session_summary().splitlines()[0]}")
        print(f"    Total cost: {format_cost(tracker.total_cost_usd)} ✓")

        # ----------------------------------------------------------------
        # 15. MCP stub client (MCPTool)
        # ----------------------------------------------------------------
        print("\n[15] MCP stub client (MCPTool pattern):")
        mcp_registry = ToolRegistry()
        register_stub_mcp_tools(mcp_registry, server_name="demo_mcp")
        mcp_executor = ToolExecutor(mcp_registry)

        r_mcp = mcp_executor.execute("demo_mcp__echo", {"text": "Hello from MCP!"})
        assert not r_mcp.is_error, f"MCP tool failed: {r_mcp.content}"
        assert "demo_mcp" in r_mcp.content
        print(f"    demo_mcp__echo: '{r_mcp.content[:60]}' ✓")
        mcp_tools = mcp_registry.filter_by_tag("mcp")
        print(f"    MCP tools registered: {[t.name for t in mcp_tools]} ✓")

        # ----------------------------------------------------------------
        # 16. TaskManager (task_create / task_get / task_list / task_update)
        # ----------------------------------------------------------------
        print("\n[16] TaskManager (task_create/get/list/update/output/stop):")
        task_registry = ToolRegistry()
        task_store = register_task_tools(task_registry)
        task_exec = ToolExecutor(task_registry)

        import json as _json2
        import re as _re
        r_tc = task_exec.execute("task_create", {"title": "Analyze codebase", "description": "Scan all Python files"})
        assert not r_tc.is_error, f"task_create failed: {r_tc.content}"
        # Response: "Created task '<id>': <title> (status=pending)"
        id_match = _re.search(r"'([0-9a-f]+)'", r_tc.content)
        assert id_match, f"Could not extract task id from: {r_tc.content}"
        task_id = id_match.group(1)
        print(f"    task_create: id={task_id} ✓")

        r_tl = task_exec.execute("task_list", {})
        assert not r_tl.is_error and task_id in r_tl.content
        print(f"    task_list: found task ✓")

        r_tu = task_exec.execute("task_update", {"task_id": task_id, "status": "running", "output": "Scanning..."})
        assert not r_tu.is_error
        r_tg = task_exec.execute("task_get", {"task_id": task_id})
        t_data = _json2.loads(r_tg.content)
        assert t_data["status"] == "running"
        print(f"    task_update + task_get: status={t_data['status']} ✓")

        r_ts = task_exec.execute("task_stop", {"task_id": task_id})
        assert not r_ts.is_error
        r_tg2 = task_exec.execute("task_get", {"task_id": task_id})
        assert _json2.loads(r_tg2.content)["status"] == "killed"
        print(f"    task_stop: status=killed ✓")

        # ----------------------------------------------------------------
        # 17. FileStateCache (record_read / record_write / is_stale / summary)
        # ----------------------------------------------------------------
        print("\n[17] FileStateCache (stale detection + context summary):")
        cache = FileStateCache()
        test_cache_file = Path(tmpdir) / "cache_test.py"
        test_cache_file.write_text("x = 1\n", encoding="utf-8")

        state_obj = cache.record_read(str(test_cache_file), "x = 1\n")
        assert not cache.is_stale(str(test_cache_file)), "File should not be stale just after read"
        print(f"    record_read: write_count={state_obj.write_count}, stale={cache.is_stale(str(test_cache_file))} ✓")

        # Simulate external modification
        import time as _time
        _time.sleep(0.01)
        test_cache_file.write_text("x = 99\n", encoding="utf-8")
        assert cache.is_stale(str(test_cache_file)), "File should be stale after external write"
        print(f"    is_stale after external write: True ✓")

        cache.record_write(str(test_cache_file), "x = 99\n")
        summary = cache.to_context_summary()
        assert len(summary) > 0
        print(f"    to_context_summary(): {len(summary)} chars ✓")

        # ----------------------------------------------------------------
        # 18. LSP tools (diagnostics / go_to_definition / find_references / format)
        # ----------------------------------------------------------------
        print("\n[18] LSP tools (diagnostics / go_to_def / references / format):")
        lsp_registry = ToolRegistry()
        register_lsp_tools(lsp_registry)
        lsp_exec = ToolExecutor(lsp_registry)

        lsp_py = Path(tmpdir) / "lsp_test.py"
        lsp_py.write_text("def greet(name):\n    print('hello', name)\n\ngreet('world')\n", encoding="utf-8")

        r_diag = lsp_exec.execute("lsp_diagnostics", {"file_path": str(lsp_py)})
        assert not r_diag.is_error, f"lsp_diagnostics failed: {r_diag.content}"
        print(f"    lsp_diagnostics: {r_diag.content[:60].strip()} ✓")

        r_def = lsp_exec.execute("lsp_go_to_definition", {"file_path": str(lsp_py), "line": 4, "character": 0})
        assert not r_def.is_error
        print(f"    lsp_go_to_definition: {r_def.content[:60].strip()} ✓")

        r_ref = lsp_exec.execute("lsp_find_references", {"file_path": str(lsp_py), "line": 1, "character": 4})
        assert not r_ref.is_error
        print(f"    lsp_find_references: {r_ref.content[:60].strip()} ✓")

        r_fmt = lsp_exec.execute("lsp_format", {"file_path": str(lsp_py), "check_only": True})
        assert not r_fmt.is_error
        print(f"    lsp_format (check_only): {r_fmt.content[:60].strip()} ✓")

        # ----------------------------------------------------------------
        # 19. ConfigManager (get / set / list / reset)
        # ----------------------------------------------------------------
        print("\n[19] ConfigManager (get/set/list/reset):")
        import tempfile as _tempfile
        cfg_file = Path(tmpdir) / "ag2_config_test.json"
        cfg_mgr = ConfigManager(config_path=str(cfg_file))

        default_model = cfg_mgr.get("model")
        assert default_model is not None
        print(f"    get('model') default: {default_model} ✓")

        cfg_mgr.set("model", "claude-opus-4-6")
        assert cfg_mgr.get("model") == "claude-opus-4-6"
        print(f"    set + get('model'): claude-opus-4-6 ✓")

        cfg_mgr.reset("model")
        assert cfg_mgr.get("model") == default_model
        print(f"    reset('model'): back to {default_model} ✓")

        all_cfg = cfg_mgr.list()
        assert "model" in all_cfg and "max_tokens" in all_cfg
        print(f"    list(): {len(all_cfg)} keys ✓")

        # Also test via registry tools
        cfg_reg = ToolRegistry()
        register_config_tools(cfg_reg, manager=cfg_mgr)
        cfg_exec = ToolExecutor(cfg_reg)
        r_cfg_get = cfg_exec.execute("config_get", {"key": "max_tokens"})
        assert not r_cfg_get.is_error
        print(f"    config_get tool: {r_cfg_get.content.strip()} ✓")

        # ----------------------------------------------------------------
        # 20. PlanModeManager (enter / exit / approve / is_active)
        # ----------------------------------------------------------------
        print("\n[20] PlanModeManager (enter/exit/approve/reject):")
        plan_mgr = PlanModeManager()
        assert not plan_mgr.is_active()

        enter_msg = plan_mgr.enter()
        assert plan_mgr.is_active()
        assert "plan" in enter_msg.lower() or len(enter_msg) > 0
        print(f"    enter(): active=True, instruction={enter_msg[:50].strip()}... ✓")

        exit_msg = plan_mgr.exit("Step 1: read files\nStep 2: write summary")
        assert not plan_mgr.is_active()
        assert "Step 1" in plan_mgr.get_plan()
        print(f"    exit(plan): active=False, plan recorded ✓")

        plan_mgr.approve()
        assert plan_mgr.state.approved
        print(f"    approve(): approved=True ✓")

        # Test reject → re-enters plan mode
        plan_mgr2 = PlanModeManager()
        plan_mgr2.enter()
        plan_mgr2.exit("bad plan")
        reject_msg = plan_mgr2.reject("Too vague")
        assert plan_mgr2.is_active(), "reject() should re-enter plan mode"
        print(f"    reject() re-enters plan mode ✓")

        # Also test via registry tools
        plan_reg = ToolRegistry()
        register_plan_mode_tools(plan_reg, manager=plan_mgr)
        plan_exec = ToolExecutor(plan_reg)
        r_enter = plan_exec.execute("enter_plan_mode", {})
        assert not r_enter.is_error
        print(f"    enter_plan_mode tool: {r_enter.content[:50].strip()} ✓")

        # ----------------------------------------------------------------
        # 21. QueryLoop plan_mode blocking
        # ----------------------------------------------------------------
        print("\n[21] QueryLoop plan_mode blocking:")
        pm_loop = build_query_loop(
            agent.registry,
            config=QueryLoopConfig(plan_mode=True),
        )
        blocked_calls = [
            {"name": "bash",       "input": {"command": "rm -rf /"}, "id": "pm1"},
            {"name": "write_file", "input": {"file_path": "/tmp/x", "content": "evil"}, "id": "pm2"},
        ]
        pm_events = list(pm_loop.run_iter_nollm(blocked_calls))
        blocked = [e for e in pm_events if e.event_type == "plan_mode_blocked"]
        assert len(blocked) == 2, f"Expected 2 blocked events, got {len(blocked)}"
        assert blocked[0].tool_name == "bash"
        assert blocked[1].tool_name == "write_file"
        print(f"    {len(blocked)} tool calls blocked by plan_mode ✓")
        print(f"    '{blocked[0].content[:60]}' ✓")

        # ----------------------------------------------------------------
        # 22. REPL tool (builtin_tools)
        # ----------------------------------------------------------------
        print("\n[22] REPL tool (exec Python code):")
        repl_exec = ToolExecutor(agent.registry)
        r_repl = repl_exec.execute("repl", {"code": "result = 2 + 2\nprint(f'2+2={result}')"})
        assert not r_repl.is_error, f"repl failed: {r_repl.content}"
        assert "2+2=4" in r_repl.content
        print(f"    repl('2+2'): {r_repl.content.strip()} ✓")

        r_repl2 = repl_exec.execute("repl", {"code": "[x**2 for x in range(5)]"})
        assert not r_repl2.is_error
        print(f"    repl (expression): {r_repl2.content.strip()[:60]} ✓")

        # ----------------------------------------------------------------
        # Done
        # ----------------------------------------------------------------
        print("\n" + "=" * 60)
        print("All checks passed. All ag2_patterns modules wired correctly.")
        print("=" * 60)


if __name__ == "__main__":
    demo_without_llm()

    # To run with a real LLM:
    # config_list = [{"model": "claude-sonnet-4-6", "api_key": os.environ["ANTHROPIC_API_KEY"]}]
    # agent = FullAgent(cwd=".", config_list=config_list)
    # print(agent.chat("List all Python files and summarize what each one does."))
