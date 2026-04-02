"""
ag2_patterns — AG2/AutoGen orchestration patterns from Claude Code
===================================================================

Quick start::

    pip install -e .

    from ag2_patterns import build_query_loop, register_all_builtin_tools
    from ag2_patterns import ToolRegistry, get_llm_config
    from autogen import AssistantAgent, UserProxyAgent

    llm_config = get_llm_config()        # reads ANTHROPIC_API_KEY / OAI_CONFIG_LIST
    registry   = ToolRegistry()
    register_all_builtin_tools(registry)

    loop = build_query_loop(registry, llm_config=llm_config)

    assistant = AssistantAgent(
        "coder",
        llm_config={**llm_config, "tools": registry.to_openai_tools()},
        function_map=registry.to_function_map(),
    )
    loop.register_as_reply_func(assistant)  # inject our loop as reply handler

    user = UserProxyAgent("user", human_input_mode="NEVER", code_execution_config=False)
    user.initiate_chat(assistant, message="List all Python files here.")

See ``ag2_patterns/examples/`` for complete runnable examples.
"""

from __future__ import annotations

# ── Configuration ────────────────────────────────────────────────────────────
from .config import (
    CODING_LLM_CONFIG,
    get_config_list,
    get_llm_config,
)

# ── Query loop (main agentic loop) ────────────────────────────────────────────
from .execution.query_loop import (
    LLMAdapter,
    LoopEvent,
    QueryLoop,
    QueryLoopConfig,
    build_query_loop,
)

# ── Tools ─────────────────────────────────────────────────────────────────────
from .tools.tool_registry import ToolRegistry
from .tools.tool_executor import ToolExecutor
from .tools.builtin_tools import register_all_builtin_tools
from .tools.task_manager import TaskStore, register_task_tools
from .tools.lsp_client import register_lsp_tools
from .tools.schemas import ToolDefinition

# ── Execution ─────────────────────────────────────────────────────────────────
from .execution.permission_manager import (
    PermissionManager,
    make_auto_mode_manager,
    make_safe_mode_manager,
)
from .execution.sandbox import CommandSandbox
from .execution.config_manager import ConfigManager, register_config_tools
from .execution.plan_mode import PlanModeManager, register_plan_mode_tools
from .execution.file_state_cache import FileStateCache
from .execution.worktree import WorktreeManager, register_worktree_tools

# ── Context ───────────────────────────────────────────────────────────────────
from .context.context_window import (
    AutoCompactCircuitBreaker,
    ContextWindowConfig,
    ContextWindowManager,
)
from .context.token_manager import TokenManager

# ── Memory ────────────────────────────────────────────────────────────────────
from .memory.state_manager import StateManager
from .memory.conversation_memory import ConversationMemory

# ── Planning ──────────────────────────────────────────────────────────────────
from .planning.dependency_graph import DependencyGraph, TaskNode
from .planning.task_planner import TaskPlanner

# ── Prompts ───────────────────────────────────────────────────────────────────
from .prompts.prompt_composer import PromptComposer, PromptConfig

# ── Retry ─────────────────────────────────────────────────────────────────────
from .retry.retry_handler import RetryHandler
from .retry.output_validator import OutputValidator

__all__ = [
    # config
    "get_llm_config",
    "get_config_list",
    "CODING_LLM_CONFIG",
    # query loop
    "QueryLoop",
    "QueryLoopConfig",
    "build_query_loop",
    "LLMAdapter",
    "LoopEvent",
    # tools
    "ToolRegistry",
    "ToolExecutor",
    "ToolDefinition",
    "register_all_builtin_tools",
    "TaskStore",
    "register_task_tools",
    "register_lsp_tools",
    # execution
    "PermissionManager",
    "make_safe_mode_manager",
    "make_auto_mode_manager",
    "CommandSandbox",
    "ConfigManager",
    "register_config_tools",
    "PlanModeManager",
    "register_plan_mode_tools",
    "FileStateCache",
    "WorktreeManager",
    "register_worktree_tools",
    # context
    "ContextWindowManager",
    "ContextWindowConfig",
    "AutoCompactCircuitBreaker",
    "TokenManager",
    # memory
    "StateManager",
    "ConversationMemory",
    # planning
    "DependencyGraph",
    "TaskNode",
    "TaskPlanner",
    # prompts
    "PromptComposer",
    "PromptConfig",
    # retry
    "RetryHandler",
    "OutputValidator",
]
