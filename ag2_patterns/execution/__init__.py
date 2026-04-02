"""ag2_patterns.execution — query loop, permissions, sandbox, config, plan mode, worktree."""

from .query_loop import QueryLoop, QueryLoopConfig, build_query_loop, LLMAdapter, LoopEvent
from .permission_manager import (
    PermissionManager,
    PermissionMode,
    PermissionBehavior,
    PermissionResult,
    make_safe_mode_manager,
    make_auto_mode_manager,
)
from .sandbox import CommandSandbox
from .config_manager import ConfigManager, register_config_tools
from .plan_mode import PlanModeManager, PlanModeState, register_plan_mode_tools
from .file_state_cache import FileStateCache, FileState
from .worktree import WorktreeManager, WorktreeSession, register_worktree_tools

__all__ = [
    "QueryLoop", "QueryLoopConfig", "build_query_loop", "LLMAdapter", "LoopEvent",
    "PermissionManager", "PermissionMode", "PermissionBehavior", "PermissionResult",
    "make_safe_mode_manager", "make_auto_mode_manager",
    "CommandSandbox",
    "ConfigManager", "register_config_tools",
    "PlanModeManager", "PlanModeState", "register_plan_mode_tools",
    "FileStateCache", "FileState",
    "WorktreeManager", "WorktreeSession", "register_worktree_tools",
]
