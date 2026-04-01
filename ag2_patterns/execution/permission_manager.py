"""
Permission Manager
==================
Gestión de permisos para control de qué acciones puede ejecutar el agente.

Fuente original (TypeScript):
  - src/utils/permissions/permissions.ts    — canUseTool(), PermissionDecision
  - src/utils/permissions/PermissionMode.ts — PermissionMode enum
  - src/utils/permissions/PermissionRule.ts — PermissionRule type
  - src/utils/permissions/denialTracking.ts — DenialTrackingState
  - src/utils/permissions/permissionRuleParser.ts — rule matching

Patrones extraídos:
  1. Modos de permiso: default | acceptEdits | bypassPermissions | plan.
  2. Allow/deny rules basadas en patterns de herramienta + args.
  3. Tracking de denials consecutivos → fallback a confirmación humana.
  4. Mapeo a human_input_mode de AG2.
  5. Always-allow rules para flujos automatizados.

En AG2, el equivalente principal es human_input_mode:
  - "NEVER"  → bypassPermissions (todo automatico)
  - "ALWAYS" → default (confirmación en cada acción)
  - "TERMINATE" → acceptEdits (confirma solo cuando termina)
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Permission modes (mirrors PermissionMode.ts)
# ---------------------------------------------------------------------------

class PermissionMode(str, Enum):
    DEFAULT = "default"           # Ask for dangerous operations
    ACCEPT_EDITS = "acceptEdits"  # Auto-accept file edits, ask for shell
    BYPASS = "bypassPermissions"  # Allow everything (headless/automated)
    PLAN = "plan"                 # Only plan, never execute


# Mapping to AG2 human_input_mode
PERMISSION_MODE_TO_AG2: dict[PermissionMode, str] = {
    PermissionMode.DEFAULT: "ALWAYS",
    PermissionMode.ACCEPT_EDITS: "TERMINATE",
    PermissionMode.BYPASS: "NEVER",
    PermissionMode.PLAN: "ALWAYS",
}


# ---------------------------------------------------------------------------
# Permission rules
# ---------------------------------------------------------------------------

class PermissionBehavior(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass
class PermissionRule:
    """
    A single allow/deny rule for a tool pattern.
    Mirrors PermissionRule in PermissionRule.ts.

    Example:
        PermissionRule("bash", "allow", pattern="git *")   # allow git commands
        PermissionRule("bash", "deny", pattern="rm -rf *") # deny dangerous rm
        PermissionRule("*", "allow")                       # allow everything
    """
    tool_name_pattern: str      # glob pattern e.g. "bash", "file_*", "*"
    behavior: PermissionBehavior
    args_pattern: str | None = None   # regex/glob on serialized args
    source: str = "user"              # "user" | "project" | "global"
    description: str = ""

    def matches(self, tool_name: str, args_str: str = "") -> bool:
        """Check if this rule applies to the given tool call."""
        if not fnmatch.fnmatch(tool_name.lower(), self.tool_name_pattern.lower()):
            return False
        if self.args_pattern and args_str:
            try:
                return bool(re.search(self.args_pattern, args_str))
            except re.error:
                return fnmatch.fnmatch(args_str, self.args_pattern)
        return True


# ---------------------------------------------------------------------------
# Denial tracking (mirrors denialTracking.ts)
# ---------------------------------------------------------------------------

DENIAL_LIMITS = {
    "max_consecutive": 3,
    "max_total": 20,
}


@dataclass
class DenialTrackingState:
    """Tracks denial counts to decide when to fall back to prompting."""
    consecutive_denials: int = 0
    total_denials: int = 0

    def record_denial(self) -> "DenialTrackingState":
        return DenialTrackingState(
            consecutive_denials=self.consecutive_denials + 1,
            total_denials=self.total_denials + 1,
        )

    def record_success(self) -> "DenialTrackingState":
        if self.consecutive_denials == 0:
            return self
        return DenialTrackingState(
            consecutive_denials=0,
            total_denials=self.total_denials,
        )

    def should_fallback_to_prompting(self) -> bool:
        return (
            self.consecutive_denials >= DENIAL_LIMITS["max_consecutive"]
            or self.total_denials >= DENIAL_LIMITS["max_total"]
        )


# ---------------------------------------------------------------------------
# Permission result
# ---------------------------------------------------------------------------

@dataclass
class PermissionResult:
    """
    Mirrors PermissionResult from types/permissions.ts.
    """
    behavior: PermissionBehavior
    message: str = ""
    matched_rule: PermissionRule | None = None

    @property
    def is_allowed(self) -> bool:
        return self.behavior == PermissionBehavior.ALLOW

    @property
    def is_denied(self) -> bool:
        return self.behavior == PermissionBehavior.DENY

    @property
    def needs_confirmation(self) -> bool:
        return self.behavior == PermissionBehavior.ASK


# ---------------------------------------------------------------------------
# Permission manager
# ---------------------------------------------------------------------------

class PermissionManager:
    """
    Central permission authority for AG2 agent tool calls.

    Usage:
        pm = PermissionManager(mode=PermissionMode.DEFAULT)
        pm.add_rule(PermissionRule("bash", PermissionBehavior.ALLOW, args_pattern="git .*"))
        pm.add_rule(PermissionRule("bash", PermissionBehavior.DENY, args_pattern="rm -rf .*"))

        result = pm.check("bash", {"command": "git status"})
        if result.is_allowed:
            execute_tool(...)
    """

    def __init__(
        self,
        mode: PermissionMode = PermissionMode.DEFAULT,
    ) -> None:
        self.mode = mode
        self._allow_rules: list[PermissionRule] = []
        self._deny_rules: list[PermissionRule] = []
        self._ask_rules: list[PermissionRule] = []
        self._denial_state = DenialTrackingState()

    # ------------------------------------------------------------------
    # Rule management
    # ------------------------------------------------------------------

    def add_rule(self, rule: PermissionRule) -> None:
        if rule.behavior == PermissionBehavior.ALLOW:
            self._allow_rules.append(rule)
        elif rule.behavior == PermissionBehavior.DENY:
            self._deny_rules.append(rule)
        else:
            self._ask_rules.append(rule)

    def allow_all(self) -> None:
        """Convenience: add wildcard allow rule (bypass mode)."""
        self._allow_rules.insert(0, PermissionRule("*", PermissionBehavior.ALLOW, source="global"))

    def deny_tool(self, tool_name: str, reason: str = "") -> None:
        self._deny_rules.append(
            PermissionRule(tool_name, PermissionBehavior.DENY, description=reason)
        )

    # ------------------------------------------------------------------
    # Check
    # ------------------------------------------------------------------

    def check(self, tool_name: str, input_data: dict[str, Any]) -> PermissionResult:
        """
        Determine if a tool call is allowed.

        Priority (mirrors Claude Code):
          1. bypassPermissions mode → always allow
          2. plan mode → always deny (no execution)
          3. Explicit deny rules → deny
          4. Explicit allow rules → allow
          5. Default behavior based on mode
        """
        import json
        args_str = json.dumps(input_data, ensure_ascii=False)

        # bypassPermissions: allow everything
        if self.mode == PermissionMode.BYPASS:
            return PermissionResult(PermissionBehavior.ALLOW, "bypass mode")

        # plan mode: deny all tool execution
        if self.mode == PermissionMode.PLAN:
            return PermissionResult(
                PermissionBehavior.DENY,
                "Plan mode: no execution allowed",
            )

        # Check deny rules first (deny wins over allow)
        for rule in self._deny_rules:
            if rule.matches(tool_name, args_str):
                result = PermissionResult(
                    PermissionBehavior.DENY,
                    rule.description or f"Denied by rule: {rule.tool_name_pattern}",
                    matched_rule=rule,
                )
                self._denial_state = self._denial_state.record_denial()
                return result

        # Check allow rules
        for rule in self._allow_rules:
            if rule.matches(tool_name, args_str):
                self._denial_state = self._denial_state.record_success()
                return PermissionResult(
                    PermissionBehavior.ALLOW,
                    matched_rule=rule,
                )

        # Check ask rules
        for rule in self._ask_rules:
            if rule.matches(tool_name, args_str):
                return PermissionResult(
                    PermissionBehavior.ASK,
                    "Confirmation required by rule",
                    matched_rule=rule,
                )

        # Default behavior by mode
        return self._default_result(tool_name)

    def _default_result(self, tool_name: str) -> PermissionResult:
        # Read-only tools are always allowed in default mode
        read_only = {"read_file", "glob", "grep", "list_dir", "search", "web_search"}
        if tool_name in read_only:
            return PermissionResult(PermissionBehavior.ALLOW, "read-only tool")

        if self.mode == PermissionMode.ACCEPT_EDITS:
            file_tools = {"write_file", "edit_file", "file_write", "file_edit"}
            if tool_name in file_tools:
                return PermissionResult(PermissionBehavior.ALLOW, "acceptEdits mode")

        # Default: ask for confirmation
        return PermissionResult(PermissionBehavior.ASK, f"Confirmation required for '{tool_name}'")

    # ------------------------------------------------------------------
    # AG2 integration
    # ------------------------------------------------------------------

    def to_ag2_human_input_mode(self) -> str:
        """Map the current permission mode to AG2's human_input_mode."""
        return PERMISSION_MODE_TO_AG2.get(self.mode, "ALWAYS")

    def make_can_use_tool_fn(self, ask_user: bool = True):
        """
        Return a canUseTool function compatible with ToolExecutor.
        If ask_user=True and behavior==ASK, prompts the user interactively.
        """
        from ..tools.tool_executor import (
            PermissionBehavior as ExecBehavior,
            PermissionResult as ExecResult,
        )

        def can_use_tool(tool_name: str, input_data: dict[str, Any]) -> ExecResult:
            result = self.check(tool_name, input_data)
            if result.is_allowed:
                return ExecResult(ExecBehavior.ALLOW)
            if result.is_denied:
                self._denial_state = self._denial_state.record_denial()
                return ExecResult(ExecBehavior.DENY, message=result.message)
            # ASK
            if ask_user:
                try:
                    answer = input(
                        f"\n[Permission] Run {tool_name}({input_data})?\n"
                        f"  Reason: {result.message}\n"
                        f"  Allow? [y/N] "
                    ).strip()
                    if answer.lower() == "y":
                        self._denial_state = self._denial_state.record_success()
                        return ExecResult(ExecBehavior.ALLOW)
                except (EOFError, KeyboardInterrupt):
                    pass
                self._denial_state = self._denial_state.record_denial()
                return ExecResult(ExecBehavior.DENY, message="User denied")
            # Non-interactive: deny
            return ExecResult(ExecBehavior.DENY, message="Non-interactive, auto-denied")

        return can_use_tool

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def denial_stats(self) -> dict[str, Any]:
        return {
            "consecutive_denials": self._denial_state.consecutive_denials,
            "total_denials": self._denial_state.total_denials,
            "should_fallback": self._denial_state.should_fallback_to_prompting(),
        }


# ---------------------------------------------------------------------------
# Preset configurations (mirrors common Claude Code modes)
# ---------------------------------------------------------------------------

def make_auto_mode_manager() -> PermissionManager:
    """
    Full automation: allow everything.
    Equivalent to --dangerously-skip-permissions in Claude Code.
    """
    pm = PermissionManager(mode=PermissionMode.BYPASS)
    return pm


def make_safe_mode_manager() -> PermissionManager:
    """
    Safe defaults: allow reads, deny writes and shell by default, ask for the rest.
    """
    pm = PermissionManager(mode=PermissionMode.DEFAULT)
    pm.add_rule(PermissionRule("read_file", PermissionBehavior.ALLOW, source="global"))
    pm.add_rule(PermissionRule("glob", PermissionBehavior.ALLOW, source="global"))
    pm.add_rule(PermissionRule("grep", PermissionBehavior.ALLOW, source="global"))
    pm.add_rule(PermissionRule("web_search", PermissionBehavior.ALLOW, source="global"))
    pm.add_rule(PermissionRule("bash", PermissionBehavior.ASK, args_pattern=".*rm -rf.*",
                               description="Potentially destructive rm"))
    return pm


def make_plan_mode_manager() -> PermissionManager:
    """Plan mode: no execution, only analysis and planning."""
    return PermissionManager(mode=PermissionMode.PLAN)


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pm = make_safe_mode_manager()
    pm.add_rule(PermissionRule("bash", PermissionBehavior.ALLOW, args_pattern="git .*"))

    tests = [
        ("read_file", {"file_path": "/etc/passwd"}),
        ("bash", {"command": "git status"}),
        ("bash", {"command": "rm -rf /"}),
        ("write_file", {"file_path": "output.txt", "content": "hello"}),
    ]

    for name, inp in tests:
        result = pm.check(name, inp)
        print(f"{name}({inp}): {result.behavior.value} — {result.message}")

    print(f"\nAG2 human_input_mode: {pm.to_ag2_human_input_mode()}")
    print(f"Denial stats: {pm.denial_stats()}")
