"""
Plan Mode
=========
Implementa el modo de planificación del agente: el agente describe lo que haría
antes de ejecutarlo, y espera aprobación antes de proceder.

Fuente original (TypeScript):
  - src/tools/EnterPlanModeTool.ts   — EnterPlanModeTool
  - src/tools/ExitPlanModeV2Tool.ts  — ExitPlanModeV2Tool
  - src/utils/planMode.ts            — plan mode state management
  - src/context/PlanModeContext.ts   — React context for plan mode

Patrones clave:
  1. enter_plan_mode: el agente entra en "planning only" — no puede ejecutar tools
     destructivas. Retorna instrucciones al LLM para que solo planifique.
  2. exit_plan_mode: el agente submite su plan como string. La persona (o código)
     puede aprobar/rechazar antes de continuar con ejecución real.
  3. PlanModeManager: mantiene estado (is_active, plan_content, approved).
  4. Integración con QueryLoop: si plan_mode=True, _execute_tool_calls() retorna
     un LoopEvent("plan_mode_blocked") en lugar de ejecutar la tool.
  5. Mirrors Claude Code's "plan mode" where agents describe actions instead of taking them.

Usage:
    manager = PlanModeManager()
    register_plan_mode_tools(registry, manager)

    # In agent loop:
    executor.execute("enter_plan_mode", {})
    assert manager.is_active()

    executor.execute("exit_plan_mode", {"plan": "1. Read files\n2. Edit main.py"})
    print(manager.plan_content)  # "1. Read files\n2. Edit main.py"
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..tools.schemas import ToolDefinition, ToolInputJSONSchema
from ..tools.tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Plan mode state
# ---------------------------------------------------------------------------

@dataclass
class PlanModeState:
    """
    State for the current plan mode session.
    Mirrors the plan mode state in Claude Code's planMode.ts.
    """
    is_active: bool = False
    plan_content: str = ""
    entered_at: float | None = None
    exited_at: float | None = None
    approved: bool = False

    def summary(self) -> str:
        if not self.is_active and not self.plan_content:
            return "Plan mode: not active"
        status = "ACTIVE" if self.is_active else "submitted"
        approved = " (approved)" if self.approved else ""
        preview = self.plan_content[:100].replace("\n", " ") if self.plan_content else "(no plan)"
        return f"Plan mode: {status}{approved} — {preview}"


# ---------------------------------------------------------------------------
# Plan mode manager
# ---------------------------------------------------------------------------

class PlanModeManager:
    """
    Manages plan mode state for an agent session.

    Usage:
        mgr = PlanModeManager()

        # Agent enters plan mode
        msg = mgr.enter()
        print(msg)  # Instructions for the LLM

        # Check if active
        assert mgr.is_active()

        # Agent submits a plan
        result = mgr.exit("1. Read files\n2. Edit main.py\n3. Run tests")
        print(result)

        # Approve (can be done by user or programmatically)
        mgr.approve()
        print(mgr.state.approved)  # True
    """

    def __init__(self) -> None:
        self.state = PlanModeState()
        self._history: list[PlanModeState] = []

    def is_active(self) -> bool:
        return self.state.is_active

    def enter(self) -> str:
        """
        Enter plan mode. Returns instruction string for the LLM.
        Mirrors EnterPlanModeTool.call().
        """
        if self.state.is_active:
            return "Already in plan mode. Use exit_plan_mode to submit your plan."

        self.state.is_active = True
        self.state.entered_at = time.time()
        self.state.plan_content = ""
        self.state.approved = False

        return (
            "## Plan Mode Active\n\n"
            "You are now in PLAN MODE. Do NOT execute any tools or make any changes.\n\n"
            "Instead:\n"
            "1. Describe what you would do step by step\n"
            "2. Explain WHY each step is necessary\n"
            "3. Identify any risks or ambiguities\n"
            "4. Call exit_plan_mode(plan=...) with your complete plan\n\n"
            "The user will review and approve before execution begins."
        )

    def exit(self, plan: str) -> str:
        """
        Exit plan mode with a plan. Returns confirmation string.
        Mirrors ExitPlanModeV2Tool.call().
        """
        if not self.state.is_active:
            return "Not currently in plan mode. Call enter_plan_mode first."

        if not plan.strip():
            return "Error: plan cannot be empty. Describe what you intend to do."

        # Archive current state
        self._history.append(PlanModeState(
            is_active=False,
            plan_content=self.state.plan_content,
            entered_at=self.state.entered_at,
            exited_at=time.time(),
            approved=self.state.approved,
        ))

        self.state.is_active = False
        self.state.plan_content = plan
        self.state.exited_at = time.time()
        self.state.approved = False

        return (
            f"Plan submitted ({len(plan.split(chr(10)))} lines). "
            "Waiting for user approval before proceeding.\n\n"
            f"Plan preview:\n{plan[:300]}{'...' if len(plan) > 300 else ''}"
        )

    def approve(self) -> None:
        """Mark the current plan as approved."""
        self.state.approved = True

    def reject(self, reason: str = "") -> str:
        """Reject the plan and re-enter plan mode."""
        self.state.approved = False
        self.state.plan_content = ""
        self.state.is_active = True
        return (
            f"Plan rejected{f': {reason}' if reason else ''}. "
            "Please revise and submit a new plan."
        )

    def get_plan(self) -> str:
        """Return the current plan content."""
        return self.state.plan_content

    def history(self) -> list[PlanModeState]:
        return list(self._history)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

ENTER_PLAN_MODE_SCHEMA = ToolInputJSONSchema(
    properties={},
).to_json_schema()

EXIT_PLAN_MODE_SCHEMA = ToolInputJSONSchema(
    properties={
        "plan": {
            "type": "string",
            "description": "The complete plan describing what you intend to do and why",
        },
    },
    required=["plan"],
).to_json_schema()


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def register_plan_mode_tools(
    registry: ToolRegistry,
    manager: PlanModeManager | None = None,
) -> PlanModeManager:
    """
    Register enter_plan_mode and exit_plan_mode tools.
    Returns the PlanModeManager instance.
    """
    manager = manager or PlanModeManager()
    existing = set(registry.list_names())

    if "enter_plan_mode" not in existing:
        registry.add(ToolDefinition(
            name="enter_plan_mode",
            description=(
                "Enter plan mode: describe your intended actions without executing them. "
                "Call exit_plan_mode with your plan when ready."
            ),
            parameters=ENTER_PLAN_MODE_SCHEMA,
            handler=lambda: manager.enter(),
            is_read_only=True,
            tags=["planning", "orchestration"],
        ))

    if "exit_plan_mode" not in existing:
        registry.add(ToolDefinition(
            name="exit_plan_mode",
            description=(
                "Exit plan mode by submitting a complete plan. "
                "The user will approve before any actions are taken."
            ),
            parameters=EXIT_PLAN_MODE_SCHEMA,
            handler=lambda plan: manager.exit(plan),
            is_read_only=True,
            tags=["planning", "orchestration"],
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

    print("=== PlanMode Demo ===\n")

    registry = ToolRegistry()
    mgr = register_plan_mode_tools(registry)
    executor = ToolExecutor(registry)

    # Enter plan mode
    r1 = executor.execute("enter_plan_mode", {})
    print(f"enter_plan_mode:\n{r1.content[:200]}")
    assert mgr.is_active()
    print(f"\nis_active: {mgr.is_active()} ✓")

    # Exit with a plan
    r2 = executor.execute("exit_plan_mode", {
        "plan": (
            "1. Read all Python files in the project\n"
            "2. Identify functions missing docstrings\n"
            "3. Add docstrings to each identified function\n"
            "4. Run linter to verify no new issues"
        ),
    })
    print(f"\nexit_plan_mode: {r2.content[:150]}")
    assert not mgr.is_active()
    assert mgr.get_plan().startswith("1. Read")
    print(f"\nis_active: {mgr.is_active()} ✓")
    print(f"plan_content: {mgr.get_plan()[:80]}... ✓")

    # Approve
    mgr.approve()
    assert mgr.state.approved
    print(f"approved: {mgr.state.approved} ✓")

    # State summary
    print(f"\nstate.summary: {mgr.state.summary()}")

    print("\n✓ PlanMode demo complete")
