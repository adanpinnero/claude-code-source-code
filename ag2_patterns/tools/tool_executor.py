"""
Tool Executor
=============
Ejecuta herramientas con validación, permisos y manejo de errores.

Fuente original (TypeScript):
  - src/Tool.ts              — ToolUseContext, canUseTool pattern
  - src/QueryEngine.ts       — wrappedCanUseTool, tool call loop
  - src/utils/toolErrors.ts  — formato de errores de tools
  - src/utils/toolPool.ts    — pool de ejecución paralela

En Claude Code el flujo de ejecución de una tool es:
  1. El modelo genera un tool_use block.
  2. canUseTool() verifica permisos (allow/deny/ask).
  3. Si permitido, se llama a tool.call(input).
  4. El resultado se convierte en tool_result y se añade al historial.
  5. En caso de error, se devuelve un tool_result con is_error=True.

Este módulo replica ese pipeline para AG2.
"""

from __future__ import annotations

import asyncio
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from .schemas import ValidationResult, validate_tool_input
from .tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Permission behavior (mirrors PermissionBehavior in Tool.ts)
# ---------------------------------------------------------------------------

class PermissionBehavior(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass
class PermissionResult:
    """
    Mirrors PermissionResult from src/types/permissions.ts.
    behavior: allow | deny | ask
    """
    behavior: PermissionBehavior
    message: str = ""
    updated_input: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Tool call result
# ---------------------------------------------------------------------------

@dataclass
class ToolCallResult:
    """
    Result of executing a tool call.
    Maps to the tool_result block in Claude's API.
    """
    tool_use_id: str
    tool_name: str
    content: str
    is_error: bool = False
    duration_ms: float = 0.0
    permission_denied: bool = False

    def to_openai_message(self) -> dict[str, Any]:
        """Convert to AG2/OpenAI tool_result message format."""
        return {
            "role": "tool",
            "tool_call_id": self.tool_use_id,
            "content": self.content,
            "name": self.tool_name,
        }

    def to_anthropic_result(self) -> dict[str, Any]:
        """Convert to Anthropic tool_result block format."""
        return {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": self.content,
            "is_error": self.is_error,
        }


# ---------------------------------------------------------------------------
# Permission checker type
# ---------------------------------------------------------------------------

CanUseToolFn = Callable[
    [str, dict[str, Any]],  # (tool_name, input)
    PermissionResult,
]


def default_can_use_tool(tool_name: str, input_data: dict[str, Any]) -> PermissionResult:
    """Default: allow everything. Override to add permission checks."""
    return PermissionResult(behavior=PermissionBehavior.ALLOW)


def confirm_dangerous_tools(tool_name: str, input_data: dict[str, Any]) -> PermissionResult:
    """
    Ask for confirmation on tools tagged as dangerous.
    Mirrors Claude Code's default permission mode.
    """
    dangerous_tools = {"bash", "shell", "exec", "python_repl"}
    if tool_name in dangerous_tools:
        try:
            answer = input(f"\n[Permission] Run {tool_name}({input_data})? [y/N] ").strip()
            if answer.lower() == "y":
                return PermissionResult(behavior=PermissionBehavior.ALLOW)
            else:
                return PermissionResult(
                    behavior=PermissionBehavior.DENY,
                    message=f"User denied execution of {tool_name}",
                )
        except (EOFError, KeyboardInterrupt):
            return PermissionResult(
                behavior=PermissionBehavior.DENY,
                message="Non-interactive mode: auto-denied",
            )
    return PermissionResult(behavior=PermissionBehavior.ALLOW)


# ---------------------------------------------------------------------------
# Tool executor
# ---------------------------------------------------------------------------

class ToolExecutor:
    """
    Executes tool calls from an LLM response with validation and permission checks.

    Mirrors Claude Code's tool execution pipeline in QueryEngine.ts:
      validate → check_permissions → execute → format_result

    Usage:
        executor = ToolExecutor(registry, can_use_tool=confirm_dangerous_tools)
        result = executor.execute("bash", {"command": "ls"}, tool_use_id="tu_001")
        messages.append(result.to_openai_message())
    """

    def __init__(
        self,
        registry: ToolRegistry,
        can_use_tool: CanUseToolFn = default_can_use_tool,
        on_tool_start: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_end: Callable[[ToolCallResult], None] | None = None,
    ) -> None:
        self.registry = registry
        self.can_use_tool = can_use_tool
        self.on_tool_start = on_tool_start
        self.on_tool_end = on_tool_end

    def execute(
        self,
        tool_name: str,
        input_data: dict[str, Any],
        tool_use_id: str = "",
    ) -> ToolCallResult:
        """
        Execute a single tool call synchronously.

        Steps:
          1. Lookup tool in registry.
          2. Validate input schema.
          3. Check permissions.
          4. Execute handler.
          5. Return ToolCallResult.
        """
        use_id = tool_use_id or f"tu_{int(time.time() * 1000)}"
        start = time.perf_counter()

        # Step 1: lookup
        tool = self.registry.find(tool_name)
        if not tool:
            return ToolCallResult(
                tool_use_id=use_id,
                tool_name=tool_name,
                content=f"Error: Tool '{tool_name}' not found in registry.",
                is_error=True,
            )

        # Step 2: validate input
        validation = validate_tool_input(tool, input_data)
        if not validation.result:
            return ToolCallResult(
                tool_use_id=use_id,
                tool_name=tool_name,
                content=f"Error: Invalid input — {validation.message}",
                is_error=True,
            )

        # Step 3: permission check
        perm = self.can_use_tool(tool_name, input_data)
        if perm.behavior == PermissionBehavior.DENY:
            return ToolCallResult(
                tool_use_id=use_id,
                tool_name=tool_name,
                content=f"Permission denied: {perm.message}",
                is_error=True,
                permission_denied=True,
            )

        # Use updated input if permission check modified it
        effective_input = perm.updated_input or input_data

        # Notify start
        if self.on_tool_start:
            self.on_tool_start(tool_name, effective_input)

        # Step 4: execute
        try:
            if not tool.handler:
                raise RuntimeError(f"Tool '{tool_name}' has no handler registered")
            output = tool.handler(**effective_input)
            content = str(output) if output is not None else "(no output)"
            is_error = False
        except Exception as exc:
            content = _format_tool_error(tool_name, exc)
            is_error = True

        duration_ms = (time.perf_counter() - start) * 1000

        result = ToolCallResult(
            tool_use_id=use_id,
            tool_name=tool_name,
            content=content,
            is_error=is_error,
            duration_ms=duration_ms,
        )

        if self.on_tool_end:
            self.on_tool_end(result)

        return result

    def execute_all(
        self,
        tool_calls: list[dict[str, Any]],
    ) -> list[ToolCallResult]:
        """
        Execute multiple tool calls sequentially.
        Returns results in the same order as input.

        Each item in tool_calls should have:
          - id: str (tool_use_id)
          - name / function.name: str
          - input / function.arguments: dict | str
        """
        results = []
        for call in tool_calls:
            name, input_data, use_id = _parse_tool_call(call)
            results.append(self.execute(name, input_data, use_id))
        return results

    async def execute_all_async(
        self,
        tool_calls: list[dict[str, Any]],
    ) -> list[ToolCallResult]:
        """
        Execute multiple tool calls concurrently (asyncio).
        Mirrors Claude Code's parallel tool call support.
        """
        loop = asyncio.get_event_loop()

        async def _run(call: dict[str, Any]) -> ToolCallResult:
            name, input_data, use_id = _parse_tool_call(call)
            return await loop.run_in_executor(
                None, self.execute, name, input_data, use_id
            )

        return list(await asyncio.gather(*[_run(c) for c in tool_calls]))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_tool_call(call: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    """Parse an AG2/OpenAI-format tool call dict into (name, input, id)."""
    import json as _json

    # OpenAI-style
    if "function" in call:
        fn = call["function"]
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        input_data = _json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        use_id = call.get("id", "")
    # Direct style (name + input)
    else:
        name = call.get("name", call.get("tool_name", ""))
        raw_input = call.get("input", call.get("arguments", {}))
        input_data = _json.loads(raw_input) if isinstance(raw_input, str) else raw_input
        use_id = call.get("id", call.get("tool_use_id", ""))

    return name, input_data, use_id


def _format_tool_error(tool_name: str, exc: Exception) -> str:
    """
    Mirrors toolErrors.ts formatting.
    Returns a concise, model-readable error message.
    """
    return (
        f"Tool '{tool_name}' failed with {type(exc).__name__}: {exc}\n"
        f"{traceback.format_exc()[-500:]}"  # last 500 chars of traceback
    )


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import subprocess

    registry = ToolRegistry()

    @registry.register(description="Run a shell command", tags=["shell"])
    def bash(command: str) -> str:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=10)
        return result.stdout or result.stderr

    @registry.register(description="Echo back any text", tags=["safe"])
    def echo(text: str) -> str:
        return text

    executor = ToolExecutor(
        registry,
        on_tool_start=lambda name, inp: print(f"[START] {name}({inp})"),
        on_tool_end=lambda r: print(f"[END]   {r.tool_name} → {'OK' if not r.is_error else 'ERROR'} ({r.duration_ms:.1f}ms)"),
    )

    # Test echo
    r1 = executor.execute("echo", {"text": "Hello, AG2!"}, "tu_001")
    print(f"\nResult: {r1.content}")

    # Test bash
    r2 = executor.execute("bash", {"command": "echo 'from shell'"}, "tu_002")
    print(f"\nResult: {r2.content.strip()}")

    # Test missing tool
    r3 = executor.execute("nonexistent", {}, "tu_003")
    print(f"\nMissing tool: {r3.is_error} — {r3.content}")

    # Bulk execution
    calls = [
        {"name": "echo", "input": {"text": "parallel 1"}, "id": "tu_004"},
        {"name": "echo", "input": {"text": "parallel 2"}, "id": "tu_005"},
    ]
    results = executor.execute_all(calls)
    print(f"\nBulk results: {[r.content for r in results]}")
