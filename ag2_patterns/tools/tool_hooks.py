"""
Tool Hooks
==========
Pre y post hooks para la ejecución de herramientas.

Fuente original (TypeScript):
  - src/services/tools/toolHooks.ts    — runPreToolUseHooks, runPostToolUseHooks
  - src/services/tools/toolExecution.ts — runToolUse (where hooks are called)
  - src/utils/hooks.ts                 — executePreCompactHooks, executePostCompactHooks
  - src/types/hooks.ts                 — HookProgress, PromptRequest, PromptResponse

Flujo en Claude Code:
  1. Antes de ejecutar una tool: runPreToolUseHooks(toolName, input)
     - Puede transformar el input (e.g. sanitizar paths)
     - Puede DENEGAR la ejecución con un mensaje
     - Puede disparar prompts al usuario (permission escalation)
  2. Después de ejecutar: runPostToolUseHooks(toolName, input, result)
     - Puede transformar el resultado (e.g. filtrar paths sensibles)
     - Puede añadir mensajes extra al historial
     - Puede actualizar el estado de la sesión

En AG2 esto se traduce a callbacks registrados en el ToolExecutor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Hook result types (mirrors hook return types in toolHooks.ts)
# ---------------------------------------------------------------------------

class HookDecision(str, Enum):
    CONTINUE = "continue"   # proceed normally
    DENY = "deny"           # block the tool call
    TRANSFORM = "transform" # use modified input/output


@dataclass
class PreHookResult:
    """
    Result of a pre-tool-use hook.
    decision=DENY blocks execution; decision=TRANSFORM uses updated_input.
    """
    decision: HookDecision = HookDecision.CONTINUE
    updated_input: dict[str, Any] | None = None
    deny_message: str = ""
    extra_messages: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PostHookResult:
    """
    Result of a post-tool-use hook.
    updated_output replaces the tool result if not None.
    """
    updated_output: str | None = None
    extra_messages: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Hook type aliases
# ---------------------------------------------------------------------------

PreToolHook = Callable[[str, dict[str, Any]], PreHookResult]
PostToolHook = Callable[[str, dict[str, Any], str], PostHookResult]


# ---------------------------------------------------------------------------
# Hook registry
# ---------------------------------------------------------------------------

class ToolHookRegistry:
    """
    Registry of pre- and post-tool-use hooks.

    Mirrors the hook system in Claude Code where external scripts or
    internal functions can intercept and transform tool calls.

    Usage:
        hooks = ToolHookRegistry()

        @hooks.pre("bash")
        def sanitize_bash(tool_name, input_data):
            cmd = input_data.get("command", "")
            if "rm -rf /" in cmd:
                return PreHookResult(decision=HookDecision.DENY, deny_message="Blocked")
            return PreHookResult()

        @hooks.post("write_file")
        def log_write(tool_name, input_data, output):
            print(f"Wrote to {input_data.get('file_path')}")
            return PostHookResult()
    """

    def __init__(self) -> None:
        self._pre_hooks: dict[str, list[PreToolHook]] = {}   # tool_name → hooks
        self._post_hooks: dict[str, list[PostToolHook]] = {}
        self._global_pre: list[PreToolHook] = []   # run for ALL tools
        self._global_post: list[PostToolHook] = []

    # ------------------------------------------------------------------
    # Registration decorators
    # ------------------------------------------------------------------

    def pre(
        self,
        tool_name: str | None = None,
    ) -> Callable[[PreToolHook], PreToolHook]:
        """Decorator to register a pre-tool-use hook."""
        def decorator(fn: PreToolHook) -> PreToolHook:
            if tool_name:
                self._pre_hooks.setdefault(tool_name, []).append(fn)
            else:
                self._global_pre.append(fn)
            return fn
        return decorator

    def post(
        self,
        tool_name: str | None = None,
    ) -> Callable[[PostToolHook], PostToolHook]:
        """Decorator to register a post-tool-use hook."""
        def decorator(fn: PostToolHook) -> PostToolHook:
            if tool_name:
                self._post_hooks.setdefault(tool_name, []).append(fn)
            else:
                self._global_post.append(fn)
            return fn
        return decorator

    def add_pre(self, fn: PreToolHook, tool_name: str | None = None) -> None:
        if tool_name:
            self._pre_hooks.setdefault(tool_name, []).append(fn)
        else:
            self._global_pre.append(fn)

    def add_post(self, fn: PostToolHook, tool_name: str | None = None) -> None:
        if tool_name:
            self._post_hooks.setdefault(tool_name, []).append(fn)
        else:
            self._global_post.append(fn)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run_pre(
        self,
        tool_name: str,
        input_data: dict[str, Any],
    ) -> PreHookResult:
        """
        Run all pre-hooks for the given tool.
        Mirrors runPreToolUseHooks() from toolHooks.ts.
        Stops at first DENY. Accumulates TRANSFORM (last transform wins).
        """
        current_input = dict(input_data)

        for hook in self._global_pre + self._pre_hooks.get(tool_name, []):
            try:
                result = hook(tool_name, current_input)
                if result.decision == HookDecision.DENY:
                    return result
                if result.decision == HookDecision.TRANSFORM and result.updated_input:
                    current_input = result.updated_input
            except Exception as e:
                # Non-fatal: log and continue (mirrors Claude Code's hook error handling)
                import logging
                logging.getLogger(__name__).warning("Pre-hook error: %s", e)

        # If input was transformed, return TRANSFORM with final input
        if current_input != input_data:
            return PreHookResult(
                decision=HookDecision.TRANSFORM,
                updated_input=current_input,
            )
        return PreHookResult(decision=HookDecision.CONTINUE)

    def run_post(
        self,
        tool_name: str,
        input_data: dict[str, Any],
        output: str,
    ) -> PostHookResult:
        """
        Run all post-hooks for the given tool.
        Mirrors runPostToolUseHooks() from toolHooks.ts.
        Accumulates output transforms and extra messages.
        """
        current_output = output
        all_extra: list[dict[str, Any]] = []

        for hook in self._global_post + self._post_hooks.get(tool_name, []):
            try:
                result = hook(tool_name, input_data, current_output)
                if result.updated_output is not None:
                    current_output = result.updated_output
                all_extra.extend(result.extra_messages)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning("Post-hook error: %s", e)

        return PostHookResult(
            updated_output=current_output if current_output != output else None,
            extra_messages=all_extra,
        )


# ---------------------------------------------------------------------------
# Built-in hooks (common patterns)
# ---------------------------------------------------------------------------

def make_path_sanitizer_hook(allowed_prefix: str) -> PreToolHook:
    """
    Pre-hook: deny tool calls that access paths outside allowed_prefix.
    Applies to file_path, path, output arguments.
    """
    import os

    def hook(tool_name: str, input_data: dict[str, Any]) -> PreHookResult:
        for key in ("file_path", "path", "output"):
            val = input_data.get(key, "")
            if val and os.path.isabs(val):
                real = os.path.realpath(val)
                allowed = os.path.realpath(allowed_prefix)
                if not real.startswith(allowed) and not real.startswith("/dev/null"):
                    return PreHookResult(
                        decision=HookDecision.DENY,
                        deny_message=f"Path '{val}' outside allowed directory '{allowed_prefix}'",
                    )
        return PreHookResult()

    return hook


def make_output_size_limiter_hook(max_chars: int = 50_000) -> PostToolHook:
    """
    Post-hook: truncate tool output to max_chars.
    Mirrors maxResultSizeChars enforcement.
    """
    def hook(tool_name: str, input_data: dict[str, Any], output: str) -> PostHookResult:
        if len(output) > max_chars:
            truncated = output[:max_chars]
            suffix = f"\n[Output truncated at {max_chars:,} chars. Full output saved to disk.]"
            return PostHookResult(updated_output=truncated + suffix)
        return PostHookResult()
    return hook


def make_audit_log_hook(log_fn: Callable[[str, dict, str], None]) -> PostToolHook:
    """Post-hook: audit log every tool call."""
    def hook(tool_name: str, input_data: dict[str, Any], output: str) -> PostHookResult:
        try:
            log_fn(tool_name, input_data, output[:200])
        except Exception:
            pass
        return PostHookResult()
    return hook


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    registry = ToolHookRegistry()

    # Register a path sanitizer
    registry.add_pre(make_path_sanitizer_hook("/home/user"), "write_file")

    # Register an audit log
    import logging
    logging.basicConfig(level=logging.INFO)
    registry.add_post(
        make_audit_log_hook(lambda n, inp, out: logging.info("AUDIT %s(%s) → %s", n, inp, out))
    )

    # Test pre-hook
    r = registry.run_pre("write_file", {"file_path": "/etc/passwd", "content": "bad"})
    print(f"Pre-hook (blocked): decision={r.decision.value}, msg={r.deny_message}")

    r2 = registry.run_pre("write_file", {"file_path": "/home/user/ok.py", "content": "ok"})
    print(f"Pre-hook (allowed): decision={r2.decision.value}")

    # Test post-hook
    r3 = registry.run_post("bash", {"command": "ls"}, "file1.py\nfile2.py")
    print(f"Post-hook output: {r3.updated_output!r}")
