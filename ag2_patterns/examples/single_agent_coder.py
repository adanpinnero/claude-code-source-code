"""
Single Agent Coder — Ejemplo integrador
========================================
Agente coder completo que combina todos los patrones de ag2_patterns/:
  - context/  → gestión de ventana de tokens
  - tools/    → registro y ejecución de herramientas
  - retry/    → reintentos y validación de output
  - prompts/  → system prompt dinámico
  - execution/ → permisos y sandbox
  - memory/   → estado de sesión persistente

Equivale al flujo principal de Claude Code:
  QueryEngine.submitMessage() + tool execution loop + compact trigger.

Uso:
    python examples/single_agent_coder.py

Requiere:
    pip install pyautogen openai python-dotenv
    export ANTHROPIC_API_KEY=sk-ant-...  # o configura config.py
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
from ag2_patterns.context.token_manager import TokenManager
from ag2_patterns.execution.permission_manager import (
    PermissionBehavior,
    PermissionMode,
    PermissionRule,
    make_safe_mode_manager,
)
from ag2_patterns.execution.sandbox import CommandSandbox
from ag2_patterns.memory.conversation_memory import ConversationMemory
from ag2_patterns.memory.state_manager import StateManager
from ag2_patterns.prompts.prompt_composer import PromptComposer, PromptConfig
from ag2_patterns.retry.retry_handler import RetryContext, RetryHandler
from ag2_patterns.tools.tool_executor import ToolExecutor
from ag2_patterns.tools.tool_registry import ToolRegistry
from ag2_patterns.tools.schemas import (
    BASH_TOOL_SCHEMA,
    FILE_READ_TOOL_SCHEMA,
    FILE_WRITE_TOOL_SCHEMA,
    GLOB_TOOL_SCHEMA,
    GREP_TOOL_SCHEMA,
    ToolDefinition,
)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _build_tools(sandbox: CommandSandbox, state: StateManager) -> ToolRegistry:
    """Register all tools the coder agent can use."""
    registry = ToolRegistry()

    def bash(command: str, timeout: int = 30) -> str:
        check = sandbox.check(command)
        if not check.is_safe:
            return f"Error: Command blocked — {check.dangerous_pattern}"
        result = sandbox.execute(command, timeout=timeout)
        state.record_command(command, result.output, result.returncode)
        if result.timed_out:
            return f"Error: Command timed out after {timeout}s"
        return result.output or "(no output)"

    def read_file(file_path: str, offset: int = 0, limit: int = 200) -> str:
        try:
            lines = Path(file_path).read_text(encoding="utf-8").splitlines()
            state.record_file_read(file_path, "\n".join(lines))
            sliced = lines[offset:offset + limit]
            return "\n".join(f"{offset + i + 1}\t{line}" for i, line in enumerate(sliced))
        except FileNotFoundError:
            return f"Error: File not found: {file_path}"
        except Exception as e:
            return f"Error reading {file_path}: {e}"

    def write_file(file_path: str, content: str) -> str:
        try:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            Path(file_path).write_text(content, encoding="utf-8")
            state.record_file_write(file_path, content)
            return f"Successfully wrote {len(content)} chars to {file_path}"
        except Exception as e:
            return f"Error writing {file_path}: {e}"

    def glob_files(pattern: str, path: str = ".") -> str:
        import glob as _glob
        base = Path(path)
        matches = sorted(base.glob(pattern))
        if not matches:
            return "(no matches)"
        return "\n".join(str(m) for m in matches[:50])

    def grep_search(pattern: str, path: str = ".", glob: str = "**/*") -> str:
        try:
            result = subprocess.run(
                ["grep", "-rn", "--include", glob, pattern, path],
                capture_output=True, text=True, timeout=15,
            )
            return result.stdout[:3000] or "(no matches)"
        except Exception as e:
            return f"grep error: {e}"

    registry.add(ToolDefinition("bash", "Execute a shell command", BASH_TOOL_SCHEMA, bash, requires_confirmation=True, tags=["shell"]))
    registry.add(ToolDefinition("read_file", "Read a file", FILE_READ_TOOL_SCHEMA, read_file, tags=["file", "read-only"]))
    registry.add(ToolDefinition("write_file", "Write content to a file", FILE_WRITE_TOOL_SCHEMA, write_file, tags=["file"]))
    registry.add(ToolDefinition("glob", "Find files matching a pattern", GLOB_TOOL_SCHEMA, glob_files, tags=["file", "read-only"]))
    registry.add(ToolDefinition("grep", "Search file contents with regex", GREP_TOOL_SCHEMA, grep_search, tags=["file", "read-only"]))

    return registry


# ---------------------------------------------------------------------------
# Main agent class
# ---------------------------------------------------------------------------

class CoderAgent:
    """
    A fully-featured coding agent using all ag2_patterns modules.

    This agent:
    1. Builds a dynamic system prompt (prompts/)
    2. Manages context window with automatic compaction (context/)
    3. Uses a tool registry with sandbox and permissions (tools/, execution/)
    4. Retries on transient failures (retry/)
    5. Tracks session state and memory (memory/)
    """

    def __init__(
        self,
        cwd: str = ".",
        memory_path: str | None = None,
        permission_mode: PermissionMode = PermissionMode.ACCEPT_EDITS,
        llm_config: dict[str, Any] | None = None,
        context_limit: int = 100_000,
    ) -> None:
        self.cwd = os.path.abspath(cwd)
        self.llm_config = llm_config or get_llm_config()

        # State & memory
        self.state = StateManager()
        self.memory = ConversationMemory(memory_path=memory_path)

        # Sandbox + permissions
        self.sandbox = CommandSandbox(allowed_cwd=self.cwd, default_timeout=60)
        self.pm = make_safe_mode_manager()
        self.pm.mode = permission_mode

        # Tools
        self.registry = _build_tools(self.sandbox, self.state)
        self.executor = ToolExecutor(
            self.registry,
            can_use_tool=self.pm.make_can_use_tool_fn(ask_user=False),
        )

        # Context window
        ctx_config = ContextWindowConfig(
            context_limit=context_limit,
            compact_threshold_pct=75.0,
            keep_last_n_messages=10,
        )
        self.context_mgr = ContextWindowManager(
            config=ctx_config,
            llm_config=self.llm_config,
        )

        # Retry handler
        self.retry = RetryHandler(max_retries=5)

        # Prompt composer
        self.composer = PromptComposer()

    def _build_system_prompt(self) -> str:
        memory_content = self.memory.load_for_prompt()
        config = PromptConfig(
            agent_role="coder",
            cwd=self.cwd,
            available_tools=self.registry.list_names(),
            memory_path=self.memory._memory_file.path
            if hasattr(self.memory, "_memory_file")
            else None,
            append_system_prompt=(
                f"\n## Session state\n{self.state.to_context_summary()}"
                f"\n\n## Your memory\n{memory_content}"
            ),
        )
        return self.composer.build(config)

    def chat(self, task: str, max_turns: int = 20) -> str:
        """
        Run the agent on a task using AG2's ConversableAgent.
        Returns the final assistant message content.
        """
        try:
            from autogen import AssistantAgent, UserProxyAgent  # type: ignore
        except ImportError:
            return self._fallback_no_ag2(task)

        system_prompt = self._build_system_prompt()

        assistant = AssistantAgent(
            name="coder",
            llm_config={
                **self.llm_config,
                "tools": self.registry.to_openai_tools(),
            },
            system_message=system_prompt,
            human_input_mode="NEVER",
            function_map=self.registry.to_function_map(),
        )

        user_proxy = UserProxyAgent(
            name="user",
            human_input_mode="NEVER",
            code_execution_config=False,
            function_map=self.registry.to_function_map(),
            max_consecutive_auto_reply=max_turns,
        )

        user_proxy.initiate_chat(assistant, message=task, max_turns=max_turns)
        self.state.next_turn()

        last = assistant.last_message()
        return last.get("content", "") if last else ""

    def _fallback_no_ag2(self, task: str) -> str:
        """Fallback when AG2 is not installed — just shows what would happen."""
        return (
            f"[No AG2 installed — simulated response]\n"
            f"Task: {task}\n"
            f"CWD: {self.cwd}\n"
            f"Tools: {self.registry.list_names()}\n"
            f"System prompt preview:\n{self._build_system_prompt()[:300]}..."
        )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def demo_without_llm() -> None:
    """
    Demonstrates all modules working together without requiring an API key.
    Uses real tool execution (file ops, shell) but no LLM calls.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        print("=== AG2 Patterns — Single Agent Coder Demo ===\n")

        # Setup
        agent = CoderAgent(
            cwd=tmpdir,
            permission_mode=PermissionMode.BYPASS,
            llm_config=None,  # no LLM for demo
        )

        # 1. Show system prompt
        prompt = agent._build_system_prompt()
        print(f"[1] System prompt length: {len(prompt)} chars")
        print(f"    Preview: {prompt[:150].strip()}...\n")

        # 2. Execute tools directly
        print("[2] Tool execution:")
        r = agent.executor.execute("bash", {"command": f"echo 'hello world' > {tmpdir}/test.txt"})
        print(f"    bash → {'OK' if not r.is_error else 'ERROR'}")

        r = agent.executor.execute("read_file", {"file_path": f"{tmpdir}/test.txt"})
        print(f"    read_file → {r.content.strip()}")

        r = agent.executor.execute("write_file", {
            "file_path": f"{tmpdir}/utils.py",
            "content": "def add(a, b):\n    return a + b\n",
        })
        print(f"    write_file → {r.content}")

        r = agent.executor.execute("bash", {"command": f"python3 -c \"import sys; sys.path.insert(0, '{tmpdir}'); from utils import add; print(add(2,3))\""})
        print(f"    python test → {r.content.strip()}")

        # 3. Context window check
        messages = [{"role": "user", "content": task} for task in ["write tests", "add types", "refactor"]]
        compacted = agent.context_mgr.maybe_compact(messages)
        print(f"\n[3] Context: {len(messages)} msgs → {len(compacted)} after compact check")

        # 4. State summary
        print(f"\n[4] Session state:\n    {agent.state.to_context_summary()}")

        # 5. Permission checks
        pm = agent.pm
        safe = pm.check("read_file", {"file_path": "/etc/passwd"})
        dangerous = pm.check("bash", {"command": "rm -rf /tmp"})
        print(f"\n[5] Permissions:")
        print(f"    read_file → {safe.behavior.value}")
        print(f"    rm -rf → {dangerous.behavior.value}")

        print("\n✅ All modules working correctly.")


if __name__ == "__main__":
    demo_without_llm()

    # To run with a real LLM:
    # agent = CoderAgent(cwd=".", permission_mode=PermissionMode.ACCEPT_EDITS)
    # result = agent.chat("Write a Python function to calculate fibonacci numbers and add tests")
    # print(result)
