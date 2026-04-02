"""
AG2 Quickstart — ag2_patterns over AutoGen AssistantAgent
==========================================================
The minimal example of using ag2_patterns as a library on top of AG2.

Shows:
  - ToolRegistry + register_all_builtin_tools (bash, read, write, glob, grep, web, todo…)
  - build_query_loop — wires our agentic loop with tool partitioning, permissions, context budget
  - loop.register_as_reply_func(assistant) — injects the loop as the AG2 reply handler
  - ContextWindowManager.transform_messages_hook — auto-compact when context grows

Usage (requires API key)::

    pip install -e .
    export ANTHROPIC_API_KEY=sk-ant-...
    python ag2_patterns/examples/ag2_quickstart.py

Usage without API key (dry-run demo):
    python ag2_patterns/examples/ag2_quickstart.py --demo
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# ── ag2_patterns public API ───────────────────────────────────────────────────
from ag2_patterns import (
    ContextWindowConfig,
    ContextWindowManager,
    QueryLoopConfig,
    ToolRegistry,
    build_query_loop,
    get_llm_config,
    make_safe_mode_manager,
    register_all_builtin_tools,
)


def build_agent(cwd: str = ".") -> tuple:
    """
    Build and return (assistant, user_proxy) AG2 agents wired with ag2_patterns.

    The assistant has:
      - All built-in tools registered (bash, file_read/write, glob, grep, web_fetch,
        web_search, todo_write, notebook_edit, str_replace, file_insert, repl, sleep…)
      - Our QueryLoop as reply function (tool partitioning, plan mode, extended thinking)
      - ContextWindowManager hook for auto-compaction
      - Permission manager in safe mode (no confirmation prompts)
    """
    try:
        from autogen import AssistantAgent, UserProxyAgent  # type: ignore
    except ImportError:
        raise ImportError("AG2 is required: pip install pyautogen")

    llm_config = get_llm_config(temperature=0.0)

    # 1. Tool registry — register all Claude Code built-in tools
    registry = ToolRegistry()
    perm_mgr = make_safe_mode_manager()
    register_all_builtin_tools(
        registry,
        allowed_cwd=cwd,
        llm_config=llm_config,
    )

    # 2. Query loop — main agentic loop with tool partitioning and context budget
    loop = build_query_loop(
        registry=registry,
        llm_config=llm_config,
        system_prompt=(
            "You are a helpful coding assistant. "
            "Use tools to explore and modify the codebase as needed."
        ),
        config=QueryLoopConfig(
            max_turns=30,
            max_tokens=8192,
            context_limit=200_000,
        ),
    )

    # 3. Context window manager — auto-compact when context exceeds 80%
    ctx_mgr = ContextWindowManager(
        config=ContextWindowConfig(context_limit=200_000),
        llm_config=llm_config,
    )

    # 4. AG2 AssistantAgent — tools come from our registry
    assistant = AssistantAgent(
        name="coder",
        llm_config={
            **llm_config,
            "tools": registry.to_openai_tools(),
        },
        function_map=registry.to_function_map(),
        human_input_mode="NEVER",
    )

    # 5. Inject our loop as the AG2 reply handler
    loop.register_as_reply_func(assistant)

    # 6. Register context compaction hook
    assistant.register_hook(
        "process_message_before_send",
        ctx_mgr.transform_messages_hook,
    )

    # 7. UserProxyAgent — drives the conversation
    user = UserProxyAgent(
        name="user",
        human_input_mode="NEVER",
        code_execution_config=False,
        function_map=registry.to_function_map(),
        max_consecutive_auto_reply=30,
    )

    return assistant, user


def run(task: str, cwd: str = ".") -> str:
    """Run the agent on a task. Returns the final assistant reply."""
    assistant, user = build_agent(cwd=cwd)
    user.initiate_chat(assistant, message=task, max_turns=30)
    last = assistant.last_message()
    return last.get("content", "") if last else ""


# ---------------------------------------------------------------------------
# Demo (no API key required)
# ---------------------------------------------------------------------------

def demo() -> None:
    """
    Verifies the library wiring without making any LLM calls.
    Run with: python ag2_patterns/examples/ag2_quickstart.py --demo
    """
    import tempfile

    print("=" * 60)
    print("ag2_quickstart — wiring demo (no API key)")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        registry = ToolRegistry()
        register_all_builtin_tools(registry, allowed_cwd=tmpdir)

        loop = build_query_loop(
            registry=registry,
            config=QueryLoopConfig(max_turns=5),
        )

        # Verify tools are registered
        tool_names = registry.list_names()
        print(f"\n[1] Tools registered: {len(tool_names)}")
        for name in sorted(tool_names):
            print(f"    - {name}")

        # Verify loop runs in no-LLM mode
        from ag2_patterns.tools.tool_executor import _partition_tool_calls
        calls = [
            {"name": "glob_files",  "input": {"pattern": "*.py", "path": tmpdir}, "id": "q1"},
            {"name": "todo_write",  "input": {"todos": [
                {"id": "1", "content": "Setup complete", "status": "completed", "priority": "high"}
            ]}, "id": "q2"},
        ]
        events = list(loop.run_iter_nollm(calls))
        results = [e for e in events if e.event_type == "tool_result"]
        print(f"\n[2] QueryLoop.run_iter_nollm(): {len(events)} events, {len(results)} results ✓")

        # Verify AG2 agent can be built (requires autogen)
        try:
            from autogen import AssistantAgent  # type: ignore
            ctx_mgr = ContextWindowManager(ContextWindowConfig(context_limit=100_000))
            assistant_stub = AssistantAgent(
                "coder_stub",
                llm_config=False,  # no LLM
                human_input_mode="NEVER",
                function_map=registry.to_function_map(),
            )
            assistant_stub.register_hook(
                "process_message_before_send",
                ctx_mgr.transform_messages_hook,
            )
            loop.register_as_reply_func(assistant_stub)
            print(f"\n[3] AG2 AssistantAgent wired with loop + context hook ✓")
        except ImportError:
            print("\n[3] autogen not installed — skipping AG2 agent check")

        print("\n" + "=" * 60)
        print("Wiring OK. Run without --demo to use with a real LLM.")
        print("=" * 60)


if __name__ == "__main__":
    if "--demo" in sys.argv or len(sys.argv) == 1:
        demo()
    else:
        task = " ".join(sys.argv[1:]) or "List all Python files in the current directory."
        print(run(task))
