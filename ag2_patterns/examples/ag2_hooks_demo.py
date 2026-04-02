"""
AG2 Hooks Demo — ContextWindowManager + ConversationMemory over AG2
====================================================================
Shows how ag2_patterns' context and memory modules plug into AG2
agents via register_hook() — the same pattern used in Claude Code.

Hooks demonstrated:
  1. "process_message_before_send"       → ctx_mgr.transform_messages_hook
       Triggered before every LLM call. Compacts conversation history
       when token usage exceeds the configured threshold (80% of limit).

  2. "process_all_messages_before_reply" → memory.build_inject_hook()
       Injects recalled memories at the top of every message batch,
       so the agent always has its important notes in context.

Usage (requires API key)::

    pip install -e .
    export ANTHROPIC_API_KEY=sk-ant-...
    python ag2_patterns/examples/ag2_hooks_demo.py

Usage without API key (wiring demo)::
    python ag2_patterns/examples/ag2_hooks_demo.py --demo
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ag2_patterns import (
    ContextWindowConfig,
    ContextWindowManager,
    ConversationMemory,
    get_llm_config,
    ToolRegistry,
    register_all_builtin_tools,
    build_query_loop,
    QueryLoopConfig,
)


def build_agent_with_hooks(cwd: str = ".") -> tuple:
    """
    Build an AG2 AssistantAgent with context compaction and memory hooks.

    Returns (assistant, user_proxy, ctx_mgr, memory).
    """
    try:
        from autogen import AssistantAgent, UserProxyAgent  # type: ignore
    except ImportError:
        raise ImportError("AG2 is required: pip install pyautogen")

    llm_config = get_llm_config(temperature=0.0)

    # Tool registry
    registry = ToolRegistry()
    register_all_builtin_tools(registry, allowed_cwd=cwd, llm_config=llm_config)

    # Query loop
    loop = build_query_loop(
        registry=registry,
        llm_config=llm_config,
        system_prompt="You are a helpful coding assistant with memory.",
        config=QueryLoopConfig(max_turns=20),
    )

    # Context window manager — auto-compact at 80% of 100k token limit
    ctx_mgr = ContextWindowManager(
        config=ContextWindowConfig(
            context_limit=100_000,
            compact_threshold_pct=80.0,
            keep_last_n_messages=10,
        ),
        llm_config=llm_config,
    )

    # Conversation memory — persists across turns
    memory = ConversationMemory()

    # AG2 assistant
    assistant = AssistantAgent(
        name="assistant_with_memory",
        llm_config={**llm_config, "tools": registry.to_openai_tools()},
        function_map=registry.to_function_map(),
        human_input_mode="NEVER",
    )

    # Hook 1: auto-compact context when it grows too large
    #   Triggered by AG2 before sending each message to the LLM.
    #   Mirrors Claude Code's compact trigger in QueryEngine.ts.
    assistant.register_hook(
        "process_message_before_send",
        ctx_mgr.transform_messages_hook,
    )

    # Hook 2: inject recalled memories before each reply
    #   Prepends remembered notes to every message batch.
    #   Mirrors Claude Code's MEMORY.md injection in systemPrompt.ts.
    def memory_inject_hook(messages: list[dict]) -> list[dict]:
        recalled = memory.load_for_prompt()
        if recalled:
            # Inject as a system note before the first user message
            return [
                {"role": "system", "content": f"[Remembered context]\n{recalled}"},
                *messages,
            ]
        return messages

    assistant.register_hook(
        "process_all_messages_before_reply",
        memory_inject_hook,
    )

    # Inject our loop as reply handler
    loop.register_as_reply_func(assistant)

    user = UserProxyAgent(
        name="user",
        human_input_mode="NEVER",
        code_execution_config=False,
        function_map=registry.to_function_map(),
        max_consecutive_auto_reply=20,
    )

    return assistant, user, ctx_mgr, memory


def run_with_memory(task: str, memory_notes: list[str] | None = None) -> str:
    """
    Run the agent on a task, optionally pre-loading memory notes.

    Example::
        result = run_with_memory(
            "What test framework does this project use?",
            memory_notes=["The project uses pytest for testing."]
        )
    """
    assistant, user, ctx_mgr, memory = build_agent_with_hooks()

    # Pre-load any provided memory notes
    if memory_notes:
        from ag2_patterns.memory.conversation_memory import MemoryEntry
        for note in memory_notes:
            memory._memory_file.append(MemoryEntry(content=note))

    user.initiate_chat(assistant, message=task, max_turns=20)
    last = assistant.last_message()
    return last.get("content", "") if last else ""


# ---------------------------------------------------------------------------
# Demo (no API key required)
# ---------------------------------------------------------------------------

def demo() -> None:
    """Verifies hook wiring without making LLM calls."""
    import tempfile

    print("=" * 60)
    print("ag2_hooks_demo — hook wiring demo (no API key)")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Context window manager
        ctx_mgr = ContextWindowManager(
            config=ContextWindowConfig(context_limit=100_000, compact_threshold_pct=80.0),
        )
        stats = ctx_mgr.stats()
        print(f"\n[1] ContextWindowManager:")
        print(f"    limit={stats['context_limit']:,}")
        print(f"    threshold={stats['threshold_pct']}%")
        print(f"    circuit_breaker={stats['circuit_breaker']} ✓")

        # 2. ConversationMemory — write and recall
        memory = ConversationMemory()
        from ag2_patterns.memory.conversation_memory import MemoryEntry
        memory._memory_file.append(MemoryEntry(content="Project uses pytest for tests."))
        memory._memory_file.append(MemoryEntry(content="Main entry point is main.py."))
        recalled = memory.load_for_prompt()
        assert "pytest" in recalled
        print(f"\n[2] ConversationMemory.load_for_prompt():")
        print(f"    {recalled.strip()[:80]}... ✓")

        # 3. Memory inject hook simulation
        def memory_inject_hook(messages: list[dict]) -> list[dict]:
            r = memory.load_for_prompt()
            if r:
                return [{"role": "system", "content": f"[Remembered]\n{r}"}, *messages]
            return messages

        sample_msgs = [{"role": "user", "content": "What do you know?"}]
        injected = memory_inject_hook(sample_msgs)
        assert injected[0]["role"] == "system"
        assert "pytest" in injected[0]["content"]
        print(f"\n[3] memory_inject_hook: prepended system note ✓")
        print(f"    '{injected[0]['content'][:60]}...'")

        # 4. AG2 agent wiring check
        try:
            from autogen import AssistantAgent  # type: ignore
            registry = ToolRegistry()
            register_all_builtin_tools(registry, allowed_cwd=tmpdir)
            loop = build_query_loop(registry)

            assistant = AssistantAgent(
                "demo_agent",
                llm_config=False,
                human_input_mode="NEVER",
                function_map=registry.to_function_map(),
            )
            assistant.register_hook("process_message_before_send", ctx_mgr.transform_messages_hook)
            assistant.register_hook("process_all_messages_before_reply", memory_inject_hook)
            loop.register_as_reply_func(assistant)
            print(f"\n[4] AG2 agent wired: {len(registry.list_names())} tools + 2 hooks + loop ✓")
        except ImportError:
            print("\n[4] autogen not installed — skipping AG2 agent check")

        print("\n" + "=" * 60)
        print("Hook wiring OK.")
        print("=" * 60)


if __name__ == "__main__":
    if "--demo" in sys.argv or len(sys.argv) == 1:
        demo()
    else:
        task = " ".join(sys.argv[1:])
        notes = ["This is a Python project.", "Tests use pytest."]
        print(run_with_memory(task, memory_notes=notes))
