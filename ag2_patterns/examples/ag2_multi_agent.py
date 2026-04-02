"""
AG2 Multi-Agent Pipeline — Planner → Coder → Reviewer
======================================================
Three-agent pipeline using ag2_patterns modules on top of AG2:

  1. **Planner** (AG2 AssistantAgent)
       Receives the goal and uses DependencyGraph to decompose it into
       ordered, independent steps. Uses our PromptComposer for system prompt.

  2. **Coder** (AG2 AssistantAgent + ag2_patterns tools)
       Executes each step from the plan using the full tool set
       (bash, file read/write, glob, grep, repl, web_fetch…).
       Backed by QueryLoop with tool partitioning + permission gate.

  3. **Reviewer** (AG2 AssistantAgent)
       Reviews the coder's output for correctness, style, and completeness.
       Returns a structured verdict: APPROVED | NEEDS_REVISION + comments.

Pipeline uses DependencyGraph.ready_batches() for topological scheduling —
independent steps run first, dependent steps wait for their dependencies.

Usage (requires API key)::

    pip install -e .
    export ANTHROPIC_API_KEY=sk-ant-...
    python ag2_patterns/examples/ag2_multi_agent.py

Usage without API key (wiring + scheduling demo)::
    python ag2_patterns/examples/ag2_multi_agent.py --demo
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ag2_patterns import (
    DependencyGraph,
    TaskNode,
    ToolRegistry,
    build_query_loop,
    get_llm_config,
    make_safe_mode_manager,
    register_all_builtin_tools,
)
from ag2_patterns.planning import TaskPlanner, TaskStatus
from ag2_patterns.prompts import PromptComposer, PromptConfig, REVIEWER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

def plan_goal(goal: str, llm_config: dict[str, Any]) -> DependencyGraph:
    """
    Use AG2 AssistantAgent as planner to decompose a goal into steps.
    Returns a DependencyGraph ready for topological scheduling.
    """
    try:
        from autogen import AssistantAgent, UserProxyAgent  # type: ignore
    except ImportError:
        raise ImportError("AG2 is required: pip install pyautogen")

    planner = AssistantAgent(
        name="planner",
        llm_config=llm_config,
        system_message=(
            "You decompose coding goals into ordered steps. "
            "Reply with a numbered list of steps, one per line, "
            "like: '1. Step description'. "
            "Mark dependencies as '[depends: 1,2]' at the end of a step."
        ),
        human_input_mode="NEVER",
    )
    proxy = UserProxyAgent(
        name="user",
        human_input_mode="NEVER",
        code_execution_config=False,
        max_consecutive_auto_reply=1,
    )
    proxy.initiate_chat(planner, message=f"Decompose this goal into steps:\n{goal}", max_turns=1)

    # Parse the planner's reply into a DependencyGraph
    reply = (planner.last_message() or {}).get("content", "")
    graph = DependencyGraph()
    for line in reply.splitlines():
        line = line.strip()
        if not line or not line[0].isdigit():
            continue
        # Parse: "1. Do something [depends: 2,3]"
        import re
        m = re.match(r"(\d+)\.\s+(.*?)(?:\s+\[depends:\s*([\d,\s]+)\])?$", line)
        if m:
            step_id = int(m.group(1))
            description = m.group(2).strip()
            deps_raw = m.group(3) or ""
            depends_on = [int(x.strip()) for x in deps_raw.split(",") if x.strip().isdigit()]
            graph.add(TaskNode(
                id=step_id,
                description=description,
                task_type="code",
                depends_on=depends_on,
            ))

    if not graph._nodes:
        # Fallback: single step
        graph.add(TaskNode(id=1, description=goal, task_type="code", depends_on=[]))

    return graph


# ---------------------------------------------------------------------------
# Coder
# ---------------------------------------------------------------------------

def build_coder(llm_config: dict[str, Any], cwd: str = "."):
    """
    Build an AG2 AssistantAgent backed by ag2_patterns QueryLoop.
    The coder has access to all built-in tools and safe permissions.
    """
    try:
        from autogen import AssistantAgent, UserProxyAgent  # type: ignore
    except ImportError:
        raise ImportError("AG2 is required: pip install pyautogen")

    registry = ToolRegistry()
    make_safe_mode_manager()
    register_all_builtin_tools(registry, allowed_cwd=cwd, llm_config=llm_config)

    composer = PromptComposer()
    system_prompt = composer.build(PromptConfig(
        agent_role="coder",
        cwd=cwd,
        available_tools=registry.list_names(),
    ))

    loop = build_query_loop(
        registry=registry,
        llm_config=llm_config,
        system_prompt=system_prompt,
    )

    coder = AssistantAgent(
        name="coder",
        llm_config={**llm_config, "tools": registry.to_openai_tools()},
        function_map=registry.to_function_map(),
        system_message=system_prompt,
        human_input_mode="NEVER",
    )
    loop.register_as_reply_func(coder)

    proxy = UserProxyAgent(
        name="coder_user",
        human_input_mode="NEVER",
        code_execution_config=False,
        function_map=registry.to_function_map(),
        max_consecutive_auto_reply=15,
    )
    return coder, proxy


def execute_step(step: TaskNode, coder, proxy) -> str:
    """Execute a single plan step with the coder agent."""
    proxy.initiate_chat(coder, message=step.description, max_turns=15)
    last = coder.last_message()
    return last.get("content", "") if last else "(no output)"


# ---------------------------------------------------------------------------
# Reviewer
# ---------------------------------------------------------------------------

def build_reviewer(llm_config: dict[str, Any]):
    """Build an AG2 AssistantAgent as code reviewer."""
    try:
        from autogen import AssistantAgent, UserProxyAgent  # type: ignore
    except ImportError:
        raise ImportError("AG2 is required: pip install pyautogen")

    reviewer = AssistantAgent(
        name="reviewer",
        llm_config=llm_config,
        system_message=REVIEWER_SYSTEM_PROMPT,
        human_input_mode="NEVER",
    )
    proxy = UserProxyAgent(
        name="reviewer_user",
        human_input_mode="NEVER",
        code_execution_config=False,
        max_consecutive_auto_reply=1,
    )
    return reviewer, proxy


def review_output(output: str, goal: str, reviewer, proxy) -> str:
    """Ask the reviewer to assess the coder's output."""
    msg = f"Goal: {goal}\n\nCoder output:\n{output}\n\nPlease review."
    proxy.initiate_chat(reviewer, message=msg, max_turns=1)
    last = reviewer.last_message()
    return last.get("content", "") if last else "(no review)"


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(goal: str, cwd: str = ".") -> dict[str, Any]:
    """
    Execute the full Planner → Coder → Reviewer pipeline.

    Returns a dict with keys: goal, plan, results, review.
    """
    llm_config = get_llm_config(temperature=0.0)

    print(f"\n[Pipeline] Goal: {goal}")

    # 1. Plan
    print("[Pipeline] Planning…")
    graph = plan_goal(goal, llm_config)
    nodes = list(graph._nodes.values())
    print(f"[Pipeline] Plan: {len(nodes)} step(s)")

    # 2. Execute in topological order
    coder, coder_proxy = build_coder(llm_config, cwd=cwd)
    results: dict[str, str] = {}

    for batch in graph.ready_batches():
        for node in batch:
            print(f"[Pipeline] Executing step {node.id}: {node.description[:60]}")
            node.status = TaskStatus.RUNNING
            try:
                out = execute_step(node, coder, coder_proxy)
                node.status = TaskStatus.COMPLETED
                node.result = out
                results[str(node.id)] = out
                print(f"[Pipeline] Step {node.id} COMPLETED")
            except Exception as exc:
                node.status = TaskStatus.FAILED
                node.error = str(exc)
                results[str(node.id)] = f"FAILED: {exc}"
                print(f"[Pipeline] Step {node.id} FAILED: {exc}")

    # 3. Review
    combined_output = "\n\n".join(f"Step {k}: {v}" for k, v in results.items())
    print("[Pipeline] Reviewing…")
    reviewer, reviewer_proxy = build_reviewer(llm_config)
    verdict = review_output(combined_output, goal, reviewer, reviewer_proxy)
    print(f"[Pipeline] Review verdict: {verdict[:80]}…")

    return {
        "goal": goal,
        "plan": [{"id": n.id, "description": n.description} for n in nodes],
        "results": results,
        "review": verdict,
    }


# ---------------------------------------------------------------------------
# Demo (no API key required)
# ---------------------------------------------------------------------------

def demo() -> None:
    """Demonstrates DependencyGraph scheduling + agent wiring without LLM calls."""
    print("=" * 60)
    print("ag2_multi_agent — pipeline wiring demo (no API key)")
    print("=" * 60)

    # 1. DependencyGraph scheduling
    print("\n[1] DependencyGraph scheduling:")
    graph = DependencyGraph()
    graph.add(TaskNode(id=1, description="Setup environment",    task_type="shell", depends_on=[]))
    graph.add(TaskNode(id=2, description="Install dependencies", task_type="shell", depends_on=[1]))
    graph.add(TaskNode(id=3, description="Run linter",           task_type="shell", depends_on=[1]))
    graph.add(TaskNode(id=4, description="Run tests",            task_type="shell", depends_on=[2, 3]))
    graph.add(TaskNode(id=5, description="Deploy",               task_type="shell", depends_on=[4]))

    order = []
    for batch in graph.ready_batches():
        ids = sorted(n.id for n in batch)
        order.append(ids)
        print(f"    Batch: {ids}")
        for n in batch:
            n.status = TaskStatus.COMPLETED
    assert order == [[1], [2, 3], [4], [5]]
    print("    Topological order correct ✓")

    # 2. Tool registry + loop wiring
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = ToolRegistry()
        register_all_builtin_tools(registry, allowed_cwd=tmpdir)
        loop = build_query_loop(registry)
        print(f"\n[2] Tool registry: {len(registry.list_names())} tools ✓")
        print(f"    Loop: {type(loop).__name__} ✓")

    # 3. Prompt composer
    from ag2_patterns.prompts import PromptComposer, PromptConfig
    composer = PromptComposer()
    prompt = composer.build(PromptConfig(agent_role="coder", cwd="/tmp"))
    assert len(prompt) > 100
    print(f"\n[3] PromptComposer (coder): {len(prompt)} chars ✓")
    print(f"    '{prompt[:80].strip()}…'")

    # 4. AG2 agents wiring check
    try:
        from autogen import AssistantAgent, UserProxyAgent  # type: ignore
        registry2 = ToolRegistry()
        register_all_builtin_tools(registry2)
        loop2 = build_query_loop(registry2)
        coder = AssistantAgent(
            "coder", llm_config=False, human_input_mode="NEVER",
            function_map=registry2.to_function_map(),
        )
        loop2.register_as_reply_func(coder)
        reviewer = AssistantAgent(
            "reviewer", llm_config=False, human_input_mode="NEVER",
        )
        print(f"\n[4] AG2 agents: coder (loop wired) + reviewer ✓")
    except ImportError:
        print("\n[4] autogen not installed — skipping AG2 agent check")

    print("\n" + "=" * 60)
    print("Pipeline wiring OK.")
    print("Run without --demo and with ANTHROPIC_API_KEY to execute the full pipeline.")
    print("=" * 60)


if __name__ == "__main__":
    if "--demo" in sys.argv or len(sys.argv) == 1:
        demo()
    else:
        goal = " ".join(a for a in sys.argv[1:] if not a.startswith("-"))
        if not goal:
            goal = "Write a Python function to reverse a string and add a pytest test for it."
        import json
        result = run_pipeline(goal)
        print("\n" + "=" * 60)
        print("Pipeline complete:")
        print(json.dumps(result, indent=2, default=str))
