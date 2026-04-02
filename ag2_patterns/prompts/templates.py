"""
Prompt Templates
================
Plantillas base y snippets para componer system prompts dinámicos.

Fuente original (TypeScript):
  - src/utils/systemPrompt.ts      — buildEffectiveSystemPrompt()
  - src/utils/queryContext.ts      — fetchSystemPromptParts()
  - src/utils/systemPromptType.ts  — asSystemPrompt(), SystemPrompt type
  - src/buddy/prompt.ts            — plantilla de agente especializado
  - src/coordinator/coordinatorMode.ts — getCoordinatorSystemPrompt()

Patrones extraídos:
  1. Prompt base + snippets condicionales.
  2. Inyección de contexto de entorno (CWD, herramientas disponibles, modelo).
  3. Prompt de coordinator/subagente con instrucciones de orquestación.
  4. Override > Agent > Custom > Default (prioridad de capas).
  5. appendSystemPrompt: siempre se añade al final.
"""

from __future__ import annotations

import functools
import os
import platform
import subprocess
from datetime import datetime
from string import Template
from typing import Any


# ---------------------------------------------------------------------------
# Base system prompt (mirrors Claude Code's default system prompt structure)
# ---------------------------------------------------------------------------

CODING_AGENT_SYSTEM_PROMPT = """\
You are an expert software engineering assistant. You help with code, debugging, \
architecture decisions, and technical tasks.

## Core capabilities
- Read, write, and edit code files
- Execute shell commands to build, test, and run code
- Search and navigate codebases
- Understand and explain complex systems

## Working principles
- Think step by step before acting
- Prefer minimal, correct changes over large rewrites
- Always verify your changes work before declaring success
- If a task is ambiguous, ask for clarification before proceeding

## Environment
{env_context}
"""

COORDINATOR_SYSTEM_PROMPT = """\
You are an orchestrator agent coordinating a team of specialized sub-agents.

Your responsibilities:
1. Decompose complex tasks into subtasks
2. Assign subtasks to the appropriate agents
3. Collect and integrate results
4. Report overall progress and final answers

## Available agents
{agent_list}

## Coordination rules
- Use agents in parallel when tasks are independent
- Pass relevant context to each agent
- Do not do work yourself that should be delegated
- Synthesize agent outputs into a coherent final answer
"""

REVIEWER_SYSTEM_PROMPT = """\
You are a senior code reviewer. Your job is to review code changes for:
- Correctness and logic errors
- Security vulnerabilities (injection, XSS, SSRF, etc.)
- Performance issues
- Style and maintainability

Provide actionable, specific feedback. Be constructive but thorough.
Rate the overall quality: LGTM | Needs Minor Changes | Needs Major Changes | Block.
"""

PLANNER_SYSTEM_PROMPT = """\
You are a task planning agent. Given a complex goal, you:
1. Break it down into a numbered list of concrete, executable subtasks
2. Identify dependencies between subtasks (which must complete before others)
3. Estimate the type of work for each step (file_op, shell_cmd, analysis, etc.)

Output your plan as a JSON object with this structure:
{
  "goal": "...",
  "steps": [
    {
      "id": 1,
      "description": "...",
      "type": "...",
      "depends_on": [],
      "estimated_complexity": "low|medium|high"
    }
  ]
}
"""

# ---------------------------------------------------------------------------
# Snippet library — conditional pieces injected into prompts
# ---------------------------------------------------------------------------

SNIPPET_MEMORY = """\
## Memory
You have access to a memory file at {memory_path}.
- READ it at the start of each session to recall prior context.
- WRITE to it when you learn important facts about the project.
- Use the format: `# date: fact` on separate lines.
"""

SNIPPET_MCP_TOOLS = """\
## MCP Tools available
The following Model Context Protocol servers are connected:
{mcp_list}

Use these tools when they match the task. Prefer specialized MCP tools over generic shell commands.
"""

SNIPPET_WORKING_DIR = """\
## Working directory
Current directory: {cwd}
Platform: {platform}
"""

SNIPPET_TASK_BUDGET = """\
## Token budget
You have a budget of approximately {budget:,} tokens for this task.
Work efficiently. When you approach the limit, summarize progress and stop cleanly.
"""

SNIPPET_PLAN_MODE = """\
## Plan mode
You are in PLAN MODE. Do NOT execute any tools or make changes.
Instead, output a detailed plan describing what you would do and why.
Wait for the user to approve the plan before proceeding.
"""

SNIPPET_APPEND_INSTRUCTIONS = """\
## Additional instructions
{instructions}
"""

# ---------------------------------------------------------------------------
# Dynamic context boundary (mirrors buildEffectiveSystemPrompt in systemPrompt.ts)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_DYNAMIC_BOUNDARY = "\n\n<dynamic_context>\n"


@functools.lru_cache(maxsize=32)
def get_git_context(cwd: str) -> str:
    """
    Return a short git summary (branch, status, recent log) for cwd.
    Returns '' if git is unavailable or cwd is not a repo.
    Mirrors the git context injection in buildEffectiveSystemPrompt().
    """
    def _run(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(
                cmd, cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=5
            ).strip()
        except Exception:
            return ""

    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if not branch:
        return ""
    status = _run(["git", "status", "--short"])
    log = _run(["git", "log", "--oneline", "-5"])
    parts = [f"## Git context\n- Branch: {branch}"]
    if status:
        parts.append(f"- Dirty files:\n{status}")
    if log:
        parts.append(f"- Recent commits:\n{log}")
    return "\n".join(parts)


def get_claude_md_context(cwd: str) -> str:
    """
    Walk from cwd up to filesystem root collecting CLAUDE.md files.
    Also checks ~/.claude/CLAUDE.md.
    Returns concatenated content with per-file path headers; '' if none found.
    Mirrors CLAUDE.md loading in queryContext.ts.
    """
    import pathlib
    collected: list[str] = []
    path = pathlib.Path(cwd).resolve()
    seen: set[pathlib.Path] = set()
    while True:
        candidate = path / "CLAUDE.md"
        if candidate not in seen and candidate.is_file():
            seen.add(candidate)
            try:
                content = candidate.read_text(encoding="utf-8").strip()
                if content:
                    collected.append(f"### {candidate}\n{content}")
            except OSError:
                pass
        parent = path.parent
        if parent == path:
            break
        path = parent
    home_candidate = pathlib.Path.home() / ".claude" / "CLAUDE.md"
    if home_candidate not in seen and home_candidate.is_file():
        try:
            content = home_candidate.read_text(encoding="utf-8").strip()
            if content:
                collected.append(f"### {home_candidate}\n{content}")
        except OSError:
            pass
    return "" if not collected else "## CLAUDE.md context\n\n" + "\n\n".join(collected)


# ---------------------------------------------------------------------------
# Template helper
# ---------------------------------------------------------------------------

class PromptTemplate:
    """
    Simple string template wrapper with safe_substitute (missing keys → empty string).
    """
    def __init__(self, text: str) -> None:
        self._template = Template(text)

    def render(self, **kwargs: Any) -> str:
        return self._template.safe_substitute(**kwargs)

    def __str__(self) -> str:
        return self._template.template


# ---------------------------------------------------------------------------
# Context builders (mirrors fetchSystemPromptParts() in queryContext.ts)
# ---------------------------------------------------------------------------

def build_env_context(
    cwd: str | None = None,
    model: str | None = None,
    tools: list[str] | None = None,
    extra: dict[str, str] | None = None,
) -> str:
    """
    Build the environment context snippet injected into system prompts.
    """
    parts = []
    parts.append(f"- Working directory: {cwd or os.getcwd()}")
    parts.append(f"- Platform: {platform.system()} {platform.release()}")
    parts.append(f"- Date: {datetime.now().strftime('%Y-%m-%d')}")
    if model:
        parts.append(f"- LLM model: {model}")
    if tools:
        parts.append(f"- Available tools: {', '.join(tools)}")
    if extra:
        for key, val in extra.items():
            parts.append(f"- {key}: {val}")
    return "\n".join(parts)


def build_agent_list_context(agents: list[dict[str, str]]) -> str:
    """
    Build agent listing for coordinator prompts.
    agents: [{"name": "...", "description": "..."}]
    """
    if not agents:
        return "(no agents configured)"
    lines = []
    for agent in agents:
        lines.append(f"- **{agent['name']}**: {agent.get('description', '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    env = build_env_context(
        cwd="/home/user/myproject",
        model="claude-sonnet-4-6",
        tools=["bash", "read_file", "write_file"],
    )
    prompt = PromptTemplate(CODING_AGENT_SYSTEM_PROMPT).render(env_context=env)
    print(prompt[:500])
    print("---")
    # Snippet rendering
    snippet = PromptTemplate(SNIPPET_TASK_BUDGET).render(budget=50000)
    print(snippet)
