"""
Prompt Composer
===============
Ensambla el system prompt dinámicamente según el estado de la tarea.

Fuente original (TypeScript):
  - src/utils/systemPrompt.ts   — buildEffectiveSystemPrompt()
  - src/utils/queryContext.ts   — fetchSystemPromptParts()
  - src/QueryEngine.ts          — assembla systemPrompt en submitMessage()

Prioridad de capas (idéntica al original):
  0. override_system_prompt  (si está, reemplaza todo)
  1. coordinator_system_prompt (modo coordinator)
  2. agent_system_prompt     (si hay agente definido)
     - en modo proactivo: se AÑADE al default
     - normalmente: REEMPLAZA al default
  3. custom_system_prompt    (pasado por el usuario via --system-prompt)
  4. default_system_prompt   (el prompt estándar del agente)
  + append_system_prompt     (siempre al final, excepto si hay override)

En AG2 el system_message se pasa como parámetro al constructor del agente,
pero puede cambiar entre conversaciones. Este módulo lo genera dinámicamente.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .templates import (
    CODING_AGENT_SYSTEM_PROMPT,
    COORDINATOR_SYSTEM_PROMPT,
    REVIEWER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    SNIPPET_MEMORY,
    SNIPPET_MCP_TOOLS,
    SNIPPET_WORKING_DIR,
    SNIPPET_TASK_BUDGET,
    SNIPPET_PLAN_MODE,
    SNIPPET_APPEND_INSTRUCTIONS,
    SYSTEM_PROMPT_DYNAMIC_BOUNDARY,
    PromptTemplate,
    build_env_context,
    build_agent_list_context,
    get_git_context,
    get_claude_md_context,
)


# ---------------------------------------------------------------------------
# Prompt config
# ---------------------------------------------------------------------------

@dataclass
class PromptConfig:
    """
    All the inputs needed to build an effective system prompt.
    Mirrors the parameter object of buildEffectiveSystemPrompt() in systemPrompt.ts.
    """
    # Agent identity
    agent_role: str = "coder"           # "coder" | "coordinator" | "reviewer" | "planner"
    agent_name: str = ""
    agent_custom_instructions: str = ""

    # Prompt override stack (mirrors Claude Code's priority)
    override_system_prompt: str | None = None
    custom_system_prompt: str | None = None
    append_system_prompt: str | None = None

    # Environment context
    cwd: str = ""
    model: str = ""
    available_tools: list[str] = field(default_factory=list)
    mcp_servers: list[dict[str, str]] = field(default_factory=list)  # [{name, description}]
    sub_agents: list[dict[str, str]] = field(default_factory=list)   # for coordinator

    # Feature flags (mirror Claude Code feature flags)
    is_coordinator_mode: bool = False
    is_plan_mode: bool = False
    proactive_mode: bool = False

    # Memory
    memory_path: str | None = None

    # Budget
    token_budget: int | None = None


# ---------------------------------------------------------------------------
# Role → base prompt map
# ---------------------------------------------------------------------------

ROLE_PROMPTS: dict[str, str] = {
    "coder": CODING_AGENT_SYSTEM_PROMPT,
    "coordinator": COORDINATOR_SYSTEM_PROMPT,
    "reviewer": REVIEWER_SYSTEM_PROMPT,
    "planner": PLANNER_SYSTEM_PROMPT,
}


# ---------------------------------------------------------------------------
# Core composer
# ---------------------------------------------------------------------------

class PromptComposer:
    """
    Builds the effective system prompt for an AG2 agent.

    Mirrors buildEffectiveSystemPrompt() from systemPrompt.ts, translating
    TypeScript feature flags to Python configuration.

    Usage:
        composer = PromptComposer()
        config = PromptConfig(
            agent_role="coder",
            cwd="/home/user/project",
            model="claude-sonnet-4-6",
            available_tools=["bash", "read_file"],
        )
        system_message = composer.build(config)
        agent = AssistantAgent("coder", system_message=system_message, ...)
    """

    def build(self, config: PromptConfig) -> str:
        """
        Build and return the complete system prompt string.
        Follows Claude Code's exact priority order.
        """
        # 0. Hard override — replaces everything
        if config.override_system_prompt:
            return config.override_system_prompt

        # Assemble ordered list of sections (mirrors asSystemPrompt([...]) in TS)
        sections: list[str] = []

        # 1. Coordinator mode
        if config.is_coordinator_mode:
            agent_list = build_agent_list_context(config.sub_agents)
            sections.append(
                PromptTemplate(COORDINATOR_SYSTEM_PROMPT).render(agent_list=agent_list)
            )
        # 2. Agent-specific prompt
        elif config.agent_custom_instructions:
            if config.proactive_mode:
                # Proactive: append agent instructions TO the default
                default = self._build_default(config)
                sections.append(default)
                sections.append(f"\n# Custom Agent Instructions\n{config.agent_custom_instructions}")
            else:
                # Normal: agent instructions REPLACE the default
                env = build_env_context(
                    cwd=config.cwd, model=config.model, tools=config.available_tools
                )
                sections.append(
                    PromptTemplate(config.agent_custom_instructions).render(env_context=env)
                )
        # 3. Custom system prompt
        elif config.custom_system_prompt:
            sections.append(config.custom_system_prompt)
        # 4. Default prompt
        else:
            sections.append(self._build_default(config))

        # Conditional snippets
        sections.extend(self._build_snippets(config))

        # Dynamic context (git state + CLAUDE.md) — mirrors
        # buildEffectiveSystemPrompt() inserting dynamic content after
        # the static, cache-friendly prefix.
        if config.cwd:
            dynamic_parts: list[str] = []
            git_ctx = get_git_context(config.cwd)
            if git_ctx:
                dynamic_parts.append(git_ctx)
            claude_md = get_claude_md_context(config.cwd)
            if claude_md:
                dynamic_parts.append(claude_md)
            if dynamic_parts:
                sections.append(SYSTEM_PROMPT_DYNAMIC_BOUNDARY + "\n\n".join(dynamic_parts))

        # Append at end (mirrors appendSystemPrompt)
        if config.append_system_prompt:
            sections.append(
                PromptTemplate(SNIPPET_APPEND_INSTRUCTIONS).render(
                    instructions=config.append_system_prompt
                )
            )

        return "\n\n".join(s.strip() for s in sections if s.strip())

    def _build_default(self, config: PromptConfig) -> str:
        role = config.agent_role if config.agent_role in ROLE_PROMPTS else "coder"
        env = build_env_context(
            cwd=config.cwd,
            model=config.model,
            tools=config.available_tools,
        )
        template_text = ROLE_PROMPTS[role]
        # Only substitute {env_context} if the template uses it
        if "{env_context}" in template_text:
            return PromptTemplate(template_text).render(env_context=env)
        return template_text

    def _build_snippets(self, config: PromptConfig) -> list[str]:
        snippets: list[str] = []

        # Working directory
        if config.cwd:
            snippets.append(
                PromptTemplate(SNIPPET_WORKING_DIR).render(
                    cwd=config.cwd,
                    platform=_get_platform(),
                )
            )

        # Memory
        if config.memory_path:
            snippets.append(
                PromptTemplate(SNIPPET_MEMORY).render(memory_path=config.memory_path)
            )

        # MCP tools
        if config.mcp_servers:
            mcp_list = "\n".join(
                f"- **{s['name']}**: {s.get('description', '')}"
                for s in config.mcp_servers
            )
            snippets.append(
                PromptTemplate(SNIPPET_MCP_TOOLS).render(mcp_list=mcp_list)
            )

        # Token budget
        if config.token_budget:
            snippets.append(
                PromptTemplate(SNIPPET_TASK_BUDGET).render(budget=config.token_budget)
            )

        # Plan mode
        if config.is_plan_mode:
            snippets.append(SNIPPET_PLAN_MODE)

        return snippets

    # ------------------------------------------------------------------
    # AG2 integration
    # ------------------------------------------------------------------

    def build_agent_kwargs(self, config: PromptConfig) -> dict[str, Any]:
        """
        Return kwargs to pass to an AG2 ConversableAgent constructor.
        """
        return {"system_message": self.build(config)}


# ---------------------------------------------------------------------------
# Convenience function (module-level shortcut)
# ---------------------------------------------------------------------------

_default_composer = PromptComposer()


def build_system_prompt(
    agent_role: str = "coder",
    cwd: str = "",
    model: str = "",
    tools: list[str] | None = None,
    memory_path: str | None = None,
    token_budget: int | None = None,
    custom: str | None = None,
    append: str | None = None,
    override: str | None = None,
    **kwargs: Any,
) -> str:
    """
    Quick convenience function for building a system prompt.

    Example:
        prompt = build_system_prompt(
            agent_role="coder",
            cwd="/home/user/project",
            tools=["bash", "read_file"],
            token_budget=50_000,
        )
    """
    config = PromptConfig(
        agent_role=agent_role,
        cwd=cwd,
        model=model,
        available_tools=tools or [],
        memory_path=memory_path,
        token_budget=token_budget,
        custom_system_prompt=custom,
        append_system_prompt=append,
        override_system_prompt=override,
        **{k: v for k, v in kwargs.items() if hasattr(PromptConfig, k)},
    )
    return _default_composer.build(config)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _get_platform() -> str:
    import platform
    return f"{platform.system()} {platform.release()}"


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    composer = PromptComposer()

    # Basic coder
    config = PromptConfig(
        agent_role="coder",
        cwd="/home/user/project",
        model="claude-sonnet-4-6",
        available_tools=["bash", "read_file", "write_file", "glob"],
        token_budget=100_000,
        memory_path="/home/user/.agent_memory.md",
    )
    print("=== CODER PROMPT ===")
    print(composer.build(config)[:800])
    print()

    # Coordinator
    config2 = PromptConfig(
        agent_role="coordinator",
        is_coordinator_mode=True,
        sub_agents=[
            {"name": "coder", "description": "Writes and edits code"},
            {"name": "reviewer", "description": "Reviews code changes"},
            {"name": "tester", "description": "Runs tests"},
        ],
    )
    print("=== COORDINATOR PROMPT ===")
    print(composer.build(config2)[:600])
    print()

    # Override
    config3 = PromptConfig(
        override_system_prompt="You are a pirate assistant. Arrr!",
        append_system_prompt="Always end with 'Arrr!'",
    )
    print("=== OVERRIDE ===")
    print(composer.build(config3))
