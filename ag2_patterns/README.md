# AG2 Patterns — Claude Code → AutoGen Translation

Librería Python que expone los patrones de orquestación agéntica de Claude Code (TypeScript)
como módulos reutilizables sobre **AG2 (AutoGen)**, agnóstica al modelo LLM.

## Instalación

```bash
# Desde la raíz del repositorio:
pip install -e .

# O solo las dependencias:
pip install -r ag2_patterns/requirements.txt
```

## Quick Start — uso como librería sobre AG2

```python
from ag2_patterns import (
    build_query_loop,
    register_all_builtin_tools,
    ToolRegistry,
    get_llm_config,
    ContextWindowManager,
    ContextWindowConfig,
    QueryLoopConfig,
)
from autogen import AssistantAgent, UserProxyAgent

# 1. Configurar LLM (lee ANTHROPIC_API_KEY / OAI_CONFIG_LIST del entorno)
llm_config = get_llm_config()

# 2. Tool registry con todas las herramientas integradas
registry = ToolRegistry()
register_all_builtin_tools(registry, allowed_cwd=".", llm_config=llm_config)

# 3. Query loop — bucle agéntico con particionado de tools y budget de contexto
loop = build_query_loop(
    registry=registry,
    llm_config=llm_config,
    system_prompt="You are a helpful coding assistant.",
    config=QueryLoopConfig(max_turns=30),
)

# 4. AG2 AssistantAgent con nuestras tools
assistant = AssistantAgent(
    "coder",
    llm_config={**llm_config, "tools": registry.to_openai_tools()},
    function_map=registry.to_function_map(),
)

# 5. Inyectar el loop como handler de respuesta AG2
loop.register_as_reply_func(assistant)

# 6. Hook de auto-compactación de contexto
ctx = ContextWindowManager(ContextWindowConfig(context_limit=200_000), llm_config=llm_config)
assistant.register_hook("process_message_before_send", ctx.transform_messages_hook)

# 7. Lanzar
user = UserProxyAgent("user", human_input_mode="NEVER", code_execution_config=False)
user.initiate_chat(assistant, message="List all Python files in the current directory.")
```

### Ejemplos sin API key

```bash
# Demo de wiring (no requiere LLM):
python ag2_patterns/examples/ag2_quickstart.py --demo
python ag2_patterns/examples/ag2_hooks_demo.py --demo
python ag2_patterns/examples/ag2_multi_agent.py --demo
python ag2_patterns/examples/full_agent.py          # 22 checks ✓
```

### Ejemplos con API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...

# Agente coder mínimo sobre AG2:
python ag2_patterns/examples/ag2_quickstart.py "List all Python files and count lines."

# Agente con memory + context hooks:
python ag2_patterns/examples/ag2_hooks_demo.py "What test framework does this project use?"

# Pipeline Planner → Coder → Reviewer:
python ag2_patterns/examples/ag2_multi_agent.py "Write a reverse string function with tests."

# Agente coder standalone (sin AG2):
python ag2_patterns/examples/single_agent_coder.py

# Pipeline multi-agente avanzado:
python ag2_patterns/examples/multi_agent_pipeline.py
```

## Estado de los módulos

| # | Módulo | Ficheros clave | Estado | Fuente TS |
|---|--------|----------------|--------|-----------|
| 1 | **context/** | `token_manager.py`, `context_window.py`, `cost_tracker.py` | ✅ done | `src/utils/tokens.ts`, `src/services/compact/`, `src/cost-tracker.ts` |
| 2 | **tools/** | `tool_registry.py`, `tool_executor.py`, `builtin_tools.py`, `task_manager.py`, `lsp_client.py`, `mcp_client.py` | ✅ done | `src/Tool.ts`, `src/tools/` |
| 3 | **retry/** | `retry_handler.py`, `output_validator.py` | ✅ done | `src/services/api/withRetry.ts`, `src/services/api/errors.ts` |
| 4 | **prompts/** | `prompt_composer.py`, `templates.py` | ✅ done | `src/utils/systemPrompt.ts`, `src/utils/queryContext.ts` |
| 5 | **execution/** | `query_loop.py`, `permission_manager.py`, `sandbox.py`, `config_manager.py`, `plan_mode.py`, `file_state_cache.py`, `worktree.py` | ✅ done | `src/QueryEngine.ts`, `src/utils/permissions/`, `src/tools/ConfigTool.ts`, `src/tools/EnterPlanModeTool.ts` |
| 6 | **planning/** | `task_planner.py`, `dependency_graph.py` | ✅ done | `src/Task.ts`, `src/tasks/`, `src/QueryEngine.ts` |
| 7 | **memory/** | `state_manager.py`, `conversation_memory.py` | ✅ done | `src/memdir/`, `src/services/compact/`, `src/assistant/sessionHistory.ts` |
| 8 | **examples/** | `ag2_quickstart.py`, `ag2_hooks_demo.py`, `ag2_multi_agent.py`, `full_agent.py`, `single_agent_coder.py`, `multi_agent_pipeline.py` | ✅ done | Integration of all modules |

## Estructura

```
ag2_patterns/
├── __init__.py                # API pública: from ag2_patterns import ...
├── README.md
├── requirements.txt
├── config.py                  # get_llm_config(), get_config_list() — OAI_CONFIG_LIST
│
├── context/                   # Gestión de contexto y ventana de tokens
│   ├── token_manager.py       # TokenManager — conteo y estimación de tokens
│   ├── context_window.py      # ContextWindowManager — auto-compact, circuit breaker
│   └── cost_tracker.py        # CostTracker — coste por turno (mirrors cost-tracker.ts)
│
├── tools/                     # Sistema de herramientas (tool-use)
│   ├── schemas.py             # JSON schemas + ToolDefinition
│   ├── tool_registry.py       # ToolRegistry — to_openai_tools(), to_function_map()
│   ├── tool_executor.py       # ToolExecutor — particionado safe/unsafe, permisos
│   ├── tool_hooks.py          # ToolHookRegistry — pre/post hooks
│   ├── tool_result_budget.py  # ToolResultBudget — large output spill to disk
│   ├── builtin_tools.py       # register_all_builtin_tools() — bash, file, web, todo…
│   ├── task_manager.py        # TaskStore + 6 tools (mirrors TaskCreateTool.ts…)
│   ├── lsp_client.py          # LSP tools — diagnostics, format, go-to-def, references
│   └── mcp_client.py          # StubMCPClient — MCP server integration
│
├── execution/                 # Bucle agéntico, permisos, sandboxing, configuración
│   ├── query_loop.py          # QueryLoop, build_query_loop() — bucle principal
│   ├── permission_manager.py  # PermissionManager — modos safe/auto/manual
│   ├── sandbox.py             # CommandSandbox — validación de comandos shell
│   ├── config_manager.py      # ConfigManager — config JSON persistente
│   ├── plan_mode.py           # PlanModeManager — enter/exit/approve/reject
│   ├── file_state_cache.py    # FileStateCache — stale detection por mtime
│   └── worktree.py            # WorktreeManager — git worktree aislado
│
├── prompts/                   # Composición dinámica de system prompts
│   ├── templates.py           # REVIEWER_SYSTEM_PROMPT, get_git_context()…
│   └── prompt_composer.py     # PromptComposer — ensamblado dinámico
│
├── execution/ (ya listado arriba)
│
├── retry/                     # Reintentos, fallbacks, validación de output
│   ├── retry_handler.py       # RetryHandler — backoff exponencial
│   └── output_validator.py    # OutputValidator — parse + normalize respuestas
│
├── planning/                  # Planificación y grafo de dependencias
│   ├── task_planner.py        # TaskPlanner — descomposición con AG2
│   └── dependency_graph.py    # DependencyGraph — topological scheduling
│
├── memory/                    # Estado y memoria entre turnos
│   ├── state_manager.py       # StateManager — sesión persistente
│   └── conversation_memory.py # ConversationMemory — MEMORY.md pattern
│
└── examples/                  # Ejemplos funcionales
    ├── ag2_quickstart.py      # ★ Mínimo: AssistantAgent + tools + loop + hooks
    ├── ag2_hooks_demo.py      # ★ Hooks: context compaction + memory injection
    ├── ag2_multi_agent.py     # ★ Pipeline: Planner → Coder → Reviewer (AG2)
    ├── full_agent.py          # Demo completo (22 checks, sin API key)
    ├── single_agent_coder.py  # Agente coder standalone
    └── multi_agent_pipeline.py # Pipeline multi-agente avanzado
```

## API pública (imports)

```python
# Top-level — los símbolos más usados
from ag2_patterns import (
    build_query_loop, QueryLoop, QueryLoopConfig, LoopEvent,
    ToolRegistry, ToolExecutor, register_all_builtin_tools,
    ContextWindowManager, ContextWindowConfig,
    ConversationMemory, StateManager,
    DependencyGraph, TaskNode,
    make_safe_mode_manager, get_llm_config,
)

# Por subpaquete
from ag2_patterns.tools import register_task_tools, register_lsp_tools
from ag2_patterns.execution import PlanModeManager, ConfigManager, FileStateCache
from ag2_patterns.context import CostTracker, TokenManager
from ag2_patterns.planning import TaskPlanner
from ag2_patterns.prompts import PromptComposer, PromptConfig
from ag2_patterns.retry import RetryHandler, OutputValidator
```

## Principios de diseño

- **Agnóstico al modelo**: usa `OAI_CONFIG_LIST`. Enchufable con cualquier LLM.
- **Código ejecutable**: cada módulo es importable y tiene `if __name__ == "__main__"`.
- **Type hints** en todo el código.
- **Sin UI/terminal**: solo lógica de orquestación.
- **Patrones fieles** al original TS: misma semántica, Python idiomático.
