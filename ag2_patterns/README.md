# AG2 Patterns — Claude Code → AutoGen Translation

Extracción de patrones de orquestación agéntica del código fuente de Claude Code (TypeScript)
traducidos a Python idiomático sobre el framework **AG2 (AutoGen)**, de forma agnóstica al modelo LLM.

## Estado de los módulos

| # | Módulo | Ficheros | Estado | Fuente TS |
|---|--------|----------|--------|-----------|
| 1 | **context/** | `token_manager.py`, `context_window.py` | ✅ done | `src/utils/tokens.ts`, `src/services/compact/` |
| 2 | **tools/** | `tool_registry.py`, `tool_executor.py`, `schemas.py` | ✅ done | `src/Tool.ts`, `src/tools/` |
| 3 | **retry/** | `retry_handler.py`, `output_validator.py` | ✅ done | `src/services/api/withRetry.ts`, `src/services/api/errors.ts` |
| 4 | **prompts/** | `prompt_composer.py`, `templates.py` | ✅ done | `src/utils/systemPrompt.ts`, `src/utils/queryContext.ts` |
| 5 | **execution/** | `permission_manager.py`, `sandbox.py` | ✅ done | `src/utils/permissions/`, `src/utils/permissions/denialTracking.ts` |
| 6 | **planning/** | `task_planner.py`, `dependency_graph.py` | ✅ done | `src/Task.ts`, `src/tasks/`, `src/QueryEngine.ts` |
| 7 | **memory/** | `state_manager.py`, `conversation_memory.py` | ✅ done | `src/memdir/`, `src/services/compact/`, `src/assistant/sessionHistory.ts` |
| 8 | **examples/** | `single_agent_coder.py`, `multi_agent_pipeline.py` | ✅ done | Integration of all modules |

## Estructura

```
ag2_patterns/
├── README.md                  # Este fichero
├── requirements.txt           # ag2, openai, pydantic, tenacity, tiktoken
├── config.py                  # Config agnóstica: OAI_CONFIG_LIST compatible con AG2
├── context/                   # Gestión de contexto y ventana de tokens
│   ├── __init__.py
│   ├── token_manager.py       # Conteo y estimación de tokens
│   └── context_window.py      # Ventana de contexto, compactación automática
├── tools/                     # Sistema de herramientas (tool-use)
│   ├── __init__.py
│   ├── schemas.py             # JSON schemas de tools + validación
│   ├── tool_registry.py       # Registro y lookup de tools
│   └── tool_executor.py       # Ejecución con permisos y error handling
├── prompts/                   # Composición dinámica de system prompts
│   ├── __init__.py
│   ├── templates.py           # Plantillas base + snippets
│   └── prompt_composer.py     # Ensamblado dinámico del system prompt
├── execution/                 # Control de ejecución, permisos, sandboxing
│   ├── __init__.py
│   ├── permission_manager.py  # Modos de permiso + allow/deny rules
│   └── sandbox.py             # Validación y sandboxing de comandos
├── retry/                     # Reintentos, fallbacks, error recovery
│   ├── __init__.py
│   ├── retry_handler.py       # withRetry pattern + backoff exponencial
│   └── output_validator.py    # Validación de output del modelo
├── planning/                  # Planificación y descomposición de tareas
│   ├── __init__.py
│   ├── task_planner.py        # Descomposición de tareas complejas con AG2
│   └── dependency_graph.py    # Grafo de dependencias entre pasos
├── memory/                    # Gestión de memoria y estado entre turnos
│   ├── __init__.py
│   ├── state_manager.py       # Estado de sesión persistente
│   └── conversation_memory.py # Memoria de conversación + compactación
└── examples/                  # Ejemplos funcionales integrando varios patrones
    ├── single_agent_coder.py  # Agente coder completo
    └── multi_agent_pipeline.py # Pipeline planner → coder → reviewer
```

## Uso rápido

```python
# 1. Instalar dependencias
# pip install -r requirements.txt

# 2. Configurar modelo (edita config.py o usa OAI_CONFIG_LIST)
export ANTHROPIC_API_KEY=sk-ant-...
# o
export OPENAI_API_KEY=sk-...

# 3. Ejecutar un ejemplo
python examples/single_agent_coder.py
python examples/multi_agent_pipeline.py
```

## Principios de diseño

- **Agnóstico al modelo**: usa `OAI_CONFIG_LIST`. Enchufable con cualquier LLM.
- **Código ejecutable**: cada módulo es importable y tiene `if __name__ == "__main__"`.
- **Type hints** en todo el código.
- **Sin UI/terminal**: solo lógica de orquestación.
- **Patrones fieles** al original TS: misma semántica, Python idiomático.
