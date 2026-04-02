"""
Query Loop
==========
El bucle agentico principal: orquesta llamadas al LLM, ejecución de tools,
compactación de contexto y tracking de estado.

Fuente original (TypeScript):
  - src/QueryEngine.ts        — clase QueryEngine, runQuery() async generator
  - src/query.ts              — submitMessage(), fetchModel(), tool extraction
  - src/services/tools/toolOrchestration.ts — runTools(), partitionToolCalls()
  - src/utils/context.ts      — token limits, compaction triggers

Patrones clave:
  1. Async generator: el loop yield-ea mensajes/resultados incrementalmente.
  2. partitionToolCalls: herramientas safe se ejecutan en paralelo, el resto en serie.
  3. autoCompact: antes de cada llamada al LLM, verifica si el contexto está lleno.
  4. ChainTracking: depth máxima = 5 para prevenir loops recursivos.
  5. Permission gate: cada tool pasa por can_use_tool() antes de ejecutarse.
  6. Hook pipeline: pre-tool + post-tool hooks alrededor de cada ejecución.
  7. Result budget: outputs > max_chars van a disco.

AG2 integration:
  - QueryLoop.run() puede usarse standalone (sin AG2) como bucle agentico puro.
  - También se puede registrar como GenerateReply hook en un ConversableAgent.
  - register_as_reply_func() inyecta el loop en un AssistantAgent de AG2.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Generator, Iterator

from ..context.context_window import ContextWindowManager, ContextWindowConfig
from ..tools.tool_executor import ToolExecutor, ToolCallResult, _parse_tool_call, _partition_tool_calls
from ..tools.tool_registry import ToolRegistry
from ..tools.tool_hooks import ToolHookRegistry
from ..tools.tool_result_budget import ToolResultBudget
from ..execution.permission_manager import PermissionManager
from ..planning.task_planner import ChainTracking


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class QueryLoopConfig:
    """
    Configuration for the query loop.
    Mirrors the parameters assembled in QueryEngine.ts.
    """
    # Context window
    context_limit: int = 200_000
    compact_threshold_pct: float = 80.0

    # Execution limits
    max_turns: int = 50          # max back-and-forth turns (mirrors maxTurns)
    max_tool_calls_per_turn: int = 20   # safety limit per turn
    max_chain_depth: int = 5     # mirrors QueryChainTracking.maxDepth

    # Token budget (passed to LLM)
    token_budget: int | None = None

    # Model parameters
    max_tokens: int = 8192
    temperature: float | None = None

    # Extended thinking (mirrors Claude Code's thinking config)
    extended_thinking: bool = False
    thinking_budget_tokens: int = 10_000

    # Plan mode (no tool execution, agent only describes actions)
    plan_mode: bool = False

    # Permission mode
    require_confirmation: bool = False  # if True: ask user before dangerous tools

    # Debug
    verbose: bool = False


# ---------------------------------------------------------------------------
# Message types (mirrors src/types/message.ts)
# ---------------------------------------------------------------------------

class MessageRole(str, Enum):
    USER      = "user"
    ASSISTANT = "assistant"
    SYSTEM    = "system"
    TOOL      = "tool"


@dataclass
class LoopEvent:
    """
    Events emitted by QueryLoop.run_iter().
    Mirrors the async generator outputs from QueryEngine.runQuery().
    """
    event_type: str  # "assistant_message" | "tool_call" | "tool_result" | "compact" | "error" | "done"
    content: str = ""
    tool_name: str = ""
    tool_input: dict[str, Any] = field(default_factory=dict)
    tool_result: ToolCallResult | None = None
    turn: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# LLM adapter (model-agnostic)
# ---------------------------------------------------------------------------

class LLMAdapter:
    """
    Thin wrapper around any OpenAI-compatible API.
    Supports AG2's config_list format (works with Claude, GPT, Ollama, etc.)
    """

    def __init__(self, llm_config: dict[str, Any]) -> None:
        self.llm_config = llm_config
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client:
            return self._client
        try:
            from openai import OpenAI  # type: ignore
        except ImportError:
            raise ImportError("pip install openai")

        config_list = self.llm_config.get("config_list", [])
        if not config_list:
            raise ValueError("llm_config must have a non-empty config_list")

        cfg = config_list[0]
        base_url = cfg.get("base_url") or cfg.get("api_base")
        api_key  = cfg.get("api_key", "EMPTY")

        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url

        self._client = OpenAI(**kwargs)
        return self._client

    @property
    def model(self) -> str:
        config_list = self.llm_config.get("config_list", [])
        if config_list:
            return config_list[0].get("model", "gpt-4o-mini")
        return "gpt-4o-mini"

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 8192,
        temperature: float | None = None,
        extended_thinking: bool = False,
        thinking_budget_tokens: int = 10_000,
    ) -> dict[str, Any]:
        """
        Single (non-streaming) call to the LLM.
        Returns the raw API response as a dict.

        extended_thinking: inject Claude's thinking config (claude-* models only).
        Mirrors the extended thinking support in Claude Code's utils/thinking.ts.
        """
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if temperature is not None:
            kwargs["temperature"] = temperature

        # Extended thinking (Anthropic Claude only, ignored by OpenAI)
        if extended_thinking and self.model.startswith("claude-"):
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_budget_tokens,
            }

        response = client.chat.completions.create(**kwargs)
        return response.model_dump() if hasattr(response, "model_dump") else dict(response)

    def call_with_thinking(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        budget_tokens: int = 10_000,
    ) -> dict[str, Any]:
        """
        Convenience wrapper to call with extended thinking enabled.
        Mirrors utils/thinking.ts thinkingConfig injection.
        """
        return self.call(
            messages=messages,
            tools=tools,
            extended_thinking=True,
            thinking_budget_tokens=budget_tokens,
        )

    def extract_tool_calls(
        self,
        response: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Extract tool calls from a model response.
        Handles both OpenAI-format and Anthropic-format (via AG2 normalization).
        """
        calls = []
        choices = response.get("choices", [])
        if not choices:
            return calls
        msg = choices[0].get("message", {})
        for tc in msg.get("tool_calls", []):
            calls.append({
                "id":   tc.get("id", ""),
                "name": tc.get("function", {}).get("name", ""),
                "input": tc.get("function", {}).get("arguments", "{}"),
            })
        # Anthropic content-block format (passed through AG2)
        content = msg.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    calls.append({
                        "id":   block.get("id", ""),
                        "name": block.get("name", ""),
                        "input": block.get("input", {}),
                    })
        return calls

    def extract_text(self, response: dict[str, Any]) -> str:
        choices = response.get("choices", [])
        if not choices:
            return ""
        msg = choices[0].get("message", {})
        content = msg.get("content", "") or ""
        if isinstance(content, list):
            parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            return " ".join(parts)
        return str(content)

    def is_tool_call_response(self, response: dict[str, Any]) -> bool:
        return bool(self.extract_tool_calls(response))


# ---------------------------------------------------------------------------
# QueryLoop
# ---------------------------------------------------------------------------

class QueryLoop:
    """
    The core agentic loop.

    Mirrors QueryEngine.runQuery() from QueryEngine.ts:
      while not done:
        1. maybe_compact(messages)         — autoCompact if context > threshold
        2. llm.call(messages, tools)       — call model
        3. if tool_calls: execute_partitioned(tool_calls)
           else: return final message
        4. append assistant message + tool results to messages
        5. check chain depth / max_turns

    Usage (without LLM — for testing):
        loop = QueryLoop(executor=executor, config=config)
        for event in loop.run_iter_nollm(messages):
            print(event)

    Usage (with LLM):
        loop = QueryLoop(executor=executor, llm_config=llm_config)
        for event in loop.run_iter(messages):
            print(event)

    For AG2 integration:
        register_as_reply_func(agent, loop)
    """

    def __init__(
        self,
        executor: ToolExecutor,
        llm_config: dict[str, Any] | None = None,
        config: QueryLoopConfig | None = None,
        system_prompt: str = "",
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> None:
        self.executor = executor
        self.llm_config = llm_config
        self.config = config or QueryLoopConfig()
        self.system_prompt = system_prompt
        self.on_event = on_event

        self._ctx_manager = ContextWindowManager(
            config=ContextWindowConfig(
                context_limit=self.config.context_limit,
                compact_threshold_pct=self.config.compact_threshold_pct,
            ),
            llm_config=llm_config,
        )

        self._llm: LLMAdapter | None = None
        if llm_config:
            self._llm = LLMAdapter(llm_config)

    # ------------------------------------------------------------------
    # Main loop (with LLM)
    # ------------------------------------------------------------------

    def run_iter(
        self,
        messages: list[dict[str, Any]],
        chain: ChainTracking | None = None,
    ) -> Iterator[LoopEvent]:
        """
        Synchronous iterator version of the query loop.
        Yields LoopEvent as the agent thinks, calls tools, and produces output.

        Mirrors QueryEngine.runQuery() but synchronous for simplicity.
        Use run_iter_async() for async operation.
        """
        if not self._llm:
            yield LoopEvent(event_type="error", content="No LLM configured. Use run_iter_nollm() for testing.")
            return

        chain = chain or ChainTracking(chain_id=str(uuid.uuid4()))
        if chain.depth >= self.config.max_chain_depth:
            yield LoopEvent(
                event_type="error",
                content=f"Max chain depth {self.config.max_chain_depth} reached.",
            )
            return

        working_messages = list(messages)
        if self.system_prompt:
            working_messages = [{"role": "system", "content": self.system_prompt}] + [
                m for m in working_messages if m.get("role") != "system"
            ]

        tools = self.executor.registry.to_openai_tools()
        turn = 0

        while turn < self.config.max_turns:
            turn += 1

            # Step 1: auto-compact context if needed
            compacted = self._ctx_manager.maybe_compact(working_messages)
            if compacted is not working_messages:
                yield LoopEvent(event_type="compact", turn=turn,
                                metadata=self._ctx_manager.stats())
                working_messages = compacted

            # Step 2: call LLM
            try:
                response = self._llm.call(
                    messages=working_messages,
                    tools=tools or None,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    extended_thinking=self.config.extended_thinking,
                    thinking_budget_tokens=self.config.thinking_budget_tokens,
                )
            except Exception as exc:
                yield LoopEvent(event_type="error", content=str(exc), turn=turn)
                return

            text = self._llm.extract_text(response)
            tool_calls = self._llm.extract_tool_calls(response)

            if text:
                yield LoopEvent(event_type="assistant_message", content=text, turn=turn)

            # Append assistant message
            working_messages.append({
                "role": "assistant",
                "content": text or None,
                **({"tool_calls": [
                    {"id": c["id"], "function": {"name": c["name"], "arguments": json.dumps(c["input"]) if isinstance(c["input"], dict) else c["input"]}, "type": "function"}
                    for c in tool_calls
                ]} if tool_calls else {}),
            })

            if not tool_calls:
                # No more tools → final answer
                yield LoopEvent(event_type="done", content=text, turn=turn)
                return

            # Step 3: execute tools (with partitioning)
            yield from self._execute_tool_calls(tool_calls, working_messages, turn)

        yield LoopEvent(event_type="error", content=f"Max turns ({self.config.max_turns}) reached.", turn=turn)

    def _execute_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        turn: int,
    ) -> Iterator[LoopEvent]:
        """Execute tool calls using partition strategy and append results to messages."""
        # Plan mode: block all tool execution, describe intent only
        if self.config.plan_mode:
            for call in tool_calls:
                name = call.get("name", "")
                yield LoopEvent(
                    event_type="plan_mode_blocked",
                    tool_name=name,
                    content=f"[Plan Mode] Tool '{name}' call blocked — describe intent only",
                    turn=turn,
                )
            return

        # Emit tool_call events
        for call in tool_calls:
            name = call.get("name", "")
            raw_input = call.get("input", {})
            input_data = json.loads(raw_input) if isinstance(raw_input, str) else raw_input
            yield LoopEvent(
                event_type="tool_call",
                tool_name=name,
                tool_input=input_data,
                turn=turn,
            )

        # Execute with partition (safe tools in parallel, unsafe serial)
        results = self.executor.execute_partitioned(tool_calls)

        # Emit tool_result events and append to messages
        for result in results:
            yield LoopEvent(
                event_type="tool_result",
                tool_name=result.tool_name,
                content=result.content,
                tool_result=result,
                turn=turn,
            )
            messages.append(result.to_openai_message())

    # ------------------------------------------------------------------
    # No-LLM version (for testing / dry-run)
    # ------------------------------------------------------------------

    def run_iter_nollm(
        self,
        tool_calls: list[dict[str, Any]],
    ) -> Iterator[LoopEvent]:
        """
        Execute a fixed list of tool calls without any LLM.
        Useful for unit testing the tool execution pipeline.
        """
        messages: list[dict[str, Any]] = []
        yield from self._execute_tool_calls(tool_calls, messages, turn=1)
        yield LoopEvent(event_type="done", content="(no-LLM run complete)", turn=1)

    def run(self, messages: list[dict[str, Any]]) -> str:
        """
        Blocking run — returns the final assistant message content.
        Convenience wrapper around run_iter().
        """
        final = ""
        for event in self.run_iter(messages):
            if self.on_event:
                self.on_event(event)
            if event.event_type in ("done", "assistant_message"):
                final = event.content
        return final

    # ------------------------------------------------------------------
    # AG2 integration
    # ------------------------------------------------------------------

    def register_as_reply_func(self, agent: Any) -> None:
        """
        Register this query loop as the reply function for an AG2 ConversableAgent.

        Mirrors the pattern of using a custom generate_reply function in AG2
        to inject the tool execution pipeline.

        Usage:
            assistant = AssistantAgent("coder", llm_config=llm_config)
            loop.register_as_reply_func(assistant)
        """
        try:
            from autogen import ConversableAgent  # type: ignore
        except ImportError:
            raise ImportError("pip install pyautogen")

        def _reply_fn(
            recipient: Any,
            messages: list[dict[str, Any]] | None,
            sender: Any,
            config: Any,
        ) -> tuple[bool, str | None]:
            if messages is None:
                return False, None
            result = self.run(list(messages))
            return True, result

        agent.register_reply(
            trigger=[ConversableAgent],
            reply_func=_reply_fn,
            position=0,
        )

    # ------------------------------------------------------------------
    # Context window stats
    # ------------------------------------------------------------------

    def context_stats(self) -> dict[str, Any]:
        return self._ctx_manager.stats()


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_query_loop(
    registry: ToolRegistry,
    llm_config: dict[str, Any] | None = None,
    system_prompt: str = "",
    config: QueryLoopConfig | None = None,
    hooks: ToolHookRegistry | None = None,
    result_budget: ToolResultBudget | None = None,
    on_event: Callable[[LoopEvent], None] | None = None,
) -> QueryLoop:
    """
    Build a QueryLoop with a fully wired ToolExecutor.

    Usage:
        loop = build_query_loop(
            registry=registry,
            llm_config={"config_list": [{"model": "claude-sonnet-4-6", "api_key": "..."}]},
            system_prompt="You are a coding assistant.",
        )
        for event in loop.run_iter([{"role": "user", "content": "List all Python files"}]):
            print(event.event_type, event.content[:80])
    """
    executor = ToolExecutor(
        registry=registry,
        hooks=hooks or ToolHookRegistry(),
        result_budget=result_budget or ToolResultBudget(),
    )
    return QueryLoop(
        executor=executor,
        llm_config=llm_config,
        config=config or QueryLoopConfig(),
        system_prompt=system_prompt,
        on_event=on_event,
    )


# ---------------------------------------------------------------------------
# Quick demo (no API key required)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent))

    from ag2_patterns.tools.tool_registry import ToolRegistry
    from ag2_patterns.tools.builtin_tools import register_all_builtin_tools

    print("=== QueryLoop Demo (no LLM) ===\n")

    registry = ToolRegistry()
    register_all_builtin_tools(registry)

    loop = build_query_loop(registry=registry)

    # Test with a batch of tool calls (safe + unsafe + safe)
    tool_calls = [
        {"name": "web_search",  "input": {"query": "AG2 AutoGen Python"}, "id": "tc1"},
        {"name": "todo_write",  "input": {"todos": [
            {"id": "1", "content": "Search docs",  "status": "completed", "priority": "high"},
            {"id": "2", "content": "Write code",   "status": "pending",   "priority": "medium"},
        ]}, "id": "tc2"},
    ]

    events: list[LoopEvent] = []
    for event in loop.run_iter_nollm(tool_calls):
        events.append(event)
        print(f"  [{event.event_type}] tool={event.tool_name!r} content={event.content[:80]!r}")

    assert any(e.event_type == "tool_result" for e in events)
    assert events[-1].event_type == "done"
    print(f"\n✓ QueryLoop demo complete. {len(events)} events emitted.")

    # Config validation
    cfg = QueryLoopConfig(context_limit=200_000)
    assert cfg.max_turns == 50
    assert cfg.max_chain_depth == 5
    print(f"✓ QueryLoopConfig: max_turns={cfg.max_turns}, max_chain_depth={cfg.max_chain_depth}")

    # LLMAdapter (no network call)
    adapter = LLMAdapter({"config_list": [{"model": "claude-sonnet-4-6", "api_key": "sk-xxx"}]})
    assert adapter.model == "claude-sonnet-4-6"
    print(f"✓ LLMAdapter model: {adapter.model}")
