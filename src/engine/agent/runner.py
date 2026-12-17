"""Agent runner for the active engine graph."""

from __future__ import annotations

import logging
import os

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from engine.agent.budget import BudgetTracker
from engine.agent.conversation import current_answer, previous_turns
from engine.agent.cost import CostTracker, reset_active_cost_tracker, set_active_cost_tracker
from engine.agent.runtime_clock import reset_runtime_steps
from engine.agent.state import AgentState
from engine.agent.tracer import finalize_tracer, start_tracer
from engine.runtime.context_manager import summarize_and_window

logger = logging.getLogger(__name__)


def _same_message(a: BaseMessage, b: BaseMessage) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, HumanMessage):
        return str(a.content or "").strip() == str(b.content or "").strip()
    if isinstance(a, AIMessage):
        return (
            str(a.content or "").strip() == str(b.content or "").strip()
            and a.tool_calls == b.tool_calls
        )
    if isinstance(a, ToolMessage):
        return (
            str(a.content or "").strip() == str(b.content or "").strip()
            and a.name == b.name
            and a.tool_call_id == b.tool_call_id
        )
    return False


def _dedupe_adjacent_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    deduped: list[BaseMessage] = []
    for msg in messages:
        if deduped and _same_message(deduped[-1], msg):
            continue
        deduped.append(msg)
    return deduped


def _benchmark_stateless_mode() -> bool:
    return os.getenv("BENCHMARK_STATELESS", "").strip().lower() in {"1", "true", "yes", "on"}


def _extract_steps(final_state: AgentState, tracker: CostTracker, budget: BudgetTracker) -> list[dict]:
    steps = list(final_state.get("workpad", {}).get("events", []))
    for msg in final_state.get("messages", []):
        if isinstance(msg, ToolMessage):
            steps.append({"node": "executor", "action": f"Tool result: {msg.name}"})
    steps.append({"node": "cost_summary", **tracker.summary()})
    steps.append({"node": "budget_summary", **budget.summary()})
    return steps


async def run_agent(
    graph,
    input_text: str,
    history: list[BaseMessage] | None = None,
    benchmark_overrides: dict | None = None,
    trace_identity: dict | None = None,
) -> tuple[str, list[dict], list[BaseMessage]]:
    trace = await run_agent_trace(
        graph,
        input_text,
        history=history,
        benchmark_overrides=benchmark_overrides,
        trace_identity=trace_identity,
    )
    return trace["answer"], trace["steps"], trace["updated_history"]


async def run_agent_trace(
    graph,
    input_text: str,
    history: list[BaseMessage] | None = None,
    benchmark_overrides: dict | None = None,
    trace_identity: dict | None = None,
) -> dict:
    if _benchmark_stateless_mode():
        history = []

    messages = list(history) if history else []
    incoming_human = HumanMessage(content=input_text)
    if not (messages and isinstance(messages[-1], HumanMessage) and str(messages[-1].content or "").strip() == input_text.strip()):
        messages.append(incoming_human)
    messages = _dedupe_adjacent_messages(messages)
    messages = summarize_and_window(messages)
    messages = _dedupe_adjacent_messages(messages)

    reset_runtime_steps()
    tracker = CostTracker()
    budget = BudgetTracker()
    initial_state: AgentState = {
        "messages": messages,
        "profile_decision": {},
        "task_profile": "general",
        "capability_flags": [],
        "ambiguity_flags": [],
        "execution_template": {},
        "answer_contract": {},
        "evidence_pack": {},
        "assumption_ledger": [],
        "provenance_map": {},
        "solver_stage": "PLAN",
        "workpad": {"events": [], "stage_outputs": {}, "tool_results": []},
        "pending_tool_call": None,
        "last_tool_result": None,
        "risk_feedback": None,
        "compliance_feedback": None,
        "review_feedback": None,
        "reflection_feedback": None,
        "checkpoint_stack": [],
        "tool_fail_count": 0,
        "last_tool_signature": "",
        "budget_tracker": budget,
        "cost_tracker": tracker,
        "memory_store": None,
        "task_intent": {},
        "benchmark_overrides": dict(benchmark_overrides or {}),
        "tool_plan": {},
        "source_bundle": {},
        "retrieval_intent": {},
        "curated_context": {},
        "review_packet": {},
        "evidence_sufficiency": {},
        "execution_journal": {
            "events": [],
            "tool_results": [],
            "routed_tool_families": [],
            "revision_count": 0,
            "self_reflection_count": 0,
            "retrieval_iterations": 0,
            "retrieval_queries": [],
            "retrieved_citations": [],
            "final_artifact_signature": "",
            "progress_signatures": [],
            "stop_reason": "",
            "contract_collapse_attempts": 0,
        },
        "quality_report": {},
        "progress_signature": {},
        "unsupported_capability_report": {},
        "trace_identity": dict(trace_identity or {}),
        "fast_path_used": False,
    }

    cost_tracker_token = set_active_cost_tracker(tracker)
    answer = ""
    try:
        tracer = start_tracer(trace_identity=trace_identity)
        if tracer:
            tracer.set_task(input_text)
        final_state = initial_state
        fallback = "I was unable to generate a response."
        try:
            async for state in graph.astream(initial_state, config={"recursion_limit": 80}, stream_mode="values"):
                if isinstance(state, dict):
                    final_state = state
        except GraphRecursionError as exc:
            logger.warning("[Safety] Recursion limit hit: %s", exc)
            fallback = "I was unable to complete this task within the step limit."
            workpad = dict(final_state.get("workpad", {}))
            workpad["events"] = [
                *workpad.get("events", []),
                {"node": "runner", "action": "recursion limit hit"},
            ]
            final_state = {**final_state, "workpad": workpad}
            final_state.get("budget_tracker", budget).log_budget_exit("recursion_limit", str(exc))

        final_state = dict(final_state)
        final_state["messages"] = _dedupe_adjacent_messages(final_state.get("messages", []))
        final_state["memory_store"] = None
        tracker = final_state.get("cost_tracker", tracker)
        budget = final_state.get("budget_tracker", budget)
        answer = current_answer(final_state["messages"]) or fallback
        # Rebuild from the windowed input, not the graph's intermediate drafts.
        updated_history = [*previous_turns(messages), incoming_human, AIMessage(content=answer)]
        return {
            "answer": answer,
            "steps": _extract_steps(final_state, tracker, budget),
            "updated_history": updated_history,
            "final_state": final_state,
        }
    finally:
        reset_active_cost_tracker(cost_tracker_token)
        finalize_tracer(answer, tracker.summary(), budget.summary())
