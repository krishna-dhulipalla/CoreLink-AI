import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from test_utils import make_state

from engine.agent import runner, tracer
from engine.agent.cost import get_active_cost_tracker
from engine.agent.nodes import orchestrator
from engine.agent.nodes.output_adapter import output_adapter


@pytest.fixture(autouse=True)
def stateful(monkeypatch):
    monkeypatch.delenv("BENCHMARK_STATELESS", raising=False)
    monkeypatch.setattr(runner, "summarize_and_window", lambda messages: messages)


class Turn:
    def __init__(self, *responses, error=None):
        self.responses = responses
        self.error = error

    async def astream(self, initial_state, **kwargs):
        yield {**initial_state, "messages": [*initial_state["messages"], *self.responses]}
        if self.error:
            raise self.error


async def test_followup_keeps_public_turns_and_discards_intermediate_messages():
    history = [HumanMessage(content="First?"), AIMessage(content="10")]
    graph = Turn(
        AIMessage(content="draft"),
        ToolMessage(content="tool output", tool_call_id="call"),
        AIMessage(content="<think>internal</think>20"),
    )
    answer, _, updated = await runner.run_agent(graph, "Second?", history=history)
    assert answer == "20"
    assert [msg.content for msg in updated] == ["First?", "10", "Second?", "20"]
    assert [msg.content for msg in history] == ["First?", "10"]


@pytest.mark.parametrize("limited", [False, True])
async def test_missing_answer_never_replays_a_previous_turn(limited):
    history = [HumanMessage(content="First?"), AIMessage(content="10")]
    graph = Turn(error=GraphRecursionError("limit") if limited else None)
    answer, _, updated = await runner.run_agent(graph, "Second?", history=history)
    assert ("step limit" if limited else "unable to generate") in answer
    assert [msg.content for msg in updated] == ["First?", "10", "Second?", answer]


@pytest.mark.parametrize("content", ["<think>internal</think>", "<THINK>internal"])
async def test_private_only_answer_is_not_published_or_wrapped(content):
    state = make_state("Return JSON", answer_contract={"format": "json", "requires_adapter": True})
    state["messages"].append(AIMessage(content=content))
    assert output_adapter(state)["messages"] == []
    answer, _, history = await runner.run_agent(Turn(AIMessage(content=content)), "Return JSON")
    assert "unable to generate" in answer
    assert "internal" not in history[-1].content


def test_adapter_and_review_ignore_previous_turn_and_tool_calls():
    state = make_state("Second?", answer_contract={"format": "json", "requires_adapter": True})
    state["messages"] = [
        HumanMessage(content="First?"),
        AIMessage(content="10"),
        *state["messages"],
        AIMessage(content="fetching", tool_calls=[{"id": "a", "name": "fetch", "args": {}}]),
    ]
    assert output_adapter(state)["messages"] == []
    assert orchestrator._latest_public_answer(state) == ""


@pytest.mark.parametrize("error", [RuntimeError("failed"), asyncio.CancelledError()])
async def test_failed_turn_releases_request_state(monkeypatch, error):
    monkeypatch.setenv("ENABLE_RUN_TRACER", "1")
    monkeypatch.setattr(tracer, "_write_trace_file", lambda *args: None)
    before = get_active_cost_tracker()
    with pytest.raises(type(error)):
        await runner.run_agent(Turn(error=error), "Second?")
    assert get_active_cost_tracker() is before
    assert tracer.get_tracer() is None


async def test_solver_receives_history_once_without_current_draft(monkeypatch):
    captured = []

    class Model:
        def invoke(self, messages):
            captured.extend(messages)
            return AIMessage(content="20")

    monkeypatch.setattr(orchestrator, "ChatOpenAI", lambda **kwargs: Model())
    monkeypatch.setattr(orchestrator, "count_tokens", lambda messages: 10)
    state = make_state("Double that.")
    state["messages"] = [
        HumanMessage(content="First?"),
        AIMessage(content="10"),
        *state["messages"],
        AIMessage(content="draft"),
    ]
    await orchestrator.make_executor({})(state)
    turns = [msg.content for msg in captured if isinstance(msg, (HumanMessage, AIMessage))]
    assert turns == ["First?", "10", "Double that."]


async def test_concurrent_runs_have_independent_step_sequences():
    from engine.agent.runtime_clock import increment_runtime_step, reset_runtime_steps

    async def steps():
        reset_runtime_steps()
        first = increment_runtime_step()
        await asyncio.sleep(0)
        # LangGraph may run a synchronous node in another thread.
        second = await asyncio.to_thread(increment_runtime_step)
        return first, second, increment_runtime_step()

    assert await asyncio.gather(steps(), steps()) == [(1, 2, 3), (1, 2, 3)]


async def test_content_blocks_only_publish_text():
    response = AIMessage(
        content=[
            {"type": "reasoning", "reasoning": "internal"},
            {"type": "text", "text": "20"},
        ]
    )
    answer, _, _ = await runner.run_agent(Turn(response), "Second?")
    assert answer == "20"
