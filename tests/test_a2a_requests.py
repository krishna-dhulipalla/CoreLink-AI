from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueue
from a2a.types import Message, MessageSendParams, Part, Role, TaskState, TextPart

from engine.a2a import executor
from engine.agent.nodes.intake import intake


async def test_request_sources_reach_intake_and_action_only_events_complete(monkeypatch):
    monkeypatch.setenv("ENABLE_JUDGE_MCP_DISCOVERY", "0")
    monkeypatch.setenv("COMPETITION_MODE", "0")
    monkeypatch.delenv("MCP_SERVER_URLS", raising=False)
    monkeypatch.delenv("MCP_SERVER_STDIO", raising=False)
    monkeypatch.setattr("engine.agent.runner.summarize_and_window", lambda messages: messages)
    captured = {}

    class Graph:
        async def astream(self, state, **kwargs):
            captured.update(state["benchmark_overrides"])
            result = intake(state)
            captured["expected"] = result["benchmark_overrides"]["source_files_expected"]
            yield {**state, "workpad": {"events": [{"action": "Started"}, {}]}}

    monkeypatch.setattr(executor, "build_agent_graph", lambda **kwargs: Graph())
    message = Message(
        message_id="test-id",
        role=Role.user,
        parts=[Part(root=TextPart(text="Find receipts"))],
        metadata={"source_files": ["first.json"], "benchmark_policy": {"untrusted": True}},
    )
    request = MessageSendParams(
        message=message, metadata={"source_docs": ["second.json"], "benchmark_name": "untrusted"}
    )
    queue = EventQueue()
    await executor.Executor().execute(RequestContext(request=request), queue)
    assert captured == {
        "source_files": ["first.json"],
        "source_docs": ["second.json"],
        "expected": ["first.json", "second.json"],
    }
    events = []
    while not queue.queue.empty():
        events.append(await queue.dequeue_event(no_wait=True))
    assert events[-1].status.state == TaskState.completed
    assert any(getattr(event, "artifact", None) for event in events)
