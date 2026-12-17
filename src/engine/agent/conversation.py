"""Select public chat turns without carrying tool calls or drafts into the next request."""

from __future__ import annotations

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|\Z)\s*", re.IGNORECASE | re.DOTALL)


def public_text(message: AIMessage) -> str:
    # LangChain's text accessor omits non-text blocks such as provider reasoning.
    text = _THINK_BLOCK.sub("", message.text)
    return re.sub(r"</think>", "", text, flags=re.IGNORECASE).strip()


def current_answer(messages: Sequence[BaseMessage]) -> str:
    """Only an assistant response to the latest question can answer it."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and not message.tool_calls:
            return public_text(message)
    return ""


def previous_turns(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Return completed exchanges preceding the current human message."""
    turns: list[BaseMessage] = []
    question = None
    answer = ""
    for message in messages:
        if isinstance(message, HumanMessage):
            if question is not None and answer:
                turns.extend((question, AIMessage(content=answer)))
            question, answer = message, ""
        elif isinstance(message, AIMessage) and not message.tool_calls:
            answer = public_text(message)
    return turns
