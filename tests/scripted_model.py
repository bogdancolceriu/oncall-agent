"""A chat model that plays back a script, so the graph can be tested without an LLM or network."""

from __future__ import annotations

import itertools
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

_ids = itertools.count(1)


def ai(text: str = "", *calls: tuple[str, dict]) -> AIMessage:
    """An AI turn with optional tool calls, e.g. ai("why", ("disk_usage", {"host": "web-1"}))."""
    return AIMessage(content=text, tool_calls=[
        {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"} for name, args in calls])


class ScriptedChatModel(BaseChatModel):
    """Returns the scripted turns in order. A turn can also be a function of the messages."""

    turns: list[Any] = Field(default_factory=list)
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs) -> "ScriptedChatModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(list(messages))
        i = len(self.seen) - 1
        if i >= len(self.turns):
            raise AssertionError(f"the script has {len(self.turns)} turns, the agent asked for turn {i + 1}")
        turn: AIMessage | Callable = self.turns[i]
        msg = turn(messages) if callable(turn) else turn
        return ChatResult(generations=[ChatGeneration(message=msg.model_copy(deep=True))])
