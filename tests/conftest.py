import datetime as dt

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from oncall_agent.audit import AuditLog
from oncall_agent.embeddings import HashingEmbeddings
from oncall_agent.fleet import SCENARIOS, FleetStore, _base
from oncall_agent.graph import Deps, build_graph
from oncall_agent.memory import IncidentMemory
from oncall_agent.tools import make_tools

NOW = dt.datetime(2026, 12, 8, 14, 30)


class Harness:
    """A graph over an in-memory fleet, with an in-memory checkpointer and memory."""

    def __init__(self, scenario: str | None, model, memory: IncidentMemory | None = None, **deps_kw):
        fleet = SCENARIOS[scenario].fleet(NOW) if scenario else _base(NOW, "healthy")
        self.incident = SCENARIOS[scenario].incident if scenario else "routine check"
        self.store = FleetStore(fleet=fleet)
        self.memory = memory if memory is not None else IncidentMemory(HashingEmbeddings(), "hash")
        self.deps = Deps(tools=make_tools(self.store), store=self.store, memory=self.memory,
                         audit=AuditLog(), **deps_kw)
        self.model = model
        self.graph = build_graph(model, self.deps, checkpointer=InMemorySaver())
        self.config = {"configurable": {"thread_id": "test"}, "recursion_limit": 60}

    def start(self):
        return self.graph.invoke({"messages": [HumanMessage(self.incident)], "incident": self.incident},
                                 self.config)

    def resume(self, answer):
        from langgraph.types import Command
        return self.graph.invoke(Command(resume=answer), self.config)

    def fleet(self):
        return self.store.load()


def approve_all(out, operator="bogdan"):
    req = out["__interrupt__"][0].value
    return {"decisions": [{"id": a["id"], "action": "approve"} for a in req["actions"]],
            "operator": operator}


@pytest.fixture
def harness():
    return Harness
