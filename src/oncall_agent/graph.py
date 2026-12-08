"""The agent as an explicit LangGraph state graph.

    START -> recall -> agent --(tool calls)--> review -> act -> agent ...
                         |
                         +--(final answer)--> verify --(healthy, or out of checks)--> remember -> END
                                                 |
                                                 +--(problems left)--> agent

recall    reads relevant memories of past incidents (agentmem-hnsw)
agent     the LLM with tools, which plans and proposes the next calls (ReAct loop)
review    the policy decides allow / ask / deny for every proposed call. For "ask" the graph
          stops with interrupt() until an operator approves, edits or rejects the call
act       runs the calls that may run, checks the policy once more right before each one,
          answers every call with a ToolMessage and writes the audit log
verify    a health check of the fleet, because the agent's claim that it is done is not proof
remember  writes what happened, and any operator feedback, to long-term memory

The graph is compiled with a checkpointer, so a run waiting for approval is saved and can be
resumed later, even from another process (see cli.py).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from .audit import AuditLog
from .fleet import FleetStore
from .memory import IncidentMemory, Recalled
from .policy import Decision, Policy
from .prompts import system_prompt
from .tools import WRITE_TOOLS

RUN_STATUSES = ("allowed", "approved", "edited")


# ---------------------------------------------------------------------- human input

class ReviewDecision(BaseModel):
    id: str = Field(description="id of the tool call, as given in the approval request")
    action: Literal["approve", "reject", "edit"]
    reason: str = ""
    args: dict[str, Any] | None = Field(default=None, description="new arguments, for 'edit'")


class ApprovalResponse(BaseModel):
    decisions: list[ReviewDecision]
    operator: str = "operator"


# ---------------------------------------------------------------------- state

class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    incident: str
    memories: list[str]
    review: dict[str, dict]                         # verdicts for the latest batch of calls
    actions: Annotated[list[dict], operator.add]    # state-changing calls and what became of them
    checks: int                                     # health checks run so far
    problems: list[str]                             # what the last health check found
    resolved: bool


@dataclass
class Deps:
    tools: dict[str, BaseTool]
    store: FleetStore
    policy: Policy = field(default_factory=Policy)
    memory: IncidentMemory | None = None
    audit: AuditLog = field(default_factory=AuditLog)
    recall_k: int = 4
    max_checks: int = 3


def call_str(tool: str, args: dict) -> str:
    inner = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{tool}({inner})"


def _last_ai(messages: list[AnyMessage]) -> AIMessage:
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            return m
    raise ValueError("no AI message in the thread")


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def format_memory(m: Recalled) -> str:
    return f"[{m.record.created_at[:10]}, {m.record.kind}, importance {m.record.importance}] {m.record.text}"


# ---------------------------------------------------------------------- graph

def build_graph(model: BaseChatModel, deps: Deps, checkpointer=None):
    llm = model.bind_tools(list(deps.tools.values()))

    def recall(state: AgentState) -> dict:
        found = deps.memory.recall(state["incident"], k=deps.recall_k) if deps.memory else []
        return {"memories": [format_memory(m) for m in found], "checks": 0, "problems": [],
                "resolved": False}

    def agent(state: AgentState) -> dict:
        prompt = SystemMessage(system_prompt(state.get("memories", [])))
        return {"messages": [llm.invoke([prompt, *state["messages"]])]}

    def after_agent(state: AgentState) -> Literal["review", "verify"]:
        last = state["messages"][-1]
        return "review" if isinstance(last, AIMessage) and last.tool_calls else "verify"

    def review(state: AgentState, config: RunnableConfig) -> dict:
        # Everything before interrupt() runs again when the graph resumes, so this part must stay
        # free of side effects. The policy is a pure function, so evaluating it twice is safe.
        last = _last_ai(state["messages"])
        outcome: dict[str, dict] = {}
        pending = []
        for tc in last.tool_calls:
            v = deps.policy.evaluate(tc["name"], tc["args"])
            o = {"tool": tc["name"], "args": tc["args"], "risk": v.risk, "policy": v.decision.value,
                 "policy_reason": v.reason}
            if v.decision is Decision.ALLOW:
                o.update(status="allowed", by="policy", reason="")
            elif v.decision is Decision.DENY:
                o.update(status="denied", by="policy", reason=v.reason)
            else:
                pending.append(tc)
            outcome[tc["id"]] = o
        if pending:
            request = {
                "thread_id": config.get("configurable", {}).get("thread_id"),
                "message": last.text,
                "actions": [{"id": tc["id"], "tool": tc["name"], "args": tc["args"],
                             "risk": outcome[tc["id"]]["risk"],
                             "reason": outcome[tc["id"]]["policy_reason"]} for tc in pending],
            }
            response: ApprovalResponse = interrupt(request, response_schema=ApprovalResponse)
            answers = {d.id: d for d in response.decisions}
            for tc in pending:
                o, d = outcome[tc["id"]], answers.get(tc["id"])
                if d is None:
                    o.update(status="rejected", by=response.operator, reason="no decision given")
                elif d.action == "approve":
                    o.update(status="approved", by=response.operator, reason=d.reason)
                elif d.action == "reject":
                    o.update(status="rejected", by=response.operator,
                             reason=d.reason or "rejected by the operator")
                else:   # an edited call is checked again: an edit must not get around the policy
                    v = deps.policy.evaluate(tc["name"], d.args or {})
                    if v.decision is Decision.DENY:
                        o.update(status="denied", by="policy", reason=f"edited call blocked: {v.reason}",
                                 edited_args=d.args or {})
                    else:
                        o.update(status="edited", by=response.operator, reason=d.reason,
                                 edited_args=d.args or {}, risk=v.risk)
        return {"review": outcome}

    def act(state: AgentState, config: RunnableConfig) -> dict:
        last = _last_ai(state["messages"])
        verdicts = state.get("review", {})
        thread = config.get("configurable", {}).get("thread_id")
        messages, actions = [], []
        for tc in last.tool_calls:
            name = tc["name"]
            o = dict(verdicts.get(tc["id"]) or {"status": "denied", "by": "act", "risk": "high",
                                                "reason": "this call was never reviewed"})
            args = o.get("edited_args", tc["args"]) if o["status"] == "edited" else tc["args"]
            if o["status"] in RUN_STATUSES:
                # Defence in depth: check the policy again right before running. An "allowed"
                # call must still be allow, and an approved one must not have become deny.
                v = deps.policy.evaluate(name, args)
                if v.decision is Decision.DENY or (o["status"] == "allowed" and v.decision is not Decision.ALLOW):
                    o.update(status="denied", by="policy", reason=f"blocked at execution: {v.reason}")
            result, ok = None, False
            if o["status"] in RUN_STATUSES:
                try:
                    result = str(deps.tools[name].invoke(args))
                    ok = True
                except Exception as exc:   # a failing tool is reported to the agent, not raised
                    result, ok = f"error: {exc}", False
                content = result
                if o["status"] == "edited":
                    content = (f"The operator changed this call to {call_str(name, args)} before it "
                               f"ran.\n{result}")
                messages.append(ToolMessage(content=content, tool_call_id=tc["id"], name=name,
                                            status="success" if ok else "error"))
            else:
                text = f"NOT EXECUTED: {o['status']} by {o['by']}"
                if o.get("reason"):
                    text += f". Reason: {o['reason']}"
                messages.append(ToolMessage(content=text, tool_call_id=tc["id"], name=name, status="error"))
            if name in WRITE_TOOLS or o["status"] == "denied":
                actions.append({"tool": name, "args": tc["args"], "ran_args": args if result is not None else None,
                                "ok": ok, "status": o["status"], "by": o["by"], "reason": o.get("reason", ""),
                                "risk": o.get("risk", "high"), "result": result})
            deps.audit.record(thread_id=thread, tool=name, proposed_args=tc["args"],
                              policy=o.get("policy"), risk=o.get("risk"), status=o["status"],
                              decided_by=o["by"], reason=o.get("reason", ""),
                              executed_args=args if result is not None else None, result=result)
        return {"messages": messages, "actions": actions}

    def verify(state: AgentState) -> Command[Literal["agent", "remember"]]:
        problems = deps.store.load().health()
        checks = state.get("checks", 0) + 1
        if not problems:
            return Command(goto="remember", update={"checks": checks, "problems": [], "resolved": True})
        if checks >= deps.max_checks:
            return Command(goto="remember", update={"checks": checks, "problems": problems,
                                                    "resolved": False})
        note = ("Automated health check after your answer: the incident is NOT resolved.\n"
                + "\n".join(f"- {p}" for p in problems)
                + "\nInvestigate these problems and continue.")
        return Command(goto="agent", update={"checks": checks, "problems": problems,
                                             "messages": [HumanMessage(note)]})

    def remember(state: AgentState) -> dict:
        if deps.memory is None:
            return {}
        incident, actions = state["incident"], state.get("actions", [])
        resolved, problems = state.get("resolved", False), state.get("problems", [])
        final = _last_ai(state["messages"]).text
        lines = [f"Incident: {_clip(incident, 300)}",
                 "Outcome: resolved" if resolved else f"Outcome: NOT resolved ({'; '.join(problems)})"]
        ran = [a for a in actions if a["ran_args"] is not None]
        if ran:
            lines.append("Actions run: " + "; ".join(call_str(a["tool"], a["ran_args"])
                                                     + ("" if a["ok"] else " (failed)") for a in ran))
        refused = [a for a in actions if a["status"] in ("rejected", "denied")]
        if refused:
            lines.append("Refused: " + "; ".join(f"{call_str(a['tool'], a['args'])} ({a['status']} by "
                                                 f"{a['by']}: {a['reason']})" for a in refused))
        if final:
            lines.append(f"Agent's summary: {_clip(final, 700)}")
        by_human = [a for a in actions if a["status"] in ("rejected", "edited") and a["by"] != "policy"]
        importance = 4 + (0 if resolved else 2) + (2 if by_human else 0)
        importance += 1 if any(a["risk"] == "high" for a in ran) else 0
        deps.memory.add("\n".join(lines), kind="episode", importance=importance, resolved=resolved)
        for a in by_human:   # operator feedback is what the agent cannot work out on its own
            if a["status"] == "rejected":
                text = (f"Operator feedback: {call_str(a['tool'], a['args'])} was rejected during the "
                        f"incident '{_clip(incident, 160)}'. Reason: {a['reason'] or 'none given'}.")
                deps.memory.add(text, kind="lesson", importance=8)
            else:
                text = (f"Operator feedback: {call_str(a['tool'], a['args'])} was changed to "
                        f"{call_str(a['tool'], a['ran_args'])} before it ran, during the incident "
                        f"'{_clip(incident, 160)}'. Reason: {a['reason'] or 'none given'}.")
                deps.memory.add(text, kind="lesson", importance=7)
        return {}

    g = StateGraph(AgentState)
    g.add_node("recall", recall)
    g.add_node("agent", agent)
    g.add_node("review", review)
    g.add_node("act", act)
    g.add_node("verify", verify)
    g.add_node("remember", remember)
    g.add_edge(START, "recall")
    g.add_edge("recall", "agent")
    g.add_conditional_edges("agent", after_agent, ["review", "verify"])
    g.add_edge("review", "act")
    g.add_edge("act", "agent")
    g.add_edge("remember", END)
    return g.compile(checkpointer=checkpointer)
