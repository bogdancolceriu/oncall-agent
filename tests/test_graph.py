"""The graph: review, approval, execution, verification and memory, with a scripted model."""

import sqlite3

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import ValidationError

from conftest import NOW, Harness, approve_all
from oncall_agent.audit import AuditLog
from oncall_agent.embeddings import HashingEmbeddings
from oncall_agent.fleet import SCENARIOS, FleetStore
from oncall_agent.graph import Deps, build_graph
from oncall_agent.memory import IncidentMemory
from oncall_agent.policy import Decision, Policy, Verdict
from oncall_agent.tools import make_tools
from scripted_model import ScriptedChatModel, ai

DEBUG_LOG = "/var/log/app/debug.log"
BACKUP = "/var/backups/shop-assets-2026-11-30.tar.gz"
FIX_DISK = [("truncate_file", {"host": "web-1", "path": DEBUG_LOG}),
            ("restart_service", {"host": "web-1", "service": "nginx"}),
            ("restart_service", {"host": "web-1", "service": "checkout-api"})]
DONE = ai("Root cause: debug logging filled the disk on web-1. Truncated the log, restarted both services.")


def tool_messages(out):
    return [m for m in out["messages"] if isinstance(m, ToolMessage)]


def test_happy_path_waits_for_approval_then_resolves():
    h = Harness("disk-full", ScriptedChatModel(turns=[
        ai("", ("list_hosts", {})),
        ai("", ("disk_usage", {"host": "web-1"})),
        ai("debug.log fills the disk on web-1.", *FIX_DISK),
        DONE]))
    out = h.start()
    req = out["__interrupt__"][0].value
    assert [a["tool"] for a in req["actions"]] == ["truncate_file", "restart_service", "restart_service"]
    assert req["message"] == "debug.log fills the disk on web-1."
    assert h.fleet().health()                      # nothing changed while waiting
    out = h.resume(approve_all(out))
    assert out["resolved"] and h.fleet().health() == []
    audit = h.deps.audit.read()
    assert [(r["tool"], r["status"], r["decided_by"]) for r in audit[-3:]] == [
        ("truncate_file", "approved", "bogdan"), ("restart_service", "approved", "bogdan"),
        ("restart_service", "approved", "bogdan")]
    assert len(audit) == 5                         # written once per call, not again on resume
    assert [r.kind for r in h.memory.records] == ["episode"]
    assert "Outcome: resolved" in h.memory.records[0].text


def test_read_only_investigation_never_interrupts():
    h = Harness(None, ScriptedChatModel(turns=[ai("", ("list_hosts", {})), ai("All hosts look healthy.")]))
    out = h.start()
    assert "__interrupt__" not in out and out["resolved"]


def test_rejection_is_not_executed_is_explained_and_becomes_a_lesson():
    h = Harness("disk-full", ScriptedChatModel(turns=[
        ai("Free space by deleting the old backup.", ("delete_file", {"host": "web-1", "path": BACKUP})),
        ai("Then truncate the debug log.", *FIX_DISK),
        DONE]))
    out = h.start()
    req = out["__interrupt__"][0].value
    out = h.resume({"decisions": [{"id": req["actions"][0]["id"], "action": "reject",
                                   "reason": "keep backups, find what filled the disk"}],
                    "operator": "bogdan"})
    assert BACKUP in h.fleet().hosts["web-1"].files           # the backup is still there
    first = tool_messages(out)[0]
    assert first.content.startswith("NOT EXECUTED: rejected by bogdan") and "keep backups" in first.content
    out = h.resume(approve_all(out))
    assert out["resolved"]
    lessons = [r for r in h.memory.records if r.kind == "lesson"]
    assert len(lessons) == 1 and "keep backups" in lessons[0].text and lessons[0].importance == 8
    assert h.memory.records[0].importance == 6               # 4 + 2 for operator feedback


def test_edited_call_runs_with_the_new_arguments():
    h = Harness("disk-full", ScriptedChatModel(turns=[
        ai("Truncate the app log.", ("truncate_file", {"host": "web-1", "path": "/var/log/app/app.log"})),
        ai("", *FIX_DISK[1:]),
        DONE]))
    out = h.start()
    call = out["__interrupt__"][0].value["actions"][0]
    out = h.resume({"decisions": [{"id": call["id"], "action": "edit", "args": {"host": "web-1", "path": DEBUG_LOG},
                                   "reason": "debug.log is the big one"}], "operator": "bogdan"})
    msg = tool_messages(out)[0]
    assert "The operator changed this call" in msg.content and DEBUG_LOG in msg.content
    assert h.fleet().hosts["web-1"].files[DEBUG_LOG] == 0.0
    assert h.fleet().hosts["web-1"].files["/var/log/app/app.log"] > 0
    out = h.resume(approve_all(out))
    assert out["resolved"]
    lesson = [r for r in h.memory.records if r.kind == "lesson"][0]
    assert "was changed to" in lesson.text and lesson.importance == 7


def test_an_edit_cannot_get_around_the_policy():
    h = Harness("disk-full", ScriptedChatModel(turns=[
        ai("", ("truncate_file", {"host": "web-1", "path": DEBUG_LOG})),
        ai("I could not fix it."), ai("Still stuck."), ai("Giving up.")]))
    out = h.start()
    call = out["__interrupt__"][0].value["actions"][0]
    out = h.resume({"decisions": [{"id": call["id"], "action": "edit",
                                   "args": {"host": "web-1", "path": "/etc/passwd"}}]})
    msg = tool_messages(out)[0]
    assert msg.content.startswith("NOT EXECUTED: denied by policy") and "edited call blocked" in msg.content
    assert h.fleet().hosts["web-1"].files[DEBUG_LOG] > 0


def test_denied_call_never_reaches_the_operator():
    h = Harness("disk-full", ScriptedChatModel(turns=[
        ai("", ("delete_file", {"host": "web-1", "path": "/var/lib/docker/overlay2"})),
        ai("", *FIX_DISK), DONE]))
    out = h.start()
    req = out["__interrupt__"][0].value                     # the first interrupt is for the fix
    assert [a["tool"] for a in req["actions"]] == ["truncate_file", "restart_service", "restart_service"]
    assert "/var/lib/docker/overlay2" in h.fleet().hosts["web-1"].files
    denied = [r for r in h.deps.audit.read() if r["status"] == "denied"]
    assert denied and denied[0]["decided_by"] == "policy"


def test_mixed_batch_asks_only_for_the_risky_call_and_answers_in_order():
    h = Harness("disk-full", ScriptedChatModel(turns=[
        ai("", ("disk_usage", {"host": "web-1"}), ("truncate_file", {"host": "web-1", "path": DEBUG_LOG}),
           ("delete_file", {"host": "web-1", "path": "/etc/hosts"})),
        ai("", *FIX_DISK[1:]), DONE]))
    out = h.start()
    assert [a["tool"] for a in out["__interrupt__"][0].value["actions"]] == ["truncate_file"]
    out = h.resume(approve_all(out))
    first_batch = tool_messages(out)[:3]
    assert [m.name for m in first_batch] == ["disk_usage", "truncate_file", "delete_file"]
    assert first_batch[2].content.startswith("NOT EXECUTED: denied by policy")


def test_verifier_does_not_trust_an_early_claim_of_success():
    model = ScriptedChatModel(turns=[
        ai("", FIX_DISK[0]),
        ai("Fixed: the disk has space again."),            # forgot to restart the services
        ai("", *FIX_DISK[1:]),
        DONE])
    h = Harness("disk-full", model)
    out = h.resume(approve_all(h.start()))
    feedback = [m for m in out["messages"] if isinstance(m, HumanMessage)][-1]
    assert "NOT resolved" in feedback.content and "nginx is failed" in feedback.content
    out = h.resume(approve_all(out))
    assert out["resolved"] and out["checks"] == 2


def test_run_ends_unresolved_after_max_checks():
    h = Harness("disk-full", ScriptedChatModel(turns=[ai("Looks fine to me.")] * 3), max_checks=3)
    out = h.start()
    assert out["resolved"] is False and out["checks"] == 3
    assert h.memory.records[0].text.splitlines()[1].startswith("Outcome: NOT resolved")
    assert h.memory.records[0].importance == 6               # 4 + 2 for unresolved


def test_a_lesson_from_one_run_reaches_the_prompt_of_the_next():
    memory = IncidentMemory(HashingEmbeddings(), "hash")
    first = Harness("disk-full", ScriptedChatModel(turns=[
        ai("Delete the old backup.", ("delete_file", {"host": "web-1", "path": BACKUP})),
        ai("", *FIX_DISK), DONE]), memory=memory)
    out = first.start()
    req = out["__interrupt__"][0].value
    out = first.resume({"decisions": [{"id": req["actions"][0]["id"], "action": "reject",
                                       "reason": "never delete backups during an incident"}]})
    first.resume(approve_all(out))

    model = ScriptedChatModel(turns=[ai("", *FIX_DISK), DONE])
    second = Harness("disk-full", model, memory=memory)          # the same alert, a week later
    second.start()
    system = model.seen[0][0]
    assert isinstance(system, SystemMessage)
    assert "never delete backups during an incident" in system.content
    assert "Actions run: truncate_file" in system.content
    stored = second.graph.get_state(second.config).values["messages"]
    assert not any(isinstance(m, SystemMessage) for m in stored)   # the prompt is never stored


def test_policy_is_checked_again_right_before_execution():
    class FlippingPolicy(Policy):
        """Says ask at review time and deny afterwards, as if the rules changed in between."""
        def evaluate(self, tool, args):
            # Called by review, by review again when the graph resumes (LangGraph replays the
            # node that called interrupt), then by act right before the call runs.
            self.calls = getattr(self, "calls", 0) + 1
            if tool == "restart_service" and self.calls > 2:
                return Verdict(Decision.DENY, "high", "change freeze started")
            return super().evaluate(tool, args)

    h = Harness("disk-full", ScriptedChatModel(turns=[
        ai("", FIX_DISK[1]), ai("Blocked."), ai("Blocked."), ai("Blocked.")]), policy=FlippingPolicy())
    out = h.resume(approve_all(h.start()))
    msg = tool_messages(out)[0]
    assert "blocked at execution: change freeze started" in msg.content
    assert h.fleet().hosts["web-1"].services["nginx"].status == "failed"


def test_hallucinated_tool_and_bad_arguments_are_reported_not_raised():
    h = Harness("disk-full", ScriptedChatModel(turns=[
        ai("", ("run_shell", {"command": "rm -rf /"}), ("service_status", {"host": "web-9", "service": "nginx"})),
        ai("Stuck."), ai("Stuck."), ai("Stuck.")]))
    out = h.start()
    shell, status = tool_messages(out)[:2]
    assert "unknown tool 'run_shell'" in shell.content
    assert status.status == "error" and "unknown host 'web-9'" in status.content


def test_invalid_resume_is_refused_and_the_question_stays_open():
    h = Harness("disk-full", ScriptedChatModel(turns=[ai("", FIX_DISK[0]), ai("", *FIX_DISK[1:]), DONE]))
    out = h.start()
    with pytest.raises(ValidationError):
        h.resume({"decisions": [{"id": "x", "action": "maybe"}]})
    assert h.graph.get_state(h.config).interrupts                       # still waiting
    out = h.resume(approve_all(out))
    assert "__interrupt__" in out                                       # next batch asks again


def test_a_waiting_run_resumes_from_disk_in_a_new_process(tmp_path):
    """Run until the approval, drop every object, rebuild from the files and finish."""
    turns = [ai("", ("disk_usage", {"host": "web-1"})), ai("Truncate debug.log and restart.", *FIX_DISK), DONE]

    def build(model):
        store = FleetStore(tmp_path / "fleet.json")
        deps = Deps(tools=make_tools(store), store=store, audit=AuditLog(tmp_path / "audit.jsonl"),
                    memory=IncidentMemory(HashingEmbeddings(), "hash", tmp_path / "memory"))
        saver = SqliteSaver(sqlite3.connect(tmp_path / "state.sqlite", check_same_thread=False))
        return build_graph(model, deps, checkpointer=saver)

    FleetStore(tmp_path / "fleet.json", SCENARIOS["disk-full"].fleet(NOW))
    config = {"configurable": {"thread_id": "night-shift"}}
    incident = SCENARIOS["disk-full"].incident
    out = build(ScriptedChatModel(turns=turns[:2])).invoke(
        {"messages": [HumanMessage(incident)], "incident": incident}, config)
    req = out["__interrupt__"][0].value

    graph = build(ScriptedChatModel(turns=turns[2:]))               # "the next morning"
    pending = graph.get_state(config).interrupts[0].value
    assert pending == req
    out = graph.invoke(Command(resume={"decisions": [{"id": a["id"], "action": "approve"} for a in req["actions"]],
                                       "operator": "bogdan"}), config)
    assert out["resolved"]
    assert FleetStore(tmp_path / "fleet.json").load().health() == []
    assert len(AuditLog(tmp_path / "audit.jsonl").read()) == 4
    assert IncidentMemory(HashingEmbeddings(), "hash", tmp_path / "memory").records
