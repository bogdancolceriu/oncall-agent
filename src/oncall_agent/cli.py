"""Command line interface.

    oncall-agent scenarios                       list the simulated incidents
    oncall-agent run disk-full                   run one, approving actions as they come
    oncall-agent run disk-full --no-wait         stop at the first approval and exit
    oncall-agent resume                          answer the pending approval and continue
    oncall-agent memory [--query TEXT]           what the agent remembers
    oncall-agent audit                           every tool call and who decided it
    oncall-agent reset [--all]                   start over (--all also forgets the memory)

State lives in ./.oncall (or $ONCALL_HOME): the simulated fleet, the LangGraph checkpoints
(SQLite), the audit log and the memory.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sqlite3
import sys
import textwrap
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from .audit import AuditLog
from .embeddings import make_embeddings
from .fleet import SCENARIOS, FleetStore
from .graph import Deps, build_graph, call_str
from .memory import IncidentMemory
from .policy import Policy
from .tools import make_tools

WIDTH = 96


# ---------------------------------------------------------------------- setup

def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env support (KEY=VALUE lines) so the API key can live outside the shell."""
    if not path.exists():
        return
    raw = path.read_bytes()
    # Windows PowerShell 5 writes UTF-16 with `echo ... > .env`
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    for line in raw.decode(encoding, errors="replace").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class Workspace:
    def __init__(self, root: Path):
        self.root = root
        self.fleet = root / "fleet.json"
        self.db = root / "checkpoints.sqlite"
        self.audit = root / "audit.jsonl"
        self.memory = root / "memory"
        self.threads = root / "threads.json"

    def read_threads(self) -> dict:
        return json.loads(self.threads.read_text(encoding="utf-8")) if self.threads.exists() else {}

    def save_thread(self, thread: str, info: dict) -> None:
        data = self.read_threads()
        data[thread] = info
        data["_current"] = thread
        self.root.mkdir(parents=True, exist_ok=True)
        self.threads.write_text(json.dumps(data, indent=1), encoding="utf-8")


def make_memory(ws: Workspace) -> IncidentMemory:
    spec = os.environ.get("ONCALL_EMBEDDINGS", "hash")
    default_floor = 0.3 if spec.startswith("hash") else 0.0   # see README, "Memory"
    floor = float(os.environ.get("ONCALL_MIN_RELEVANCE", default_floor))
    return IncidentMemory(make_embeddings(spec), spec, ws.memory, min_relevance=floor)


def make_graph(ws: Workspace, model_spec: str | None, read_only: bool, use_memory: bool):
    from .models import make_model   # imported here so that `scenarios`, `audit` etc. start fast

    store = FleetStore(ws.fleet)
    deps = Deps(tools=make_tools(store), store=store, policy=Policy(read_only=read_only),
                memory=make_memory(ws) if use_memory else None, audit=AuditLog(ws.audit))
    ws.root.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(ws.db, check_same_thread=False))
    try:
        model = make_model(model_spec)
    except Exception as exc:   # most often a missing API key
        sys.exit(f"Could not create the chat model: {exc}\n"
                 "Put GOOGLE_API_KEY=... in a .env file here, or pick another model with "
                 "--model / ONCALL_MODEL (for example ollama:qwen3:8b).")
    return build_graph(model, deps, checkpointer=saver), deps


# ---------------------------------------------------------------------- output

def say(text: str = "", indent: str = "", hang: str | None = None) -> None:
    """Print wrapped text. `hang` is the indent of continuation lines (default: `indent`)."""
    for para in str(text).splitlines() or [""]:
        print(textwrap.fill(para, WIDTH, initial_indent=indent,
                            subsequent_indent=indent if hang is None else hang) if para else "")


def clip_lines(text: str, n: int = 12) -> str:
    lines = str(text).splitlines()
    return "\n".join(lines[:n] + ([f"... ({len(lines) - n} more lines)"] if len(lines) > n else []))


def render(node: str, update: dict) -> None:
    if node == "recall":
        mems = update.get("memories", [])
        say(f"[memory] {len(mems)} relevant memories from past incidents" if mems
            else "[memory] nothing relevant from past incidents")
        for m in mems:
            say(m if len(m) < 300 else m[:297] + "...", indent="    ")
    elif node == "agent":
        msg = update["messages"][-1]
        if msg.text.strip():
            print()
            say(f"[agent] {msg.text.strip()}", hang="        ")
        for tc in msg.tool_calls:
            say(f"  -> {call_str(tc['name'], tc['args'])}", hang="       ")
    elif node == "review":
        for o in update.get("review", {}).values():
            if o["status"] == "allowed":
                continue
            note = f": {o['reason']}" if o.get("reason") else ""
            if o["status"] == "edited":
                note = f" to {call_str(o['tool'], o['edited_args'])}" + note
            say(f"  [{o['by']}] {o['status']} {call_str(o['tool'], o['args'])}{note}", hang="      ")
    elif node == "act":
        for m in update.get("messages", []):
            content = clip_lines(m.content)
            if "\n" in content:
                print(f"  <- {m.name}:")
                print(textwrap.indent(content, "       "))
            else:
                say(f"  <- {m.name}: {content}", hang="       ")
    elif node == "verify":
        if update.get("resolved"):
            say("\n[health check] every host is healthy")
        elif update.get("problems"):
            say("\n[health check] problems left: " + "; ".join(update["problems"]))
    elif node == "remember":
        say("[memory] saved what happened in this incident")


def print_request(req: dict) -> None:
    print("\n" + "=" * 26 + " APPROVAL NEEDED " + "=" * 26)
    if req.get("message", "").strip():
        say(f"The agent says: {req['message'].strip()}")
    for i, a in enumerate(req["actions"], 1):
        say(f"[{i}] {call_str(a['tool'], a['args'])}", hang="    ")
        say(f"risk {a['risk']}: {a['reason']}", indent="    ", hang="      ")


# ---------------------------------------------------------------------- approvals

def operator_name() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return "operator"


def ask_operator(req: dict) -> dict:
    print_request(req)
    decisions = []
    for i, a in enumerate(req["actions"], 1):
        while True:
            choice = input(f"[{i}] approve, reject or edit? [a/r/e] ").strip().lower()
            if choice in ("a", "approve", "y", "yes"):
                decisions.append({"id": a["id"], "action": "approve"})
                break
            if choice in ("r", "reject", "n", "no"):
                reason = input("    why? (the agent reads this and memory keeps it): ").strip()
                decisions.append({"id": a["id"], "action": "reject", "reason": reason})
                break
            if choice in ("e", "edit"):
                raw = input(f"    new arguments as JSON {json.dumps(a['args'])}: ").strip()
                try:
                    new_args = json.loads(raw) if raw else a["args"]
                except json.JSONDecodeError:
                    new_args = None
                if not isinstance(new_args, dict):
                    print("    that is not a JSON object, try again")
                    continue
                reason = input("    why? (optional): ").strip()
                decisions.append({"id": a["id"], "action": "edit", "args": new_args, "reason": reason})
                break
            print("    type a, r or e")
    return {"decisions": decisions, "operator": operator_name()}


def auto_approve(req: dict) -> dict:
    print_request(req)
    say("(--yes: approving every action, but the policy still blocks what it denies)")
    return {"decisions": [{"id": a["id"], "action": "approve"} for a in req["actions"]],
            "operator": "auto"}


# ---------------------------------------------------------------------- running

def drive(graph, inp, config: dict, auto: bool, wait: bool) -> int:
    thread = config["configurable"]["thread_id"]
    while True:
        pending = None
        try:
            for chunk in graph.stream(inp, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        pending = update[0]
                    else:
                        render(node, update or {})
        except GraphRecursionError:
            print("\nStopped: the run reached its step limit. The audit log has what happened.")
            return 1
        if pending is None:
            break
        if not wait:
            print_request(pending.value)
            print(f"\nThe run is saved and waits for a decision. Continue it with:\n"
                  f"  oncall-agent resume --thread {thread}")
            return 0
        try:
            answer = auto_approve(pending.value) if auto else ask_operator(pending.value)
        except (KeyboardInterrupt, EOFError):
            print(f"\n\nPaused. The run is saved. Continue it with:\n  oncall-agent resume --thread {thread}")
            return 130
        inp = Command(resume=answer)
    state = graph.get_state(config).values
    counts: dict[str, int] = {}
    for a in state.get("actions", []):
        counts[a["status"]] = counts.get(a["status"], 0) + 1
    print("\n" + "=" * 69)
    print("RESULT: " + ("resolved" if state.get("resolved") else "NOT resolved: " + "; ".join(state.get("problems", []))))
    if counts:
        print("changes proposed: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    print(f"thread: {thread}")
    return 0 if state.get("resolved") else 2


def workspace(args) -> Workspace:
    return Workspace(Path(args.home or os.environ.get("ONCALL_HOME", ".oncall")))


def cmd_scenarios(args) -> int:
    for s in SCENARIOS.values():
        print(textwrap.fill(f"{s.name:<15} {s.incident}", WIDTH, subsequent_indent=" " * 16))
    return 0


def cmd_run(args) -> int:
    ws = workspace(args)
    scenario = SCENARIOS[args.scenario]
    FleetStore(ws.fleet, scenario.fleet())     # a fresh simulated fleet for this incident
    incident = args.incident or scenario.incident
    thread = args.thread or f"{scenario.name}-{uuid.uuid4().hex[:6]}"
    ws.save_thread(thread, {"scenario": scenario.name, "read_only": args.read_only,
                            "memory": not args.no_memory, "model": args.model})
    graph, deps = make_graph(ws, args.model, args.read_only, not args.no_memory)
    from .models import DEFAULT_MODEL
    say(f"Incident ({scenario.name}): {incident}")
    say(f"[model] {args.model or os.environ.get('ONCALL_MODEL') or DEFAULT_MODEL}"
        + ("  [read-only mode]" if args.read_only else ""))
    if deps.memory is not None:
        n = len(deps.memory.records)
        say(f"[memory] backend: {deps.memory.backend}, {n} memor{'y' if n == 1 else 'ies'} stored")
    config = {"configurable": {"thread_id": thread}, "recursion_limit": args.max_steps}
    inp = {"messages": [HumanMessage(incident)], "incident": incident}
    return drive(graph, inp, config, auto=args.yes, wait=not args.no_wait)


def cmd_resume(args) -> int:
    ws = workspace(args)
    threads = ws.read_threads()
    thread = args.thread or threads.get("_current")
    if not thread or thread not in threads:
        sys.exit("No such run. Start one with: oncall-agent run <scenario>")
    info = threads[thread]
    graph, _ = make_graph(ws, args.model or info.get("model"), info["read_only"], info["memory"])
    config = {"configurable": {"thread_id": thread}, "recursion_limit": args.max_steps}
    snap = graph.get_state(config)
    if not snap.next:
        print(f"Run {thread} has already finished.")
        return 0
    if snap.interrupts:
        req = snap.interrupts[0].value
        try:
            answer = auto_approve(req) if args.yes else ask_operator(req)
        except (KeyboardInterrupt, EOFError):
            print("\nNothing changed. The run still waits.")
            return 130
        return drive(graph, Command(resume=answer), config, auto=args.yes, wait=True)
    return drive(graph, None, config, auto=args.yes, wait=True)   # continue after a crash


def cmd_memory(args) -> int:
    mem = make_memory(workspace(args))
    if args.query:
        found = mem.recall(args.query, k=args.k, touch=False)
        if not found:
            print("nothing relevant")
        for r in found:
            say(f"relevance {r.relevance:.2f} | {r.record.kind} | importance {r.record.importance}")
            say(r.record.text, indent="    ")
        return 0
    n = len(mem.records)
    say(f"{n} memor{'y' if n == 1 else 'ies'}, backend: {mem.backend}, embeddings: {mem.embedder_name}")
    for r in mem.records:
        say(f"\n{r.created_at} | {r.kind} | importance {r.importance}")
        say(r.text, indent="    ")
    return 0


def cmd_audit(args) -> int:
    for rec in AuditLog(workspace(args).audit).read():
        if args.thread and rec.get("thread_id") != args.thread:
            continue
        line = (f"{rec['ts']} {rec.get('thread_id', '')} {rec['status']:<8} by {rec['decided_by']:<8} "
                f"{call_str(rec['tool'], rec['proposed_args'])}")
        if rec.get("reason"):
            line += f" | {rec['reason']}"
        say(line)
    return 0


def cmd_reset(args) -> int:
    ws = workspace(args)
    targets = [ws.fleet, ws.db, Path(str(ws.db) + "-wal"), Path(str(ws.db) + "-shm"), ws.audit, ws.threads]
    if args.all:
        targets += [ws.memory / "memory.json", ws.memory / "memory.npy"]
    for p in targets:
        if p.exists():
            p.unlink()
    print("reset done" + (" (memory too)" if args.all else " (memory kept)"))
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")   # model output may not fit a Windows code page
    except AttributeError:
        pass
    load_dotenv()
    p = argparse.ArgumentParser(prog="oncall-agent", description=__doc__.split("\n\n")[0])
    p.add_argument("--home", help="state directory (default ./.oncall or $ONCALL_HOME)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("scenarios", help="list the simulated incidents").set_defaults(fn=cmd_scenarios)

    r = sub.add_parser("run", help="run an incident")
    r.add_argument("scenario", choices=sorted(SCENARIOS))
    r.add_argument("--incident", help="override the incident text")
    r.add_argument("--thread", help="thread id (default: generated)")
    r.add_argument("--model", help="provider:model, e.g. google_genai:gemini-flash-latest")
    r.add_argument("--yes", action="store_true", help="approve every action the policy lets through")
    r.add_argument("--no-wait", action="store_true", help="stop at the first approval and resume later")
    r.add_argument("--read-only", action="store_true", help="deny every change")
    r.add_argument("--no-memory", action="store_true", help="do not recall or store memories")
    r.add_argument("--max-steps", type=int, default=100, help="LangGraph recursion limit")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("resume", help="answer the pending approval and continue")
    s.add_argument("--thread", help="default: the latest run")
    s.add_argument("--model")
    s.add_argument("--yes", action="store_true")
    s.add_argument("--max-steps", type=int, default=100)
    s.set_defaults(fn=cmd_resume)

    m = sub.add_parser("memory", help="show the long-term memory")
    m.add_argument("--query", help="show what would be recalled for this text")
    m.add_argument("-k", type=int, default=4)
    m.set_defaults(fn=cmd_memory)

    a = sub.add_parser("audit", help="show the audit log")
    a.add_argument("--thread")
    a.set_defaults(fn=cmd_audit)

    z = sub.add_parser("reset", help="delete the fleet, checkpoints and audit log")
    z.add_argument("--all", action="store_true", help="also delete the memory")
    z.set_defaults(fn=cmd_reset)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
