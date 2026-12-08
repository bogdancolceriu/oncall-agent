# oncall-agent

An incident-response agent for Linux servers, built with [LangGraph](https://github.com/langchain-ai/langgraph).
It investigates an incident on its own, but every action that would change a server waits for a
human to approve, edit or reject it. It remembers past incidents and the operator's feedback in
a long-term memory built on [agentmem-hnsw](https://github.com/bogdancolceriu/agentmem-hnsw).

The servers are simulated, so the agent runs anywhere and never touches a real machine. The
simulation follows the rules that make incidents tricky: a service does not start on a full
disk, a renewed certificate is served only after nginx restarts, and restarting the database
does not help while a worker keeps leaking connections.

```
$ oncall-agent run disk-full
Incident (disk-full): Alert: https://shop.example.com returns 502 Bad Gateway. Health checks on
web-1 have been failing for about 20 minutes.
...
========================== APPROVAL NEEDED ==========================
The agent says: ...
[1] truncate_file(host='web-1', path='/var/log/app/debug.log')
    risk low: empties /var/log/app/debug.log on web-1 but keeps the file
[2] restart_service(host='web-1', service='nginx')
    risk medium: nginx on web-1 is down for a few seconds
[1] approve, reject or edit? [a/r/e]
```

## How it works

```mermaid
flowchart LR
    start([incident]) --> recall
    recall --> agent
    agent -- tool calls --> review
    review -- "ask: interrupt()" --> operator{{operator}}
    operator -- "approve / edit / reject" --> review
    review --> act
    act --> agent
    agent -- final answer --> verify
    verify -- problems left --> agent
    verify -- "healthy, or out of checks" --> remember
    remember --> stop([end])
```

| Node | Role | What it does |
|---|---|---|
| `recall` | memory | Finds memories of similar past incidents and puts them in the system prompt. |
| `agent` | planner and executor | The LLM with tools, in a ReAct loop: read, reason, propose the next calls. |
| `review` | governance | The policy decides allow, ask or deny for every proposed call. For "ask" the graph stops with `interrupt()` and waits for the operator. |
| `act` | execution | Runs what may run, checks the policy once more right before each call, answers every call with a `ToolMessage` and writes the audit log. |
| `verify` | verifier | A health check of the fleet. The agent saying "fixed" is not proof, so the run goes back to the agent if problems are left (up to three checks). |
| `remember` | memory | Saves what happened and any operator feedback. |

The graph is written out node by node instead of using a prebuilt agent. LangChain's
`HumanInTheLoopMiddleware` is configured per tool name, while this agent needs rules on the
arguments (which file, which service), a deny level that never reaches a human, a second check
before execution, a verifier and memory nodes.

### Human approval

Every proposed call goes through a policy (`policy.py`) with three outcomes, the same model as
Claude Code's permission settings:

| Outcome | Examples |
|---|---|
| allow | every read-only tool (`list_hosts`, `read_logs`, `disk_usage`, ...) |
| ask | truncate a log (low risk), restart nginx (medium), delete a backup or restart postgres (high) |
| deny | anything under `/etc`, `/var/lib`, `/usr` and other system paths, paths with `..` or wildcards, unknown tools, any change in `--read-only` mode, a new write tool with no rule yet |

For "ask" calls the `review` node calls LangGraph's `interrupt()` with the agent's explanation
and the risk of each call. The run is saved by the checkpointer (SQLite), so the operator can
answer right away, or later from another process:

```bash
oncall-agent run bad-config --no-wait   # stops at the first approval and exits
oncall-agent resume                     # rebuilds the graph from disk and asks
```

The operator can approve, reject with a reason or edit the arguments. The agent sees the reason
of a rejection and has to adapt. An edited call goes through the policy again, so an edit
cannot get around a deny rule. The answer is validated against a Pydantic schema
(`interrupt(..., response_schema=ApprovalResponse)`), so a malformed answer is refused and the
question stays open.

Two details matter for correctness:

- When the graph resumes, LangGraph runs the interrupted node again from its start. `review`
  therefore has no side effects before `interrupt()`, and the audit log is written in `act`,
  once per call, after every decision is final.
- `act` checks the policy again right before each call runs (defence in depth). An "allowed"
  call must still be allowed and an approved call must not have become denied in the meantime.

`oncall-agent audit` shows the audit log: every call, the policy's verdict, who decided and what ran.

### Memory

After each run `remember` writes two kinds of memory:

- **episode**: the incident, the actions that ran, what was refused and the agent's summary
- **lesson**: an action the operator rejected or edited, with the reason

`recall` ranks memories with the Generative Agents score (Park et al., 2023), recency plus
importance plus relevance, with the weights of the paper's reference code (0.5, 2 and 3). The store
is agentmem's: the whole score is folded into one inner-product search, so the top results are
the true top results instead of "fetch the most similar, then re-rank". With `hnswlib` installed
(`pip install -e ".[hnsw]"`, which needs a C++ compiler on Windows) it is agentmem's folded HNSW
index. Without it, an exact scan of the same score, which is also the faster option for the few
hundred memories of one agent. The two store files are vendored
from agentmem-hnsw in `src/oncall_agent/_vendor/agentmem`.

Importance is a rule, not an LLM rating as in the paper: 4 for an episode, +2 if it was not
resolved, +2 if the operator rejected or edited something, +1 if a high-risk action ran.
Operator lessons get 8 (rejection) or 7 (edit). Human feedback is the one thing the agent cannot
work out on its own, so it should come back first.

Embeddings default to feature hashing of words and word pairs (`hash`). That needs no model or
network, so tests and CI are deterministic, and it works here because matching incidents share
concrete words. Memories below a cosine similarity of 0.3 are not recalled. For matching by
meaning, set `ONCALL_EMBEDDINGS=google_genai:gemini-embedding-2` (or any LangChain embedding
model). The stored texts are re-embedded automatically when the embedder changes.

Try it: run `disk-full`, reject an action with a reason, then run `disk-full` again and look at
the `[memory]` lines and at what the agent proposes.

## Scenarios

| Name | Incident | What makes it non-trivial |
|---|---|---|
| `disk-full` | 502 errors, web-1 down | Deleting the old backup frees too little. The real cause is a 26 GB debug log, and both services must be restarted afterwards. |
| `bad-config` | web-2 out of the load balancer after a deploy | Restarting fails again until the config is rolled back. |
| `cert-expired` | browser warnings on the shop | A renewed certificate is served only after nginx restarts. |
| `oom-worker` | orders stuck, no emails | The worker was killed by the OOM killer. A restart fixes it, the memory leak needs a follow-up. |
| `db-connections` | HTTP 500 that mention the database | Restarting postgres (high risk) does not help: a worker on another host leaks connections. |

## Quick start

Python 3.10 or newer.

```bash
git clone https://github.com/bogdancolceriu/oncall-agent
cd oncall-agent
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[gemini]"
echo GOOGLE_API_KEY=your-key > .env  # a key from Google AI Studio
oncall-agent scenarios
oncall-agent run disk-full
```

The default model is `google_genai:gemini-flash-latest`, limited to about 9 requests a minute
because the free tier allows only a few. If you still get 429 errors, lower `ONCALL_RPS`. Any
LangChain chat model with tool calling works, for example a local one:

```bash
pip install -e ".[ollama]"
ollama pull qwen3:8b
oncall-agent run disk-full --model ollama:qwen3:8b
```

| Setting | Default | |
|---|---|---|
| `ONCALL_MODEL` | `google_genai:gemini-flash-latest` | chat model, `provider:model` |
| `ONCALL_RPS` | 0.15 for Gemini, off otherwise | requests per second |
| `ONCALL_EMBEDDINGS` | `hash` | `hash` or `provider:model` |
| `ONCALL_MIN_RELEVANCE` | 0.3 for `hash`, 0 otherwise | memories below it are not recalled |
| `ONCALL_HOME` | `./.oncall` | fleet, checkpoints, audit log, memory |

Other flags: `--yes` approves every action the policy lets through (the policy still denies),
`--read-only` denies every change, `--no-memory` runs without memory. `oncall-agent memory
--query "..."` shows what would be recalled. `oncall-agent reset --all` starts over. There is one
simulated fleet at a time, so a new `run` replaces the fleet of a run that is still waiting.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

53 tests, no LLM and no network: a scripted chat model plays the agent's turns. They cover the
policy rules, every scenario's fix and trap, approve, reject and edit, edits that try to get
around the policy, the second policy check before execution, invalid approval answers, the
verifier sending the agent back, a waiting run resumed from SQLite by a new graph, the
command line, and memory (persistence, a lesson from one run reaching the next run's prompt,
folded HNSW against the exact scan).

## Limits

- The fleet is simulated. A real backend (SSH, Ansible) would go behind the same tools.
- Tool calls are not transactional. If the process dies inside `act`, LangGraph runs the node
  again and a call can run twice. Real tools would have to be idempotent.
- Approvals are not authenticated. Whoever answers the prompt is the operator. A real setup
  would take approvals from an authenticated channel and record who approved.
- Paths are checked as strings. A real system would resolve symlinks before checking them.
- The default embeddings match words, not meaning.

## Layout

```
src/oncall_agent/
  graph.py        the LangGraph graph: state, nodes, approval schema
  policy.py       allow / ask / deny rules
  tools.py        read-only and state-changing tools
  fleet.py        the simulated servers and the five scenarios
  memory.py       long-term memory on agentmem's store
  embeddings.py   offline hashing embeddings, or any LangChain model
  audit.py        JSON Lines audit log
  cli.py          command line
  _vendor/agentmem/   store files from agentmem-hnsw (MIT)
tests/            pytest suite with a scripted chat model
```

## Licence

MIT
