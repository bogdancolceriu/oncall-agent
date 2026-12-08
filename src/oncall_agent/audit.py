"""Append-only audit trail: one JSON line per tool call the agent proposed.

Each record says what was proposed, what the policy said, who decided, what actually ran and
what came back. Records are written once, by the node that runs the tools, after every
decision is final. Writing them earlier would duplicate them, because LangGraph re-runs a node
from its start when it resumes after an interrupt.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path


class AuditLog:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self._records: list[dict] = []

    def record(self, **event) -> None:
        event = {"ts": dt.datetime.now().isoformat(timespec="seconds"), **event}
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        else:
            self._records.append(event)

    def read(self) -> list[dict]:
        if self.path:
            if not self.path.exists():
                return []
            return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]
        return list(self._records)
