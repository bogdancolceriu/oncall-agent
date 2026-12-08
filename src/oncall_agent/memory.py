"""Long-term memory of past incidents, on the store from agentmem-hnsw.

Memories are ranked with the Generative Agents score (Park et al., 2023):

    score = 0.5 * recency + 2 * importance + 3 * relevance      (each min-max normalised)

with the weights of the paper's reference code. agentmem folds this score into one
inner-product search, so the top-k is exact instead of "fetch the most similar, then re-rank".
With hnswlib installed the store is agentmem's FoldedHNSW. Without it, the store is an exact
scan of the same score, which is also the faster choice for the few hundred memories of one
agent.

Two kinds of memory are written after every run (see graph.remember):

    episode  what happened: the incident, the actions that ran, the outcome
    lesson   operator feedback: an action that was rejected or edited, with the reason

A recalled memory counts as accessed, which refreshes its recency, as in the paper. Memories
below `min_relevance` (cosine similarity) are not returned and are not refreshed.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from ._vendor.agentmem import ExactStore, FoldedHNSW, MemoryStore, Weights

EPOCH = dt.datetime(2000, 1, 1)
WEIGHTS = Weights(recency=0.5, importance=2.0, relevance=3.0, minmax=True)
DECAY = 0.999   # per hour: recency halves in about 29 days


def hours(t: dt.datetime) -> float:
    return (t - EPOCH).total_seconds() / 3600.0


@dataclass
class MemoryRecord:
    text: str
    kind: str            # episode | lesson
    importance: int      # 1..10
    created_at: str      # ISO timestamps
    last_accessed_at: str
    meta: dict = field(default_factory=dict)


@dataclass
class Recalled:
    record: MemoryRecord
    relevance: float     # cosine similarity to the query


class IncidentMemory:
    def __init__(self, embeddings: Embeddings, embedder_name: str = "hash", path: Path | None = None,
                 min_relevance: float = 0.3, index: str = "auto"):
        self.embeddings = embeddings
        self.embedder_name = embedder_name
        self.dir = Path(path) if path else None
        self.min_relevance = min_relevance
        self.index = index
        self.records: list[MemoryRecord] = []
        self.E = np.zeros((0, 0), dtype=np.float32)
        self._store: MemoryStore | None = None
        self._id2rec: list[int] = []
        self._load()

    # ------------------------------------------------------------------ store
    @property
    def backend(self) -> str:
        if self.index == "hnsw" or (self.index == "auto" and importlib.util.find_spec("hnswlib")):
            return "folded HNSW (agentmem)"
        return "exact scan (agentmem)"

    def _new_store(self, dim: int) -> MemoryStore:
        cls = FoldedHNSW if self.backend.startswith("folded") else ExactStore
        return cls(dim, decay=DECAY)

    def _rebuild(self) -> None:
        self._store, self._id2rec = None, []
        if not self.records:
            return
        self._store = self._new_store(self.E.shape[1])
        t = np.array([hours(dt.datetime.fromisoformat(r.last_accessed_at)) for r in self.records])
        order = np.argsort(t, kind="stable")
        imp = np.array([r.importance / 10.0 for r in self.records])
        self._store.add(self.E[order], imp[order], t[order])
        self._id2rec = order.tolist()

    def _embed(self, texts: list[str]) -> np.ndarray:
        E = np.asarray(self.embeddings.embed_documents(texts), dtype=np.float32)
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)

    # ------------------------------------------------------------------ api
    def add(self, text: str, kind: str, importance: int, when: dt.datetime | None = None,
            **meta) -> MemoryRecord:
        when = (when or dt.datetime.now()).replace(microsecond=0)
        importance = int(min(10, max(1, importance)))
        rec = MemoryRecord(text=text, kind=kind, importance=importance, created_at=when.isoformat(),
                           last_accessed_at=when.isoformat(), meta=meta)
        e = self._embed([text])
        self.E = e if len(self.records) == 0 else np.vstack([self.E, e])
        self.records.append(rec)
        if self._store is None:
            self._store = self._new_store(e.shape[1])
        self._store.add(e, importance / 10.0, hours(when))
        self._id2rec.append(len(self.records) - 1)
        self.save()
        return rec

    def recall(self, query: str, k: int = 4, when: dt.datetime | None = None,
               touch: bool = True) -> list[Recalled]:
        if not self.records or self._store is None:
            return []
        when = (when or dt.datetime.now()).replace(microsecond=0)
        T = hours(when)
        q = self._embed([query])[0]
        ids = self._store.retrieve(q, T, k, WEIGHTS, refresh=False)
        kept, out = [], []
        for sid in ids.tolist():
            ri = self._id2rec[sid]
            rel = float(self.E[ri] @ q)
            if rel >= self.min_relevance:
                kept.append(sid)
                out.append(Recalled(self.records[ri], rel))
        if kept and touch:   # only memories that are actually used count as accessed
            self._touch(np.asarray(kept, dtype=np.int64), T)
            for sid in kept:
                self.records[self._id2rec[sid]].last_accessed_at = when.isoformat()
            self.save()
        return out

    def _touch(self, ids: np.ndarray, T: float) -> None:
        # the same bookkeeping MemoryStore.retrieve does with refresh=True, applied to `ids` only
        s = self._store
        s.t_last[ids] = T
        s.t_hi = max(s.t_hi, T)
        s._push_times(ids, np.full(len(ids), T))
        s._on_refresh(ids, T)

    # ------------------------------------------------------------------ files
    def save(self) -> None:
        if not self.dir:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {"version": 1, "embedder": self.embedder_name,
                "records": [asdict(r) for r in self.records]}
        (self.dir / "memory.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False),
                                              encoding="utf-8")
        np.save(self.dir / "memory.npy", self.E)

    def _load(self) -> None:
        if not self.dir or not (self.dir / "memory.json").exists():
            return
        meta = json.loads((self.dir / "memory.json").read_text(encoding="utf-8"))
        self.records = [MemoryRecord(**r) for r in meta["records"]]
        if not self.records:
            return
        npy = self.dir / "memory.npy"
        if meta.get("embedder") == self.embedder_name and npy.exists():
            self.E = np.load(npy)
        else:   # embedder changed: the texts are kept, so embed them again
            self.E = self._embed([r.text for r in self.records])
        self._rebuild()
        if meta.get("embedder") != self.embedder_name:
            self.save()
