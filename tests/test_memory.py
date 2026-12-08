"""Long-term memory on the agentmem store."""

import datetime as dt
import random

import numpy as np
import pytest

from conftest import NOW
from oncall_agent.embeddings import HashingEmbeddings
from oncall_agent.memory import IncidentMemory


def mem(**kw) -> IncidentMemory:
    return IncidentMemory(HashingEmbeddings(), "hash", **kw)


DISK = "Incident: 502 on web-1, disk full because /var/log/app/debug.log grew to 26 GB. Truncated it."
CERT = "Incident: browser warning on shop.example.com, TLS certificate on web-1 expired. Renewed it."
LESSON = ("Operator feedback: delete_file(host='web-1', path='/var/backups/x.tar.gz') was rejected. "
          "Reason: keep backups, truncate the debug log instead.")


def test_relevant_memory_comes_first_and_unrelated_is_filtered():
    m = mem()
    m.add(DISK, "episode", 5, when=NOW - dt.timedelta(days=3))
    m.add(CERT, "episode", 5, when=NOW - dt.timedelta(days=2))
    got = m.recall("web-1 disk full, nginx cannot write logs", when=NOW)
    assert got[0].record.text == DISK
    assert m.recall("quarterly marketing budget spreadsheet", when=NOW) == []


def test_importance_breaks_a_tie_in_relevance():
    m = mem()
    m.add("disk full on web-1 again", "episode", 2, when=NOW)
    m.add("disk full on web-1 again!", "lesson", 9, when=NOW)
    got = m.recall("disk full on web-1", when=NOW)
    assert got[0].record.importance == 9


def test_only_returned_memories_count_as_accessed():
    m = mem()
    m.add(DISK, "episode", 5, when=NOW - dt.timedelta(days=10))
    m.add("payroll export finished", "episode", 5, when=NOW - dt.timedelta(days=10))
    m.recall("disk full on web-1", when=NOW)
    accessed = {r.text: r.last_accessed_at for r in m.records}
    assert accessed[DISK] == NOW.isoformat()
    assert accessed["payroll export finished"] != NOW.isoformat()


def test_saved_memory_reloads_and_survives_an_embedder_change(tmp_path):
    m = mem(path=tmp_path)
    m.add(DISK, "episode", 5, when=NOW)
    m.add(LESSON, "lesson", 8, when=NOW)
    again = mem(path=tmp_path)
    assert [r.text for r in again.records] == [DISK, LESSON]
    assert again.recall("backups on web-1", when=NOW)[0].record.text == LESSON
    smaller = IncidentMemory(HashingEmbeddings(256), "hash:256", tmp_path)
    assert smaller.E.shape == (2, 256)
    assert smaller.recall("backups on web-1", when=NOW)[0].record.text == LESSON


def test_folded_hnsw_and_exact_scan_agree():
    pytest.importorskip("hnswlib")
    rng = random.Random(7)
    words = ("nginx postgres disk full cert expired worker leak oom restart rollback config web-1 web-2 "
             "app-1 db-1 backup log timeout latency deploy release cache queue dns tls").split()
    texts = [" ".join(rng.choices(words, k=8)) + f" #{i}" for i in range(600)]   # > buffer of 256
    hnsw, exact = mem(index="hnsw", min_relevance=-1.0), mem(index="exact", min_relevance=-1.0)
    for i, t in enumerate(texts):
        when = NOW - dt.timedelta(hours=600 - i)
        imp = 1 + i % 10
        hnsw.add(t, "episode", imp, when=when)
        exact.add(t, "episode", imp, when=when)
    assert hnsw.backend.startswith("folded") and exact.backend.startswith("exact")
    assert hnsw._store.segments, "the buffer should have been flushed into an HNSW segment"
    agree = 0
    for q in ["disk full on web-1", "postgres connection leak", "tls cert expired", "oom worker restart"]:
        a = [r.record.text for r in hnsw.recall(q, k=5, when=NOW, touch=False)]
        b = [r.record.text for r in exact.recall(q, k=5, when=NOW, touch=False)]
        agree += len(set(a) & set(b))
    assert agree >= 18   # HNSW is approximate: 18 of 20 or better


def test_embeddings_are_unit_length_and_deterministic():
    e = HashingEmbeddings()
    a, b = np.array(e.embed_query("nginx failed on web-1")), np.array(e.embed_query("nginx failed on web-1"))
    assert np.allclose(a, b) and abs(np.linalg.norm(a) - 1) < 1e-6
