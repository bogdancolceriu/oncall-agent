"""Vendored copy of the memory store from agentmem-hnsw.

Source: https://github.com/bogdancolceriu/agentmem-hnsw (commit 43c829b), files
agentmem/score.py and agentmem/stores.py, copied without changes (MIT licence, same author).

Only these two modules are copied because the full repository also carries the seminar's
experiments and their heavy dependencies (numba, faiss, matplotlib). The store needs NumPy,
plus hnswlib once it flushes its write buffer into an HNSW segment.
"""

from .score import Weights, exact_scores, fold_memories, fold_query, topk
from .stores import ExactStore, FoldedHNSW, MemoryStore

__all__ = ["Weights", "exact_scores", "fold_memories", "fold_query", "topk", "ExactStore",
           "FoldedHNSW", "MemoryStore"]
