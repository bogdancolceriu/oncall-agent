"""Text embeddings for the incident memory.

The default, "hash", is feature hashing of words and word pairs. It needs no model and no
network, so tests and CI are deterministic, and it works well enough here because incidents
that should match share concrete words (host and service names, error messages). For semantic
matching, pass any LangChain embedding model as "provider:model", for example
"google_genai:gemini-embedding-2" or "ollama:nomic-embed-text".
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from langchain_core.embeddings import Embeddings

_TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_STOP = frozenset("""a an and are as at be been but by for from has have in is it its of on or
that the their there this to was were will with not no into than then so if our we you they he
she i about after all also any can could did do does had more most other some such only own
same too very just over again""".split())


def tokens(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        parts = re.split(r"[._-]", tok)
        if len(parts) > 1:
            out.extend(p for p in parts if p and p not in _STOP and not p.isdigit())
    return out


class HashingEmbeddings(Embeddings):
    """Bag of words and word pairs, hashed into `dim` signed buckets, L2-normalised."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def _embed(self, text: str) -> list[float]:
        toks = tokens(text)
        feats = Counter(toks)
        for a, b in zip(toks, toks[1:]):
            feats[f"{a} {b}"] += 0.5
        vec = [0.0] * self.dim
        for feat, count in feats.items():
            i, sign = self._bucket(feat)
            weight = 1.0 + math.log(count) if count >= 1 else count   # word pairs count 0.5
            vec[i] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def make_embeddings(spec: str = "hash") -> Embeddings:
    """'hash', 'hash:<dim>' or any 'provider:model' accepted by langchain's init_embeddings."""
    if spec == "hash" or spec.startswith("hash:"):
        dim = int(spec.split(":", 1)[1]) if ":" in spec else 512
        return HashingEmbeddings(dim)
    from langchain.embeddings import init_embeddings

    return init_embeddings(spec)
