"""Long-term memory: facts about a user persisted in ChromaDB and recalled by semantic similarity.

* Embeddings: the Day 12 local all-MiniLM-L6-v2 model (vendor copy), 384 dimensions, cosine distance.
* Persistence: chromadb.PersistentClient(path) - the store survives process restarts (tested across processes).
* Isolation (least privilege): every record carries its owner's user id and every query filters on it, so one user
  can never recall another user's memories.
* De-duplication: the record id is a hash of (user, normalised fact), so saving the same fact twice keeps one record.
* Recall threshold 0.15 (cosine), calibrated in calibrate_recall.py: paraphrased questions score 0.12-0.17 against the
  right fact with this small model, unrelated questions at most 0.10.
* Safety: facts that look like secrets (passwords, keys, tokens) are refused, and facts are length-limited.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import chromadb
from src.embeddings import LocalEmbedder

COLLECTION = "agent_memory"
MAX_FACT_CHARS = 300
SECRET_LIKE = re.compile(
    r"(password|passwd|passphrase|api[_ -]?key|secret|token|private key|\bpin\b|gsk_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9]{8,})", re.I
)


class MemoryRejected(ValueError):
    """A fact was refused (empty, too long, or secret-like)."""


@dataclass(frozen=True)
class Memory:
    id: str
    fact: str
    similarity: float
    created_utc: str
    source: str


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


class LongTermMemory:
    def __init__(self, path: Path | str, embedder: LocalEmbedder | None = None):
        self.path = Path(path)
        self.embedder = embedder or LocalEmbedder()
        self._client = chromadb.PersistentClient(path=str(self.path))
        self._col = self._client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)

    @staticmethod
    def validate(fact: str) -> str:
        fact = (fact or "").strip()
        if len(fact) < 5:
            raise MemoryRejected("fact is empty or too short")
        if len(fact) > MAX_FACT_CHARS:
            raise MemoryRejected(f"fact is longer than {MAX_FACT_CHARS} characters")
        if SECRET_LIKE.search(fact):
            raise MemoryRejected("facts that look like credentials or secrets are never stored")
        return fact

    def remember(self, user: str, fact: str, source: str = "agent") -> str:
        fact = self.validate(fact)
        mid = hashlib.sha256(f"{user}\x00{_norm(fact)}".encode()).hexdigest()[:16]
        self._col.upsert(
            ids=[mid],
            documents=[fact],
            embeddings=[self.embedder.embed_one(fact)],
            metadatas=[{"user": user, "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "source": source}],
        )
        return mid

    def count(self, user: str | None = None) -> int:
        if user is None:
            return self._col.count()
        return len(self._col.get(where={"user": user}, include=[])["ids"])

    def recall(self, user: str, query: str, k: int = 3, min_similarity: float = 0.15) -> list[Memory]:
        n = self.count(user)
        if n == 0 or not query.strip():
            return []
        res = self._col.query(
            query_embeddings=[self.embedder.embed_one(query)],
            n_results=min(k, n),
            where={"user": user},
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for mid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        ):
            sim = 1.0 - float(dist)
            if sim >= min_similarity:
                out.append(Memory(mid, doc, round(sim, 4), meta.get("created_utc", ""), meta.get("source", "")))
        return out
