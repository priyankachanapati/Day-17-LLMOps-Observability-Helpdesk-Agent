"""Knowledge-base search for the helpdesk: the Day 13 RAG v2 retrieval, reused unchanged (decision D3).

Configuration: v1 paragraph chunking (800/150) + hybrid retrieval (dense MiniLM + BM25 fused with Reciprocal Rank
Fusion, k=60, 10 candidates), no cross-encoder reranker. Context = the first 4 chunks of the fused ranking whose
dense similarity is at least 0.25 (the v1 relevance rule); if none passes, the KB has no answer (gate fails).
The Day 13 code (vendor/rag/rag_v2, byte-identical to commit 7862f39) builds a Day 15 index in .chroma-v2/.
"""

from __future__ import annotations

from functools import lru_cache

from rag_v2.config_v2 import RAGv2Config
from rag_v2.pipeline_v2 import RAGPipelineV2
from src.config import load_settings

from common.config import PROJECT_ROOT

CONFIG = RAGv2Config(chunking="v1_paragraph_800_150", retrieval="hybrid", rerank=False)
INDEX_DIR = PROJECT_ROOT / ".chroma-v2"
MAX_QUERY_CHARS = 500


class KBInputError(ValueError):
    pass


@lru_cache(maxsize=1)
def pipeline() -> RAGPipelineV2:
    return RAGPipelineV2(load_settings(), CONFIG, chroma_dir=INDEX_DIR)


def search_kb(query: str) -> dict:
    if not isinstance(query, str) or not query.strip():
        raise KBInputError("query must be a non-empty string")
    if len(query) > MAX_QUERY_CHARS:
        raise KBInputError(f"query is longer than {MAX_QUERY_CHARS} characters")
    r = pipeline().retrieve(query.strip())
    return {
        "query": r.query,
        "retrieval": CONFIG.name,
        "answer_found_in_kb": r.gate_passes,
        "best_dense_similarity": None if r.best_dense_similarity is None else round(r.best_dense_similarity, 4),
        "chunks": [
            {
                "rank": c.rank,
                "chunk_id": c.chunk_id,
                "policy_id": c.policy_id,
                "title": c.title,
                "section": c.section,
                "dense_similarity": round(c.similarity, 4),
                "text": c.text,
            }
            for c in r.context
        ],
    }
