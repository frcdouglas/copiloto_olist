"""Semantic Qdrant retriever with metadata filtering and CPU-cached embeddings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer

from src.config.settings import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9_-]{3,}")
_PT_STOPWORDS = {
    "como", "para", "pelo", "pela", "qual", "quais", "quando", "onde", "sobre",
    "com", "sem", "uma", "uns", "umas", "dos", "das", "nos", "nas", "que",
    "por", "mais", "após", "apos", "cliente", "clientes", "pedido", "pedidos",
    "deve", "pode", "fazer", "usar", "aplicar", "caso", "produto", "produtos",
}


def _lexical_overlap_score(query: str, text: str) -> float:
    """Compute lightweight token-overlap ratio (excluding generic stopwords)."""
    q_tokens = {t.lower() for t in _TOKEN_RE.findall(query) if t.lower() not in _PT_STOPWORDS}
    if not q_tokens:
        return 0.0
    t_tokens = {t.lower() for t in _TOKEN_RE.findall(text)}
    return len(q_tokens & t_tokens) / len(q_tokens)


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    title: str
    source_file: str
    doc_type: str
    department: str
    section: str
    score: float
    text: str
    applies_to_complaint: list[str]

    def to_citation_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "source_file": self.source_file,
            "doc_type": self.doc_type,
            "department": self.department,
            "section": self.section,
            "relevance_score": round(self.score, 4),
            "excerpt": self.text[:320] + ("..." if len(self.text) > 320 else ""),
        }


@lru_cache(maxsize=2)
def _load_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device="cpu")


class KnowledgeBaseRetriever:
    """Queries Qdrant corporate knowledge base with optional metadata filters."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
        embedder: SentenceTransformer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or QdrantClient(
            url=self.settings.qdrant_url,
            timeout=10,
            check_compatibility=False,
        )
        self.embedder = embedder or _load_embedder(self.settings.nlp_embedding_model)

    def _build_filter(
        self,
        complaint_category: str | None = None,
        doc_type: str | None = None,
        department: str | None = None,
    ) -> Filter | None:
        conditions: list[FieldCondition] = []
        if complaint_category and complaint_category != "positive_feedback":
            conditions.append(
                FieldCondition(
                    key="applies_to_complaint",
                    match=MatchValue(value=complaint_category),
                )
            )
        if doc_type:
            conditions.append(
                FieldCondition(key="doc_type", match=MatchValue(value=doc_type))
            )
        if department:
            conditions.append(
                FieldCondition(key="department", match=MatchValue(value=department))
            )
        return Filter(must=conditions) if conditions else None

    def _to_chunk(self, point: Any) -> RetrievedChunk:
        payload = point.payload or {}
        return RetrievedChunk(
            doc_id=str(payload.get("doc_id", "UNKNOWN")),
            title=str(payload.get("title", "")),
            source_file=str(payload.get("source_file", "")),
            doc_type=str(payload.get("doc_type", "")),
            department=str(payload.get("department", "")),
            section=str(payload.get("section", "")),
            score=float(point.score),
            text=str(payload.get("text", "")),
            applies_to_complaint=list(payload.get("applies_to_complaint") or []),
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        complaint_category: str | None = None,
        doc_type: str | None = None,
        department: str | None = None,
        max_per_doc: int = 2,
        lexical_weight: float = 0.25,
    ) -> list[RetrievedChunk]:
        """Hybrid dense+lexical retrieval with per-document diversity cap."""
        query_vec = self.embedder.encode(
            query, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        q_filter = self._build_filter(
            complaint_category=complaint_category,
            doc_type=doc_type,
            department=department,
        )

        candidate_limit = max(top_k * 5, 16)
        response = self.client.query_points(
            collection_name=self.settings.qdrant_collection,
            query=query_vec,
            query_filter=q_filter,
            limit=candidate_limit,
            with_payload=True,
        )
        candidates = [self._to_chunk(pt) for pt in response.points]

        # Backfill broadly if metadata filter returned too few unique docs
        if q_filter is not None and len(candidates) < top_k * 2:
            seen_keys = {(c.source_file, c.section, c.text[:80]) for c in candidates}
            broad = self.client.query_points(
                collection_name=self.settings.qdrant_collection,
                query=query_vec,
                limit=candidate_limit,
                with_payload=True,
            )
            for pt in broad.points:
                cand = self._to_chunk(pt)
                key = (cand.source_file, cand.section, cand.text[:80])
                if key not in seen_keys:
                    candidates.append(cand)
                    seen_keys.add(key)

        # Hybrid reranking: dense cosine similarity + exact lexical overlap boost
        reranked: list[RetrievedChunk] = []
        for cand in candidates:
            lex = _lexical_overlap_score(query, f"{cand.doc_id} {cand.title} {cand.section} {cand.text}")
            hybrid_score = (1.0 - lexical_weight) * cand.score + lexical_weight * lex
            reranked.append(
                RetrievedChunk(
                    doc_id=cand.doc_id,
                    title=cand.title,
                    source_file=cand.source_file,
                    doc_type=cand.doc_type,
                    department=cand.department,
                    section=cand.section,
                    score=hybrid_score,
                    text=cand.text,
                    applies_to_complaint=cand.applies_to_complaint,
                )
            )
        reranked.sort(key=lambda c: c.score, reverse=True)

        # Enforce per-document diversity so top_k spans complementary policies
        selected: list[RetrievedChunk] = []
        per_doc_counts: dict[str, int] = {}
        for cand in reranked:
            if per_doc_counts.get(cand.doc_id, 0) >= max_per_doc:
                continue
            selected.append(cand)
            per_doc_counts[cand.doc_id] = per_doc_counts.get(cand.doc_id, 0) + 1
            if len(selected) >= top_k:
                break

        return selected
