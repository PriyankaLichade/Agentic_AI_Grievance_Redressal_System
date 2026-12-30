import hashlib
import math
import re
from functools import lru_cache
from collections.abc import Sequence
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import config
from app.core.masking import mask_text
from app.db.models import CaseMemoryEmbedding, History, TextEmbeddingCache


class EmbeddingProvider(Protocol):
    def embed_query(self, text: str) -> list[float]: ...

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...


class LocalE5Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Install backend requirements to use local case-memory embeddings."
            ) from error
        self.model_name = model_name or config.MEMORY_EMBEDDING_MODEL
        self._model = SentenceTransformer(self.model_name)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        safe_texts = [mask_text(text) for text in texts]
        vector = self._model.encode(
            [f"query: {text}" for text in safe_texts],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [row.tolist() for row in vector]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        safe_texts = [mask_text(text) for text in texts]
        vectors = self._model.encode(
            [f"passage: {text}" for text in safe_texts],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        return [vector.tolist() for vector in vectors]


@lru_cache(maxsize=2)
def get_local_e5_embedder(model_name: str | None = None) -> LocalE5Embedder:
    return LocalE5Embedder(model_name)


def embedding_model_name(embedder: EmbeddingProvider) -> str:
    return str(getattr(embedder, "model_name", config.MEMORY_EMBEDDING_MODEL))


def embed_texts_cached(
    session: Session,
    texts: Sequence[str],
    *,
    prefix: str,
    embedder: EmbeddingProvider,
) -> list[list[float]]:
    if prefix not in {"query", "passage"}:
        raise ValueError("E5 embedding prefix must be 'query' or 'passage'.")

    model_name = embedding_model_name(embedder)
    masked_texts = [mask_text(text) for text in texts]
    hashed_texts = {
        hashlib.sha256(text.encode("utf-8")).hexdigest(): text
        for text in masked_texts
    }
    hashes = list(hashed_texts)
    cached_rows = session.scalars(
        select(TextEmbeddingCache).where(
            TextEmbeddingCache.model_name == model_name,
            TextEmbeddingCache.prefix == prefix,
            TextEmbeddingCache.text_hash.in_(hashes),
        )
    ).all() if hashes else []
    embeddings = {row.text_hash: row.embedding for row in cached_rows}
    missing_hashes = [text_hash for text_hash in hashes if text_hash not in embeddings]
    missing_texts = [hashed_texts[text_hash] for text_hash in missing_hashes]
    if missing_texts:
        if prefix == "query":
            embed_queries = getattr(embedder, "embed_queries", None)
            vectors = (
                embed_queries(missing_texts)
                if embed_queries is not None
                else [embedder.embed_query(text) for text in missing_texts]
            )
        else:
            vectors = embedder.embed_passages(missing_texts)
        for text_hash, vector in zip(missing_hashes, vectors, strict=True):
            embeddings[text_hash] = vector
            session.add(TextEmbeddingCache(
                model_name=model_name,
                prefix=prefix,
                text_hash=text_hash,
                embedding=vector,
            ))
        session.flush()
    return [
        embeddings[hashlib.sha256(text.encode("utf-8")).hexdigest()]
        for text in masked_texts
    ]


class VectorStore(Protocol):
    def upsert(self, session: Session, record: CaseMemoryEmbedding) -> None: ...

    def search(
        self,
        session: Session,
        category_id: str,
        query_vector: Sequence[float],
    ) -> list[tuple[CaseMemoryEmbedding, float]]: ...


class SQLiteVectorStore:
    """Portable vector-store adapter; PostgreSQL/pgvector can implement this interface."""

    def upsert(self, session: Session, record: CaseMemoryEmbedding) -> None:
        existing = session.scalar(
            select(CaseMemoryEmbedding).where(
                CaseMemoryEmbedding.source_type == record.source_type,
                CaseMemoryEmbedding.source_id == record.source_id,
            )
        )
        if existing is None:
            session.add(record)
            return
        existing.category_id = record.category_id
        existing.masked_text = record.masked_text
        existing.embedding = record.embedding
        existing.resolution_text = record.resolution_text
        existing.days_taken = record.days_taken
        existing.feedback = record.feedback
        session.add(existing)

    def search(
        self,
        session: Session,
        category_id: str,
        query_vector: Sequence[float],
    ) -> list[tuple[CaseMemoryEmbedding, float]]:
        records = session.scalars(
            select(CaseMemoryEmbedding).where(
                CaseMemoryEmbedding.category_id == category_id,
            )
        ).all()
        return [
            (record, _cosine_similarity(query_vector, record.embedding))
            for record in records
        ]


_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {token.casefold() for token in _TOKEN_PATTERN.findall(text)}


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    cosine = sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)
    return max(0.0, min(1.0, cosine))


def _keyword_similarity(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def search_case_memory(
    session: Session,
    complaint_text: str,
    category_id: str,
    *,
    embedder: EmbeddingProvider | None,
    vector_store: VectorStore | None = None,
    limit: int = 5,
    minimum_score: float | None = None,
) -> list[dict]:
    safe_query = mask_text(complaint_text)
    store = vector_store or SQLiteVectorStore()
    visible_history_ids = select(History.grievance_id).where(
        History.sensitive.is_(False),
        History.identity_hiding.is_(False),
    )
    safe_records = session.scalars(
        select(CaseMemoryEmbedding).where(
            CaseMemoryEmbedding.category_id == category_id,
            CaseMemoryEmbedding.source_type == "history",
            CaseMemoryEmbedding.source_id.in_(visible_history_ids),
        )
    ).all()
    fallback = embedder is None
    minimum = (
        config.MEMORY_FALLBACK_MIN_SCORE
        if fallback and minimum_score is None
        else config.MEMORY_MIN_SCORE if minimum_score is None else minimum_score
    )
    if fallback:
        scored_records = [
            (record, _keyword_similarity(safe_query, record.masked_text))
            for record in safe_records
        ]
    else:
        query_vector = embed_texts_cached(
            session, [safe_query], prefix="query", embedder=embedder
        )[0]
        safe_keys = {
            (record.source_type, record.source_id) for record in safe_records
        }
        scored_records = [
            (record, score)
            for record, score in store.search(session, category_id, query_vector)
            if (record.source_type, record.source_id) in safe_keys
        ]

    matches = []
    for record, vector_score in scored_records:
        keyword_score = _keyword_similarity(safe_query, record.masked_text)
        score = (
            vector_score
            if fallback
            else 0.85 * vector_score + 0.15 * keyword_score
        )
        if score < minimum:
            continue
        shared_term_count = len(_tokens(safe_query) & _tokens(record.masked_text))
        rationale = (
            (
                f"LEXICAL FALLBACK; same category; keyword similarity {vector_score:.2f}; "
                if fallback
                else f"Same category; E5 semantic similarity {vector_score:.2f}; "
            )
            + f"{shared_term_count} shared terms."
        )
        case_id = record.source_id
        matches.append({
            "case_id": case_id,
            "source_type": record.source_type,
            "score": round(score, 4),
            "semantic_score": round(vector_score, 4),
            "matching_mode": "LEXICAL_FALLBACK" if fallback else "E5_EMBEDDING",
            "model_name": None if fallback else embedding_model_name(embedder),
            "why_matched": rationale,
            "resolution": (
                mask_text(record.resolution_text)
                if record.resolution_text else "No resolution recorded."
            ),
            "days_taken": record.days_taken,
            "feedback": mask_text(record.feedback) if record.feedback else "No feedback recorded.",
        })
    matches.sort(key=lambda item: item["score"], reverse=True)
    return matches[: max(0, limit)]
