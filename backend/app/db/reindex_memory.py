"""Rebuild derived, masked history embeddings. Run: python -m app.db.reindex_memory"""
from datetime import date, datetime, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core import config
from app.core.masking import MASKING_POLICY_VERSION, mask_text
from app.core.memory import (
    EmbeddingProvider,
    embed_texts_cached,
    embedding_model_name,
    get_local_e5_embedder,
)
from app.db.models import (
    Base,
    CaseMemoryEmbedding,
    History,
    MemoryIndexState,
    TextEmbeddingCache,
)


def _index_signature(embedder: EmbeddingProvider) -> str:
    return f"{embedding_model_name(embedder)}|{MASKING_POLICY_VERSION}"


def _text_field(data: dict, *keys: str) -> str:
    for key in keys:
        value = data.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _days_taken(submission_date: date, resolution_date: date | None) -> int | None:
    if resolution_date is None:
        return None
    return max(0, (resolution_date - submission_date).days)


def reindex_history(session: Session, embedder: EmbeddingProvider) -> int:
    signature = _index_signature(embedder)
    index_state = session.get(MemoryIndexState, 1)
    if index_state is None or index_state.model_name != signature:
        session.execute(delete(TextEmbeddingCache))

    histories = session.scalars(
        select(History).where(
            History.sensitive.is_(False),
            History.identity_hiding.is_(False),
        ).order_by(History.grievance_id)
    ).all()
    documents = [mask_text(row.complaint_text) for row in histories]
    vectors = embed_texts_cached(
        session, documents, prefix="passage", embedder=embedder
    ) if documents else []

    session.execute(
        delete(CaseMemoryEmbedding).where(CaseMemoryEmbedding.source_type == "history")
    )
    for history, masked_text, vector in zip(histories, documents, vectors):
        resolution = mask_text(_text_field(
            history.data, "resolution_text", "resolution", "resolution_remarks"
        ))
        feedback = mask_text(_text_field(
            history.data, "citizen_feedback", "feedback", "feedback_text"
        ))
        session.add(CaseMemoryEmbedding(
            source_type="history",
            source_id=history.grievance_id,
            category_id=history.category_id,
            masked_text=masked_text,
            embedding=vector,
            resolution_text=resolution,
            days_taken=_days_taken(history.submission_date, history.resolution_date),
            feedback=feedback,
        ))
    if index_state is None:
        index_state = MemoryIndexState(
            id=1,
            model_name=signature,
        )
    else:
        index_state.model_name = signature
        index_state.indexed_at = datetime.now(timezone.utc)
    session.add(index_state)
    session.commit()
    return len(histories)


def ensure_history_index_current(session: Session, embedder: EmbeddingProvider) -> bool:
    state = session.get(MemoryIndexState, 1)
    if state and state.model_name == _index_signature(embedder):
        return False
    reindex_history(session, embedder)
    return True


def main() -> None:
    from app.db.session import SessionLocal, engine

    Base.metadata.create_all(engine)
    embedder = get_local_e5_embedder(config.MEMORY_EMBEDDING_MODEL)
    with SessionLocal() as session:
        count = reindex_history(session, embedder)
    print(
        f"Re-indexed {count} non-sensitive historical cases "
        f"with model {embedding_model_name(embedder)}."
    )


if __name__ == "__main__":
    main()
