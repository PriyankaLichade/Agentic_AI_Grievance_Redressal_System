import re
import unicodedata
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import config
from app.core.masking import mask_text
from app.core.memory import (
    EmbeddingProvider,
    _cosine_similarity,
    embed_texts_cached,
    embedding_model_name,
)
from app.db.models import DuplicateAssessment, Grievance, Incident


def _normalise(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", value, re.UNICODE))


def _lexical_score(left: str, right: str) -> float:
    left_tokens = set(_normalise(mask_text(left)).split())
    right_tokens = set(_normalise(mask_text(right)).split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _meaning_scores(
    session: Session,
    complaint: str,
    candidate_texts: list[str],
    embedder: EmbeddingProvider | None,
) -> list[float]:
    if not candidate_texts:
        return []
    if embedder is None:
        return [_lexical_score(complaint, text) for text in candidate_texts]
    query_vector = embed_texts_cached(
        session, [complaint], prefix="query", embedder=embedder
    )[0]
    candidate_vectors = embed_texts_cached(
        session, candidate_texts, prefix="passage", embedder=embedder
    )
    return [
        _cosine_similarity(query_vector, vector)
        for vector in candidate_vectors
    ]


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def _location(case: Grievance) -> tuple[str | None, bool]:
    value = case.location if isinstance(case.location, dict) else {}
    location = value.get("value")
    verified = bool(value.get("verified")) and isinstance(location, str) and bool(location.strip())
    return (_normalise(location) if isinstance(location, str) else None, verified)


def _new_incident(session: Session) -> Incident:
    incident = Incident()
    session.add(incident)
    session.flush()
    return incident


def assess_duplicate(
    session: Session,
    grievance: Grievance,
    *,
    embedder: EmbeddingProvider | None = None,
    embedding_error: str | None = None,
    now: datetime | None = None,
) -> DuplicateAssessment:
    current_time = _aware(now or datetime.now(timezone.utc))
    current_created = _aware(grievance.created_at or current_time)
    current_location, current_location_verified = _location(grievance)

    if grievance.sensitive:
        incident = _new_incident(session)
        grievance.incident_id = incident.id
        assessment = DuplicateAssessment(
            grievance_id=grievance.id,
            incident_id=incident.id,
            status="EXCLUDED_SENSITIVE",
            reason="Sensitive cases are excluded from duplicate matching.",
        )
        session.add(grievance)
        session.add(assessment)
        session.flush()
        return assessment

    candidates = session.scalars(
        select(Grievance).where(
            Grievance.id != grievance.id,
            Grievance.sensitive.is_(False),
            Grievance.category_id == grievance.category_id,
            Grievance.category_id.is_not(None),
        )
    ).all() if grievance.category_id else []

    eligible: list[tuple[Grievance, float, bool]] = []
    for candidate in candidates:
        created = _aware(candidate.created_at)
        age_days = abs((current_created - created).total_seconds()) / 86400
        if age_days > config.DUPLICATE_WINDOW_DAYS:
            continue

        candidate_location, candidate_location_verified = _location(candidate)
        both_verified = current_location_verified and candidate_location_verified
        if (
            both_verified
            and current_location != candidate_location
        ):
            continue
        eligible.append((candidate, age_days, both_verified))

    try:
        meanings = _meaning_scores(
            session,
            grievance.original_text,
            [candidate.original_text for candidate, _, _ in eligible],
            embedder,
        )
    except Exception as error:
        embedder = None
        embedding_error = type(error).__name__
        meanings = _meaning_scores(
            session,
            grievance.original_text,
            [candidate.original_text for candidate, _, _ in eligible],
            None,
        )
    ranked: list[tuple[float, float, float, float, Grievance, bool]] = []
    for (candidate, age_days, both_verified), meaning in zip(
        eligible, meanings, strict=True
    ):
        if embedder is not None and meaning < config.DUPLICATE_MEANING_MIN_SCORE:
            continue
        place = 1.0 if both_verified else 0.0
        time_score = max(0.0, 1.0 - age_days / config.DUPLICATE_WINDOW_DAYS)
        score = (
            config.DUPLICATE_MEANING_WEIGHT * meaning
            + config.DUPLICATE_LOCATION_WEIGHT * place
            + config.DUPLICATE_TIME_WEIGHT * time_score
        )
        ranked.append((score, meaning, place, time_score, candidate, both_verified))

    ranked.sort(key=lambda row: row[0], reverse=True)
    matched = ranked[0] if ranked else None

    suggestion_only_match = (
        matched is not None
        and not matched[5]
        and matched[1] >= config.DUPLICATE_MEANING_MIN_SCORE
    )
    if matched is None or (
        matched[0] < config.DUPLICATE_REVIEW_SCORE
        and not suggestion_only_match
    ):
        incident = _new_incident(session)
        grievance.incident_id = incident.id
        status = "NEW_INCIDENT"
        matched_case_id = None
        score = meaning = place = time_score = 0.0
        location_verified = current_location_verified
        mode_label = (
            f"LEXICAL FALLBACK ({embedding_error or 'embedding unavailable'})"
            if embedder is None
            else f"E5 EMBEDDING ({embedding_model_name(embedder)})"
        )
        reason = (
            f"{mode_label}; no compatible case met the calibrated duplicate "
            "review score."
        )
    else:
        score, meaning, place, time_score, candidate, location_verified = matched
        matched_case_id = candidate.id
        fallback = embedder is None
        mode_label = (
            f"LEXICAL FALLBACK ({embedding_error or 'embedding unavailable'})"
            if fallback
            else f"E5 EMBEDDING ({embedding_model_name(embedder)})"
        )
        fallback_reason = (
            f"{mode_label}; " if fallback else f"{mode_label}; "
        )
        if fallback:
            incident = _new_incident(session)
            grievance.incident_id = incident.id
            status = "SUGGESTED"
            reason = (
                f"{fallback_reason}Possible duplicate only; embedding matching is "
                "unavailable, so automatic grouping is disabled."
            )
        elif not location_verified:
            incident = _new_incident(session)
            grievance.incident_id = incident.id
            status = "SUGGESTED"
            reason = "Possible duplicate only; unverified location prevents auto-grouping."
        elif score >= config.DUPLICATE_GROUP_SCORE:
            incident = session.get(Incident, candidate.incident_id) if candidate.incident_id else None
            if incident is None:
                incident = _new_incident(session)
                candidate.incident_id = incident.id
                session.add(candidate)
            grievance.incident_id = incident.id
            status = "GROUPED"
            reason = (
                f"{mode_label}; compatible category, verified place, and time "
                "window; score meets calibrated grouping threshold."
            )
        else:
            incident = _new_incident(session)
            grievance.incident_id = incident.id
            status = "OFFICER_REVIEW"
            reason = (
                f"{mode_label}; compatible candidate meets calibrated officer-review score, "
                "below the calibrated auto-group threshold."
            )

    assessment = DuplicateAssessment(
        grievance_id=grievance.id,
        incident_id=incident.id,
        matched_grievance_id=matched_case_id,
        status=status,
        score=round(score, 4),
        meaning_score=round(meaning, 4),
        location_score=round(place, 4),
        time_score=round(time_score, 4),
        location_verified=location_verified,
        reason=reason,
        updated_at=current_time,
    )
    session.add_all([grievance, assessment])
    session.flush()
    return assessment


def ungroup_case(session: Session, grievance: Grievance) -> DuplicateAssessment:
    assessment = session.get(DuplicateAssessment, grievance.id)
    incident = _new_incident(session)
    grievance.incident_id = incident.id
    if assessment is None:
        assessment = DuplicateAssessment(
            grievance_id=grievance.id,
            incident_id=incident.id,
            status="UNGROUPED",
            reason="Officer separated this case into its own incident.",
        )
    else:
        assessment.incident_id = incident.id
        assessment.status = "UNGROUPED"
        assessment.reason = "Officer separated this case into its own incident."
        assessment.updated_at = datetime.now(timezone.utc)
    session.add_all([grievance, assessment])
    session.flush()
    return assessment


def group_case_with_candidate(
    session: Session,
    grievance: Grievance,
    candidate: Grievance,
    *,
    embedder: EmbeddingProvider | None = None,
) -> DuplicateAssessment:
    if grievance.sensitive or candidate.sensitive:
        raise ValueError("Sensitive cases cannot be duplicate-grouped.")
    if not grievance.category_id or grievance.category_id != candidate.category_id:
        raise ValueError("Duplicate grouping requires the same category.")
    current_location, current_verified = _location(grievance)
    candidate_location, candidate_verified = _location(candidate)
    if not current_verified or not candidate_verified or current_location != candidate_location:
        raise ValueError("Duplicate grouping requires the same verified place.")
    age_days = abs(
        (_aware(grievance.created_at) - _aware(candidate.created_at)).total_seconds()
    ) / 86400
    if age_days > config.DUPLICATE_WINDOW_DAYS:
        raise ValueError("Duplicate grouping is outside the configured time window.")

    meaning = _meaning_scores(
        session, grievance.original_text, [candidate.original_text], embedder
    )[0]
    score = (
        config.DUPLICATE_MEANING_WEIGHT
        * meaning
        + config.DUPLICATE_LOCATION_WEIGHT
        + config.DUPLICATE_TIME_WEIGHT
        * max(0.0, 1.0 - age_days / config.DUPLICATE_WINDOW_DAYS)
    )
    if score < config.DUPLICATE_REVIEW_SCORE:
        raise ValueError("Duplicate grouping requires at least the officer-review score.")
    incident = session.get(Incident, candidate.incident_id) if candidate.incident_id else None
    if incident is None:
        incident = _new_incident(session)
        candidate.incident_id = incident.id
        session.add(candidate)
    grievance.incident_id = incident.id

    assessment = session.get(DuplicateAssessment, grievance.id)
    if assessment is None:
        assessment = DuplicateAssessment(
            grievance_id=grievance.id,
            incident_id=incident.id,
            matched_grievance_id=candidate.id,
        )
    assessment.incident_id = incident.id
    assessment.matched_grievance_id = candidate.id
    assessment.status = "GROUPED"
    assessment.score = round(score, 4)
    assessment.meaning_score = round(meaning, 4)
    assessment.location_score = 1.0
    assessment.time_score = round(
        max(0.0, 1.0 - age_days / config.DUPLICATE_WINDOW_DAYS), 4
    )
    assessment.location_verified = True
    assessment.reason = (
        f"E5 EMBEDDING ({embedding_model_name(embedder)}); officer reviewed "
        "and grouped compatible reports."
        if embedder is not None
        else "LEXICAL FALLBACK; officer manually grouped compatible reports."
    )
    assessment.updated_at = datetime.now(timezone.utc)
    session.add_all([grievance, assessment])
    session.flush()
    return assessment
