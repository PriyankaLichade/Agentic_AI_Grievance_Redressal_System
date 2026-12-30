import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from sqlalchemy import or_, select, text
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

logger = logging.getLogger(__name__)
_INDIA_TIMEZONE = ZoneInfo("Asia/Kolkata")
_WORD_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def _normalise(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(_WORD_PATTERN.findall(value))


def _text_fingerprint(value: str) -> str:
    canonical = _normalise(mask_text(value))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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


@dataclass(frozen=True)
class _LocationContext:
    verified: bool
    identity: dict[str, str]
    locality: str
    taluka: str
    district: str
    value: str
    pincode: str
    landmark: str


@dataclass(frozen=True)
class _CandidateScore:
    score: float
    meaning: float
    location: float
    incident_time: float
    candidate: Grievance
    match_type: str
    location_verified: bool
    incident_time_precise: bool
    landmark_conflict: bool


def _location(case: Grievance) -> _LocationContext:
    value = case.location if isinstance(case.location, dict) else {}
    match = value.get("match") if isinstance(value.get("match"), dict) else {}
    identity: dict[str, str] = {}
    for key in (
        "lgd_code",
        "village_code",
        "locality_code",
        "ward_code",
        "taluka_lgd",
        "taluka_code",
        "district_code",
    ):
        item = match.get(key) or value.get(key)
        if item is not None and str(item).strip():
            identity[key] = _normalise(str(item))

    raw_value = value.get("value")
    raw_locality = value.get("locality") or value.get("village") or ""
    raw_taluka = value.get("taluka") or match.get("taluka") or ""
    raw_district = value.get("district") or match.get("district") or ""
    raw_landmark = value.get("landmark") or ""
    raw_pincode = match.get("pincode") or value.get("pincode") or ""
    return _LocationContext(
        verified=bool(value.get("verified"))
        and isinstance(raw_value, str)
        and bool(raw_value.strip()),
        identity=identity,
        locality=_normalise(str(raw_locality)),
        taluka=_normalise(str(raw_taluka)),
        district=_normalise(str(raw_district)),
        value=_normalise(str(raw_value)) if isinstance(raw_value, str) else "",
        pincode=_normalise(str(raw_pincode)),
        landmark=_normalise(str(raw_landmark)),
    )


def _compare_locations(
    left: _LocationContext,
    right: _LocationContext,
) -> tuple[bool, float, bool, bool]:
    both_verified = left.verified and right.verified
    if not both_verified:
        return False, 0.0, False, False

    for key in (
        "lgd_code",
        "village_code",
        "locality_code",
        "ward_code",
        "taluka_lgd",
        "taluka_code",
        "district_code",
    ):
        left_id = left.identity.get(key)
        right_id = right.identity.get(key)
        if left_id and right_id and left_id != right_id:
            return True, 0.0, True, False
    if left.pincode and right.pincode and left.pincode != right.pincode:
        return True, 0.0, True, False
    if left.taluka and right.taluka and left.taluka != right.taluka:
        return True, 0.0, True, False
    if left.district and right.district and left.district != right.district:
        return True, 0.0, True, False

    shared_identity = any(
        left.identity.get(key) == right.identity.get(key)
        for key in (
            "lgd_code",
            "village_code",
            "locality_code",
            "ward_code",
        )
        if key in left.identity.keys() & right.identity.keys()
    )
    same_text_location = (
        bool(left.value) and left.value == right.value
    ) or (
        bool(left.locality) and left.locality == right.locality
    )
    if not shared_identity and not same_text_location:
        return True, 0.0, True, False

    landmark_conflict = bool(
        left.landmark and right.landmark and left.landmark != right.landmark
    )
    return (
        False,
        0.75 if landmark_conflict else 1.0,
        True,
        landmark_conflict,
    )


def _reported_time(case: Grievance) -> tuple[datetime | None, str]:
    precision = case.reported_incident_time_precision or "unknown"
    if (
        precision not in {"date", "approximate", "exact"}
        or case.reported_incident_at is None
    ):
        return None, "unknown"
    return _aware(case.reported_incident_at), precision


def _time_context(
    left: Grievance,
    right: Grievance,
) -> tuple[bool, float, bool]:
    left_time, left_precision = _reported_time(left)
    right_time, right_precision = _reported_time(right)
    if left_time is None or right_time is None:
        return True, 0.0, False

    left_local = left_time.astimezone(_INDIA_TIMEZONE)
    right_local = right_time.astimezone(_INDIA_TIMEZONE)
    if left_precision == "date" or right_precision == "date":
        date_difference = abs((left_local.date() - right_local.date()).days)
        if date_difference > 1:
            return False, 0.0, False
        return True, 1.0 if date_difference == 0 else 0.5, False

    difference_hours = abs((left_time - right_time).total_seconds()) / 3600
    if left_precision == "exact" and right_precision == "exact":
        tolerance = config.DUPLICATE_INCIDENT_TIME_TOLERANCE_HOURS
        if difference_hours > tolerance:
            return False, 0.0, False
        auto_tolerance = config.DUPLICATE_INCIDENT_TIME_AUTO_TOLERANCE_MINUTES / 60
        return (
            True,
            max(0.0, 1.0 - difference_hours / tolerance),
            difference_hours <= auto_tolerance,
        )

    tolerance = config.DUPLICATE_APPROX_TIME_TOLERANCE_HOURS
    if difference_hours > tolerance:
        return False, 0.0, False
    return True, max(0.0, 1.0 - difference_hours / tolerance), False


def _new_incident(session: Session) -> Incident:
    incident = Incident()
    session.add(incident)
    session.flush()
    return incident


def _lock_candidate_scope(session: Session, category_id: str) -> None:
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:lock_key))"),
            {"lock_key": f"agent4:{category_id}"},
        )
    elif dialect == "sqlite":
        session.execute(
            text(
                "UPDATE categories SET category_id = category_id "
                "WHERE category_id = :category_id"
            ),
            {"category_id": category_id},
        )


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

    fingerprint = _text_fingerprint(grievance.original_text)
    grievance.duplicate_fingerprint = fingerprint
    session.add(grievance)
    if grievance.category_id:
        _lock_candidate_scope(session, grievance.category_id)

    lower_created = current_created - timedelta(days=config.DUPLICATE_WINDOW_DAYS)
    upper_created = current_created + timedelta(days=config.DUPLICATE_WINDOW_DAYS)
    candidate_windows = [Grievance.created_at.between(lower_created, upper_created)]
    current_reported_time, _ = _reported_time(grievance)
    if current_reported_time is not None:
        max_time_window = config.DUPLICATE_APPROX_TIME_TOLERANCE_HOURS
        event_window = timedelta(hours=max_time_window)
        candidate_windows.append(
            Grievance.reported_incident_at.between(
                current_reported_time - event_window,
                current_reported_time + event_window,
            )
        )

    base_query = select(Grievance).where(
        Grievance.id != grievance.id,
        Grievance.sensitive.is_(False),
        Grievance.category_id == grievance.category_id,
        or_(*candidate_windows),
    ).order_by(
        Grievance.incident_id.is_(None),
        Grievance.created_at.desc(),
    )
    candidates: list[Grievance] = []
    seen_candidate_ids: set[int] = set()
    if grievance.category_id:
        exact_candidates = session.scalars(
            base_query.where(Grievance.duplicate_fingerprint == fingerprint)
        ).all()
        semantic_candidates = session.scalars(
            base_query.where(
                or_(
                    Grievance.duplicate_fingerprint.is_(None),
                    Grievance.duplicate_fingerprint != fingerprint,
                )
            )
        ).all()
        for candidate in (*exact_candidates, *semantic_candidates):
            if candidate.id not in seen_candidate_ids:
                seen_candidate_ids.add(candidate.id)
                candidates.append(candidate)

    eligible: list[tuple[Grievance, str, float, bool, bool]] = []
    conflicting_location = False
    conflicting_time = False
    saw_exact_text = False
    for candidate in candidates:
        candidate_fingerprint = (
            candidate.duplicate_fingerprint
            or _text_fingerprint(candidate.original_text)
        )
        exact_text = candidate_fingerprint == fingerprint
        saw_exact_text = saw_exact_text or exact_text
        if candidate.duplicate_fingerprint is None:
            candidate.duplicate_fingerprint = candidate_fingerprint
            session.add(candidate)

        location_conflict, place, both_verified, landmark_conflict = (
            _compare_locations(_location(grievance), _location(candidate))
        )
        if location_conflict:
            conflicting_location = True
            continue
        time_compatible, incident_time_score, time_precise = _time_context(
            grievance, candidate
        )
        if not time_compatible:
            conflicting_time = True
            continue
        match_type = (
            "EXACT"
            if exact_text
            else "SEMANTIC"
        )
        eligible.append((
            candidate,
            match_type,
            incident_time_score,
            both_verified,
            time_precise,
        ))

    non_exact = [
        item for item in eligible if item[1] != "EXACT"
    ]
    meanings_by_id: dict[int, float] = {
        candidate.id: 1.0
        for candidate, match_type, _, _, _ in eligible
        if match_type == "EXACT"
    }
    if non_exact:
        try:
            meanings = _meaning_scores(
                session,
                grievance.original_text,
                [candidate.original_text for candidate, _, _, _, _ in non_exact],
                embedder,
            )
        except Exception as error:
            embedder = None
            embedding_error = type(error).__name__
            logger.warning(
                "duplicate_embedding_failed",
                extra={"error_type": embedding_error},
            )
            meanings = _meaning_scores(
                session,
                grievance.original_text,
                [candidate.original_text for candidate, _, _, _, _ in non_exact],
                None,
            )
        meanings_by_id.update({
            candidate.id: meaning
            for (candidate, _, _, _, _), meaning in zip(
                non_exact, meanings, strict=True
            )
        })

    ranked: list[_CandidateScore] = []
    current_location = _location(grievance)
    for candidate, match_type, incident_time_score, both_verified, time_precise in eligible:
        meaning = meanings_by_id[candidate.id]
        if (
            match_type != "EXACT"
            and embedder is not None
            and meaning < config.DUPLICATE_MEANING_MIN_SCORE
        ):
            continue

        _, place, _, landmark_conflict = _compare_locations(
            current_location, _location(candidate)
        )
        score = (
            config.DUPLICATE_MEANING_WEIGHT * meaning
            + config.DUPLICATE_LOCATION_WEIGHT * place
            + config.DUPLICATE_TIME_WEIGHT * incident_time_score
        )
        ranked.append(_CandidateScore(
            score=score,
            meaning=meaning,
            location=place,
            incident_time=incident_time_score,
            candidate=candidate,
            match_type=(
                match_type
                if match_type == "EXACT" or embedder is not None
                else "LEXICAL_FALLBACK"
            ),
            location_verified=both_verified,
            incident_time_precise=time_precise,
            landmark_conflict=landmark_conflict,
        ))

    ranked.sort(
        key=lambda item: (item.score, item.match_type == "EXACT"),
        reverse=True,
    )
    matched = ranked[0] if ranked else None

    suggestion_only_match = (
        matched is not None
        and (
            (
                not matched.location_verified
                or not matched.incident_time_precise
                or matched.landmark_conflict
                or matched.match_type == "LEXICAL_FALLBACK"
            )
            and matched.meaning >= (
                config.MEMORY_FALLBACK_MIN_SCORE
                if matched.match_type == "LEXICAL_FALLBACK"
                else config.DUPLICATE_MEANING_MIN_SCORE
            )
        )
    )
    if matched is None or (
        matched.score < config.DUPLICATE_REVIEW_SCORE
        and not suggestion_only_match
    ):
        incident = _new_incident(session)
        grievance.incident_id = incident.id
        status = "NEW_INCIDENT"
        matched_case_id = None
        score = meaning = place = time_score = 0.0
        match_type = "EXACT" if saw_exact_text else "NONE"
        location_verified = current_location.verified
        mode_label = (
            f"LEXICAL FALLBACK ({embedding_error or 'embedding unavailable'})"
            if embedder is None
            else f"E5 EMBEDDING ({embedding_model_name(embedder)})"
        )
        if conflicting_location:
            reason = "Verified location, administrative ID, or pincode conflicts with candidates."
        elif conflicting_time:
            reason = "Reported incident time conflicts with candidate incidents."
        else:
            reason = f"{mode_label}; no compatible candidate met the officer-review threshold."
    else:
        score = matched.score
        meaning = matched.meaning
        place = matched.location
        time_score = matched.incident_time
        candidate = matched.candidate
        matched_case_id = candidate.id
        match_type = matched.match_type
        location_verified = matched.location_verified
        mode_label = (
            "EXACT TEXT"
            if match_type == "EXACT"
            else f"LEXICAL FALLBACK ({embedding_error or 'embedding unavailable'})"
            if match_type == "LEXICAL_FALLBACK"
            else f"E5 EMBEDDING ({embedding_model_name(embedder)})"
        )
        if match_type == "LEXICAL_FALLBACK":
            incident = _new_incident(session)
            grievance.incident_id = incident.id
            status = "SUGGESTED"
            reason = (
                f"{mode_label}; heuristic lexical match is suggestion-only."
            )
        elif not location_verified:
            incident = _new_incident(session)
            grievance.incident_id = incident.id
            status = "SUGGESTED"
            reason = f"{mode_label}; missing or unverified location requires officer review."
        elif matched.landmark_conflict:
            incident = _new_incident(session)
            grievance.incident_id = incident.id
            status = "OFFICER_REVIEW"
            reason = f"{mode_label}; verified locality matches but landmarks conflict."
        elif not matched.incident_time_precise:
            incident = _new_incident(session)
            grievance.incident_id = incident.id
            status = "OFFICER_REVIEW"
            reason = (
                f"{mode_label}; incident time is unknown, approximate, or not "
                "sufficiently aligned for automatic grouping."
            )
        elif score >= config.DUPLICATE_GROUP_SCORE:
            incident = session.get(Incident, candidate.incident_id) if candidate.incident_id else None
            if incident is None:
                incident = _new_incident(session)
                candidate.incident_id = incident.id
                session.add(candidate)
            grievance.incident_id = incident.id
            status = "GROUPED"
            reason = (
                f"{mode_label}; category, verified location, and reported "
                "incident time are compatible; heuristic score meets the "
                "automatic grouping threshold."
            )
        else:
            incident = _new_incident(session)
            grievance.incident_id = incident.id
            status = "OFFICER_REVIEW"
            reason = (
                f"{mode_label}; compatible candidate is below the automatic "
                "grouping threshold."
            )

    assessment = DuplicateAssessment(
        grievance_id=grievance.id,
        incident_id=incident.id,
        matched_grievance_id=matched_case_id,
        status=status,
        match_type=match_type,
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
    if grievance.category_id:
        _lock_candidate_scope(session, grievance.category_id)
    assessment = session.get(DuplicateAssessment, grievance.id)
    incident = (
        session.get(Incident, grievance.incident_id)
        if grievance.incident_id is not None
        else None
    )
    if incident is not None:
        another_grievance_id = session.scalar(
            select(Grievance.id)
            .where(
                Grievance.incident_id == incident.id,
                Grievance.id != grievance.id,
            )
            .limit(1)
        )
        if another_grievance_id is not None:
            incident = None
    if incident is None:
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
    _lock_candidate_scope(session, grievance.category_id)
    location_conflict, place, both_verified, landmark_conflict = (
        _compare_locations(_location(grievance), _location(candidate))
    )
    if location_conflict or not both_verified:
        raise ValueError("Duplicate grouping requires the same verified place.")

    meaning = _meaning_scores(
        session, grievance.original_text, [candidate.original_text], embedder
    )[0]
    time_compatible, incident_time_score, _ = _time_context(grievance, candidate)
    if not time_compatible:
        incident_time_score = 0.0
    grievance.duplicate_fingerprint = _text_fingerprint(grievance.original_text)
    candidate.duplicate_fingerprint = _text_fingerprint(candidate.original_text)
    score = (
        config.DUPLICATE_MEANING_WEIGHT
        * meaning
        + config.DUPLICATE_LOCATION_WEIGHT * place
        + config.DUPLICATE_TIME_WEIGHT
        * incident_time_score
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
    assessment.match_type = (
        "EXACT"
        if grievance.duplicate_fingerprint == candidate.duplicate_fingerprint
        else "SEMANTIC"
        if embedder is not None
        else "LEXICAL_FALLBACK"
    )
    assessment.score = round(score, 4)
    assessment.meaning_score = round(meaning, 4)
    assessment.location_score = round(place, 4)
    assessment.time_score = round(incident_time_score, 4)
    assessment.location_verified = True
    assessment.reason = (
        "EXACT TEXT; officer manually grouped compatible reports."
        if assessment.match_type == "EXACT"
        else f"E5 EMBEDDING ({embedding_model_name(embedder)}); officer reviewed "
        "and grouped compatible reports."
        if embedder is not None
        else "LEXICAL FALLBACK; officer manually grouped compatible reports."
    )
    if landmark_conflict or not time_compatible:
        assessment.reason += (
            " Officer confirmation overrides uncertain landmark or incident-time context."
        )
    assessment.updated_at = datetime.now(timezone.utc)
    session.add_all([grievance, candidate, assessment])
    session.flush()
    return assessment
