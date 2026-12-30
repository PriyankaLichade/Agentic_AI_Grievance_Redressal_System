import base64
import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import EvidenceComparison, RepairEvidence

UPLOAD_DIR = Path(__file__).resolve().parents[3] / "uploads"


def _decode_image(payload: str) -> bytes:
    if payload.startswith("data:"):
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload)


def store_evidence(
    session: Session,
    *,
    grievance_id: int,
    submitted_by: str,
    evidence_type: str,
    file_name: str,
    mime_type: str,
    payload: str,
    gps_lat: float | None,
    gps_lon: float | None,
    captured_at: datetime | None,
) -> RepairEvidence:
    raw = _decode_image(payload)
    digest = hashlib.sha256(raw).hexdigest()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    storage_ref = UPLOAD_DIR / f"{digest}_{Path(file_name).name}"
    if not storage_ref.exists():
        storage_ref.write_bytes(raw)

    perceptual_hash = None
    try:
        from PIL import Image
        import imagehash
        with Image.open(storage_ref) as image:
            perceptual_hash = str(imagehash.phash(image.convert("RGB")))
    except Exception:
        perceptual_hash = None

    evidence = RepairEvidence(
        grievance_id=grievance_id,
        submitted_by=submitted_by,
        evidence_type=evidence_type,
        file_name=Path(file_name).name,
        mime_type=mime_type,
        sha256=digest,
        perceptual_hash=perceptual_hash,
        gps_lat=gps_lat,
        gps_lon=gps_lon,
        captured_at=captured_at,
        storage_ref=str(storage_ref),
    )
    session.add(evidence)
    session.flush()
    return evidence


def _hamming(left: str | None, right: str | None) -> int | None:
    if not left or not right or len(left) != len(right):
        return None
    return sum(bit1 != bit2 for bit1, bit2 in zip(left, right))


def _gps_distance_km(
    lat1: float | None,
    lon1: float | None,
    lat2: float | None,
    lon2: float | None,
) -> float | None:
    if None in (lat1, lon1, lat2, lon2):
        return None
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compare_evidence(
    session: Session,
    *,
    grievance_id: int,
    original_evidence_id: int,
    submitted_evidence_id: int,
) -> EvidenceComparison:
    original = session.get(RepairEvidence, original_evidence_id)
    submitted = session.get(RepairEvidence, submitted_evidence_id)
    if original is None or submitted is None:
        raise ValueError("Evidence record not found.")
    if original.grievance_id != grievance_id or submitted.grievance_id != grievance_id:
        raise ValueError("Evidence must belong to the same grievance.")

    matched: list[str] = []
    suspicious: list[str] = []
    uncertain: list[str] = []

    if original.sha256 == submitted.sha256:
        suspicious.append("Exact reused photograph detected.")
    hamming = _hamming(original.perceptual_hash, submitted.perceptual_hash)
    if hamming is not None:
        if hamming <= 5:
            matched.append(f"Perceptual image similarity detected (hash distance {hamming}).")
            suspicious.append("The officer image may be an unchanged or cropped copy.") if hamming <= 2 else None
        elif hamming <= 12:
            uncertain.append(f"Partial visual similarity is uncertain (hash distance {hamming}).")
        else:
            uncertain.append("Perceptual similarity could not confirm a clear match.")

    distance = _gps_distance_km(
        original.gps_lat, original.gps_lon, submitted.gps_lat, submitted.gps_lon
    )
    if distance is None:
        uncertain.append("GPS location or one coordinate was unavailable.")
    elif distance <= 0.25:
        matched.append("GPS locations are close to the same area.")
    elif distance <= 2.0:
        uncertain.append(f"GPS locations differ by approximately {distance:.2f} km.")
    else:
        suspicious.append(f"GPS locations differ by approximately {distance:.2f} km.")

    if original.captured_at is None or submitted.captured_at is None:
        uncertain.append("A capture timestamp was missing.")
    else:
        original_time = original.captured_at
        submitted_time = submitted.captured_at
        if original_time.tzinfo is None:
            original_time = original_time.replace(tzinfo=timezone.utc)
        if submitted_time.tzinfo is None:
            submitted_time = submitted_time.replace(tzinfo=timezone.utc)
        if submitted_time <= original_time:
            suspicious.append("Submitted evidence timestamp is not after the original complaint evidence.")
        else:
            matched.append("Submitted evidence has a later capture timestamp.")

    if suspicious:
        assessment = "DOUBTFUL"
        confidence = 0.35
    elif uncertain:
        assessment = "UNCERTAIN"
        confidence = 0.55
    elif matched:
        assessment = "MATCHED"
        confidence = 0.75
    else:
        assessment = "UNCERTAIN"
        confidence = 0.5

    explanation = (
        "Automated evidence comparison indicates "
        f"{assessment.lower()} evidence. This is a review aid, not proof of repair or fraud."
    )
    comparison = EvidenceComparison(
        grievance_id=grievance_id,
        original_evidence_id=original_evidence_id,
        submitted_evidence_id=submitted_evidence_id,
        assessment=assessment,
        confidence=confidence,
        matched_signals=matched,
        suspicious_signals=suspicious,
        uncertain_signals=uncertain,
        explanation=explanation,
    )
    session.add(comparison)
    session.flush()
    return comparison
