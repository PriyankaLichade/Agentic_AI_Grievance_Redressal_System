"""Account-scoped citizen complaint history APIs."""

from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.auth import current_citizen, get_auth_db
from app.core.attachments import attachment_path, save_upload
from app.core.masking import mask_text
from app.db.models import (
    CaseAssignment,
    Category,
    CitizenComplaintOwnership,
    CitizenUser,
    ComplaintAttachment,
    Department,
    Grievance,
    AuditLog,
)

router = APIRouter(prefix="/api/complaints", tags=["citizen complaints"])


def _owned_complaint(db: Session, reference_no: str, user: CitizenUser) -> Grievance:
    complaint = db.scalar(select(Grievance).join(CitizenComplaintOwnership).where(
        Grievance.reference_no == reference_no,
        CitizenComplaintOwnership.user_id == user.id,
    ))
    if complaint is None:
        raise HTTPException(status_code=404, detail="Complaint not found.")
    return complaint


def _attachment_payload(row: ComplaintAttachment) -> dict:
    return {
        "id": row.id,
        "filename": row.original_filename,
        "media_type": row.media_type,
        "size_bytes": row.size_bytes,
        "created_at": row.created_at,
    }


@router.post("/{reference_no}/attachments", status_code=status.HTTP_201_CREATED)
async def upload_complaint_attachment(
    reference_no: str,
    file: UploadFile = File(...),
    user: CitizenUser = Depends(current_citizen),
    db: Session = Depends(get_auth_db),
):
    complaint = _owned_complaint(db, reference_no, user)
    key, media_type, size = await save_upload(file)
    safe_name = Path(file.filename or "evidence").name[:255] or "evidence"
    row = ComplaintAttachment(
        grievance_id=complaint.id,
        uploaded_by_user_id=user.id,
        original_filename=safe_name,
        media_type=media_type,
        size_bytes=size,
        storage_key=key,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _attachment_payload(row)


@router.get("/{reference_no}/attachments")
def list_complaint_attachments(
    reference_no: str,
    user: CitizenUser = Depends(current_citizen),
    db: Session = Depends(get_auth_db),
):
    complaint = _owned_complaint(db, reference_no, user)
    rows = db.scalars(
        select(ComplaintAttachment)
        .where(ComplaintAttachment.grievance_id == complaint.id)
        .order_by(ComplaintAttachment.created_at, ComplaintAttachment.id)
    ).all()
    return [_attachment_payload(row) for row in rows]


@router.get("/{reference_no}/attachments/{attachment_id}/content")
def download_complaint_attachment(
    reference_no: str,
    attachment_id: int,
    user: CitizenUser = Depends(current_citizen),
    db: Session = Depends(get_auth_db),
):
    complaint = _owned_complaint(db, reference_no, user)
    row = db.scalar(select(ComplaintAttachment).where(
        ComplaintAttachment.id == attachment_id,
        ComplaintAttachment.grievance_id == complaint.id,
    ))
    if row is None:
        raise HTTPException(status_code=404, detail="Attachment not found.")
    return FileResponse(
        attachment_path(row.storage_key),
        media_type=row.media_type,
        filename=row.original_filename,
        content_disposition_type="attachment",
        headers={"X-Content-Type-Options": "nosniff"},
    )


def _complaint_payload(db: Session, complaint: Grievance) -> dict:
    assignment = db.get(CaseAssignment, complaint.id)
    department = (
        db.get(Department, assignment.department_id)
        if assignment is not None and assignment.department_id else None
    )
    category = db.get(Category, complaint.category_id) if complaint.category_id else None
    return {
        "id": complaint.id,
        "reference_no": complaint.reference_no,
        "title": category.subcategory if category is not None else "Public service complaint",
        "summary": mask_text(complaint.original_text)[:500],
        "category_id": complaint.category_id,
        "status": complaint.status,
        "department_id": assignment.department_id if assignment else None,
        "department_name": department.department_name if department else None,
        "priority": assignment.priority if assignment else None,
        "due_at": assignment.due_at if assignment else None,
        "location": complaint.location,
        "created_at": complaint.created_at,
        "attachments": [
            _attachment_payload(row)
            for row in db.scalars(
                select(ComplaintAttachment)
                .where(ComplaintAttachment.grievance_id == complaint.id)
                .order_by(ComplaintAttachment.created_at, ComplaintAttachment.id)
            ).all()
        ],
        "timeline": [
            {
                "action": row.action,
                "timestamp": row.timestamp,
            }
            for row in db.scalars(
                select(AuditLog)
                .where(AuditLog.reference_no == complaint.reference_no)
                .order_by(AuditLog.timestamp, AuditLog.id)
            ).all()
        ],
    }


@router.get("")
def list_my_complaints(
    user: CitizenUser = Depends(current_citizen),
    db: Session = Depends(get_auth_db),
):
    rows = db.scalars(
        select(Grievance)
        .join(CitizenComplaintOwnership)
        .where(CitizenComplaintOwnership.user_id == user.id)
        .order_by(Grievance.created_at.desc(), Grievance.id.desc())
    ).all()
    return [_complaint_payload(db, complaint) for complaint in rows]


@router.get("/{reference_no}")
def get_my_complaint(
    reference_no: str,
    user: CitizenUser = Depends(current_citizen),
    db: Session = Depends(get_auth_db),
):
    complaint = db.scalar(select(Grievance).join(CitizenComplaintOwnership).where(
        Grievance.reference_no == reference_no,
        CitizenComplaintOwnership.user_id == user.id,
    ))
    if complaint is None:
        raise HTTPException(status_code=404, detail="Complaint not found.")
    return _complaint_payload(db, complaint)
