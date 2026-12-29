"""Account-scoped citizen complaint history APIs."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.auth import current_citizen, get_auth_db
from app.core.masking import mask_text
from app.db.models import (
    CaseAssignment,
    Category,
    CitizenComplaintOwnership,
    CitizenUser,
    Department,
    Grievance,
    AuditLog,
)

router = APIRouter(prefix="/api/complaints", tags=["citizen complaints"])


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
