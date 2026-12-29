from app.agents.verification import (
    AttachmentMetadata,
    VerificationAgent,
    VerificationRequest,
)


def test_complete_text_without_flags_is_verified():
    result = VerificationAgent().verify(VerificationRequest(
        original_text="Water supply has stopped in Ward 12.",
        category_id="CAT-WATER",
        description="Water supply is unavailable.",
        location={"value": "Ward 12", "verified": True},
        confidence=0.95,
    ))

    assert result.status == "VERIFIED"
    assert result.human_review_required is False
    assert result.missing_information == []
    assert result.evidence_status == "NOT_PROVIDED"
    assert result.complaint_rejected is False


def test_missing_details_and_identifier_recommend_review_without_rejection():
    result = VerificationAgent().verify(VerificationRequest(
        original_text="Please contact me at citizen@example.org about this issue.",
        description=None,
        location=None,
        confidence=0.3,
    ))

    assert result.status == "HUMAN_REVIEW"
    assert result.human_review_required is True
    assert "description" in result.missing_information
    assert result.privacy_flags == ["IDENTIFIER_PRESENT"]
    assert result.complaint_rejected is False


def test_unsupported_attachment_metadata_is_flagged_for_officer_review():
    result = VerificationAgent().verify(VerificationRequest(
        original_text="A damaged public sign is near Ward 2.",
        category_id="CAT-ROADS",
        description="A public sign is damaged.",
        location={"value": "Ward 2", "verified": False},
        confidence=0.9,
        attachments=[AttachmentMetadata(
            filename="evidence.exe",
            media_type="application/x-msdownload",
            size_bytes=2048,
        )],
    ))

    assert result.status == "HUMAN_REVIEW"
    assert result.evidence_status == "METADATA_INVALID"
    assert "UNSUPPORTED_MEDIA_TYPE" in result.attachment_warnings
    assert result.complaint_rejected is False
