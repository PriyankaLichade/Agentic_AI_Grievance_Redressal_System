from app.core.masking import mask_text


def test_masks_phone_email_and_aadhaar_like_numbers():
    original = (
        "Call 98765-43210 or +91 91234 56789, email help@example.org, "
        "Aadhaar 1234 5678 9012."
    )

    masked = mask_text(original)

    assert "[REDACTED_PHONE]" in masked
    assert "[REDACTED_EMAIL]" in masked
    assert "[REDACTED_AADHAAR]" in masked
    assert "98765" not in masked
    assert "help@example.org" not in masked
    assert "1234 5678 9012" not in masked


def test_does_not_claim_to_mask_names_or_addresses():
    assert mask_text("Person Example, Main Street") == "Person Example, Main Street"
