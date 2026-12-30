import pytest

from app.core.masking import mask_text


def test_masks_phone_email_and_aadhaar_like_numbers():
    original = (
        "Call 98765-43210 or +91 91234 56789 or +1 (202) 555-0184, "
        "email help@example.org, "
        "Aadhaar 1234 5678 9012."
    )

    masked = mask_text(original)

    assert "[REDACTED_PHONE]" in masked
    assert "202" not in masked
    assert "[REDACTED_EMAIL]" in masked
    assert "[REDACTED_AADHAAR]" in masked
    assert "98765" not in masked
    assert "help@example.org" not in masked
    assert "1234 5678 9012" not in masked


def test_masks_indic_phone_and_aadhaar_digits_without_matching_embedded_ids():
    source = "फोन +९१ ९८७६५ ४३२१०, आधार १२३४ ५६७८ ९०१२, meter ID 1234567890."

    masked = mask_text(source)

    assert "[REDACTED_PHONE]" in masked
    assert "[REDACTED_AADHAAR]" in masked
    assert "९८७६५" not in masked
    assert "१२३४ ५६७८ ९०१२" not in masked
    assert "1234567890" in masked


@pytest.mark.parametrize(
    ("source", "private_name"),
    [
        ("My name is Priya Sharma. Water is unavailable.", "Priya Sharma"),
        ("मेरा नाम अनिल कुमार है। पानी उपलब्ध नहीं है।", "अनिल कुमार"),
        ("माझं नाव सीमा पाटील आहे। पाणीपुरवठा बंद आहे।", "सीमा पाटील"),
        ("Mera naam Asha Kulkarni hai. Pani nahi aa raha.", "Asha Kulkarni"),
    ],
)
def test_masks_explicitly_labeled_names_in_supported_languages(source, private_name):
    masked = mask_text(source)

    assert "[REDACTED_NAME]" in masked
    assert private_name not in masked
    assert any(word in masked for word in ("Water", "पानी", "पाणीपुरवठा", "Pani"))


@pytest.mark.parametrize(
    ("source", "private_name"),
    [
        ("I am Priya Sharma from Ward 12. Water is unavailable.", "Priya Sharma"),
        ("मैं अनिल कुमार हूँ।", "अनिल कुमार"),
        ("अनिल कुमार ने पानी की शिकायत की।", "अनिल कुमार"),
        ("सीमा पाटील यांनी पाणीपुरवठ्याची तक्रार केली।", "सीमा पाटील"),
        ("मी सीमा पाटील आहे।", "सीमा पाटील"),
        ("Main Asha Kulkarni hoon. Pani nahi aa raha.", "Asha Kulkarni"),
        ("Priya Sharma reported a water outage in Ward 12.", "Priya Sharma"),
        ("Ramesh Patil ne report ki.", "Ramesh Patil"),
    ],
)
def test_masks_contextually_identifiable_names_without_name_labels(
    source, private_name
):
    masked = mask_text(source)

    assert "[REDACTED_NAME]" in masked
    assert private_name not in masked


@pytest.mark.parametrize(
    ("source", "private_detail", "civic_detail"),
    [
        (
            "My home address is 42 Cedar Road, Ward 12, Pune. Water outage near "
            "Ward 12 on Main Road.",
            "42 Cedar Road",
            "Ward 12 on Main Road",
        ),
        (
            "मेरा घर का पता मकान नंबर १२, वार्ड ५, पुणे। पानी की समस्या वार्ड ५ में है।",
            "मकान नंबर १२",
            "वार्ड ५",
        ),
        (
            "माझ्या घराचा पत्ता घर नं. ४२, वॉर्ड ७, पुणे। पाणीपुरवठा बंद आहे।",
            "घर नं. ४२",
            "वॉर्ड ७",
        ),
        (
            "Mera ghar ka pata house no 23, Ward 8, Pune. Pani nahi aa raha.",
            "house no 23",
            "Ward 8",
        ),
    ],
)
def test_masks_explicit_residential_details_and_preserves_civic_context(
    source, private_detail, civic_detail
):
    masked = mask_text(source)

    assert "[REDACTED_ADDRESS]" in masked
    assert private_detail not in masked
    assert civic_detail in masked
    assert any(word in masked for word in ("Water", "पानी", "पाणीपुरवठा", "Pani"))


def test_preserves_civic_locations_without_claiming_general_name_detection():
    civic_complaint = (
        "Water leak near Ward 12, Main Road, Village Khed, old school landmark."
    )
    assert mask_text(civic_complaint) == civic_complaint
    assert mask_text("Person Example, Main Street") == "Person Example, Main Street"
    assert mask_text("Village Khed reported a water outage.") == (
        "Village Khed reported a water outage."
    )


def test_masks_unlabeled_residential_street_details_but_preserves_civic_roads():
    source = (
        "Water outage at 42 Cedar Road, Flat B-12 in Ward 7. "
        "The residence is 18, Lake View Street. "
        "The public route is Route 66 Main Road in Village Khed."
    )

    masked = mask_text(source)

    assert "42 Cedar Road" not in masked
    assert "Flat B-12" not in masked
    assert "18, Lake View Street" not in masked
    assert "Ward 7" in masked
    assert "Route 66 Main Road" in masked
    assert "Village Khed" in masked
    assert "Water outage" in masked


def test_does_not_mask_non_phone_numeric_ids_or_unlabeled_civic_context():
    source = "Meter ID 1234567890. Ward 12, Main Road, Village Khed."

    assert mask_text(source) == source


def test_invalid_masking_input_fails_closed():
    with pytest.raises(TypeError, match="requires text input"):
        mask_text(None)
