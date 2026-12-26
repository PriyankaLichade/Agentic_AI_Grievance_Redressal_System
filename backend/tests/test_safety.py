import pytest

from app.core.safety import has_immediate_danger, screen_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I want to die.", "SELF_HARM"),
        ("मला वाचवा", "IMMEDIATE_DANGER"),
        ("मुझे बचाओ", "IMMEDIATE_DANGER"),
        ("marna chahta hu", "SELF_HARM"),
        ("mala maranyachi dhamki", "VIOLENCE_THREAT"),
        ("jaan se maarne ki dhamki", "VIOLENCE_THREAT"),
    ],
)
def test_safety_screen_detects_supported_languages_and_romanised_text(text, expected):
    assert expected in screen_text(text)


def test_safety_screen_returns_each_distinct_signal_once():
    assert screen_text("I will kill you; I am in danger.") == [
        "VIOLENCE_THREAT",
        "IMMEDIATE_DANGER",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sexual harassment at work", "SENSITIVE_HARASSMENT"),
        ("जाति के आधार पर भेदभाव", "SENSITIVE_DISCRIMINATION"),
        ("घरगुती हिंसा", "SENSITIVE_ABUSE"),
        ("bachche ki suraksha", "SENSITIVE_CHILD_PROTECTION"),
        ("I want to die", "SELF_HARM"),
        ("अधिकाऱ्याने लाच मागितली", "SENSITIVE_CORRUPTION"),
        ("चिकित्सा रिकॉर्ड", "SENSITIVE_PRIVATE_HEALTH"),
    ],
)
def test_sensitive_keywords_raise_non_emergency_signals(text, expected):
    flags = screen_text(text)

    assert expected in flags
    assert not has_immediate_danger(flags)


@pytest.mark.parametrize(
    "text",
    [
        "The streetlight is not working in Test Ward 7.",
        "टेस्ट वार्ड 7 में पानी की आपूर्ति नहीं हो रही है।",
        "टेस्ट वार्ड 7 मधील रस्ता दुरुस्त करावा.",
        "test ward 7 me paani ki supply nahi aa rahi hai",
    ],
)
def test_ordinary_service_complaints_have_no_keyword_safety_flags(text):
    assert screen_text(text) == []


@pytest.mark.parametrize("text", ["", "   ", None])
def test_safety_screen_ignores_empty_or_non_text_inputs(text):
    assert screen_text(text) == []
