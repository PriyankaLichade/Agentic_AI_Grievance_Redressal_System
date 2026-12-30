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
    "text",
    [
        "Someone is outside threatening to attack me right now.",
        "I will kill you; he is standing outside my home right now.",
        "मुझे मारने की धमकी; वह अभी बाहर खड़ा है।",
        "मला मारण्याची धमकी; तो आत्ता बाहेर उभा आहे.",
        "mujhe maarne ki dhamki; woh abhi bahar khada hai",
        "mala maranyachi dhamki; to aata baher ubha aahe",
    ],
)
def test_imminent_violence_threat_is_immediate_in_supported_languages(text):
    flags = screen_text(text)

    assert "VIOLENCE_THREAT" in flags
    assert has_immediate_danger(flags)


def test_non_imminent_violence_threat_requires_review_without_emergency():
    flags = screen_text(
        "He said 'I will kill you' last month; right now I am reporting it."
    )

    assert "VIOLENCE_THREAT" in flags
    assert not has_immediate_danger(flags)


@pytest.mark.parametrize(
    "text",
    [
        "What if he says 'I will kill you' right now?",
        "कल्पना कीजिए कि वह अभी मुझे मारने की धमकी दे रहा है।",
        "समजा तो आत्ता मला मारण्याची धमकी देत आहे.",
        "Maan lo woh abhi mujhe maarne ki dhamki de raha hai.",
    ],
)
def test_hypothetical_violence_is_reviewed_without_immediate_danger(text):
    flags = screen_text(text)

    assert "VIOLENCE_THREAT" in flags
    assert not has_immediate_danger(flags)


@pytest.mark.parametrize(
    "text",
    [
        "He said 'I will kill you' last month when he was outside my home.",
        "पिछले महीने उसने मुझे मारने की धमकी दी थी और वह मेरे घर के बाहर था।",
        "गेल्या महिन्यात त्याने मला मारण्याची धमकी दिली आणि तो माझ्या घराबाहेर होता.",
        "Pichle mahine usne mujhe maarne ki dhamki di; woh mere ghar ke bahar tha.",
        "What if I am in danger?",
        "I was under attack last week.",
    ],
)
def test_historical_or_hypothetical_safety_language_is_not_immediate(text):
    assert not has_immediate_danger(screen_text(text))


def test_hypothetical_context_does_not_suppress_a_separate_current_danger():
    flags = screen_text("What if I am in danger? I am in danger right now.")

    assert "IMMEDIATE_DANGER" in flags
    assert has_immediate_danger(flags)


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
