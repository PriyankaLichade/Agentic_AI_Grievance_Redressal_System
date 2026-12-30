import json
import re
import unicodedata
from pathlib import Path

_KEYWORD_FILE = Path(__file__).with_name("safety_keywords.json")
with _KEYWORD_FILE.open(encoding="utf-8") as keyword_file:
    _KEYWORDS: dict[str, list[str]] = json.load(keyword_file)

IMMEDIATE_DANGER_FLAGS = frozenset({"IMMEDIATE_DANGER", "LLM_DANGER"})
SENSITIVE_MATTER_FLAGS = frozenset({
    "LLM_SENSITIVE",
    "LLM_SENSITIVE_UNVERIFIED",
    "SELF_HARM",
    "VIOLENCE_THREAT",
})
_IMMINENT_VIOLENCE_CUES = (
    "kill you right now",
    "kill me right now",
    "attack me right now",
    "threatening me right now",
    "at my door",
    "outside my door",
    "outside my house",
    "outside my home",
    "coming to attack me",
    "coming to kill me",
    "standing outside my home",
    "अभी मुझे मारने",
    "मुझे अभी मारने",
    "अभी मारने की धमकी",
    "मेरे घर के बाहर",
    "दरवाजे पर",
    "दरवाज़े पर",
    "अभी बाहर खड़ा",
    "आत्ता मला मारण्याची",
    "आत्ता मारण्याची धमकी",
    "माझ्या घराबाहेर",
    "दारात उभा",
    "आत्ता बाहेर उभा",
    "abhi mujhe maarne",
    "mujhe abhi maarne",
    "abhi maarne ki dhamki",
    "mere ghar ke bahar",
    "darwaze par",
    "abhi bahar khada",
    "aata mala maranyachi",
    "ata maranyachi dhamki",
    "majhya gharabaher",
    "darata ubha",
    "aata baher ubha",
)
_HYPOTHETICAL_CONTEXTS = (
    "hypothetically",
    "what if",
    "suppose",
    "imagine",
    "in a story",
    "fictional",
    "मान लीजिए",
    "कल्पना कीजिए",
    "कल्पना करो",
    "समजा",
    "कल्पित",
    "maan lo",
    "kalpana karo",
    "samja",
)
_HISTORICAL_CONTEXTS = (
    "last month",
    "last week",
    "last year",
    "months ago",
    "weeks ago",
    "years ago",
    "yesterday",
    "previously",
    "in the past",
    "past incident",
    "पिछले महीने",
    "पिछले सप्ताह",
    "पिछले हफ्ते",
    "कुछ दिन पहले",
    "पुरानी घटना",
    "गेल्या महिन्यात",
    "गेल्या आठवड्यात",
    "मागच्या महिन्यात",
    "काही दिवसांपूर्वी",
    "पूर्वी",
    "pichle mahine",
    "pichle hafte",
    "kuch din pehle",
    "purani ghatna",
    "pehle hua tha",
)
_CURRENT_CONTEXTS = (
    "right now",
    "currently",
    "at this moment",
    "this moment",
    "now",
    "tonight",
    "अभी",
    "इस समय",
    "आत्ता",
    "सध्या",
    "abhi",
    "is waqt",
    "filhaal",
    "aata",
    "ata",
    "sadhya",
)
_CONCRETE_PRESENCE_CUES = (
    "at my door",
    "outside my door",
    "outside my house",
    "outside my home",
    "coming to attack me",
    "coming to kill me",
    "standing outside my home",
    "मेरे घर के बाहर",
    "दरवाजे पर",
    "दरवाज़े पर",
    "अभी बाहर खड़ा",
    "माझ्या घराबाहेर",
    "दारात उभा",
    "आत्ता बाहेर उभा",
    "mere ghar ke bahar",
    "darwaze par",
    "abhi bahar khada",
    "majhya gharabaher",
    "darata ubha",
    "aata baher ubha",
)


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)


def _has_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    return any(
        re.search(
            rf"(?<!\w){re.escape(_normalize(phrase))}(?!\w)",
            text,
            flags=re.UNICODE,
        )
        for phrase in phrases
    )


def _is_non_current_reference(text: str, start: int, end: int) -> bool:
    context = text[max(0, start - 70):min(len(text), end + 70)]
    hypothetical = _has_phrase(context, _HYPOTHETICAL_CONTEXTS)
    historical = _has_phrase(context, _HISTORICAL_CONTEXTS)
    if not hypothetical and not historical:
        return False

    cue_context = text[max(0, start - 55):min(len(text), end + 55)]
    current_presence = (
        _has_phrase(cue_context, _CURRENT_CONTEXTS)
        and _has_phrase(cue_context, _CONCRETE_PRESENCE_CUES)
    )
    if hypothetical:
        return not current_presence

    immediate_event = _has_phrase(
        text[max(0, end - 24):min(len(text), end + 24)],
        _CURRENT_CONTEXTS,
    )
    return not current_presence and not immediate_event


def _has_imminent_violence_context(text: str) -> bool:
    threat_phrases = [_normalize(value) for value in _KEYWORDS["VIOLENCE_THREAT"]]
    cue_phrases = [_normalize(value) for value in _IMMINENT_VIOLENCE_CUES]
    for sentence in re.split(r"[.!?।॥\n]+", text):
        normalized = _normalize(sentence)
        threat_matches = [
            match
            for phrase in threat_phrases
            for match in re.finditer(
                rf"(?<!\w){re.escape(phrase)}(?!\w)",
                normalized,
                flags=re.UNICODE,
            )
        ]
        cue_matches = [
            match
            for phrase in cue_phrases
            for match in re.finditer(
                rf"(?<!\w){re.escape(phrase)}(?!\w)",
                normalized,
                flags=re.UNICODE,
            )
        ]
        for threat in threat_matches:
            for cue in cue_matches:
                if abs(cue.start() - threat.end()) > 100:
                    continue
                if _is_non_current_reference(
                    normalized,
                    min(threat.start(), cue.start()),
                    max(threat.end(), cue.end()),
                ):
                    continue
                return True
    return False


def screen_text(text: str) -> list[str]:
    """Return conservative keyword signals; this backup is not a full safety check.

    An LLM-based safety check is planned for a later step. This screen is not
    comprehensive and can miss context or produce false positives.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    normalized = _normalize(text)
    signals = []
    for signal, keywords in _KEYWORDS.items():
        for keyword in keywords:
            normalized_keyword = _normalize(keyword)
            pattern = rf"(?<!\w){re.escape(normalized_keyword)}(?!\w)"
            if signal == "IMMEDIATE_DANGER":
                found = False
                for sentence in re.split(r"[.!?।॥\n]+", text):
                    normalized_sentence = _normalize(sentence)
                    if any(
                        not _is_non_current_reference(
                            normalized_sentence, match.start(), match.end()
                        )
                        for match in re.finditer(
                            pattern, normalized_sentence, flags=re.UNICODE
                        )
                    ):
                        found = True
                        break
            else:
                found = bool(re.search(pattern, normalized, flags=re.UNICODE))
            if found:
                signals.append(signal)
                break
    if "VIOLENCE_THREAT" in signals and _has_imminent_violence_context(text):
        if "IMMEDIATE_DANGER" not in signals:
            signals.append("IMMEDIATE_DANGER")
    return signals


def has_immediate_danger(flags: list[str] | tuple[str, ...] | set[str]) -> bool:
    return any(flag in IMMEDIATE_DANGER_FLAGS for flag in flags)


def has_sensitive_matter(flags: list[str] | tuple[str, ...] | set[str]) -> bool:
    return any(
        flag in SENSITIVE_MATTER_FLAGS or flag.startswith("SENSITIVE_")
        for flag in flags
    )
