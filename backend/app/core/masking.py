import re

# Bump when mask_text behavior changes so derived indexes are rebuilt.
MASKING_POLICY_VERSION = "pii-mask-v3"

_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_AADHAAR = re.compile(r"(?<!\w)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\w)")
_INTERNATIONAL_PHONE = re.compile(r"(?<!\w)\+\d{1,3}(?:[\s().-]*\d){7,12}(?!\w)")
_PHONE = re.compile(
    r"(?<!\w)(?:(?:\+?91|९१)[\s().-]?)?(?:0[\s().-]?)?"
    r"[6-9६-९](?:[\s().-]?[\d]){9}(?!\w)"
)

_NAME_TOKEN = r"[A-Za-z\u0900-\u0963\u0970-\u097F]+"
_LATIN_NAME_TOKEN = r"(?:[A-Z][a-z]+|[A-Z]{2,})(?:['-](?:[A-Z][a-z]+|[A-Z]{2,}))?"
_DEVANAGARI_NAME_TOKEN = r"[\u0900-\u0963\u0970-\u097F]{2,}"
_NAME_STOP_WORDS = (
    r"and|or|but|the|my|there|hai|hain|hoon|hun|hu|ahe|aahe|"
    r"है|हैं|आहे|आहेत|और|आणि"
)
_LABELED_NAME = re.compile(
    r"(?P<prefix>(?:"
    r"\bmy\s+name\s+is\b|\bname\s*(?:is\b|:)|"
    r"मेरा\s+नाम|मेरे\s+नाम|"
    r"माझं\s+नाव|माझे\s+नाव|माझं\s+नांव|"
    r"mera\s+naam|mera\s+nam|"
    r"majha\s+naav|majha\s+nav|maza\s+naav|maza\s+nav"
    r")\s*)"
    rf"(?P<name>{_NAME_TOKEN}(?:[ \t]+(?!(?:{_NAME_STOP_WORDS})(?=[ \t,;.!?।]|$))"
    rf"{_NAME_TOKEN}){{0,2}})",
    re.IGNORECASE,
)
_SELF_IDENTIFICATION_NAMES = (
    re.compile(
        rf"(?P<prefix>(?i:\b(?:i\s+am|i['’]m|this\s+is)\s+))"
        rf"(?P<name>{_LATIN_NAME_TOKEN}(?:[ \t]+{_LATIN_NAME_TOKEN}){{0,2}})"
        r"(?=\s*(?:[,;.!?।]|$|\b(?:from|and|but|near|in)\b))"
    ),
    re.compile(
        rf"(?P<prefix>मैं\s+)(?P<name>{_DEVANAGARI_NAME_TOKEN}"
        rf"(?:[ \t]+{_DEVANAGARI_NAME_TOKEN}){{0,2}})"
        r"(?=\s+(?:हूँ|हूं|है|हैं|हो)(?=\s|$|[,;.!?।]))"
    ),
    re.compile(
        rf"(?P<prefix>मी\s+)(?P<name>{_DEVANAGARI_NAME_TOKEN}"
        rf"(?:[ \t]+{_DEVANAGARI_NAME_TOKEN}){{0,2}})"
        r"(?=\s+(?:आहे|आहेत|आहोत)(?=\s|$|[,;.!?।]))"
    ),
    re.compile(
        rf"(?P<prefix>(?i:\b(?:main|mai|mi|mee)\s+))"
        rf"(?P<name>{_LATIN_NAME_TOKEN}(?:[ \t]+{_LATIN_NAME_TOKEN}){{0,2}})"
        r"(?=\s+(?i:hoon|hun|hu|aahe|ahe|aahet|ahet|aho)\b)"
    ),
)
_CONTEXTUAL_NAMES = (
    re.compile(
        rf"(?<!\w)(?P<name>{_LATIN_NAME_TOKEN}[ \t]+{_LATIN_NAME_TOKEN}"
        rf"(?:[ \t]+{_LATIN_NAME_TOKEN})?)"
        r"(?=\s+(?i:called|reported|visited|said|told|complained|"
        r"lives|resides|submitted|contacted)\b)",
    ),
    re.compile(
        rf"(?<!\w)(?P<name>{_DEVANAGARI_NAME_TOKEN}[ \t]+{_DEVANAGARI_NAME_TOKEN})"
        r"(?=\s+(?:ने|यांनी|याने)\s+)",
    ),
    re.compile(
        rf"(?<!\w)(?P<name>{_LATIN_NAME_TOKEN}[ \t]+{_LATIN_NAME_TOKEN})"
        r"(?=\s+(?i:ne|yanni)\s+(?:kaha|bataya|report|complaint|shikayat)\b)",
    ),
)
_CIVIC_NAME_WORDS = frozenset({
    "ward", "sector", "block", "village", "town", "city", "district",
    "taluka", "tehsil", "road", "street", "lane", "nagar", "market",
    "chowk", "square", "area", "pune", "mumbai", "delhi", "वार्ड",
    "वॉर्ड", "गांव", "गाँव", "गाव", "ग्राम", "नगर", "सड़क", "रस्ता",
    "मार्ग", "तालुका", "जिला", "शहर", "पुणे", "मुंबई", "दिल्ली",
})

_UNIT_ADDRESS = re.compile(
    r"""(?ix)
    \b(?:house|flat|apt\.?|apartment|plot|unit|building|room|suite)\s*
    (?:(?:no\.?|number)\s*|\#\s*)?(?:[A-Za-z]\s*[-/]\s*)?\d[\d/-]*[A-Za-z]?\b
    |
    \bdoor\s*(?:no\.?|number|\#)\s*\d[\d/-]*[A-Za-z]?\b
    |
    (?:घर|मकान|फ्लैट|प्लॉट|इमारत|कमरा)\s*
    (?:(?:नं\.?|नंबर|क्रमांक|no\.?|number)\s*)?\d[\d/-]*
    |
    (?:दरवाजा|दरवाज़ा)\s*(?:नं\.?|नंबर|क्रमांक|no\.?|number)\s*\d[\d/-]*
    |
    \b(?:ghar|makaan|makan|flat|plot|unit|apartment|room)\s*
    (?:(?:no\.?|number)\s*)?(?:[A-Za-z]\s*[-/]\s*)?\d[\d/-]*[A-Za-z]?\b
    |
    \bdarwaza\s*(?:no\.?|number)\s*\d[\d/-]*[A-Za-z]?\b
    """
)

_ADDRESS_LABEL_VALUE = re.compile(
    r"(?P<label>(?:"
    r"\bmy\s+(?:(?:home|residential|full)\s+)?address\b|"
    r"\bhome\s+address\b|\bresidential\s+address\b|"
    r"मेरा\s+(?:घर\s+का\s+)?पता|मेरे\s+घर\s+का\s+पता|घर\s+का\s+पता|"
    r"माझा\s+(?:(?:घराचा|घरचा|पूर्ण)\s+)?पत्ता|"
    r"माझ्या\s+(?:(?:घराचा|घरचा)\s+)?पत्ता|"
    r"माझं\s+(?:(?:घराचं|घरचं)\s+)?पत्ता|माझे\s+पत्ता|"
    r"mera\s+(?:(?:ghar\s+ka)\s+)?pata|"
    r"mere\s+ghar\s+ka\s+pata|ghar\s+ka\s+pata|"
    r"majha\s+(?:(?:gharacha|gharachaa)\s+)?patta|"
    r"maza\s+(?:(?:gharacha|gharachaa)\s+)?patta|"
    r"majhya\s+(?:(?:gharacha|gharachaa)\s+)?patta"
    r")\s*(?:(?:is|है|आहे)\s*|[:=]\s*)?)"
    r"(?P<value>[^.!?;\n\u0964]*)",
    re.IGNORECASE,
)

_NUMBERED_STREET_ADDRESS = re.compile(
    r"(?<!\d)\d{1,5}\s*,?\s+(?:[\w.'/-]+\s+){0,3}"
    r"(?:road|rd|street|st|lane|ln|avenue|ave|drive|dr|"
    r"सड़क|सडक|मार्ग|रस्ता|गली|गल्ली|"
    r"sadak|rasta|gali|galli)"
    r"(?=[\s,;.!?।]|$)",
    re.IGNORECASE,
)
_CIVIC_NUMBER_PREFIX = re.compile(
    r"(?<!\w)(?:ward|sector|block|village|town|city|district|taluka|tehsil|"
    r"route|highway|national\s+highway|state\s+highway|nh|sh|"
    r"वार्ड|सेक्टर|गांव|गाँव|ग्राम|तालुका|वॉर्ड|राजमार्ग|महामार्ग)"
    r"\s*(?:(?:no\.?|number|नं\.?|नंबर)\s*)?$",
    re.IGNORECASE,
)


def _mask_labeled_address(match: re.Match[str]) -> str:
    value = match.group("value")

    def redact_numbered_street(address_match: re.Match[str]) -> str:
        prefix = value[max(0, address_match.start() - 32):address_match.start()]
        if _CIVIC_NUMBER_PREFIX.search(prefix):
            return address_match.group()
        return "[REDACTED_ADDRESS]"

    value = _UNIT_ADDRESS.sub("[REDACTED_ADDRESS]", value)
    value = _NUMBERED_STREET_ADDRESS.sub(redact_numbered_street, value)
    return f"{match.group('label')}{value}"


def _mask_numbered_street_addresses(text: str) -> str:
    def redact(match: re.Match[str]) -> str:
        prefix = text[max(0, match.start() - 40):match.start()]
        if _CIVIC_NUMBER_PREFIX.search(prefix):
            return match.group()
        return "[REDACTED_ADDRESS]"

    return _NUMBERED_STREET_ADDRESS.sub(redact, text)


def _mask_contextual_name(match: re.Match[str]) -> str:
    name = match.group("name")
    if any(token.casefold() in _CIVIC_NAME_WORDS for token in name.split()):
        return match.group()
    return "[REDACTED_NAME]"


def mask_text(text: str) -> str:
    """Mask common contact details and heuristic name/address patterns.

    Name and address detection is heuristic, not general-purpose identification.
    Unrecognized identifiers are left unchanged; callers must not use this as the
    sole privacy control for raw data storage.
    """
    if not isinstance(text, str):
        raise TypeError("PII masking requires text input.")

    masked = _EMAIL.sub("[REDACTED_EMAIL]", text)
    masked = _AADHAAR.sub("[REDACTED_AADHAAR]", masked)
    masked = _INTERNATIONAL_PHONE.sub("[REDACTED_PHONE]", masked)
    masked = _PHONE.sub("[REDACTED_PHONE]", masked)
    masked = _LABELED_NAME.sub(
        lambda match: f"{match.group('prefix')}[REDACTED_NAME]",
        masked,
    )
    for pattern in _SELF_IDENTIFICATION_NAMES:
        masked = pattern.sub(
            lambda match: f"{match.group('prefix')}[REDACTED_NAME]",
            masked,
        )
    for pattern in _CONTEXTUAL_NAMES:
        masked = pattern.sub(_mask_contextual_name, masked)
    masked = _UNIT_ADDRESS.sub("[REDACTED_ADDRESS]", masked)
    masked = _mask_numbered_street_addresses(masked)
    return _ADDRESS_LABEL_VALUE.sub(_mask_labeled_address, masked)
