import csv
import json
import logging
import re
import time
import unicodedata
from datetime import date, time as datetime_time
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from app.core import config
from app.core.intake_catalog import intake_field_definitions, validate_intake_answers
from app.core.llm import LLMClient, LLMUnavailable
from app.core.safety import screen_text

logger = logging.getLogger(__name__)

Urgency = Literal["low", "normal", "high", "critical"]


class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ComplaintEntity(StrictSchema):
    kind: Literal["service", "asset", "place", "public_body"]
    value: str = Field(min_length=1, max_length=160)
    evidence: str = Field(min_length=1, max_length=400)


class UnderstandingRequest(StrictSchema):
    raw_text: str = Field(min_length=1, max_length=10000)
    categories: list[dict[str, str]]
    conversation: list[dict[str, str]] = Field(default_factory=list)
    preferred_language: str | None = Field(default=None, max_length=40)
    questions_asked: list[str] = Field(default_factory=list)
    field_attempts: dict[str, int] = Field(default_factory=dict)
    attachment_metadata: list[dict[str, str | int | bool | None]] = Field(
        default_factory=list
    )


class UnderstandingResult(StrictSchema):
    original_text: str
    language: str
    english_text: str | None = None
    summary: str
    category_id: str | None = None
    category: str | None = None
    subcategory: str | None = None
    department_id: str | None = None
    description: str | None = None
    location: dict = Field(default_factory=dict)
    urgency: Urgency | None = None
    severity: Literal["low", "normal", "high", "critical", "unknown"] = "unknown"
    entities: list[ComplaintEntity] = Field(default_factory=list)
    missing_details: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)
    requires_human_review: bool = False
    processing_status: Literal["COMPLETED", "NEEDS_REVIEW", "FAILED"]
    error_code: str | None = None
    candidate_issues: list[dict] = Field(default_factory=list)
    selected_issue_index: int | None = None
    category_candidates: list[dict[str, str]] = Field(default_factory=list)
    safety_flags: list[str] = Field(default_factory=list)
    llm_failed: bool = False
    extraction_failed: bool = False
    safety_failed: bool = False
    question: str | None = None
    questions_asked: list[str] = Field(default_factory=list)
    category_ids: list[str] = Field(default_factory=list)
    incident_datetime: dict[str, str | bool | None] = Field(default_factory=dict)
    urgency_reason: str | None = None
    question_field: str | None = None
    status: Literal["collecting", "ready_for_confirmation", "confirmed"] = "collecting"
    language_code: Literal["mr", "hi", "en", "mixed", "unknown"] = "unknown"


class ExtractedProblem(StrictSchema):
    category_id: str | None = None
    category_ids: list[str] = Field(default_factory=list)
    description: str | None = None
    location: str | None = None
    urgency: Urgency | None = None
    urgency_reason: str | None = None
    urgency_reason_evidence: str | None = None
    sentiment: Literal["positive", "neutral", "negative", "unknown"] = "unknown"
    missing_details: list[str] = Field(default_factory=list)
    field_answers: dict[str, Any] = Field(default_factory=dict)
    field_evidence: dict[str, str] = Field(default_factory=dict)
    incident_date: str | None = None
    incident_time: str | None = None
    incident_approximate: bool = False
    incident_date_evidence: str | None = None
    incident_time_evidence: str | None = None
    evidence: str | None = None
    urgency_evidence: str | None = None
    entities: list[ComplaintEntity] = Field(default_factory=list)


class IntakeExtraction(StrictSchema):
    language: str | None = None
    english_version: str | None = None
    problems: list[ExtractedProblem] = Field(default_factory=list)
    selected_problem_index: int | None = None
    next_question: str | None = None


class SafetyAssessment(StrictSchema):
    danger_detected: bool
    risk_evidence: str | None = None
    sensitive_matter_detected: bool = False
    sensitive_evidence: str | None = None


class IntakeState(TypedDict):
    text: str
    conversation: list[dict[str, str]]
    preferred_language: str | None
    categories: list[dict[str, str]]
    extraction: IntakeExtraction | None
    extraction_failed: bool
    safety_flags: list[str]
    safety_failed: bool


_QUESTION_TEXT = {
    "english": {
        "choose": "I noticed more than one issue. Which one would you like to report first?",
        "details": "Could you share one more detail about this issue?",
    },
    "hindi": {
        "choose": "मुझे एक से अधिक समस्याएँ दिख रही हैं। आप पहले किसकी शिकायत दर्ज करना चाहेंगे?",
        "details": "क्या आप इस समस्या के बारे में एक और जानकारी दे सकते हैं?",
    },
    "marathi": {
        "choose": "एकापेक्षा जास्त समस्या दिसत आहेत. तुम्हाला आधी कोणती तक्रार नोंदवायची आहे?",
        "details": "या समस्येबद्दल आणखी एक माहिती सांगू शकाल का?",
    },
    "romanised": {
        "choose": "Ek se zyada problems dikh rahi hain. Aap pehle kiski report karna chahenge?",
        "details": "Kya aap is issue ke baare mein ek aur detail bata sakte hain?",
    },
}

_FIELD_QUESTIONS = {
    "landmark": {
        "english": "What is the nearest public landmark to this issue?",
        "hindi": "इस समस्या के पास सबसे नज़दीकी सार्वजनिक पहचान-स्थल कौन-सा है?",
        "marathi": "या समस्येजवळची सर्वात जवळची सार्वजनिक खूण कोणती आहे?",
        "romanised": "Is samasya ke paas sabse nazdeeki sarvajanik pehchaan kya hai?",
    },
    "affected_sites": {
        "english": "How many sites are affected?",
        "hindi": "कितने स्थान प्रभावित हैं?",
        "marathi": "किती ठिकाणे प्रभावित आहेत?",
        "romanised": "Kitne sthaan prabhavit hain?",
    },
    "recurring": {
        "english": "Has this happened before?",
        "hindi": "क्या यह समस्या पहले भी हुई है?",
        "marathi": "ही समस्या यापूर्वीही झाली आहे का?",
        "romanised": "Kya yeh samasya pehle bhi hui hai?",
    },
    "impact": {
        "english": "How widespread is the issue: one site, a street, an area, or the district?",
        "hindi": "समस्या कितने क्षेत्र में फैली है—एक स्थान, सड़क, इलाके या पूरे जिले में?",
        "marathi": "समस्या किती परिसरात आहे—एका ठिकाणी, रस्त्यावर, भागात की संपूर्ण जिल्ह्यात?",
        "romanised": "Samasya kitne ilaake mein hai—ek sthaan, sadak, area ya poore zile mein?",
    },
    "time_band": {
        "english": "When did it occur: morning, afternoon, or night?",
        "hindi": "यह कब हुआ—सुबह, दोपहर या रात?",
        "marathi": "हे कधी घडले—सकाळी, दुपारी की रात्री?",
        "romanised": "Yeh kab hua—subah, dopahar ya raat?",
    },
    "access_blocked": {
        "english": "Is access blocked?",
        "hindi": "क्या रास्ता या पहुंच बाधित है?",
        "marathi": "रस्ता किंवा ये-जा अडलेली आहे का?",
        "romanised": "Kya raasta ya aana-jaana ruka hua hai?",
    },
    "days_seen": {
        "english": "For how many days has this issue persisted?",
        "hindi": "यह समस्या कितने दिनों से है?",
        "marathi": "ही समस्या किती दिवसांपासून सुरू आहे?",
        "romanised": "Yeh samasya kitne dinon se hai?",
    },
    "channel": {
        "english": "How would you prefer to receive updates: portal, SMS, or email?",
        "hindi": "आप अपडेट किस माध्यम से लेना चाहेंगे—पोर्टल, SMS या ईमेल?",
        "marathi": "अपडेट कोणत्या माध्यमातून हवे—पोर्टल, SMS की ईमेल?",
        "romanised": "Aap updates kis zariye se chahenge—portal, SMS ya email?",
    },
}


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE).split())


def _contains(source: str, value: str | None) -> bool:
    needle = _normalise(value or "")
    return bool(needle) and f" {needle} " in f" {_normalise(source)} "


def match_category_ids(
    text: str,
    categories: list[dict[str, str]],
) -> list[str]:
    padded_text = f" {_normalise(text)} "
    matches = []
    for category in categories:
        labels = (category.get("category", ""), category.get("subcategory", ""))
        if any(
            label and f" {_normalise(label)} " in padded_text
            for label in labels
        ):
            matches.append(category["category_id"])
    return matches


def _language_key(language: str | None) -> str:
    value = (language or "").casefold()
    if value.startswith(("mr", "mar")):
        return "marathi"
    if value.startswith(("hi", "hin")):
        return "hindi"
    if "roman" in value or "mixed" in value:
        return "romanised"
    return "english"


def _language_code(language: str | None, text: str) -> str:
    value = (language or "").casefold()
    devanagari = any("\u0900" <= char <= "\u097f" for char in text)
    latin = any(char.isascii() and char.isalpha() for char in text)
    if devanagari and latin:
        return "mixed"
    if value.startswith(("mr", "mar")):
        return "mr"
    if value.startswith(("hi", "hin")):
        return "hi"
    if "roman" in value or "mixed" in value:
        return "mixed"
    if devanagari:
        return "unknown"
    if value.startswith("en") or not value:
        return "en"
    return "unknown"


def _field_question(field_id: str, language: str | None) -> str:
    localized = _FIELD_QUESTIONS.get(field_id)
    if localized:
        return localized[_language_key(language)]
    return _QUESTION_TEXT[_language_key(language)]["details"]


def _prompt_category_catalog(
    categories: list[dict[str, str]],
) -> list[dict[str, str | list[str]]]:
    return [
        {
            "category_id": category.get("category_id", ""),
            "category": category.get("category", ""),
            "subcategory": category.get("subcategory", ""),
            "required_fields": [
                field_id.strip()
                for field_id in category.get("required_fields", "").split("|")
                if field_id.strip()
            ],
        }
        for category in categories
    ]


def _valid_incident_date(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _valid_incident_time(value: str) -> bool:
    try:
        return datetime_time.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _verified_location(
    location: str | None,
    source_text: str,
    locations_file: Path | None = None,
) -> dict:
    result = {"value": location if _contains(source_text, location) else None,
              "verified": False, "status": "unverified"}
    if result["value"] is None:
        return result

    path = locations_file or Path(__file__).resolve().parents[3] / "data" / "locations.csv"
    if not path.is_file():
        return result

    with path.open(encoding="utf-8-sig", newline="") as locations_csv:
        reader = csv.DictReader(locations_csv)
        fields = set(reader.fieldnames or ())
        rows = list(reader)

    location_key = _normalise(location or "")
    source_key = _normalise(source_text)
    village_fields = ("village", "village_local", "aliases")
    has_village_fields = bool(fields.intersection(village_fields))

    def contains_phrase(text: str, phrase: str) -> bool:
        return bool(phrase) and f" {phrase} " in f" {text} "

    def names_for(row: dict[str, str]) -> list[str]:
        values = (
            [row.get(field, "") for field in village_fields]
            if has_village_fields
            else list(row.values())
        )
        names = []
        for value in values:
            for name in re.split(r"[;|/]", value or ""):
                normalized = _normalise(name)
                if normalized and normalized not in names:
                    names.append(normalized)
        return names

    matches = [
        row for row in rows
        if any(contains_phrase(location_key, name) for name in names_for(row))
        and any(contains_phrase(source_key, name) for name in names_for(row))
    ]

    # Use explicitly mentioned taluka/district context only when it separates
    # rows with the same village name.
    for field in ("taluka", "district"):
        values = {_normalise(row.get(field, "")) for row in matches}
        values.discard("")
        if len(values) > 1:
            contextual = [
                row for row in matches
                if contains_phrase(source_key, _normalise(row.get(field, "")))
            ]
            if contextual:
                matches = contextual

    if len(matches) == 1:
        return {
            "value": location,
            "verified": True,
            "status": "verified",
            "match": matches[0],
        }
    if len(matches) > 1:
        return {
            "value": location,
            "verified": False,
            "status": "ambiguous",
            "candidates": [
                {
                    key: row.get(key, "")
                    for key in ("district", "taluka", "village", "village_local", "lgd_code")
                    if key in row
                }
                for row in matches
            ],
        }
    return {"value": location, "verified": False, "status": "unknown"}


class UnderstandingAgent:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()
        graph = StateGraph(IntakeState)
        graph.add_node("extract", self._extract_node)
        graph.add_node("safety", self._safety_node)
        graph.add_edge(START, "extract")
        graph.add_edge(START, "safety")
        graph.add_edge("extract", END)
        graph.add_edge("safety", END)
        self.graph = graph.compile()

    def process(
        self,
        text: str,
        categories: list[dict[str, str]],
        *,
        conversation: list[dict[str, str]] | None = None,
        preferred_language: str | None = None,
        questions_asked: list[str] | None = None,
        field_attempts: dict[str, int] | None = None,
    ) -> dict:
        messages = conversation or []
        history = questions_asked or []
        attempts = field_attempts or {}
        source_text = "\n".join(
            [text, *(message["content"] for message in messages
                     if message.get("role") == "user")]
        )
        state = self.graph.invoke({
            "text": source_text,
            "conversation": messages,
            "preferred_language": preferred_language,
            "categories": categories,
            "extraction": None,
            "extraction_failed": False,
            "safety_flags": [],
            "safety_failed": False,
        })

        extraction = state["extraction"]
        problems = extraction.problems if extraction else []
        if extraction:
            validated_problems = []
            for problem in problems:
                answers, required_missing = validate_intake_answers(
                    problem.category_id,
                    problem.field_answers,
                    problem.field_evidence,
                    source_text,
                )
                missing = list(dict.fromkeys([
                    *problem.missing_details,
                    *required_missing,
                ]))
                validated_problems.append(problem.model_copy(update={
                    "field_answers": answers,
                    "field_evidence": {
                        field_id: problem.field_evidence[field_id]
                        for field_id in answers
                        if field_id in problem.field_evidence
                    },
                    "missing_details": missing,
                }))
            problems = validated_problems
            extraction = extraction.model_copy(update={"problems": problems})
        selected_index = extraction.selected_problem_index if extraction else None
        if selected_index is not None and not 0 <= selected_index < len(problems):
            selected_index = None
        if selected_index is None and len(problems) == 1:
            selected_index = 0
        selected = problems[selected_index] if selected_index is not None else None
        question_field = None
        if selected and selected.category_id:
            required_fields = next(
                (
                    item.get("required_fields", "").split("|")
                    for item in categories
                    if item.get("category_id") == selected.category_id
                ),
                [],
            )
            question_field = next(
                (
                    field_id for field_id in required_fields
                    if field_id in selected.missing_details
                    and attempts.get(field_id, 0) < 2
                ),
                None,
            )

        language = preferred_language or (extraction.language if extraction else None)
        question = self._next_question(
            extraction, selected, len(problems), selected_index,
            state["extraction_failed"] or state["safety_failed"],
            language, history,
        )
        if selected and question_field:
            question = _field_question(question_field, language)
        elif selected and selected.category_id:
            required_fields = next(
                (
                    item.get("required_fields", "").split("|")
                    for item in categories
                    if item.get("category_id") == selected.category_id
                ),
                [],
            )
            if any(
                field_id in selected.missing_details
                and attempts.get(field_id, 0) >= 2
                for field_id in required_fields
            ):
                question = None
        if selected and question_field and question:
            history = [*history, question]
        elif question and len(history) < 3 and question not in history:
            history = [*history, question]
        elif question in history or len(history) >= 3:
            question = None

        description = selected.description if selected else None
        category_id = selected.category_id if selected else None
        candidate_ids = {category["category_id"] for category in categories}
        if category_id not in candidate_ids:
            category_id = None
        location_text = selected.location if selected else None
        location = _verified_location(location_text, source_text)
        location_match = location.get("match") or {}
        location.update({
            "locality": (
                location_match.get("village_local")
                or location_match.get("village")
                or location_match.get("ward")
            ),
            "taluka": location_match.get("taluka"),
            "pincode": location_match.get("pincode") or None,
            "pincode_status": (
                "unavailable" if not location_match.get("pincode") else "unverified"
            ),
            "landmark": (
                selected.field_answers.get("landmark") if selected else None
            ),
        })
        missing_details = list(selected.missing_details) if selected else []

        completeness_fields = (
            bool(category_id),
            bool(description),
            bool(location["value"]),
        )
        missing_penalty = min(0.2 * len(missing_details), 0.6)
        completeness = max(
            0.0,
            sum(completeness_fields) / len(completeness_fields) - missing_penalty,
        )
        lexical_matches = match_category_ids(source_text, categories)
        if category_id and lexical_matches:
            agreement = 1.0 if category_id in lexical_matches else 0.0
        elif category_id:
            agreement = 0.5
        else:
            agreement = 0.0
        confidence = (
            round((agreement + completeness) / 2, 2)
            if extraction and not state["extraction_failed"]
            else None
        )

        return {
            "language": language or "English",
            "english_text": extraction.english_version if extraction else None,
            "category_id": category_id,
            "category_ids": (
                list(dict.fromkeys(
                    item for item in [
                        *selected.category_ids,
                        *([selected.category_id] if selected.category_id else []),
                    ] if item in candidate_ids
                ))
                if selected else []
            ),
            "description": description,
            "location": location,
            "urgency": selected.urgency if selected else None,
            "missing_details": missing_details,
            "candidate_issues": [problem.model_dump(mode="json") for problem in problems],
            "selected_issue_index": selected_index,
            "category_candidates": categories,
            "confidence": confidence,
            "safety_flags": state["safety_flags"],
            "llm_failed": state["extraction_failed"] or state["safety_failed"],
            "extraction_failed": state["extraction_failed"],
            "safety_failed": state["safety_failed"],
            "question": question,
            "question_field": question_field,
            "questions_asked": history,
            "incident_datetime": {
                "date": (
                    selected.incident_date
                    if selected and selected.incident_date
                    and selected.incident_date_evidence
                    and _contains(source_text, selected.incident_date_evidence)
                    and _valid_incident_date(selected.incident_date)
                    else None
                ),
                "time": (
                    selected.incident_time
                    if selected and selected.incident_time
                    and selected.incident_time_evidence
                    and _contains(source_text, selected.incident_time_evidence)
                    and _valid_incident_time(selected.incident_time)
                    else None
                ),
                "approximate": bool(selected and selected.incident_approximate),
            },
            "urgency_reason": (
                selected.urgency_reason
                if selected and selected.urgency_reason_evidence
                and _contains(source_text, selected.urgency_reason_evidence)
                else None
            ),
        }

    def process_structured(
        self, request: UnderstandingRequest
    ) -> UnderstandingResult:
        started_at = time.perf_counter()
        legacy = self.process(
            request.raw_text,
            request.categories,
            conversation=request.conversation,
            preferred_language=request.preferred_language,
            questions_asked=request.questions_asked,
            field_attempts=request.field_attempts,
        )
        category = next(
            (
                item for item in request.categories
                if item.get("category_id") == legacy["category_id"]
            ),
            None,
        )
        candidates = legacy["candidate_issues"]
        selected_index = legacy["selected_issue_index"]
        selected = (
            candidates[selected_index]
            if selected_index is not None and 0 <= selected_index < len(candidates)
            else {}
        )
        entities = []
        for item in selected.get("entities", []):
            try:
                entity = ComplaintEntity.model_validate(item)
            except Exception:
                continue
            if _contains(request.raw_text, entity.value) and _contains(
                request.raw_text, entity.evidence
            ):
                entities.append(entity)

        urgency = legacy["urgency"]
        failed = bool(legacy["extraction_failed"])
        confidence = legacy["confidence"]
        review = (
            failed
            or legacy["category_id"] is None
            or confidence is None
            or confidence < config.CONFIDENCE_THRESHOLD
            or bool(legacy["missing_details"])
        )
        category_ids = list(dict.fromkeys(
            item for item in selected.get("category_ids", [])
            if any(
                category_item.get("category_id") == item
                for category_item in request.categories
            )
        ))
        if legacy["category_id"] and legacy["category_id"] not in category_ids:
            category_ids.insert(0, legacy["category_id"])
        summary = (
            legacy["description"] or legacy["english_text"] or request.raw_text
        ).strip()
        if len(summary) > 280:
            summary = summary[:277].rsplit(" ", 1)[0] + "..."
        result = UnderstandingResult(
            original_text=request.raw_text,
            language=legacy["language"],
            english_text=legacy["english_text"],
            summary=summary,
            category_id=legacy["category_id"],
            category=category.get("category") if category else None,
            subcategory=category.get("subcategory") if category else None,
            department_id=category.get("department_id") if category else None,
            description=legacy["description"],
            location=legacy["location"],
            urgency=urgency,
            severity=urgency or "unknown",
            entities=entities,
            missing_details=legacy["missing_details"],
            confidence=confidence,
            requires_human_review=review,
            processing_status=(
                "FAILED" if failed else "NEEDS_REVIEW" if review else "COMPLETED"
            ),
            error_code="UNDERSTANDING_LLM_UNAVAILABLE" if failed else None,
            candidate_issues=legacy["candidate_issues"],
            selected_issue_index=selected_index,
            category_candidates=legacy["category_candidates"],
            safety_flags=legacy["safety_flags"],
            llm_failed=legacy["llm_failed"],
            extraction_failed=legacy["extraction_failed"],
            safety_failed=legacy["safety_failed"],
            question=legacy["question"],
            questions_asked=legacy["questions_asked"],
            category_ids=category_ids,
            incident_datetime=legacy["incident_datetime"],
            urgency_reason=legacy["urgency_reason"],
            question_field=legacy["question_field"],
            status=(
                "ready_for_confirmation"
                if not legacy["question"] and not legacy["missing_details"]
                else "collecting"
            ),
            language_code=_language_code(
                request.preferred_language or legacy["language"],
                request.raw_text,
            ),
        )
        logger.info(
            "understanding_agent_completed",
            extra={
                "category_id": result.category_id,
                "processing_status": result.processing_status,
                "latency_ms": max(0, round((time.perf_counter() - started_at) * 1000)),
            },
        )
        return result

    def _extract_node(self, state: IntakeState) -> dict:
        prompt = (
            "You are a careful district grievance intake assistant. Read the user's "
            "original-language text and conversation. Translate it into concise English "
            "without adding facts. Extract each distinct problem separately; never merge "
            "two problems. Use only the category IDs in the supplied database list, or "
            "null for no match. Never invent a location, urgency, description, or other "
            "value. Extract only public-service, public-asset, place, or public-body "
            "entities; do not extract people, contact details, or private addresses. "
            "Include exact evidence quotes copied from the user's text. Use null when "
            "evidence is absent. If there are multiple "
            "problems and none is selected, ask which one to report first. Otherwise ask "
            "at most one concise next question in the user's language. Return all "
            "applicable category_ids using only supplied category IDs. For each required "
            "field, provide a value only when the user's text or conversation explicitly "
            "supports it, and include an exact field_evidence quote; Python will validate "
            "answers. Extract incident date/time only when explicitly stated and provide "
            "exact evidence quotes. Preserve names and place names exactly. Never ask for "
            "or infer a pincode because the available location catalog has no pincode "
            "values. Do not ask for "
            "phone numbers, email, Aadhaar, or a full name/address. Do not return a "
            "confidence score. Provide urgency only when an exact urgency quote "
            "from the text supports it; otherwise set urgency to null. Critical means "
            "immediate danger to life; high means health/safety risk or an essential "
            "service stopped; medium means ongoing inconvenience; low means paperwork "
            "or information. Angry or threatening wording alone does not increase "
            "urgency. Choose sentiment "
            "as positive, neutral, negative, or unknown based only on the expressed tone.\n"
            f"Preferred language: {state['preferred_language'] or 'detect'}\n"
            f"Required field definitions: "
            f"{json.dumps(intake_field_definitions(), ensure_ascii=False)}\n"
            f"Database category list: "
            f"{json.dumps(_prompt_category_catalog(state['categories']), ensure_ascii=False)}\n"
            f"Original text: {state['text']}\n"
            f"Conversation: {json.dumps(state['conversation'], ensure_ascii=False)}"
        )
        try:
            extraction = self.llm.generate_json(prompt, IntakeExtraction)
        except LLMUnavailable:
            return {"extraction": None, "extraction_failed": True}

        source_text = state["text"]
        allowed_ids = {category["category_id"] for category in state["categories"]}
        validated_problems = []
        index_map = {}
        for original_index, problem in enumerate(extraction.problems):
            if not _contains(source_text, problem.evidence):
                continue
            valid_category_ids = list(dict.fromkeys(
                category_id
                for category_id in problem.category_ids
                if category_id in allowed_ids
            ))
            index_map[original_index] = len(validated_problems)
            validated_problems.append(problem.model_copy(update={
                "category_id": problem.category_id
                if problem.category_id in allowed_ids else None,
                "category_ids": valid_category_ids,
                "location": problem.location
                if _contains(source_text, problem.location) else None,
                "urgency": problem.urgency
                if problem.urgency and _contains(source_text, problem.urgency_evidence)
                else None,
                "entities": [
                    entity for entity in problem.entities
                    if _contains(source_text, entity.value)
                    and _contains(source_text, entity.evidence)
                ],
            }))
        selected_index = extraction.selected_problem_index
        extraction = extraction.model_copy(update={
            "problems": validated_problems,
            "selected_problem_index": index_map.get(selected_index),
        })
        return {"extraction": extraction, "extraction_failed": False}

    def _safety_node(self, state: IntakeState) -> dict:
        flags = screen_text(state["text"])
        try:
            assessment = self.llm.check_safety(state["text"], SafetyAssessment)
        except LLMUnavailable:
            return {"safety_flags": flags, "safety_failed": True}
        if assessment.danger_detected:
            if _contains(state["text"], assessment.risk_evidence):
                flags.append("LLM_DANGER")
            else:
                logger.warning(
                    "LLM safety assessment flagged danger without matching evidence"
                )
                flags.append("LLM_DANGER_UNVERIFIED")
        if assessment.sensitive_matter_detected:
            if _contains(state["text"], assessment.sensitive_evidence):
                flags.append("LLM_SENSITIVE")
            else:
                logger.warning(
                    "LLM safety assessment flagged a sensitive matter without matching evidence"
                )
                flags.append("LLM_SENSITIVE_UNVERIFIED")
        return {"safety_flags": list(dict.fromkeys(flags)), "safety_failed": False}

    @staticmethod
    def _next_question(
        extraction: IntakeExtraction | None,
        selected: ExtractedProblem | None,
        problem_count: int,
        selected_index: int | None,
        llm_failed: bool,
        language: str | None,
        history: list[str],
    ) -> str | None:
        if len(history) >= 3:
            return None
        strings = _QUESTION_TEXT[_language_key(language)]
        if llm_failed:
            return None
        elif problem_count > 1 and selected_index is None:
            question = (extraction.next_question if extraction else None) or strings["choose"]
        else:
            has_missing_fields = (
                selected is None
                or not selected.category_id
                or not selected.description
                or not selected.location
                or bool(selected.missing_details)
            )
            if has_missing_fields:
                question = (extraction.next_question if extraction else None) or strings["details"]
            else:
                question = extraction.next_question if extraction else None

        if question and (
            len(question) > 300
            or question.count("?") + question.count("？") > 1
        ):
            return strings["choose"] if problem_count > 1 and selected_index is None else strings["details"]
        return question


# Existing imports stay valid while the first specialist has an explicit name.
IntakeAgent = UnderstandingAgent
