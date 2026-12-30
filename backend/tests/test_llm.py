import json

import httpx
import pytest

from app.core import llm as llm_module
from app.agents.intake import SafetyAssessment
from app.core.llm import LLMClient, LLMUnavailable


def test_groq_fallback_receives_pii_masked_prompt(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(llm_module.config, "LLM_PROVIDER_ORDER", ("gemini", "groq"))
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("GROQ_MODEL", "invented-test-model")
    requests = []

    def handler(request):
        requests.append(request)
        if "generativelanguage.googleapis.com" in str(request.url):
            return httpx.Response(503, json={"error": "temporary"})
        body = json.loads(request.content)
        assert body["model"] == "invented-test-model"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"danger_detected": false}'}}],
        })

    http_client = httpx.Client(transport=httpx.MockTransport(handler), timeout=2)
    llm = LLMClient(http_client=http_client)
    try:
        result = llm.generate_json(
            "Review 9876543210 and contact help@example.org.",
            SafetyAssessment,
        )
    finally:
        http_client.close()

    assert result.danger_detected is False
    assert len(requests) == 4
    assert all("generativelanguage.googleapis.com" in str(request.url)
               for request in requests[:3])
    assert "api.groq.com" in str(requests[3].url)
    for request in requests:
        prompt = request.content.decode("utf-8")
        assert "9876543210" not in prompt
        assert "help@example.org" not in prompt


def test_provider_order_defaults_to_groq_then_gemini_and_is_overridable(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER_ORDER", "groq,gemini")
    assert llm_module.config._read_llm_provider_order() == ("groq", "gemini")
    monkeypatch.setenv("LLM_PROVIDER_ORDER", "gemini,groq")
    assert llm_module.config._read_llm_provider_order() == ("gemini", "groq")


def test_client_uses_configured_groq_provider_first(monkeypatch):
    monkeypatch.setattr(llm_module.config, "LLM_PROVIDER_ORDER", ("groq", "gemini"))
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    requested_urls = []

    def handler(request):
        requested_urls.append(str(request.url))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"danger_detected": false}'}}],
        })

    http_client = httpx.Client(transport=httpx.MockTransport(handler), timeout=2)
    llm = LLMClient(http_client=http_client)
    try:
        result = llm.generate_json("safe prompt", SafetyAssessment)
    finally:
        http_client.close()

    assert result.danger_detected is False
    assert len(requested_urls) == 1
    assert "api.groq.com" in requested_urls[0]


def test_invalid_groq_response_falls_back_to_gemini(monkeypatch):
    monkeypatch.setattr(llm_module.config, "LLM_PROVIDER_ORDER", ("groq", "gemini"))
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    requested_urls = []

    def handler(request):
        requested_urls.append(str(request.url))
        if "api.groq.com" in str(request.url):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "{}"}}],
            })
        return httpx.Response(200, json={
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": (
                            '{"danger_detected": false, "risk_evidence": null, '
                            '"sensitive_matter_detected": false, '
                            '"sensitive_evidence": null}'
                        ),
                    }],
                },
            }],
        })

    http_client = httpx.Client(transport=httpx.MockTransport(handler), timeout=2)
    llm = LLMClient(http_client=http_client)
    try:
        result = llm.generate_json("safe prompt", SafetyAssessment)
    finally:
        http_client.close()

    assert result.danger_detected is False
    assert len(requested_urls) == 2
    assert "api.groq.com" in requested_urls[0]
    assert "generativelanguage.googleapis.com" in requested_urls[1]


def test_llm_reports_missing_provider_keys(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    llm = LLMClient()
    try:
        with pytest.raises(LLMUnavailable, match="No LLM provider keys"):
            llm.generate_json("safe prompt", SafetyAssessment)
    finally:
        llm.close()


def test_safety_prompt_distinguishes_routine_faults_from_immediate_danger(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    prompts = []

    def handler(request):
        body = json.loads(request.content)
        prompts.append(body["messages"][0]["content"])
        return httpx.Response(200, json={
            "choices": [{
                "message": {
                    "content": (
                        '{"danger_detected": false, "risk_evidence": null, '
                        '"sensitive_matter_detected": false, "sensitive_evidence": null}'
                    ),
                },
            }],
        })

    http_client = httpx.Client(transport=httpx.MockTransport(handler), timeout=2)
    llm = LLMClient(http_client=http_client)
    try:
        result = llm.check_safety(
            "There is a pothole in Test Ward 7.",
            SafetyAssessment,
        )
    finally:
        http_client.close()

    assert result.danger_detected is False
    assert result.sensitive_matter_detected is False
    prompt = prompts[0].casefold()
    assert "immediate or near-term" in prompt
    assert "water shortage" in prompt
    assert "pothole" in prompt
    assert "streetlight outage" in prompt
    assert "exact excerpt" in prompt
    assert "harassment" in prompt
    assert "discrimination" in prompt
    assert "similarly situated" in prompt
    assert "child protection" in prompt
    assert "private health information" in prompt


def test_provider_retries_429_and_503_with_exponential_backoff(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    delays = []
    responses = iter([
        httpx.Response(429, json={"error": "rate limited"}),
        httpx.Response(503, json={"error": "temporarily unavailable"}),
        httpx.Response(200, json={
            "choices": [{
                "message": {
                    "content": (
                        '{"danger_detected": false, "risk_evidence": null, '
                        '"sensitive_matter_detected": false, "sensitive_evidence": null}'
                    ),
                },
            }],
        }),
    ])

    def handler(_request):
        return next(responses)

    monkeypatch.setattr(llm_module.time, "sleep", delays.append)
    http_client = httpx.Client(transport=httpx.MockTransport(handler), timeout=2)
    llm = LLMClient(http_client=http_client)
    try:
        result = llm.generate_json("synthetic probe", SafetyAssessment)
    finally:
        http_client.close()

    assert result.danger_detected is False
    assert delays == [0.25, 0.5]


def test_provider_retries_stay_within_configured_time_budget(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setattr(llm_module.config, "LLM_TIMEOUT_SECONDS", 0.3)
    clock = [0.0]
    calls = []

    class AlwaysUnavailableProvider:
        def post(self, url, **kwargs):
            calls.append(kwargs["timeout"])
            return httpx.Response(503, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        llm_module.time,
        "sleep",
        lambda delay: clock.__setitem__(0, clock[0] + delay),
    )
    llm = LLMClient(http_client=AlwaysUnavailableProvider())

    with pytest.raises(LLMUnavailable):
        llm.generate_json("synthetic probe", SafetyAssessment)

    assert len(calls) == 2
    assert clock[0] == pytest.approx(0.3)
