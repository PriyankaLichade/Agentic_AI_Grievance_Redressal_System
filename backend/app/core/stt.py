import os
from dataclasses import dataclass
from typing import Protocol

import httpx


class SpeechServiceUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str | None
    confidence: float | None


class SpeechTranscriber(Protocol):
    async def transcribe(
        self,
        audio: bytes,
        *,
        filename: str,
        content_type: str,
        language: str | None = None,
    ) -> Transcription: ...


class GroqWhisperTranscriber:
    endpoint = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(self, *, http_client: httpx.AsyncClient | None = None) -> None:
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = os.getenv("STT_MODEL", "whisper-large-v3-turbo").strip()
        self._http_client = http_client

    async def transcribe(
        self,
        audio: bytes,
        *,
        filename: str,
        content_type: str,
        language: str | None = None,
    ) -> Transcription:
        if not self.api_key:
            raise SpeechServiceUnavailable("Speech transcription is not configured.")
        if not audio:
            raise ValueError("The audio recording is empty.")

        try:
            if self._http_client is None:
                async with httpx.AsyncClient(timeout=60) as client:
                    response = await self._send(
                        client, audio, filename, content_type, language
                    )
            else:
                response = await self._send(
                    self._http_client, audio, filename, content_type, language
                )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as error:
            raise SpeechServiceUnavailable(
                f"Speech provider returned HTTP {error.response.status_code}."
            ) from error
        except (httpx.HTTPError, ValueError) as error:
            raise SpeechServiceUnavailable("Speech provider request failed.") from error

        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise SpeechServiceUnavailable("Speech provider returned no transcript.")
        language = payload.get("language")
        return Transcription(
            text=text.strip(),
            language=language if isinstance(language, str) else None,
            confidence=None,
        )

    async def _send(
        self,
        client: httpx.AsyncClient,
        audio: bytes,
        filename: str,
        content_type: str,
        language: str | None,
    ) -> httpx.Response:
        data = {
            "model": self.model,
            "response_format": "verbose_json",
        }
        if language:
            data["language"] = language
        return await client.post(
            self.endpoint,
            headers={"Authorization": f"Bearer {self.api_key}"},
            data=data,
            files={"file": (filename, audio, content_type)},
        )
