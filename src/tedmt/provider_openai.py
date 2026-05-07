from __future__ import annotations

import json
import time
from typing import Any
from urllib import error, request


class MockResponsesClient:
    def __init__(self, mapping: dict[str, str]):
        self.mapping = dict(mapping)

    def translate(
        self,
        *,
        sample_id: str,
        source_text: str,
        prompt: str,
        user_content: str | None = None,
        model: str,
        max_output_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        prediction = self.mapping.get(sample_id)
        if prediction is None:
            prediction = self.mapping.get(source_text)
        if prediction is None and user_content is not None:
            prediction = self.mapping.get(user_content)
        if prediction is None:
            raise KeyError(f"Mock response missing sample_id={sample_id}")
        return {
            "prediction_en": prediction,
            "response_id": f"mock-{sample_id}",
            "usage": {"input_tokens": 0, "output_tokens": len(prediction.split())},
        }

    def complete(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        max_output_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        key = ""
        if messages:
            key = str(messages[-1].get("content", ""))
        prediction = self.mapping.get(key)
        if prediction is None:
            raise KeyError("Mock completion missing prompt content mapping")
        return {
            "text": prediction,
            "response_id": "mock-complete",
            "usage": {"input_tokens": 0, "output_tokens": len(prediction.split())},
        }


class OpenAIChatCompletionsClient:
    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        timeout_seconds: int,
        max_retries: int,
    ):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        if not self.api_key:
            raise RuntimeError("OpenAI API key must be a non-empty string")

    def complete(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        max_output_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        endpoint = chat_completions_endpoint(self.api_base)
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_output_tokens,
            "temperature": temperature,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                req = request.Request(endpoint, data=body, headers=headers, method="POST")
                with request.urlopen(req, timeout=self.timeout_seconds) as response:
                    parsed = json.loads(response.read().decode("utf-8"))
                return {
                    "text": extract_chat_completion_text(parsed),
                    "response_id": parsed.get("id", "response-generic"),
                    "usage": parsed.get("usage", {}),
                }
            except (error.URLError, error.HTTPError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(1 + attempt)
        raise RuntimeError(
            f"OpenAI chat completion request failed: {format_request_error(last_error)}"
        )

    def translate(
        self,
        *,
        sample_id: str,
        source_text: str,
        prompt: str,
        user_content: str | None = None,
        model: str,
        max_output_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        result = self.complete(
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_content if user_content is not None else source_text},
            ],
            model=model,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )
        return {
            "prediction_en": result["text"],
            "response_id": result.get("response_id", f"response-{sample_id}"),
            "usage": result.get("usage", {}),
        }


def chat_completions_endpoint(api_base: str) -> str:
    return api_base if api_base.endswith("/chat/completions") else f"{api_base}/chat/completions"


def extract_chat_completion_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Could not extract choices from OpenAI-compatible chat completion payload")
    message = choices[0].get("message", {})
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        collected = [
            str(item.get("text", "")).strip()
            for item in content
            if isinstance(item, dict) and item.get("type") == "text" and item.get("text")
        ]
        text = "\n".join(part for part in collected if part)
        if text:
            return text
    raise ValueError("Could not extract message content from OpenAI-compatible chat completion payload")


def format_request_error(exc: Exception | None) -> str:
    if exc is None:
        return "unknown error"
    if isinstance(exc, error.HTTPError):
        detail = exc.read().decode("utf-8", errors="replace").strip()
        if detail:
            return f"{exc}; body={detail}"
    return str(exc)
