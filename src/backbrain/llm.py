"""Model access. One narrow interface so the pipeline can be tested without a network.

``AnthropicLLM`` is the only real processor in phase one. Processor policy
(which vendor may perform ``extract`` / ``reason`` on which owner's material)
is carried on artifacts and evaluated in ``authorize``; this module only
performs the call.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_MODEL = "claude-opus-5"
# A dropped connection, an overloaded or failing server, or a rate limit is retried this many times
# (with RETRY_BACKOFF seconds before each), then reported as an LLMError so the caller records that
# one artifact as failed and goes on with the rest.
RETRIES = 3
RETRY_BACKOFF = (5.0, 20.0, 60.0)


def is_transport_error(exc: BaseException) -> bool:
    """A network failure below the SDK: a connection closed mid-stream raises the HTTP library's own
    error (httpx/httpcore), not one of the SDK's, when the response body is being read."""
    return any(c.__module__.split(".")[0].startswith(("httpx", "httpcore")) for c in type(exc).__mro__)


class LLMError(RuntimeError):
    pass


class LLMTruncated(LLMError):
    """The response hit ``max_tokens`` before it was complete. A caller that can ask for less in one call
    (a smaller part of the input) may retry; anyone else treats it as any other LLMError."""


class LLM(Protocol):
    model_name: str

    def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000
    ) -> dict[str, Any]: ...


@dataclass
class FakeLLM:
    """Returns queued responses in order. Used by tests."""

    responses: list[dict[str, Any]]
    model_name: str = "fake"
    calls: list[dict[str, Any]] = field(default_factory=list)

    def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000
    ) -> dict[str, Any]:
        self.calls.append({"system": system, "user": user, "schema": schema, "max_tokens": max_tokens})
        if not self.responses:
            raise LLMError("FakeLLM has no more queued responses")
        return self.responses.pop(0)


class AnthropicLLM:
    def __init__(self, model: str | None = None, effort: str | None = None, fallbacks: bool | None = None):
        import anthropic  # imported lazily so tests never need the SDK configured

        self._anthropic = anthropic
        # BRAIN_API_KEY takes precedence: Claude Code cloud environments reserve
        # ANTHROPIC_API_KEY and strip it from sessions. With no BRAIN_API_KEY the
        # SDK resolves credentials its usual way (ANTHROPIC_API_KEY, auth profile).
        self._client = anthropic.Anthropic(api_key=os.environ.get("BRAIN_API_KEY") or None)
        self.model_name = model or os.environ.get("BRAIN_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("BRAIN_EFFORT", "high")
        env_fallbacks = os.environ.get("BRAIN_FALLBACKS", "1") != "0"
        self.fallbacks = env_fallbacks if fallbacks is None else fallbacks
        self._sleep = time.sleep  # tests replace it

    def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        }
        message = self._send(kwargs)
        if message.stop_reason == "refusal":
            raise LLMError("model refused the request")
        if message.stop_reason == "max_tokens":
            raise LLMTruncated(f"response truncated at max_tokens ({max_tokens})")
        text = next((b.text for b in message.content if b.type == "text"), None)
        if text is None:
            raise LLMError("no text block in response")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(f"model returned invalid JSON: {exc}") from exc

    def _send(self, kwargs: dict[str, Any]) -> Any:
        """One streamed request, retried on transient failures (see RETRIES)."""
        for attempt in range(RETRIES + 1):
            try:
                return self._stream(kwargs)
            except self._anthropic.APIStatusError as exc:
                # 429 (rate limited), 5xx and 529 (overloaded) are worth another try; 4xx are not.
                if (exc.status_code == 429 or exc.status_code >= 500) and attempt < RETRIES:
                    self._sleep(RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)])
                    continue
                if isinstance(exc, self._anthropic.RateLimitError):
                    raise LLMError(f"rate limited: {exc.message}") from exc
                raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
            except self._anthropic.APIConnectionError as exc:
                if attempt < RETRIES:
                    self._sleep(RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)])
                    continue
                raise LLMError(f"connection error: {exc}") from exc
            except TypeError as exc:  # the SDK raises TypeError when no credential source resolves
                if "authentication" in str(exc).lower():
                    raise LLMError(
                        "no Anthropic credentials found: set BRAIN_API_KEY (or ANTHROPIC_API_KEY) or run `ant auth login`"
                    ) from exc
                raise
            except Exception as exc:
                if not is_transport_error(exc):
                    raise
                if attempt < RETRIES:
                    self._sleep(RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)])
                    continue
                raise LLMError(f"connection dropped: {type(exc).__name__}: {exc}") from exc
        raise AssertionError("unreachable")

    def _stream(self, kwargs: dict[str, Any]) -> Any:
        if self.fallbacks:
            # Server-side refusal fallback: if the primary model declines, the API
            # re-runs the request on a fallback model inside the same call.
            with self._client.beta.messages.stream(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            ) as stream:
                return stream.get_final_message()
        with self._client.messages.stream(**kwargs) as stream:
            return stream.get_final_message()


def get_llm() -> LLM:
    return AnthropicLLM()
