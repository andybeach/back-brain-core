"""AnthropicLLM retries transient failures, then reports them as LLMError so one artifact fails, not the run.

No network: the SDK client is replaced by a fake that raises or answers in turn.
"""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import pytest

from backbrain.llm import RETRIES, AnthropicLLM, LLMError, is_transport_error

# What a connection closed mid-stream raises: the HTTP library's own error, not the SDK's.
RemoteProtocolError = type("RemoteProtocolError", (Exception,), {"__module__": "httpx2._exceptions"})


def status_error(code: int) -> anthropic.APIStatusError:
    exc = anthropic.APIStatusError.__new__(anthropic.APIStatusError)
    exc.status_code, exc.message = code, f"status {code}"
    return exc


class _Stream:
    def __init__(self, outcome):
        self.outcome = outcome

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def make_llm(*outcomes):
    queue = list(outcomes)
    llm = AnthropicLLM.__new__(AnthropicLLM)
    llm._anthropic = anthropic
    llm._client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **_: _Stream(queue.pop(0))))
    llm.model_name, llm.effort, llm.fallbacks = "test-model", "high", False
    llm.slept = []
    llm._sleep = llm.slept.append
    return llm


OK = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text='{"ok": 1}')])


def call(llm):
    return llm.complete_json(system="s", user="u", schema={"type": "object"})


def test_a_connection_dropped_mid_stream_is_retried():
    llm = make_llm(RemoteProtocolError("peer closed connection"), OK)
    assert call(llm) == {"ok": 1}
    assert len(llm.slept) == 1


@pytest.mark.parametrize("code", [429, 500, 529])
def test_rate_limits_and_server_errors_are_retried(code):
    llm = make_llm(status_error(code), status_error(code), OK)
    assert call(llm) == {"ok": 1}
    assert len(llm.slept) == 2


def test_a_lasting_drop_becomes_an_llm_error_after_the_retries():
    llm = make_llm(*[RemoteProtocolError("closed")] * (RETRIES + 1))
    with pytest.raises(LLMError, match="connection dropped"):
        call(llm)
    assert len(llm.slept) == RETRIES


def test_a_client_error_is_not_retried():
    llm = make_llm(status_error(400))
    with pytest.raises(LLMError, match="API error 400"):
        call(llm)
    assert llm.slept == []


def test_other_exceptions_are_not_swallowed():
    llm = make_llm(ValueError("a bug"))
    with pytest.raises(ValueError):
        call(llm)
    assert not is_transport_error(ValueError("x")) and is_transport_error(RemoteProtocolError("x"))


def test_a_truncated_response_is_reported_as_truncation_not_retried():
    from backbrain.llm import LLMTruncated

    truncated = SimpleNamespace(stop_reason="max_tokens", content=[SimpleNamespace(type="text", text='{"ok": ')])
    llm = make_llm(truncated, OK)
    with pytest.raises(LLMTruncated, match="max_tokens"):
        call(llm)
    assert issubclass(LLMTruncated, LLMError)
