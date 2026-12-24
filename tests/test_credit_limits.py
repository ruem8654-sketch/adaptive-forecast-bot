"""Regression tests for OpenRouter 402 handling; never contact a live API."""

import asyncio

import litellm
import pytest
from forecasting_tools import GeneralLlm
from forecasting_tools.ai_models import general_llm

from main import CreditAwareLlm, runtime_llm


def credit_error(affordable, status=402):
    return litellm.APIError(
        status_code=status,
        message=f"OpenrouterException: You requested up to 4096 tokens, "
        f"but can only afford {affordable}.",
        llm_provider="openrouter",
        model="anthropic/claude-haiku-5.5",
    )


def make_model():
    return runtime_llm(
        model="openrouter/anthropic/claude-haiku-5.5:online",
        max_tokens=4096,
        min_tokens=1024,
    )


def test_request_is_capped_at_provider_boundary(monkeypatch):
    calls = []

    async def fake_completion(**kwargs):
        calls.append(kwargs)
        return litellm.ModelResponse()

    monkeypatch.setattr(general_llm, "acompletion", fake_completion)
    model = make_model()
    asyncio.run(model._call_litellm("example"))
    assert calls[0]["max_tokens"] == 4096
    assert calls[0]["model"].endswith(":online")


def test_credit_hint_retries_with_headroom_and_preserves_shared_model(monkeypatch):
    calls = []

    async def fake_completion(**kwargs):
        calls.append(kwargs["max_tokens"])
        if kwargs["max_tokens"] == 4096:
            raise credit_error("2,000")
        return litellm.ModelResponse()

    monkeypatch.setattr(general_llm, "acompletion", fake_completion)
    model = make_model()

    async def run():
        await asyncio.gather(
            model._call_litellm("question one"),
            model._call_litellm("question two"),
        )

    asyncio.run(run())
    assert sorted(calls) == [1800, 1800, 4096, 4096]
    assert model.litellm_kwargs["max_tokens"] == 4096


@pytest.mark.parametrize("affordable,status", [(100, 402), (2000, 429), (4096, 402)])
def test_not_enough_tokens_or_unrelated_error_propagates(monkeypatch, affordable, status):
    calls = []

    async def fake_completion(**kwargs):
        calls.append(kwargs["max_tokens"])
        raise credit_error(affordable, status)

    monkeypatch.setattr(general_llm, "acompletion", fake_completion)
    with pytest.raises(litellm.APIError):
        asyncio.run(make_model()._call_litellm("example"))
    assert calls == [4096]


def test_repeated_credit_rejection_is_not_looped(monkeypatch):
    calls = []

    async def fake_completion(**kwargs):
        calls.append(kwargs["max_tokens"])
        raise credit_error(2000 if len(calls) == 1 else 1100)

    monkeypatch.setattr(general_llm, "acompletion", fake_completion)
    with pytest.raises(litellm.APIError):
        asyncio.run(make_model()._call_litellm("example"))
    assert calls == [4096, 1800]


def test_preserves_custom_non_openrouter_model():
    model = runtime_llm(model="openai/gpt-4o-mini", max_tokens=4096, min_tokens=1024)
    assert isinstance(model, GeneralLlm)
    assert not isinstance(model, CreditAwareLlm)
    assert "max_tokens" not in model.litellm_kwargs


def test_invalid_token_bounds_are_rejected():
    with pytest.raises(ValueError):
        CreditAwareLlm(model="openrouter/example", max_tokens=100, min_tokens=200)
