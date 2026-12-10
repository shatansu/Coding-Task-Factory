"""Explicitly opt-in live LLM smoke test (never runs during normal pytest runs)."""

from __future__ import annotations

import os

import pytest

from task_factory.config import LLMConfig, load_config
from task_factory.llm import (
    LLMBudgetTracker,
    LLMMessage,
    LLMRequest,
    create_llm_provider,
    resolve_api_key,
    run_llm_preflight,
)

_OPT_IN = os.environ.get("CTF_RUN_LIVE_LLM_TESTS", "").strip() == "1"
_LIVE_PROFILE = os.environ.get("CTF_LIVE_LLM_PROFILE", "").strip()
_HAS_OPENAI = bool(os.environ.get("OPENAI_API_KEY", "").strip())
_HAS_GEMINI = bool(
    os.environ.get("GEMINI_API_KEY", "").strip()
    or os.environ.get("GOOGLE_API_KEY", "").strip()
)


@pytest.mark.live_llm
@pytest.mark.skipif(
    not (_OPT_IN and (_HAS_OPENAI or _HAS_GEMINI)),
    reason=(
        "Explicitly opt-in live LLM test skipped unless CTF_RUN_LIVE_LLM_TESTS=1 "
        "and OPENAI_API_KEY or GEMINI_API_KEY/GOOGLE_API_KEY is set."
    ),
)
def test_live_provider_json_smoke() -> None:
    provider_name = "openai" if _HAS_OPENAI else "gemini"
    provider = create_llm_provider(
        LLMConfig(
            provider=provider_name,
            max_requests=2,
            max_total_tokens=2_000,
            max_output_tokens=256,
            timeout_seconds=30,
        )
    )
    resp = provider.generate(
        LLMRequest(
            messages=(
                LLMMessage(role="system", content="Return strict JSON only."),
                LLMMessage(role="user", content='Return {"pong": true}.'),
            ),
            purpose="live_smoke_check",
            response_format="json",
            json_required_keys=("pong",),
        )
    )
    assert isinstance(resp.parsed_json, dict)
    assert "pong" in resp.parsed_json
    assert resp.usage.total_tokens > 0


@pytest.mark.live_llm
@pytest.mark.skipif(
    not (_OPT_IN and _LIVE_PROFILE),
    reason=(
        "Explicitly opt-in live profile test skipped unless CTF_RUN_LIVE_LLM_TESTS=1 "
        "and CTF_LIVE_LLM_PROFILE=<profile_name> is set."
    ),
)
def test_live_profile_preflight_smoke() -> None:
    cfg = load_config(overrides={"llm": {"profile_name": _LIVE_PROFILE}})
    budget = LLMBudgetTracker(max_requests=4, max_total_tokens=4_096)
    provider = create_llm_provider(cfg.llm, budget=budget)
    api_key, _ = resolve_api_key(cfg.llm)
    report = run_llm_preflight(
        provider,
        profile_name=cfg.llm.profile_name,
        api_key=api_key,
        auth_mode=cfg.llm.resolved_auth_mode,
        custom_headers=cfg.llm.custom_headers,
        cost_policy=cfg.llm.resolved_cost_policy,
        allow_paid_consent=cfg.llm.allow_paid_consent,
    )
    assert report.ok is True
