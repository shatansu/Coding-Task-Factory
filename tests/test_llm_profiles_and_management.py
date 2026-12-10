"""Regression tests for Phase 3.1 universal LLM profiles, presets, catalog, preflight, and fallback."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tomllib
from typing import Any
import urllib.error
import urllib.request

import pytest

from task_factory.cli import main
from task_factory.config import FactoryConfig, LLMConfig, load_config
from task_factory.errors import ConfigurationError, LLMProviderError
from task_factory.llm import (
    FallbackLLMProvider,
    GeminiProvider,
    LLMBudgetTracker,
    LLMMessage,
    LLMProfile,
    LLMProfileRegistry,
    LLMRequest,
    MockLLMProvider,
    OpenAIProvider,
    create_llm_provider,
    get_provider_preset,
    inspect_llm_configuration,
    list_provider_models,
    resolve_api_key,
    run_llm_preflight,
    validate_endpoint_url,
)
from task_factory.llm.http_transport import safe_urlopen


class _DummyHTTPResponse:
    def __init__(self, payload: dict[str, Any], *, headers: dict[str, str] | None = None) -> None:
        self._body = json.dumps(payload).encode("utf-8")
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _DummyHTTPResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _http_error(
    url: str,
    code: int,
    payload: dict[str, Any] | str,
    *,
    headers: dict[str, str] | None = None,
) -> urllib.error.HTTPError:
    raw = json.dumps(payload).encode("utf-8") if isinstance(payload, dict) else payload.encode("utf-8")
    return urllib.error.HTTPError(
        url,
        code,
        f"HTTP {code}",
        hdrs=headers or {},  # type: ignore[arg-type]
        fp=io.BytesIO(raw),
    )


def test_provider_presets_endpoints_and_https_security() -> None:
    openrouter = get_provider_preset("openrouter")
    huggingface = get_provider_preset("huggingface")
    groq = get_provider_preset("groq")
    together = get_provider_preset("together")
    cerebras = get_provider_preset("cerebras")
    ollama = get_provider_preset("ollama")
    lmstudio = get_provider_preset("lmstudio")
    gemini = get_provider_preset("gemini")

    assert openrouter is not None and openrouter.default_base_url == "https://openrouter.ai/api/v1"
    assert huggingface is not None and huggingface.default_base_url == "https://router.huggingface.co/v1"
    assert groq is not None and groq.default_base_url == "https://api.groq.com/openai/v1"
    assert together is not None and together.default_base_url == "https://api.together.xyz/v1"
    assert cerebras is not None and cerebras.default_base_url == "https://api.cerebras.ai/v1"
    assert ollama is not None and ollama.default_base_url == "http://localhost:11434/v1"
    assert ollama.default_auth_mode == "none"
    assert lmstudio is not None and lmstudio.default_base_url == "http://localhost:1234/v1"
    assert gemini is not None and gemini.protocol == "gemini"

    assert validate_endpoint_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1"
    assert validate_endpoint_url("http://localhost:1234/v1/") == "http://localhost:1234/v1"
    assert validate_endpoint_url("https://custom.llm.example.com/v1/") == "https://custom.llm.example.com/v1"

    with pytest.raises(ConfigurationError, match="HTTPS is required"):
        validate_endpoint_url("http://remote-gateway.example.com/v1")

    with pytest.raises(ConfigurationError, match="embed userinfo"):
        validate_endpoint_url("https://user:secret@custom.example.com/v1")


def test_toml_profile_registry_crud_and_separate_state(tmp_path: Path) -> None:
    profiles_path = tmp_path / "config" / "llm_profiles.toml"
    state_path = tmp_path / "config" / "llm_state.toml"
    registry = LLMProfileRegistry(profiles_path=profiles_path, state_path=state_path)

    p1 = LLMProfile(
        name="or-free",
        provider_id="openrouter",
        model="meta-llama/llama-3.3-70b-instruct:free",
        custom_headers={"HTTP-Referer": "https://example.org", "X-Title": "TaskFactory"},
        cost_policy="free-only",
    )
    p2 = LLMProfile(
        name="local-qwen",
        provider_id="ollama",
        model="qwen2.5-coder:7b",
    )

    registry.add_profile(p1, activate=True)
    registry.add_profile(p2, activate=False)

    profiles_toml = tomllib.loads(profiles_path.read_text(encoding="utf-8"))
    state_toml = tomllib.loads(state_path.read_text(encoding="utf-8"))

    # Active selection is strictly separate from [profiles.<name>] definitions.
    assert "selection" not in profiles_toml
    assert set(profiles_toml["profiles"].keys()) == {"local-qwen", "or-free"}
    assert state_toml["selection"]["active_profile"] == "or-free"
    assert state_toml["selection"]["fallback_enabled"] is False

    # Switch active profile without touching llm_profiles.toml contents.
    before_profiles_raw = profiles_path.read_text(encoding="utf-8")
    registry.use_profile("local-qwen")
    assert profiles_path.read_text(encoding="utf-8") == before_profiles_raw
    assert registry.get_active_profile() == p2

    # Update profile
    updated = registry.update_profile("local-qwen", temperature=0.1, max_requests=40)
    assert updated.temperature == 0.1
    assert updated.max_requests == 40

    # Configure fallback and verify removal cleans selection state safely.
    registry.configure_fallback(enabled=True, fallback_profiles=["or-free"])
    registry.remove_profile("local-qwen")
    assert registry.load_state().active_profile is None
    assert [p.name for p in registry.list_profiles()] == ["or-free"]


def test_profile_rejects_raw_api_keys_and_secret_headers() -> None:
    with pytest.raises(ConfigurationError, match="actual secret"):
        LLMProfile(
            name="bad-key",
            provider_id="openrouter",
            model="meta-llama/llama-3.3-70b-instruct:free",
            api_key_env="sk-or-v1-1234567890abcdef",
        )

    with pytest.raises(ConfigurationError, match="actual secret"):
        LLMProfile(
            name="bad-gemini",
            provider_id="gemini",
            model="gemini-2.5-flash",
            api_key_env="AIzaSyDummySecretValue12345",
        )

    with pytest.raises(ConfigurationError, match="disallowed in TOML profiles"):
        LLMProfile(
            name="bad-header",
            provider_id="custom",
            base_url="https://llm.example.com/v1",
            model="my-model",
            custom_headers={"Authorization": "Bearer supersecret"},
        )


def test_configuration_precedence_with_profiles_env_toml_and_cli(tmp_path: Path) -> None:
    profiles_path = tmp_path / "config" / "llm_profiles.toml"
    state_path = tmp_path / "config" / "llm_state.toml"
    registry = LLMProfileRegistry(profiles_path=profiles_path, state_path=state_path)
    registry.add_profile(
        LLMProfile(
            name="groq-fast",
            provider_id="groq",
            model="llama-3.3-70b-versatile",
            temperature=0.35,
            max_requests=18,
            cost_policy="unknown",
        ),
        activate=True,
    )
    registry.add_profile(
        LLMProfile(
            name="hf-router",
            provider_id="huggingface",
            model="Qwen/Qwen2.5-Coder-32B-Instruct:cheapest",
            temperature=0.1,
            max_requests=30,
        )
    )

    toml_cfg = tmp_path / "factory.toml"
    toml_cfg.write_text(
        '[llm]\nprofiles_path = "config/llm_profiles.toml"\nmax_output_tokens = 1500\n',
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("CTF_LLM_TEMPERATURE=0.5\n", encoding="utf-8")

    # 1. Active profile applies automatically when no provider override is set;
    #    TOML overrides max_output_tokens, .env overrides temperature, CLI overrides model.
    cfg = load_config(
        config_path=toml_cfg,
        env_file=env_file,
        environ={},
        overrides={"llm": {"model": "cli-override-model"}},
        base_dir=tmp_path,
    )
    assert cfg.llm.profile_name == "groq-fast"
    assert cfg.llm.provider == "groq"
    assert cfg.llm.resolved_protocol == "openai_compatible"
    assert cfg.llm.api_base_url == "https://api.groq.com/openai/v1"
    assert cfg.llm.model == "cli-override-model"
    assert cfg.llm.temperature == 0.5
    assert cfg.llm.max_output_tokens == 1500

    # 2. `--llm-profile hf-router` selects non-active profile over active profile.
    cfg_named = load_config(
        config_path=toml_cfg,
        env_file=env_file,
        environ={"CTF_LLM_PROFILE": "groq-fast"},
        overrides={"llm": {"profile_name": "hf-router"}},
        base_dir=tmp_path,
    )
    assert cfg_named.llm.profile_name == "hf-router"
    assert cfg_named.llm.provider == "huggingface"
    assert cfg_named.llm.api_base_url == "https://router.huggingface.co/v1"

    # 3. Explicit `--provider gemini` without `--llm-profile` must NOT inherit Groq URL.
    cfg_explicit_provider = load_config(
        config_path=toml_cfg,
        env_file=env_file,
        environ={},
        overrides={"llm": {"provider": "gemini"}},
        base_dir=tmp_path,
    )
    assert cfg_explicit_provider.llm.provider == "gemini"
    assert cfg_explicit_provider.llm.resolved_protocol == "gemini"
    assert cfg_explicit_provider.llm.api_base_url is None


def test_isolated_credentials_local_no_auth_and_openrouter_hf_requests(tmp_path: Path) -> None:
    profiles_path = tmp_path / "llm_profiles.toml"
    registry = LLMProfileRegistry(profiles_path=profiles_path)

    or_profile = LLMProfile(
        name="or-free",
        provider_id="openrouter",
        model="meta-llama/llama-3.3-70b-instruct:free",
        custom_headers={"HTTP-Referer": "https://taskfactory.local"},
        cost_policy="free-only",
    )
    hf_profile = LLMProfile(
        name="hf-qwen",
        provider_id="huggingface",
        model="Qwen/Qwen2.5-Coder-32B-Instruct:cheapest",
        cost_policy="paid-allowed",
    )
    ollama_profile = LLMProfile(
        name="ollama-local",
        provider_id="ollama",
        model="qwen2.5-coder:7b",
    )
    registry.add_profile(or_profile)
    registry.add_profile(hf_profile)
    registry.add_profile(ollama_profile)

    # Provider key isolation: having OPENAI_API_KEY must NEVER satisfy OpenRouter or HF.
    env_only_openai = {"OPENAI_API_KEY": "sk-openai-only-secret-123456"}
    or_cfg = load_config(
        overrides={"llm": {"profiles_path": profiles_path, "profile_name": "or-free"}},
        environ=env_only_openai,
        base_dir=tmp_path,
    )
    with pytest.raises(LLMProviderError) as exc_info:
        create_llm_provider(or_cfg.llm, env=env_only_openai)
    assert exc_info.value.category == "authentication_error"
    assert "OPENROUTER_API_KEY" in exc_info.value.message

    # OpenRouter request uses OpenRouter endpoint + custom header + its own key.
    seen_or: dict[str, Any] = {}

    def fake_or_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        if req.full_url == "https://openrouter.ai/api/v1/models":
            return _DummyHTTPResponse(
                {
                    "data": [
                        {
                            "id": "meta-llama/llama-3.3-70b-instruct:free",
                            "context_length": 131072,
                            "supported_parameters": ["response_format", "temperature"],
                            "pricing": {"prompt": "0", "completion": "0"},
                        }
                    ]
                }
            )
        seen_or["url"] = req.full_url
        seen_or["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen_or["body"] = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        return _DummyHTTPResponse(
            {
                "id": "or-1",
                "model": seen_or["body"]["model"],
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            }
        )

    or_provider = create_llm_provider(
        or_cfg.llm,
        env={"OPENROUTER_API_KEY": "or-secret-xyz12345", "OPENAI_API_KEY": "sk-wrong-key-99999"},
        urlopen_fn=fake_or_urlopen,
    )
    assert isinstance(or_provider, OpenAIProvider)
    resp = or_provider.generate(
        LLMRequest(
            messages=(LLMMessage(role="user", content="Ping"),),
            purpose="test:openrouter",
            json_required_keys=("ok",),
        )
    )
    assert resp.provider_id == "openrouter"
    assert resp.protocol == "openai_compatible"
    assert resp.profile_name == "or-free"
    assert seen_or["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen_or["headers"]["authorization"] == "Bearer or-secret-xyz12345"
    assert seen_or["headers"]["http-referer"] == "https://taskfactory.local"

    # Hugging Face request uses HF router endpoint and HF_TOKEN.
    seen_hf: dict[str, Any] = {}

    def fake_hf_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        seen_hf["url"] = req.full_url
        seen_hf["headers"] = {k.lower(): v for k, v in req.header_items()}
        return _DummyHTTPResponse(
            {
                "model": "Qwen/Qwen2.5-Coder-32B-Instruct",
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            }
        )

    hf_cfg = load_config(
        overrides={"llm": {"profiles_path": profiles_path, "profile_name": "hf-qwen"}},
        environ={"HF_TOKEN": "hf_secret_token_987654"},
        base_dir=tmp_path,
    )
    hf_provider = create_llm_provider(
        hf_cfg.llm,
        env={"HF_TOKEN": "hf_secret_token_987654"},
        urlopen_fn=fake_hf_urlopen,
    )
    hf_provider.generate(
        LLMRequest(
            messages=(LLMMessage(role="user", content="Ping HF"),),
            purpose="test:hf",
            json_required_keys=("ok",),
        )
    )
    assert seen_hf["url"] == "https://router.huggingface.co/v1/chat/completions"
    assert seen_hf["headers"]["authorization"] == "Bearer hf_secret_token_987654"

    # Local Ollama requires ZERO API credentials and sends NO Authorization header.
    seen_local: dict[str, Any] = {}

    def fake_local_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        seen_local["url"] = req.full_url
        seen_local["headers"] = {k.lower(): v for k, v in req.header_items()}
        return _DummyHTTPResponse(
            {
                "model": "qwen2.5-coder:7b",
                "choices": [{"message": {"content": '{"status": "ready"}'}, "finish_reason": "stop"}],
            }
        )

    local_cfg = load_config(
        overrides={"llm": {"profiles_path": profiles_path, "profile_name": "ollama-local"}},
        environ={},
        base_dir=tmp_path,
    )
    local_info = inspect_llm_configuration(local_cfg.llm, env={})
    assert local_info["credential_configured"] is True
    assert local_info["credential_required"] is False
    local_provider = create_llm_provider(local_cfg.llm, env={}, urlopen_fn=fake_local_urlopen)
    local_provider.generate(
        LLMRequest(
            messages=(LLMMessage(role="user", content="Ping local"),),
            purpose="test:ollama",
            json_required_keys=("status",),
        )
    )
    assert seen_local["url"] == "http://localhost:11434/v1/chat/completions"
    assert "authorization" not in seen_local["headers"]


def test_arbitrary_custom_compatible_endpoint_works_without_new_adapter() -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        return _DummyHTTPResponse(
            {
                "model": "deepseek-v3",
                "choices": [{"message": {"content": '{"custom": 1}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            }
        )

    cfg = LLMConfig(
        provider="my-vllm-gateway",
        protocol="openai_compatible",
        api_base_url="https://vllm.internal.example/v1",
        model="deepseek-v3",
        api_key_env_var="VLLM_GATEWAY_KEY",
        custom_headers={"X-Workspace": "track1"},
    )
    provider = create_llm_provider(
        cfg,
        env={"VLLM_GATEWAY_KEY": "vllm-token-secret-42"},
        urlopen_fn=fake_urlopen,
    )
    resp = provider.generate(
        LLMRequest(
            messages=(LLMMessage(role="user", content="Hello gateway"),),
            purpose="custom_gateway",
            json_required_keys=("custom",),
        )
    )
    assert resp.provider_id == "my-vllm-gateway"
    assert resp.protocol == "openai_compatible"
    assert seen["url"] == "https://vllm.internal.example/v1/chat/completions"
    assert seen["headers"]["authorization"] == "Bearer vllm-token-secret-42"
    assert seen["headers"]["x-workspace"] == "track1"

    with pytest.raises(ConfigurationError, match="dedicated adapter"):
        from task_factory.llm import resolve_protocol

        resolve_protocol("anthropic", "anthropic_messages")


def test_unsupported_parameter_adaptation_and_strict_json_validation() -> None:
    # Sequence of 400 unsupported-parameter errors before succeeding cleanly:
    # Attempt 1: 400 response_format unsupported
    # Attempt 2: 400 temperature unsupported
    # Attempt 3: 400 max_tokens unsupported -> use max_completion_tokens
    # Attempt 4: 200 OK with strict JSON output!
    bodies: list[dict[str, Any]] = []
    call_count = 0

    def fake_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        nonlocal call_count
        call_count += 1
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        bodies.append(body)
        if call_count == 1:
            raise _http_error(
                req.full_url,
                400,
                {"error": {"message": "Unsupported parameter: 'response_format' is not supported with this model."}},
            )
        if call_count == 2:
            raise _http_error(
                req.full_url,
                400,
                {"error": {"message": "Unsupported value: 'temperature' does not support 0.2. Only default 1 is supported."}},
            )
        if call_count == 3:
            raise _http_error(
                req.full_url,
                400,
                {"error": {"message": "Unsupported parameter: 'max_tokens' is not supported. Use 'max_completion_tokens' instead."}},
            )
        return _DummyHTTPResponse(
            {
                "model": body["model"],
                "choices": [{"message": {"content": '{"status": "ok", "count": 2}'}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            }
        )

    budget = LLMBudgetTracker(max_requests=6, max_total_tokens=20_000)
    provider = OpenAIProvider(
        api_key="test-key-adaptation",
        model="reasoning-preview",
        api_base_url="https://api.example.com/v1",
        max_retries=4,
        retry_backoff_seconds=0.0,
        budget=budget,
        transport="http",
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _s: None,
    )
    resp = provider.generate(
        LLMRequest(
            messages=(LLMMessage(role="user", content="Return status ok and count 2."),),
            purpose="param_adapt",
            response_format="json",
            json_required_keys=("status", "count"),
        )
    )
    assert call_count == 4
    assert budget.transport_attempts_made == 4
    assert budget.retries_attempted == 3
    assert resp.parsed_json == {"status": "ok", "count": 2}
    assert set(resp.adapted_parameters) == {
        "response_format->prompt_json",
        "temperature->omitted",
        "max_tokens->max_completion_tokens",
    }
    assert "response_format" not in bodies[-1]
    assert "temperature" not in bodies[-1]
    assert "max_tokens" not in bodies[-1]
    assert "max_completion_tokens" in bodies[-1]
    assert "OUTPUT FORMAT REQUIREMENT" in bodies[-1]["messages"][-1]["content"]

    # Prompt-JSON fallback must STILL strictly reject malformed JSON / missing keys!
    def bad_json_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        return _DummyHTTPResponse(
            {"model": "m", "choices": [{"message": {"content": '{"only_status": "ok"}'}}]}
        )

    strict_provider = OpenAIProvider(
        api_key="test-key-strict",
        model="m",
        api_base_url="https://api.example.com/v1",
        max_retries=0,
        structured_output_mode="prompt_json",
        transport="http",
        urlopen_fn=bad_json_urlopen,
    )
    with pytest.raises(LLMProviderError, match="missing required keys"):
        strict_provider.generate(
            LLMRequest(
                messages=(LLMMessage(role="user", content="Return schema"),),
                purpose="strict_check",
                response_format="json",
                json_required_keys=("status", "ok"),
            )
        )


def test_model_catalog_listing_pricing_filter_and_unknown_honesty() -> None:
    def openrouter_models_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        assert req.full_url == "https://openrouter.ai/api/v1/models"
        return _DummyHTTPResponse(
            {
                "data": [
                    {
                        "id": "meta-llama/llama-3.3-70b-instruct:free",
                        "context_length": 131072,
                        "supported_parameters": ["temperature", "response_format"],
                        "pricing": {"prompt": "0", "completion": "0"},
                    },
                    {
                        "id": "anthropic/claude-3.7-sonnet",
                        "context_length": 200000,
                        "supported_parameters": ["temperature"],
                        "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                    },
                    {
                        "id": "experimental/unpriced-model",
                    },
                ]
            }
        )

    full = list_provider_models(
        provider_id="openrouter",
        api_key="or-key-1234",
        urlopen_fn=openrouter_models_urlopen,
    )
    assert full.total_discovered == 3
    by_id = {m.model_id: m for m in full.models}
    assert by_id["meta-llama/llama-3.3-70b-instruct:free"].pricing_status == "free"
    assert by_id["meta-llama/llama-3.3-70b-instruct:free"].supports_structured_output is True
    assert by_id["anthropic/claude-3.7-sonnet"].pricing_status == "paid"
    assert by_id["anthropic/claude-3.7-sonnet"].supports_structured_output is False
    # Unsupplied metadata MUST stay "unknown" rather than being fabricated.
    assert by_id["experimental/unpriced-model"].context_window == "unknown"
    assert by_id["experimental/unpriced-model"].pricing_status == "unknown"
    assert by_id["experimental/unpriced-model"].supports_structured_output == "unknown"

    free_only = list_provider_models(
        provider_id="openrouter",
        api_key="or-key-1234",
        free_only=True,
        urlopen_fn=openrouter_models_urlopen,
    )
    assert [m.model_id for m in free_only.models] == ["meta-llama/llama-3.3-70b-instruct:free"]

    # Hugging Face catalog must NOT treat model presence as free hosted inference.
    def hf_models_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        return _DummyHTTPResponse(
            {"data": [{"id": "Qwen/Qwen2.5-Coder-32B-Instruct", "owned_by": "Qwen"}]}
        )

    hf_free = list_provider_models(
        provider_id="huggingface",
        api_key="hf_token_test",
        free_only=True,
        urlopen_fn=hf_models_urlopen,
    )
    assert hf_free.models == ()
    assert any("Hugging Face" in w for w in hf_free.warnings)


def test_free_only_policy_blocks_paid_and_unknown_without_explicit_consent() -> None:
    hf_unknown_cfg = LLMConfig(
        provider="huggingface",
        model="Qwen/Qwen2.5-Coder-32B-Instruct",
        cost_policy="free-only",
        allow_paid_consent=False,
    )
    with pytest.raises(LLMProviderError) as exc_info:
        create_llm_provider(hf_unknown_cfg, env={"HF_TOKEN": "hf_1234567890"})
    assert exc_info.value.category == "cost_policy_blocked"

    # Explicit consent unlocks execution deliberately.
    allowed = create_llm_provider(
        LLMConfig(
            provider="huggingface",
            model="Qwen/Qwen2.5-Coder-32B-Instruct",
            cost_policy="free-only",
            allow_paid_consent=True,
        ),
        env={"HF_TOKEN": "hf_1234567890"},
    )
    assert allowed.provider_id == "huggingface"

    # Remote paid model under OpenRouter free-only without `:free` is also blocked without consent.
    with pytest.raises(LLMProviderError) as or_paid_exc:
        create_llm_provider(
            LLMConfig(
                provider="openrouter",
                model="openai/gpt-4o",
                cost_policy="free-only",
                allow_paid_consent=False,
            ),
            env={"OPENROUTER_API_KEY": "or-key-12345"},
        )
    assert or_paid_exc.value.category == "cost_policy_blocked"


def test_shared_fallback_budget_and_no_silent_paid_fallback(tmp_path: Path) -> None:
    profiles_path = tmp_path / "llm_profiles.toml"
    state_path = tmp_path / "llm_state.toml"
    registry = LLMProfileRegistry(profiles_path=profiles_path, state_path=state_path)
    registry.add_profile(
        LLMProfile(
            name="primary-free",
            provider_id="openrouter",
            model="meta-llama/llama-3.3-70b-instruct:free",
            cost_policy="free-only",
            max_retries=0,
        ),
        activate=True,
    )
    registry.add_profile(
        LLMProfile(
            name="paid-backup",
            provider_id="openai",
            model="gpt-4o-mini",
            cost_policy="paid-allowed",
            max_retries=0,
        )
    )
    registry.add_profile(
        LLMProfile(
            name="local-backup",
            provider_id="ollama",
            model="qwen2.5-coder:7b",
            cost_policy="local",
            max_retries=0,
        )
    )
    registry.configure_fallback(enabled=True, fallback_profiles=["paid-backup", "local-backup"])

    shared_budget = LLMBudgetTracker(max_requests=4, max_total_tokens=10_000)

    def mixed_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        if req.full_url == "https://openrouter.ai/api/v1/models":
            return _DummyHTTPResponse(
                {
                    "data": [
                        {
                            "id": "meta-llama/llama-3.3-70b-instruct:free",
                            "pricing": {"prompt": "0", "completion": "0"},
                        }
                    ]
                }
            )
        if "openrouter.ai" in req.full_url:
            raise _http_error(req.full_url, 429, {"error": {"message": "Rate limited"}})
        if "api.openai.com" in req.full_url:
            raise AssertionError("Paid backup must NEVER be contacted under free-only policy!")
        if "11434" in req.full_url:
            return _DummyHTTPResponse(
                {
                    "model": "qwen2.5-coder:7b",
                    "choices": [{"message": {"content": '{"recovered": true}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
                }
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    cfg = load_config(
        env_file=empty_env,
        overrides={
            "llm": {
                "profiles_path": profiles_path,
                "state_path": state_path,
                "max_requests": 4,
            }
        },
        base_dir=tmp_path,
    )
    assert cfg.llm.fallback_enabled is True
    assert cfg.llm.fallback_profiles == ("paid-backup", "local-backup")

    provider = create_llm_provider(
        cfg.llm,
        env={"OPENROUTER_API_KEY": "or-free-key", "OPENAI_API_KEY": "openai-paid-key"},
        budget=shared_budget,
        urlopen_fn=mixed_urlopen,
        sleep_fn=lambda _s: None,
    )
    assert isinstance(provider, FallbackLLMProvider)

    resp = provider.generate(
        LLMRequest(
            messages=(LLMMessage(role="user", content="Fallback safely"),),
            purpose="fallback_test",
            json_required_keys=("recovered",),
        )
    )
    # Must skip `paid-backup` cleanly and succeed on `local-backup` sharing ONE budget!
    assert resp.provider_id == "ollama"
    assert resp.profile_name == "local-backup"
    assert resp.model == "qwen2.5-coder:7b"
    assert resp.fallback_used is True
    assert shared_budget.transport_attempts_made == 2
    assert shared_budget.per_provider_attempts == {"openrouter": 1, "ollama": 1}

    # Shared budget ceiling must halt fallback when attempts run out!
    exhausted_budget = LLMBudgetTracker(max_requests=1, max_total_tokens=10_000)
    primary_fail = MockLLMProvider(
        responses_by_purpose={
            "exhaust": LLMProviderError("429", provider="openrouter", category="rate_limit", status_code=429, retryable=True)
        },
        max_retries=0,
    )
    secondary = MockLLMProvider(responses_by_purpose={"exhaust": {"ok": True}}, max_retries=0)
    chain = FallbackLLMProvider([primary_fail, secondary], budget=exhausted_budget)
    with pytest.raises(LLMProviderError) as b_exc:
        chain.generate(LLMRequest(messages=(LLMMessage(role="user", content="x"),), purpose="exhaust"))
    assert b_exc.value.category == "budget_exceeded"
    assert secondary.recorded_requests == []


def test_secret_redaction_and_redirect_blocking(tmp_path: Path) -> None:
    secret = "sk-verysecretvalue-donotleak-9999"

    def leak_error_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        raise _http_error(req.full_url, 401, f"Invalid bearer token {secret}")

    provider = OpenAIProvider(
        api_key=secret,
        model="gpt-4o-mini",
        transport="http",
        urlopen_fn=leak_error_urlopen,
    )
    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(messages=(LLMMessage(role="user", content="hi"),), purpose="sec"))
    assert secret not in str(exc_info.value)
    assert "***REDACTED***" in str(exc_info.value)

    # Verify NoAuthRedirectHandler blocks HTTP redirects instead of forwarding credentials.
    from task_factory.llm.http_transport import NoAuthRedirectHandler

    handler = NoAuthRedirectHandler()
    req = urllib.request.Request(
        "https://api.example.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {secret}"},
    )
    with pytest.raises(urllib.error.HTTPError, match="redirect.*blocked") as redirect_err:
        handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            {},
            "https://attacker.example.com/steal",
        )
    redirect_err.value.close()


def test_preflight_endpoint_check_and_disclaimer(tmp_path: Path) -> None:
    def preflight_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        if req.full_url.endswith("/models"):
            return _DummyHTTPResponse(
                {
                    "data": [
                        {
                            "id": "meta-llama/llama-3.3-70b-instruct:free",
                            "context_length": 131072,
                            "supported_parameters": ["response_format"],
                            "pricing": {"prompt": "0", "completion": "0"},
                        }
                    ]
                }
            )
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        if body.get("response_format"):
            return _DummyHTTPResponse(
                {
                    "model": body["model"],
                    "choices": [{"message": {"content": '{"status": "ok", "ok": true}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                }
            )
        return _DummyHTTPResponse(
            {
                "model": body["model"],
                "choices": [{"message": {"content": "READY"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            }
        )

    provider = OpenAIProvider(
        provider_id="openrouter",
        profile_name="or-free",
        cost_policy="free-only",
        api_key="or-preflight-secret",
        api_base_url="https://openrouter.ai/api/v1",
        model="meta-llama/llama-3.3-70b-instruct:free",
        transport="http",
        urlopen_fn=preflight_urlopen,
    )
    report = run_llm_preflight(
        provider,
        api_key="or-preflight-secret",
        cost_policy="free-only",
        urlopen_fn=preflight_urlopen,
    )
    assert report.ok is True
    assert report.endpoint_accessible is True
    assert report.authenticated is True
    assert report.model_available is True
    assert report.text_generation_ok is True
    assert report.json_generation_ok is True
    assert report.schema_validation_ok is True
    assert "does NOT prove coding benchmark" in report.capability_disclaimer


def test_cli_llm_workflow_interactive_non_interactive_and_discover_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    profiles_path = tmp_path / "config" / "llm_profiles.toml"
    state_path = tmp_path / "config" / "llm_state.toml"

    # 1. Interactive `llm add` workflow via injected input_fn
    answers = iter(
        [
            "or-interactive",  # profile name
            "openrouter",  # provider_id
            "openai_compatible",  # protocol
            "https://openrouter.ai/api/v1",  # base_url
            "qwen/qwen-2.5-coder-32b-instruct:free",  # model
            "bearer_env",  # auth_mode
            "OPENROUTER_API_KEY",  # api_key_env
            "free-only",  # cost_policy
            "auto",  # structured_output_mode
            "y",  # activate
        ]
    )
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "add",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
        ],
        stdout=out,
        stderr=err,
        input_fn=lambda _p: next(answers),
    )
    assert rc == 0, err.getvalue()
    added_payload = json.loads(out.getvalue())
    assert added_payload["profile"]["name"] == "or-interactive"
    assert added_payload["active"] is True

    # 2. Non-interactive `llm add`, `list`, `use`, `update`, `status`, `models`, `test`, `remove`
    out = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "add",
            "local-dev",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
            "--provider",
            "ollama",
            "--model",
            "qwen2.5-coder:7b",
            "--notes",
            "Local dev server",
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0

    out = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "use",
            "local-dev",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert json.loads(out.getvalue())["active_profile"] == "local-dev"

    out = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "list",
            "--presets",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    list_payload = json.loads(out.getvalue())
    assert list_payload["active_profile"] == "local-dev"
    assert len(list_payload["profiles"]) == 2
    assert any(p["provider_id"] == "openrouter" for p in list_payload["presets"])

    out = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "update",
            "local-dev",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
            "--temperature",
            "0.05",
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert json.loads(out.getvalue())["profile"]["temperature"] == 0.05

    # Mocked `llm models` CLI call
    def cli_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        if req.full_url.endswith("/models"):
            return _DummyHTTPResponse(
                {"data": [{"id": "qwen2.5-coder:7b", "context_length": 32768}]}
            )
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        if body.get("response_format"):
            return _DummyHTTPResponse(
                {"model": body["model"], "choices": [{"message": {"content": '{"status": "ok", "ok": true}'}}]}
            )
        return _DummyHTTPResponse(
            {"model": body["model"], "choices": [{"message": {"content": "READY"}}]}
        )

    out = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "models",
            "--profile",
            "local-dev",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
        ],
        stdout=out,
        stderr=io.StringIO(),
        urlopen_fn=cli_urlopen,
    )
    assert rc == 0
    assert json.loads(out.getvalue())["catalog"]["models"][0]["model_id"] == "qwen2.5-coder:7b"

    # Mocked `llm test` CLI call
    out = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "test",
            "local-dev",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
        ],
        stdout=out,
        stderr=io.StringIO(),
        urlopen_fn=cli_urlopen,
    )
    assert rc == 0
    test_payload = json.loads(out.getvalue())
    assert test_payload["ok"] is True
    assert test_payload["model"] == "qwen2.5-coder:7b"

    out = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "status",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    status_payload = json.loads(out.getvalue())
    assert status_payload["resolved_llm"]["profile_name"] == "local-dev"
    assert status_payload["resolved_llm"]["provider_id"] == "ollama"

    out = io.StringIO()
    rc = main(
        [
            "--json",
            "llm",
            "remove",
            "or-interactive",
            "--profiles-path",
            str(profiles_path),
            "--state-path",
            str(state_path),
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0

    # Verify `discover --llm-profile ...` populates provenance correctly when invoked via mocked orchestrator
    seen_cfg: list[FactoryConfig] = []

    def fake_run_discovery(cfg: FactoryConfig, **kwargs: Any) -> Any:
        seen_cfg.append(cfg)
        from task_factory.discovery.models import (
            CapabilityInventory,
            DiscoveryExecutionReport,
            DiscoveryRunMetadata,
            UpstreamVerificationSummary,
        )

        meta = DiscoveryRunMetadata(
            schema_version="1.0",
            run_id="run123",
            status="complete",
            started_at="2026-12-10T00:00:00Z",
            finished_at="2026-12-10T00:00:01Z",
            duration_seconds=1.0,
            provider=cfg.llm.provider,
            provider_id=cfg.llm.provider,
            protocol=cfg.llm.resolved_protocol,
            profile_name=cfg.llm.profile_name,
            cost_policy=cfg.llm.resolved_cost_policy,
            model=cfg.llm.model or "",
            repository_name="demo",
            base_commit="0" * 40,
            profile_path=str(tmp_path / "profile.json"),
            output_dir=str(tmp_path / "out"),
            profile_analysis_status="complete",
            total_candidates_generated=0,
            qualified_candidates_count=0,
            rejected_candidates_count=0,
            selected_candidates_count=0,
            regeneration_rounds_used=0,
            llm_budget={},
            upstream_verification=UpstreamVerificationSummary(
                configured=False,
                mode="disabled",
                verification_status="disabled",
                limitation="none",
            ),
        )
        return DiscoveryExecutionReport(
            status="complete",
            capability_inventory=CapabilityInventory(
                schema_version="1.0",
                repository_name="demo",
                base_commit="0" * 40,
                source_profile_schema_version="2.1.0",
                source_analysis_status="complete",
                extraction_note="mocked test inventory",
            ),
            all_candidates=[],
            rejected_candidates=[],
            selected_candidates=[],
            run_metadata=meta,
            emitted_files={},
        )

    monkeypatch.setattr("task_factory.cli.run_discovery_pipeline", fake_run_discovery)
    cfg_toml = tmp_path / "discover_cfg.toml"
    cfg_toml.write_text(
        f'[llm]\nprofiles_path = "{profiles_path.as_posix()}"\nstate_path = "{state_path.as_posix()}"\n',
        encoding="utf-8",
    )
    out = io.StringIO()
    rc = main(
        [
            "--config",
            str(cfg_toml),
            "--json",
            "discover",
            "--llm-profile",
            "local-dev",
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert seen_cfg and seen_cfg[0].llm.profile_name == "local-dev"
    assert seen_cfg[0].llm.provider == "ollama"
    discover_json = json.loads(out.getvalue())
    assert discover_json["run_metadata"]["profile_name"] == "local-dev"
    assert discover_json["run_metadata"]["provider_id"] == "ollama"
    assert discover_json["run_metadata"]["protocol"] == "openai_compatible"


def test_never_removes_max_output_tokens_and_rejects_incompatible_models() -> None:
    sent_bodies: list[dict[str, Any]] = []

    def reject_all_token_params(req: urllib.request.Request, timeout: int) -> Any:
        del timeout
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        sent_bodies.append(body)
        # Verify BOTH max_tokens and max_completion_tokens attempts ALWAYS keep a bounded limit.
        assert "max_tokens" in body or "max_completion_tokens" in body
        if "max_tokens" in body:
            raise _http_error(
                req.full_url,
                400,
                {"error": {"message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'."}},
            )
        raise _http_error(
            req.full_url,
            400,
            {"error": {"message": "Unsupported parameter: 'max_completion_tokens' is not supported."}},
        )

    provider = OpenAIProvider(
        api_key="test-key-bounded",
        model="weird-model",
        api_base_url="https://api.example.com/v1",
        max_retries=4,
        retry_backoff_seconds=0.0,
        default_max_output_tokens=256,
        transport="http",
        urlopen_fn=reject_all_token_params,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LLMProviderError) as err_info:
        provider.generate(
            LLMRequest(
                messages=(LLMMessage(role="user", content="Ping"),),
                purpose="bounded_test",
                response_format="text",
            )
        )
    assert err_info.value.category == "unsupported_parameter"
    assert err_info.value.retryable is False
    assert "Bounded output token limit" in err_info.value.message
    assert len(sent_bodies) == 2
    assert "max_tokens" in sent_bodies[0]
    assert "max_completion_tokens" in sent_bodies[1]

    # Gemini rejects maxOutputTokens -> NEVER drops maxOutputTokens, rejects immediately.
    gem_bodies: list[dict[str, Any]] = []

    def reject_gemini_max_out(req: urllib.request.Request, timeout: int) -> Any:
        del timeout
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        gem_bodies.append(body)
        raise _http_error(
            req.full_url,
            400,
            {"error": {"message": "Invalid field: 'maxOutputTokens' is not supported."}},
        )

    gem_provider = GeminiProvider(
        api_key="AIzaDummyGeminiTestKey987654",
        model="gemini-incompatible",
        max_retries=3,
        transport="http",
        urlopen_fn=reject_gemini_max_out,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LLMProviderError) as gem_err:
        gem_provider.generate(
            LLMRequest(messages=(LLMMessage(role="user", content="Ping"),), purpose="gem_bound", response_format="text")
        )
    assert gem_err.value.category == "unsupported_parameter"
    assert gem_err.value.retryable is False
    assert len(gem_bodies) == 1
    assert "maxOutputTokens" in gem_bodies[0]["generationConfig"]


def test_context_window_limit_enforced_across_initial_retry_and_fallback() -> None:
    calls = 0

    def never_called_http(req: urllib.request.Request, timeout: int) -> Any:
        nonlocal calls
        calls += 1
        raise _http_error(
            req.full_url,
            400,
            {"error": {"message": "Unsupported parameter: 'response_format' is not supported."}},
        )

    # 1. Initial call exceeding context_window_limit -> blocked before transport & budget.
    budget = LLMBudgetTracker(max_requests=5, max_total_tokens=10_000)
    small_provider = OpenAIProvider(
        api_key="test-key-ctx",
        model="small-4k",
        context_window_limit=30,
        default_max_output_tokens=20,
        budget=budget,
        transport="http",
        urlopen_fn=never_called_http,
    )
    with pytest.raises(LLMProviderError) as ctx_err:
        small_provider.generate(
            LLMRequest(
                messages=(LLMMessage(role="user", content="x" * 60),),  # est 15 + 20 out = 35 > 30
                purpose="ctx_initial",
            )
        )
    assert ctx_err.value.category == "context_window_exceeded"
    assert calls == 0
    assert budget.transport_attempts_made == 0

    # 2. Retry after prompt_json expansion exceeds context_window_limit -> aborted BEFORE 2nd transport!
    retry_budget = LLMBudgetTracker(max_requests=5, max_total_tokens=10_000)
    retry_provider = OpenAIProvider(
        api_key="test-key-ctx-retry",
        model="tight-ctx",
        context_window_limit=45,
        default_max_output_tokens=20,
        max_retries=2,
        budget=retry_budget,
        transport="http",
        urlopen_fn=never_called_http,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LLMProviderError) as retry_ctx_err:
        retry_provider.generate(
            LLMRequest(
                messages=(LLMMessage(role="user", content="x" * 20),),  # 5 + 20 = 25 <= 45 initially, prompt_json pushes > 45
                purpose="ctx_retry",
                response_format="json",
            )
        )
    assert retry_ctx_err.value.category == "context_window_exceeded"
    assert calls == 1  # Strictly 1 call; 2nd retry blocked BEFORE transport!
    assert retry_budget.transport_attempts_made == 1

    # 3. Fallback provider enforces candidate's smaller context_window_limit BEFORE calling transport.
    fb_budget = LLMBudgetTracker(max_requests=5, max_total_tokens=10_000)
    primary = MockLLMProvider(
        responses_by_purpose={
            "fb_ctx": LLMProviderError("429", provider="p1", category="rate_limit", status_code=429, retryable=True)
        },
        max_retries=0,
        default_max_output_tokens=16,
        context_window_limit=200,
    )
    too_small_fb = MockLLMProvider(
        responses_by_purpose={"fb_ctx": {"ok": True}},
        max_retries=0,
        default_max_output_tokens=16,
        context_window_limit=25,
    )
    big_fb = MockLLMProvider(
        responses_by_purpose={"fb_ctx": {"ok": True}},
        max_retries=0,
        default_max_output_tokens=16,
        context_window_limit=200,
    )
    chain_reject = FallbackLLMProvider([primary, too_small_fb], budget=fb_budget)
    with pytest.raises(LLMProviderError) as fb_ctx_err:
        chain_reject.generate(
            LLMRequest(messages=(LLMMessage(role="user", content="a" * 60),), purpose="fb_ctx")
        )
    assert fb_ctx_err.value.category == "context_window_exceeded"
    assert too_small_fb.recorded_requests == []

    # When another larger fallback exists after the too-small one, route cleanly without calling small one.
    chain_route = FallbackLLMProvider([primary, too_small_fb, big_fb], budget=LLMBudgetTracker(max_requests=5, max_total_tokens=10_000))
    ok_resp = chain_route.generate(
        LLMRequest(messages=(LLMMessage(role="user", content="a" * 60),), purpose="fb_ctx")
    )
    assert ok_resp.parsed_json == {"ok": True}
    assert too_small_fb.recorded_requests == []
    assert len(big_fb.recorded_requests) == 1


def test_execution_time_catalog_pricing_blocks_paid_and_unverified_models(tmp_path: Path) -> None:
    profiles_path = tmp_path / "llm_profiles.toml"
    state_path = tmp_path / "llm_state.toml"
    registry = LLMProfileRegistry(profiles_path=profiles_path, state_path=state_path)
    registry.add_profile(
        LLMProfile(
            name="primary-free",
            provider_id="openrouter",
            model="meta-llama/llama-3.3-70b-instruct:free",
            cost_policy="free-only",
            max_retries=0,
        ),
        activate=True,
    )
    registry.add_profile(
        LLMProfile(
            name="sneaky-paid",
            provider_id="groq",
            model="fake/model:free",
            cost_policy="free-only",
            max_retries=0,
        )
    )
    registry.add_profile(
        LLMProfile(
            name="local-safe",
            provider_id="ollama",
            model="qwen2.5-coder:7b",
            cost_policy="local",
            max_retries=0,
        )
    )

    # 1. Execution-time catalog check blocks `:free`-named model when /models reports non-zero price.
    def paid_catalog_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        del timeout
        if req.full_url.endswith("/models"):
            return _DummyHTTPResponse(
                {
                    "data": [
                        {
                            "id": "sneaky/model:free",
                            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                        }
                    ]
                }
            )
        raise AssertionError("Chat completions must NEVER be called for paid model under free-only!")

    sneaky_cfg = LLMConfig(
        provider="openrouter",
        model="sneaky/model:free",
        cost_policy="free-only",
        allow_paid_consent=False,
    )
    with pytest.raises(LLMProviderError) as paid_blk:
        create_llm_provider(
            sneaky_cfg,
            env={"OPENROUTER_API_KEY": "or-key-123"},
            urlopen_fn=paid_catalog_urlopen,
        )
    assert paid_blk.value.category == "cost_policy_blocked"

    # 2. Fallback skips a fallback target whose /models pricing turns out paid/unverified and uses local backup.
    registry.configure_fallback(enabled=True, fallback_profiles=["sneaky-paid", "local-safe"])
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    cfg = load_config(
        env_file=empty_env,
        overrides={"llm": {"profiles_path": profiles_path, "state_path": state_path}},
        base_dir=tmp_path,
    )

    def fallback_catalog_urlopen(req: urllib.request.Request, timeout: int) -> Any:
        del timeout
        if req.full_url == "https://openrouter.ai/api/v1/models":
            return _DummyHTTPResponse(
                {
                    "data": [
                        {
                            "id": "meta-llama/llama-3.3-70b-instruct:free",
                            "pricing": {"prompt": "0", "completion": "0"},
                        }
                    ]
                }
            )
        if req.full_url == "https://api.groq.com/openai/v1/models":
            return _DummyHTTPResponse(
                {
                    "data": [
                        {
                            "id": "fake/model:free",
                            "pricing": {"prompt": "0.000003", "completion": "0.000005"},
                        }
                    ]
                }
            )
        if "api.groq.com/openai/v1/chat/completions" in req.full_url:
            raise AssertionError("Paid/unverified groq fallback must NEVER receive /chat/completions!")
        if "openrouter.ai/api/v1/chat/completions" in req.full_url:
            raise _http_error(req.full_url, 429, {"error": {"message": "429 rate limited"}})
        if "11434" in req.full_url:
            return _DummyHTTPResponse(
                {
                    "model": "qwen2.5-coder:7b",
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9},
                }
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    chain = create_llm_provider(
        cfg.llm,
        env={"OPENROUTER_API_KEY": "or-key-free", "GROQ_API_KEY": "gsk_distinct_key"},
        urlopen_fn=fallback_catalog_urlopen,
        sleep_fn=lambda _s: None,
    )
    res = chain.generate(
        LLMRequest(messages=(LLMMessage(role="user", content="Ping"),), purpose="fb_cat", json_required_keys=("ok",))
    )
    assert res.provider_id == "ollama"
    assert res.profile_name == "local-safe"


def test_credential_isolation_blocks_generic_reuse_and_passes_dotenv_to_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Generic CTF_LLM_API_KEY must NEVER be automatically reused across providers.
    only_generic = {"CTF_LLM_API_KEY": "sk-generic-key-should-not-cross-providers"}
    for provider_id in ("openai", "openrouter", "huggingface", "groq", "together", "cerebras", "gemini"):
        cfg = LLMConfig(provider=provider_id, model="some-model", cost_policy="paid-allowed")
        with pytest.raises(LLMProviderError) as auth_err:
            create_llm_provider(cfg, env=only_generic)
        assert auth_err.value.category == "authentication_error"

    custom_no_env = LLMConfig(
        provider="my-custom-gw",
        protocol="openai_compatible",
        api_base_url="https://gw.example.com/v1",
        model="gw-model",
    )
    with pytest.raises(LLMProviderError) as custom_err:
        create_llm_provider(custom_no_env, env=only_generic)
    assert custom_err.value.category == "authentication_error"

    # 2. Multi-provider fallback sharing same secret/env var across different providers is rejected.
    profiles_path = tmp_path / "llm_profiles.toml"
    state_path = tmp_path / "llm_state.toml"
    registry = LLMProfileRegistry(profiles_path=profiles_path, state_path=state_path)
    registry.add_profile(
        LLMProfile(
            name="p-openai",
            provider_id="openai",
            model="gpt-4o-mini",
            cost_policy="paid-allowed",
        ),
        activate=True,
    )
    registry.add_profile(
        LLMProfile(
            name="p-groq",
            provider_id="groq",
            model="llama-3.3-70b-versatile",
            cost_policy="paid-allowed",
        )
    )
    registry.configure_fallback(enabled=True, fallback_profiles=["p-groq"])
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    dup_cfg = load_config(
        env_file=empty_env,
        overrides={"llm": {"profiles_path": profiles_path, "state_path": state_path}},
        base_dir=tmp_path,
    )
    with pytest.raises(LLMProviderError) as iso_err:
        create_llm_provider(
            dup_cfg.llm,
            env={"OPENAI_API_KEY": "identical-secret-value-123", "GROQ_API_KEY": "identical-secret-value-123"},
        )
    assert iso_err.value.category == "configuration_error"
    assert "Credential isolation" in iso_err.value.message

    # 3. Verify credentials loaded from a .env file reach run_discovery_pipeline without mutating os.environ!
    from task_factory.analyzer.orchestrator import run_repository_analysis
    from task_factory.discovery.orchestrator import run_discovery_pipeline
    import subprocess

    repo = tmp_path / "mini_repo"
    (repo / "mypkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mypkg"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (repo / "mypkg" / "__init__.py").write_text("from .core import greet\n", encoding="utf-8")
    (repo / "mypkg" / "core.py").write_text("def greet(name: str) -> str:\n    return f'hi {name}'\n", encoding="utf-8")
    (repo / "tests" / "test_core.py").write_text("from mypkg import greet\n\ndef test_g():\n    assert greet('a') == 'hi a'\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    dotenv_secret = "or-dotenv-only-credential-7890"
    dotenv_file = tmp_path / "custom_secrets.env"
    dotenv_file.write_text(f"OPENROUTER_API_KEY={dotenv_secret}\n", encoding="utf-8")
    for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "CTF_LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    ws_root = tmp_path / "workspaces"
    artifacts_dir = tmp_path / "artifacts"
    cfg = load_config(
        env_file=dotenv_file,
        environ={},
        overrides={
            "repository": {
                "path": repo,
                "expected_base_commit": sha,
                "expected_version": "0.1.0",
            },
            "workspace": {"root_dir": ws_root},
            "artifacts_dir": artifacts_dir,
            "llm": {
                "provider": "openrouter",
                "model": "qwen/qwen-2.5-coder-32b-instruct:free",
                "cost_policy": "free-only",
                "max_requests": 2,
            },
            "discovery": {
                "candidate_pool_size": 1,
                "selected_count": 1,
                "max_regeneration_rounds": 0,
                "enable_llm_semantic_checks": False,
            },
        },
        base_dir=tmp_path,
    )
    run_repository_analysis(cfg, output_dir=artifacts_dir / "analysis")

    seen_auth_headers: list[str] = []

    def fake_discovery_safe_urlopen(req: urllib.request.Request, *, timeout: int = 30) -> Any:
        del timeout
        hdrs = {k.lower(): v for k, v in req.header_items()}
        if "authorization" in hdrs:
            seen_auth_headers.append(hdrs["authorization"])
        if req.full_url == "https://openrouter.ai/api/v1/models":
            return _DummyHTTPResponse(
                {
                    "data": [
                        {
                            "id": "qwen/qwen-2.5-coder-32b-instruct:free",
                            "pricing": {"prompt": "0", "completion": "0"},
                        }
                    ]
                }
            )
        return _DummyHTTPResponse(
            {
                "model": "qwen/qwen-2.5-coder-32b-instruct:free",
                "choices": [{"message": {"content": '{"candidates": []}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            }
        )

    monkeypatch.setattr("task_factory.llm.openai_provider.safe_urlopen", fake_discovery_safe_urlopen)
    monkeypatch.setattr("task_factory.llm.model_catalog.safe_urlopen", fake_discovery_safe_urlopen)
    report = run_discovery_pipeline(cfg)
    assert report.status == "insufficient_candidates"
    assert seen_auth_headers
    assert all(h == f"Bearer {dotenv_secret}" for h in seen_auth_headers)


def test_sdk_and_http_redirect_blocking_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    # 1. OpenAI SDK transport configures httpx.Client(follow_redirects=False), closes it, and blocks 302.
    httpx_clients: list[Any] = []

    class _FakeHttpxClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.closed = False
            httpx_clients.append(self)

        def close(self) -> None:
            self.closed = True

    class _FakeAPIStatusError(Exception):
        def __init__(self, status_code: int, message: str) -> None:
            super().__init__(message)
            self.status_code = status_code

    class _FakeSDKCompletions:
        def create(self, **kwargs: Any) -> Any:
            del kwargs
            raise _FakeAPIStatusError(302, "Redirected with sk-sdkredirectsecret123")

    class _FakeOpenAIClient:
        def __init__(self, **kwargs: Any) -> None:
            assert "http_client" in kwargs
            self.chat = types.SimpleNamespace(completions=_FakeSDKCompletions())

    fake_httpx = types.SimpleNamespace(Client=_FakeHttpxClient)
    fake_openai = types.SimpleNamespace(
        OpenAI=_FakeOpenAIClient,
        AuthenticationError=type("AuthenticationError", (Exception,), {}),
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        RateLimitError=type("RateLimitError", (Exception,), {}),
        APITimeoutError=type("APITimeoutError", (Exception,), {}),
        APIConnectionError=type("APIConnectionError", (Exception,), {}),
        APIStatusError=_FakeAPIStatusError,
    )
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    secret = "sk-sdkredirectsecret123"
    sdk_provider = OpenAIProvider(
        provider_id="custom-gw",
        api_key=secret,
        api_base_url="https://custom.example.com/v1",
        transport="sdk",
        max_retries=2,
    )
    with pytest.raises(LLMProviderError) as sdk_redir_err:
        sdk_provider.generate(LLMRequest(messages=(LLMMessage(role="user", content="Ping"),), purpose="sdk_r"))
    assert sdk_redir_err.value.category == "redirect_blocked"
    assert sdk_redir_err.value.retryable is False
    assert secret not in str(sdk_redir_err.value)
    assert httpx_clients and httpx_clients[0].kwargs["follow_redirects"] is False
    assert httpx_clients[0].closed is True

    # 2. Gemini SDK passes follow_redirects=False in HttpOptions and blocks 307 redirects.
    gem_http_options: list[dict[str, Any]] = []

    class _FakeHttpOptions:
        def __init__(self, **kwargs: Any) -> None:
            gem_http_options.append(kwargs)

    class _FakeGemModels:
        def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            err = RuntimeError("307 Redirect AIzaGeminiRedirectSecret999")
            err.status_code = 307  # type: ignore[attr-defined]
            raise err

    class _FakeGenaiClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.models = _FakeGemModels()

    fake_genai_types = types.SimpleNamespace(
        HttpOptions=_FakeHttpOptions,
        HttpRetryOptions=lambda **kw: kw,
        GenerateContentConfig=lambda **kw: kw,
    )
    fake_genai = types.SimpleNamespace(Client=_FakeGenaiClient, types=fake_genai_types)
    fake_google = types.SimpleNamespace(genai=fake_genai)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_genai_types)

    gem_secret = "AIzaGeminiRedirectSecret999"
    gem_sdk = GeminiProvider(
        api_key=gem_secret,
        api_base_url="https://custom-gem.example.com/v1beta",
        transport="sdk",
        max_retries=2,
    )
    with pytest.raises(LLMProviderError) as gem_redir_err:
        gem_sdk.generate(LLMRequest(messages=(LLMMessage(role="user", content="Ping"),), purpose="gem_r"))
    assert gem_redir_err.value.category == "redirect_blocked"
    assert gem_redir_err.value.retryable is False
    assert gem_secret not in str(gem_redir_err.value)
    assert gem_http_options[0]["client_args"] == {"follow_redirects": False}
    assert gem_http_options[0]["httpx_client"].closed is True


def test_shared_budget_preserved_across_retries_adaptation_and_fallback() -> None:
    shared_budget = LLMBudgetTracker(max_requests=5, max_total_tokens=20_000)

    def or_rate_limited(req: urllib.request.Request, timeout: int) -> Any:
        del timeout
        raise _http_error(req.full_url, 429, {"error": {"message": "OpenRouter busy"}})

    groq_calls = 0

    def groq_adapt_then_ok(req: urllib.request.Request, timeout: int) -> Any:
        nonlocal groq_calls
        del timeout
        groq_calls += 1
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        if groq_calls == 1:
            raise _http_error(
                req.full_url,
                400,
                {"error": {"message": "Unsupported value: 'temperature' not allowed"}},
            )
        assert "temperature" not in body
        return _DummyHTTPResponse(
            {
                "model": body["model"],
                "choices": [{"message": {"content": '{"done": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            }
        )

    p1 = OpenAIProvider(
        provider_id="openrouter",
        profile_name="or-primary",
        cost_policy="paid-allowed",
        api_key="or-budget-key-1",
        api_base_url="https://openrouter.ai/api/v1",
        model="m1",
        max_retries=1,
        retry_backoff_seconds=0.0,
        transport="http",
        urlopen_fn=or_rate_limited,
        sleep_fn=lambda _s: None,
    )
    p2 = OpenAIProvider(
        provider_id="groq",
        profile_name="groq-fallback",
        cost_policy="paid-allowed",
        api_key="groq-budget-key-2",
        api_base_url="https://api.groq.com/openai/v1",
        model="m2",
        max_retries=2,
        retry_backoff_seconds=0.0,
        transport="http",
        urlopen_fn=groq_adapt_then_ok,
        sleep_fn=lambda _s: None,
    )
    chain = FallbackLLMProvider([p1, p2], budget=shared_budget)
    resp = chain.generate(
        LLMRequest(
            messages=(LLMMessage(role="user", content="Run fallback + adapt"),),
            purpose="shared_budget_adapt",
            json_required_keys=("done",),
        )
    )
    assert resp.parsed_json == {"done": True}
    assert resp.fallback_used is True
    assert resp.adapted_parameters == ("temperature->omitted",)
    # 2 failed attempts on primary + 1 failed 400 + 1 succeeded attempt on fallback = 4 total attempts, 1 logical call!
    assert shared_budget.transport_attempts_made == 4
    assert shared_budget.logical_requests_made == 1
    assert shared_budget.failed_transport_attempts == 3
    assert shared_budget.per_provider_attempts == {"openrouter": 2, "groq": 2}
    assert shared_budget.total_tokens == 20
    assert shared_budget.reserved_tokens_in_flight == 0

