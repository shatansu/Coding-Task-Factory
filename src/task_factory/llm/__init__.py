"""Provider-independent LLM abstractions, profiles, presets, catalog, fallback, and budget tracking."""

from task_factory.llm.base import (
    LLMProvider,
    RawTransportResponse,
    TransportParamOverrides,
    extract_json_payload,
    sanitize_secret_text,
)
from task_factory.llm.factory import (
    create_llm_provider,
    create_single_llm_provider,
    inspect_llm_configuration,
    llm_config_from_profile,
    resolve_api_key,
    resolve_candidate_env_vars,
)
from task_factory.llm.fallback import FallbackLLMProvider, is_failover_eligible
from task_factory.llm.gemini_provider import DEFAULT_GEMINI_MODEL, GeminiProvider
from task_factory.llm.mock_provider import MockLLMProvider
from task_factory.llm.model_catalog import (
    DiscoveredModel,
    ModelCatalogResult,
    list_provider_models,
)
from task_factory.llm.models import (
    LLMBudgetTracker,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    TokenUsage,
    estimate_token_count,
)
from task_factory.llm.openai_provider import DEFAULT_OPENAI_MODEL, OpenAIProvider
from task_factory.llm.policy import PolicyAssessment, enforce_cost_policy, evaluate_cost_policy
from task_factory.llm.preflight import (
    PREFLIGHT_SUITABILITY_DISCLAIMER,
    PreflightCheckResult,
    run_llm_preflight,
)
from task_factory.llm.presets import (
    PROVIDER_PRESETS,
    AuthMode,
    CostPolicy,
    ProtocolType,
    ProviderPreset,
    get_provider_preset,
    list_provider_presets,
    resolve_protocol,
    validate_endpoint_url,
)
from task_factory.llm.profiles import (
    LLMProfile,
    LLMProfileRegistry,
    LLMSelectionState,
    StructuredOutputMode,
)

__all__ = [
    "AuthMode",
    "CostPolicy",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "DiscoveredModel",
    "FallbackLLMProvider",
    "GeminiProvider",
    "LLMBudgetTracker",
    "LLMMessage",
    "LLMProfile",
    "LLMProfileRegistry",
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "LLMSelectionState",
    "MockLLMProvider",
    "ModelCatalogResult",
    "OpenAIProvider",
    "PREFLIGHT_SUITABILITY_DISCLAIMER",
    "PROVIDER_PRESETS",
    "PolicyAssessment",
    "PreflightCheckResult",
    "ProtocolType",
    "ProviderPreset",
    "RawTransportResponse",
    "StructuredOutputMode",
    "TokenUsage",
    "TransportParamOverrides",
    "create_llm_provider",
    "create_single_llm_provider",
    "enforce_cost_policy",
    "estimate_token_count",
    "evaluate_cost_policy",
    "extract_json_payload",
    "get_provider_preset",
    "inspect_llm_configuration",
    "is_failover_eligible",
    "list_provider_models",
    "list_provider_presets",
    "llm_config_from_profile",
    "resolve_api_key",
    "resolve_candidate_env_vars",
    "resolve_protocol",
    "run_llm_preflight",
    "sanitize_secret_text",
    "validate_endpoint_url",
]
