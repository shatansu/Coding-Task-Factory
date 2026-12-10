"""Cost-policy and free-only safeguard validation for LLM profile execution and fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from task_factory.errors import LLMProviderError
from task_factory.llm.model_catalog import DiscoveredModel, PricingStatus
from task_factory.llm.presets import CostPolicy

EffectivePricingTier = Literal["local", "free", "free_declared", "paid", "unknown"]


@dataclass(frozen=True)
class PolicyAssessment:
    """Evaluated cost-policy decision for a target provider/model invocation."""

    allowed: bool
    effective_policy: CostPolicy
    pricing_tier: EffectivePricingTier
    requires_paid_consent: bool
    consent_granted: bool
    reason: str
    disclaimers: tuple[str, ...] = (
        "Token budgets restrict estimated/measured tokens consumed, NOT guaranteed monetary spending.",
        "Open-source weights and Hugging Face listings do NOT guarantee free hosted inference.",
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "allowed": self.allowed,
            "effective_policy": self.effective_policy,
            "pricing_tier": self.pricing_tier,
            "requires_paid_consent": self.requires_paid_consent,
            "consent_granted": self.consent_granted,
            "reason": self.reason,
            "disclaimers": list(self.disclaimers),
        }


def resolve_pricing_tier(
    *,
    provider_id: str,
    model: str,
    is_local_endpoint: bool,
    declared_cost_policy: CostPolicy,
    catalog_entry: DiscoveredModel | None = None,
    catalog_pricing_status: PricingStatus | None = None,
) -> EffectivePricingTier:
    """Determine conservative pricing tier from localness, verified catalog metadata, and policy."""
    if is_local_endpoint:
        return "local"

    known_status = catalog_pricing_status or (
        catalog_entry.pricing_status if catalog_entry is not None else None
    )
    if known_status == "paid":
        return "paid"
    if known_status == "free":
        return "free"

    if declared_cost_policy == "paid-allowed":
        return "paid"
    if declared_cost_policy == "unknown":
        return "unknown"

    normalized_pid = provider_id.strip().lower()
    cleaned_model = model.strip().lower()
    if declared_cost_policy == "free-only":
        if normalized_pid == "openrouter" and (
            cleaned_model.endswith(":free") or cleaned_model == "openrouter/free"
        ):
            return "free_declared"
        return "unknown"

    return "unknown"


def evaluate_cost_policy(
    *,
    provider_id: str,
    model: str,
    is_local_endpoint: bool,
    profile_cost_policy: CostPolicy,
    enforced_policy: CostPolicy | None = None,
    allow_paid_consent: bool = False,
    catalog_entry: DiscoveredModel | None = None,
    catalog_pricing_status: PricingStatus | None = None,
    is_fallback: bool = False,
) -> PolicyAssessment:
    """Evaluate whether a target invocation complies with the configured cost policy."""
    effective_policy = enforced_policy or profile_cost_policy
    tier = resolve_pricing_tier(
        provider_id=provider_id,
        model=model,
        is_local_endpoint=is_local_endpoint,
        declared_cost_policy=profile_cost_policy,
        catalog_entry=catalog_entry,
        catalog_pricing_status=catalog_pricing_status,
    )

    if effective_policy == "local" and tier != "local":
        return PolicyAssessment(
            allowed=False,
            effective_policy=effective_policy,
            pricing_tier=tier,
            requires_paid_consent=False,
            consent_granted=allow_paid_consent,
            reason=(
                f"Cost policy 'local' blocks remote provider '{provider_id}' / model '{model}'."
            ),
        )

    if effective_policy == "free-only":
        if tier in ("local", "free", "free_declared"):
            return PolicyAssessment(
                allowed=True,
                effective_policy=effective_policy,
                pricing_tier=tier,
                requires_paid_consent=False,
                consent_granted=allow_paid_consent,
                reason=f"Target permitted under 'free-only' policy (tier={tier}).",
            )
        if allow_paid_consent and not is_fallback:
            return PolicyAssessment(
                allowed=True,
                effective_policy=effective_policy,
                pricing_tier=tier,
                requires_paid_consent=True,
                consent_granted=True,
                reason=(
                    f"Paid or unknown-price model '{model}' on '{provider_id}' permitted "
                    "only because explicit user paid consent was provided."
                ),
            )
        if is_fallback:
            return PolicyAssessment(
                allowed=False,
                effective_policy=effective_policy,
                pricing_tier=tier,
                requires_paid_consent=True,
                consent_granted=allow_paid_consent,
                reason=(
                    f"Refused silent fallback to paid or unknown-price profile "
                    f"('{provider_id}' / '{model}', tier={tier}) under 'free-only' policy."
                ),
            )
        return PolicyAssessment(
            allowed=False,
            effective_policy=effective_policy,
            pricing_tier=tier,
            requires_paid_consent=True,
            consent_granted=False,
            reason=(
                f"Model '{model}' on remote provider '{provider_id}' has pricing tier "
                f"'{tier}' under a 'free-only' policy. Explicit consent is required before use."
            ),
        )

    return PolicyAssessment(
        allowed=True,
        effective_policy=effective_policy,
        pricing_tier=tier,
        requires_paid_consent=(tier in ("paid", "unknown")),
        consent_granted=allow_paid_consent,
        reason=f"Target permitted under '{effective_policy}' policy (tier={tier}).",
    )


def enforce_cost_policy(
    *,
    provider_id: str,
    model: str,
    is_local_endpoint: bool,
    profile_cost_policy: CostPolicy,
    enforced_policy: CostPolicy | None = None,
    allow_paid_consent: bool = False,
    catalog_entry: DiscoveredModel | None = None,
    catalog_pricing_status: PricingStatus | None = None,
    is_fallback: bool = False,
) -> PolicyAssessment:
    """Validate policy compliance and raise a structured error when blocked."""
    assessment = evaluate_cost_policy(
        provider_id=provider_id,
        model=model,
        is_local_endpoint=is_local_endpoint,
        profile_cost_policy=profile_cost_policy,
        enforced_policy=enforced_policy,
        allow_paid_consent=allow_paid_consent,
        catalog_entry=catalog_entry,
        catalog_pricing_status=catalog_pricing_status,
        is_fallback=is_fallback,
    )
    if not assessment.allowed:
        raise LLMProviderError(
            assessment.reason,
            provider=provider_id,
            category="cost_policy_blocked",
            retryable=False,
            details=assessment.to_dict(),
            hint=(
                "Use a verified free/local model, update the profile's cost_policy, "
                "or pass explicit --allow-paid-consent if authorized."
            ),
        )
    return assessment
