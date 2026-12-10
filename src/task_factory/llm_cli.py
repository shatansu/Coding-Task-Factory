"""CLI handlers and parser helpers for `task-factory llm ...` provider/profile management."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import replace
import json
from pathlib import Path
import re
import sys
from typing import Any, TextIO

from task_factory.config import FactoryConfig, LLMConfig
from task_factory.errors import ConfigurationError, LLMProviderError
from task_factory.llm.factory import (
    create_single_llm_provider,
    inspect_llm_configuration,
    llm_config_from_profile,
    resolve_api_key,
    resolve_candidate_env_vars,
)
from task_factory.llm.model_catalog import list_provider_models
from task_factory.llm.models import LLMBudgetTracker
from task_factory.llm.preflight import run_llm_preflight
from task_factory.llm.presets import (
    PROVIDER_PRESETS,
    SUPPORTED_AUTH_MODES,
    SUPPORTED_COST_POLICIES,
    SUPPORTED_PROTOCOLS,
    get_provider_preset,
    list_provider_presets,
    resolve_protocol,
)
from task_factory.llm.profiles import (
    LLMProfile,
    LLMProfileRegistry,
    SUPPORTED_STRUCTURED_OUTPUT_MODES,
    validate_custom_headers,
)


def _parse_header_pairs(pairs: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in pairs or []:
        if "=" not in raw:
            raise ConfigurationError(
                f"Invalid --header specification {raw!r}. Expected KEY=VALUE."
            )
        key, val = raw.split("=", 1)
        parsed[key.strip()] = val.strip()
    return validate_custom_headers(parsed)


def register_llm_subparser(
    subparsers: Any,
    *,
    sub_common: argparse.ArgumentParser,
) -> None:
    """Attach the `llm` command tree onto the main CLI parser."""
    llm_parser = subparsers.add_parser(
        "llm",
        help="Manage universal LLM provider presets, TOML model profiles, fallback, and preflight tests.",
        parents=[sub_common],
    )
    llm_sub = llm_parser.add_subparsers(dest="llm_command", required=True)

    # `llm list`
    list_p = llm_sub.add_parser(
        "list",
        help="List saved model profiles and optionally provider presets.",
        parents=[sub_common],
    )
    list_p.add_argument(
        "--profiles-path",
        type=Path,
        default=None,
        help="Override path to TOML profile registry (default: config/llm_profiles.toml).",
    )
    list_p.add_argument(
        "--state-path",
        type=Path,
        default=None,
        help="Override path to separate selection state file (default: llm_state.toml sibling).",
    )
    list_p.add_argument(
        "--presets",
        action="store_true",
        help="Include built-in provider presets in output.",
    )

    # Shared helper for add/update flags
    def _add_profile_fields(p: argparse.ArgumentParser, *, is_update: bool) -> None:
        p.add_argument(
            "--profiles-path",
            type=Path,
            default=None,
            help="Override path to TOML profile registry.",
        )
        p.add_argument(
            "--state-path",
            type=Path,
            default=None,
            help="Override path to separate active selection state file.",
        )
        p.add_argument("--provider", default=None, help="Provider identity (e.g., openrouter, huggingface, groq, together, cerebras, openai, ollama, lmstudio, gemini, custom).")
        p.add_argument("--protocol", choices=SUPPORTED_PROTOCOLS[:2], default=None, help="API protocol (`openai_compatible` or `gemini`).")
        p.add_argument("--base-url", default=None, help="Endpoint base URL (HTTPS required for remote; loopback HTTP allowed locally).")
        p.add_argument("--model", default=None, help="Exact model identifier expected by the provider endpoint.")
        p.add_argument("--api-key-env", default=None, help="Environment variable NAME holding the credential (never a raw key).")
        p.add_argument("--auth-mode", choices=SUPPORTED_AUTH_MODES, default=None, help="Authentication mechanism.")
        p.add_argument("--header", action="append", default=None, help="Optional non-secret custom header KEY=VALUE (repeatable).")
        p.add_argument("--temperature", type=float, default=None, help="Sampling temperature (0.0-2.0).")
        p.add_argument("--max-output-tokens", type=int, default=None, help="Default max output tokens per request.")
        p.add_argument("--context-window", type=int, default=None, help="Optional known context window token limit.")
        p.add_argument("--timeout", type=int, default=None, help="HTTP request timeout in seconds.")
        p.add_argument("--max-retries", type=int, default=None, help="Maximum retry attempts per request.")
        p.add_argument("--retry-backoff", type=float, default=None, help="Retry backoff base seconds.")
        p.add_argument("--max-requests", type=int, default=None, help="Default transport request budget.")
        p.add_argument("--max-tokens", type=int, default=None, help="Default cumulative token budget.")
        p.add_argument("--structured-output-mode", choices=SUPPORTED_STRUCTURED_OUTPUT_MODES, default=None, help="Structured JSON handling mode.")
        p.add_argument("--cost-policy", choices=SUPPORTED_COST_POLICIES, default=None, help="Cost safeguard policy (`free-only`, `local`, `paid-allowed`, `unknown`).")
        p.add_argument("--notes", default=None, help="Optional human description stored in TOML.")
        p.add_argument("--interactive", action="store_true", help="Prompt interactively for profile fields.")
        if not is_update:
            p.add_argument("--use", dest="activate", action="store_true", help="Set this profile as active after creation.")
            p.add_argument("--overwrite", action="store_true", help="Overwrite if profile name already exists.")
        else:
            p.add_argument("--clear-headers", action="store_true", help="Remove existing custom headers before applying new --header flags.")

    # `llm add`
    add_p = llm_sub.add_parser(
        "add",
        help="Add a reusable non-secret model profile to config/llm_profiles.toml.",
        parents=[sub_common],
    )
    add_p.add_argument("profile_name", nargs="?", default=None, help="Unique profile name (optional if prompted interactively or using --name).")
    add_p.add_argument("--name", dest="flag_name", default=None, help="Alternative flag for profile name.")
    _add_profile_fields(add_p, is_update=False)

    # `llm update PROFILE_NAME`
    upd_p = llm_sub.add_parser(
        "update",
        help="Update an existing saved LLM profile.",
        parents=[sub_common],
    )
    upd_p.add_argument("profile_name", help="Existing profile name to update.")
    _add_profile_fields(upd_p, is_update=True)

    # `llm use PROFILE_NAME`
    use_p = llm_sub.add_parser(
        "use",
        help="Select the active LLM profile in config/llm_state.toml.",
        parents=[sub_common],
    )
    use_p.add_argument("profile_name", help="Profile name to activate.")
    use_p.add_argument("--profiles-path", type=Path, default=None)
    use_p.add_argument("--state-path", type=Path, default=None)

    # `llm remove PROFILE_NAME`
    rm_p = llm_sub.add_parser(
        "remove",
        help="Remove a saved LLM profile from the registry.",
        parents=[sub_common],
    )
    rm_p.add_argument("profile_name", help="Profile name to remove.")
    rm_p.add_argument("--profiles-path", type=Path, default=None)
    rm_p.add_argument("--state-path", type=Path, default=None)

    # `llm fallback`
    fb_p = llm_sub.add_parser(
        "fallback",
        help="Configure explicit shared-budget fallback profile ordering (disabled by default).",
        parents=[sub_common],
    )
    fb_group = fb_p.add_mutually_exclusive_group()
    fb_group.add_argument("--enable", action="store_true", help="Enable explicit fallback ordering.")
    fb_group.add_argument("--disable", action="store_true", help="Disable fallback (default).")
    fb_p.add_argument("--profiles", nargs="*", default=None, help="Ordered list of fallback profile names.")
    fb_p.add_argument("--profiles-path", type=Path, default=None)
    fb_p.add_argument("--state-path", type=Path, default=None)

    # `llm status`
    status_p = llm_sub.add_parser(
        "status",
        help="Show resolved active LLM profile, credentials state (non-secret), and fallback status.",
        parents=[sub_common],
    )
    status_p.add_argument("--profiles-path", type=Path, default=None)
    status_p.add_argument("--state-path", type=Path, default=None)

    # `llm test`
    test_p = llm_sub.add_parser(
        "test",
        help="Run a lightweight connectivity, authentication, text, and JSON schema preflight check.",
        parents=[sub_common],
    )
    test_p.add_argument("profile_name", nargs="?", default=None, help="Optional profile name (defaults to active profile/config).")
    test_p.add_argument("--profiles-path", type=Path, default=None)
    test_p.add_argument("--state-path", type=Path, default=None)
    test_p.add_argument("--allow-paid-consent", action="store_true", help="Explicit consent for paid or unknown-price models under free-only policy.")
    test_p.add_argument("--skip-catalog", action="store_true", help="Skip querying /models catalog before generation tests.")

    # `llm models`
    models_p = llm_sub.add_parser(
        "models",
        help="Query compatible provider /models endpoint where supported.",
        parents=[sub_common],
    )
    models_p.add_argument("--profile", dest="profile_name", default=None, help="Query using settings from a saved profile.")
    models_p.add_argument("--provider", default=None, help="Provider preset or custom ID to query.")
    models_p.add_argument("--protocol", choices=SUPPORTED_PROTOCOLS[:2], default=None)
    models_p.add_argument("--base-url", default=None)
    models_p.add_argument("--api-key-env", default=None)
    models_p.add_argument("--auth-mode", choices=SUPPORTED_AUTH_MODES, default=None)
    models_p.add_argument("--free-only", action="store_true", help="Keep only models with verified zero pricing metadata.")
    models_p.add_argument("--limit", type=int, default=30, help="Maximum models to display (default 30).")
    models_p.add_argument("--profiles-path", type=Path, default=None)
    models_p.add_argument("--state-path", type=Path, default=None)


def _prompt_with_default(
    prompt_text: str,
    *,
    default: str | None,
    out: TextIO,
    input_fn: Callable[[str], str],
    required: bool = False,
) -> str:
    suffix = f" [{default}]" if default is not None and default != "" else ""
    while True:
        print(f"{prompt_text}{suffix}: ", end="", file=out, flush=True)
        try:
            raw = input_fn("")
        except EOFError as exc:
            if default is not None and not required:
                return default
            raise ConfigurationError(
                f"Interactive input ended before receiving value for: {prompt_text}. "
                "Supply CLI flags for non-interactive invocation."
            ) from exc
        cleaned = raw.strip()
        if cleaned:
            return cleaned
        if default is not None and (default != "" or not required):
            return default
        if not required:
            return ""
        print("A non-empty value is required.", file=out)


def _interactive_build_profile(
    *,
    args: argparse.Namespace,
    out: TextIO,
    input_fn: Callable[[str], str],
) -> tuple[LLMProfile, bool]:
    print("=== Interactive LLM Profile Setup ===", file=out)
    print(
        "Presets: " + ", ".join(p.provider_id for p in list_provider_presets() if p.provider_id != "mock"),
        file=out,
    )
    print(
        "SECURITY NOTE: Enter only the environment variable NAME for credentials (e.g. OPENROUTER_API_KEY), never a secret value.",
        file=out,
    )
    name = args.profile_name or args.flag_name or _prompt_with_default(
        "Profile name", default=None, out=out, input_fn=input_fn, required=True
    )
    provider_id = args.provider or _prompt_with_default(
        "Provider ID", default="openrouter", out=out, input_fn=input_fn, required=True
    )
    preset = get_provider_preset(provider_id)
    default_proto = resolve_protocol(provider_id, args.protocol)
    protocol = args.protocol or _prompt_with_default(
        "API protocol (openai_compatible/gemini)",
        default=default_proto,
        out=out,
        input_fn=input_fn,
        required=True,
    )
    default_url = args.base_url or (preset.default_base_url if preset else None)
    base_url = args.base_url or _prompt_with_default(
        "Base URL",
        default=default_url or "",
        out=out,
        input_fn=input_fn,
        required=(default_url is None),
    )
    model = args.model or _prompt_with_default(
        "Exact model identifier (no defaults hardcoded; check `llm models` if needed)",
        default=None,
        out=out,
        input_fn=input_fn,
        required=True,
    )
    default_auth = args.auth_mode or (preset.default_auth_mode if preset else "bearer_env")
    auth_mode = args.auth_mode or _prompt_with_default(
        "Auth mode (bearer_env/header_x_goog_api_key/none)",
        default=default_auth,
        out=out,
        input_fn=input_fn,
        required=True,
    )
    fallback_custom_env = (
        re.sub(r"[^A-Za-z0-9]+", "_", provider_id).strip("_").upper() or "CUSTOM"
    ) + "_API_KEY"
    default_env = (
        args.api_key_env
        if args.api_key_env is not None
        else (
            ""
            if auth_mode == "none"
            else (preset.default_api_key_env_vars[0] if preset and preset.default_api_key_env_vars else fallback_custom_env)
        )
    )
    api_key_env = (
        args.api_key_env
        if args.api_key_env is not None
        else (
            None
            if auth_mode == "none"
            else _prompt_with_default(
                "API key environment variable NAME",
                default=default_env,
                out=out,
                input_fn=input_fn,
                required=True,
            )
        )
    )
    default_policy = args.cost_policy or (preset.default_cost_policy if preset else "unknown")
    cost_policy = args.cost_policy or _prompt_with_default(
        "Cost policy (free-only/local/paid-allowed/unknown)",
        default=default_policy,
        out=out,
        input_fn=input_fn,
        required=True,
    )
    structured_mode = args.structured_output_mode or _prompt_with_default(
        "Structured output mode (auto/native_json/prompt_json/text)",
        default="auto",
        out=out,
        input_fn=input_fn,
        required=True,
    )
    activate = bool(getattr(args, "activate", False))
    if not activate:
        ans = _prompt_with_default(
            "Activate this profile now? (y/n)", default="y", out=out, input_fn=input_fn
        ).lower()
        activate = ans in ("y", "yes", "true", "1")

    headers = _parse_header_pairs(getattr(args, "header", None))
    profile = LLMProfile(
        name=name,
        provider_id=provider_id,
        protocol=protocol,  # type: ignore[arg-type]
        base_url=base_url or None,
        model=model,
        api_key_env=api_key_env,
        auth_mode=auth_mode,  # type: ignore[arg-type]
        custom_headers=headers,
        temperature=args.temperature if args.temperature is not None else 0.2,
        max_output_tokens=args.max_output_tokens if args.max_output_tokens is not None else 2048,
        context_window_limit=args.context_window,
        timeout_seconds=args.timeout if args.timeout is not None else 60,
        max_retries=args.max_retries if args.max_retries is not None else 2,
        retry_backoff_seconds=args.retry_backoff if args.retry_backoff is not None else 1.5,
        max_requests=args.max_requests if args.max_requests is not None else 24,
        max_total_tokens=args.max_tokens if args.max_tokens is not None else 250_000,
        structured_output_mode=structured_mode,  # type: ignore[arg-type]
        cost_policy=cost_policy,  # type: ignore[arg-type]
        notes=args.notes or "",
    )
    return profile, activate


def _resolve_registry(args: argparse.Namespace, config: FactoryConfig) -> LLMProfileRegistry:
    p_path = getattr(args, "profiles_path", None) or config.llm.profiles_path
    s_path = getattr(args, "state_path", None) or config.llm.state_path
    return LLMProfileRegistry(profiles_path=p_path, state_path=s_path)


def handle_llm_command(
    args: argparse.Namespace,
    config: FactoryConfig,
    *,
    json_mode: bool,
    out: TextIO,
    err: TextIO | None = None,
    input_fn: Callable[[str], str] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> int:
    """Dispatch `task-factory llm <subcommand>` operations."""
    reader: Callable[[str], str] = input_fn or (lambda prompt: input(prompt))
    prompt_out: TextIO = (err or sys.stderr) if json_mode else out
    registry = _resolve_registry(args, config)
    cmd = args.llm_command

    if cmd == "list":
        profiles = registry.list_profiles()
        state = registry.load_state()
        if json_mode:
            payload: dict[str, Any] = {
                "ok": True,
                "profiles_path": str(registry.profiles_path),
                "state_path": str(registry.state_path),
                "active_profile": state.active_profile,
                "fallback_enabled": state.fallback_enabled,
                "fallback_profiles": list(state.fallback_profiles),
                "profiles": [p.to_dict() for p in profiles],
            }
            if getattr(args, "presets", False):
                payload["presets"] = [preset.to_dict() for preset in list_provider_presets()]
            print(json.dumps(payload, indent=2, ensure_ascii=False), file=out)
            return 0

        print("=== Configured LLM Profiles ===", file=out)
        print(f"Registry:       {registry.profiles_path}", file=out)
        print(f"Selection File: {registry.state_path}", file=out)
        print(f"Active Profile: {state.active_profile or '(none)'}", file=out)
        print(
            f"Fallback:       {'ENABLED' if state.fallback_enabled else 'DISABLED'} "
            f"({', '.join(state.fallback_profiles) or 'none'})",
            file=out,
        )
        print("", file=out)
        if not profiles:
            print("No saved LLM profiles yet. Run `task-factory llm add` to create one.", file=out)
        else:
            for p in profiles:
                marker = "* " if p.name == state.active_profile else "  "
                key_hint = p.api_key_env if p.auth_mode != "none" else "none(local)"
                print(
                    f"{marker}{p.name:18s} provider={p.provider_id} protocol={p.protocol} "
                    f"model={p.model} policy={p.cost_policy} auth={key_hint}",
                    file=out,
                )
        if getattr(args, "presets", False):
            print("", file=out)
            print("Built-in Provider Presets:", file=out)
            for preset in list_provider_presets():
                if preset.provider_id == "mock":
                    continue
                print(
                    f"  - {preset.provider_id:12s} protocol={preset.protocol:17s} "
                    f"base={preset.default_base_url or '(custom)'} auth={preset.default_auth_mode}",
                    file=out,
                )
        return 0

    if cmd == "add":
        supplied_name = args.profile_name or args.flag_name
        use_interactive = bool(args.interactive) or not supplied_name or not args.model
        if use_interactive:
            if not args.interactive and input_fn is None and not sys.stdin.isatty():
                raise ConfigurationError(
                    "Non-interactive `llm add` requires a profile name and `--model` (or pass `--interactive` on a TTY)."
                )
            profile, activate = _interactive_build_profile(
                args=args, out=prompt_out, input_fn=reader
            )
        else:
            provider_id = args.provider or "custom"
            headers = _parse_header_pairs(args.header)
            profile = LLMProfile(
                name=supplied_name,
                provider_id=provider_id,
                protocol=args.protocol,
                base_url=args.base_url,
                model=args.model,
                api_key_env=args.api_key_env,
                auth_mode=args.auth_mode,
                custom_headers=headers,
                temperature=args.temperature if args.temperature is not None else 0.2,
                max_output_tokens=args.max_output_tokens if args.max_output_tokens is not None else 2048,
                context_window_limit=args.context_window,
                timeout_seconds=args.timeout if args.timeout is not None else 60,
                max_retries=args.max_retries if args.max_retries is not None else 2,
                retry_backoff_seconds=args.retry_backoff if args.retry_backoff is not None else 1.5,
                max_requests=args.max_requests if args.max_requests is not None else 24,
                max_total_tokens=args.max_tokens if args.max_tokens is not None else 250_000,
                structured_output_mode=args.structured_output_mode or "auto",
                cost_policy=args.cost_policy,
                notes=args.notes or "",
            )
            activate = bool(args.activate)

        saved = registry.add_profile(
            profile,
            activate=activate,
            overwrite=bool(args.overwrite),
        )
        state = registry.load_state()
        if json_mode:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "action": "added",
                        "active": state.active_profile == saved.name,
                        "profile": saved.to_dict(),
                        "profiles_path": str(registry.profiles_path),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                file=out,
            )
        else:
            print(
                f"Saved LLM profile '{saved.name}' ({saved.provider_id} / {saved.model}) to {registry.profiles_path}.",
                file=out,
            )
            if state.active_profile == saved.name:
                print(f"Activated profile '{saved.name}' in {registry.state_path}.", file=out)
        return 0

    if cmd == "update":
        existing = registry.get_profile(args.profile_name)
        if args.interactive:
            provider_id = args.provider or _prompt_with_default(
                "Provider ID", default=existing.provider_id, out=prompt_out, input_fn=reader
            )
            protocol = args.protocol or _prompt_with_default(
                "Protocol", default=existing.protocol, out=prompt_out, input_fn=reader
            )
            base_url = args.base_url or _prompt_with_default(
                "Base URL", default=existing.base_url or "", out=prompt_out, input_fn=reader
            )
            model = args.model or _prompt_with_default(
                "Model ID", default=existing.model, out=prompt_out, input_fn=reader, required=True
            )
            auth_mode = args.auth_mode or _prompt_with_default(
                "Auth mode", default=existing.auth_mode, out=prompt_out, input_fn=reader
            )
            api_key_env = (
                args.api_key_env
                if args.api_key_env is not None
                else (
                    ""
                    if auth_mode == "none"
                    else _prompt_with_default(
                        "API key env var NAME",
                        default=existing.api_key_env
                        or (
                            re.sub(r"[^A-Za-z0-9]+", "_", provider_id).strip("_").upper()
                            or "CUSTOM"
                        )
                        + "_API_KEY",
                        out=prompt_out,
                        input_fn=reader,
                    )
                )
            )
            cost_policy = args.cost_policy or _prompt_with_default(
                "Cost policy", default=existing.cost_policy, out=prompt_out, input_fn=reader
            )
            updates: dict[str, Any] = {
                "provider_id": provider_id,
                "protocol": protocol,
                "base_url": base_url or None,
                "model": model,
                "auth_mode": auth_mode,
                "api_key_env": api_key_env or None,
                "cost_policy": cost_policy,
            }
        else:
            updates = {}
            for attr, field_name in (
                ("provider", "provider_id"),
                ("protocol", "protocol"),
                ("base_url", "base_url"),
                ("model", "model"),
                ("api_key_env", "api_key_env"),
                ("auth_mode", "auth_mode"),
                ("temperature", "temperature"),
                ("max_output_tokens", "max_output_tokens"),
                ("context_window", "context_window_limit"),
                ("timeout", "timeout_seconds"),
                ("max_retries", "max_retries"),
                ("retry_backoff", "retry_backoff_seconds"),
                ("max_requests", "max_requests"),
                ("max_tokens", "max_total_tokens"),
                ("structured_output_mode", "structured_output_mode"),
                ("cost_policy", "cost_policy"),
                ("notes", "notes"),
            ):
                val = getattr(args, attr, None)
                if val is not None:
                    updates[field_name] = val
            if args.clear_headers or args.header:
                new_headers = {} if args.clear_headers else dict(existing.custom_headers)
                new_headers.update(_parse_header_pairs(args.header))
                updates["custom_headers"] = new_headers

        updated = registry.update_profile(existing.name, **updates)
        if json_mode:
            print(
                json.dumps(
                    {"ok": True, "action": "updated", "profile": updated.to_dict()},
                    indent=2,
                    ensure_ascii=False,
                ),
                file=out,
            )
        else:
            print(
                f"Updated LLM profile '{updated.name}' ({updated.provider_id} / {updated.model}).",
                file=out,
            )
        return 0

    if cmd == "use":
        selected = registry.use_profile(args.profile_name)
        if json_mode:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "action": "selected",
                        "active_profile": selected.name,
                        "profile": selected.to_dict(),
                        "state_path": str(registry.state_path),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                file=out,
            )
        else:
            print(
                f"Active LLM profile set to '{selected.name}' ({selected.provider_id} / {selected.model}) in {registry.state_path}.",
                file=out,
            )
        return 0

    if cmd == "remove":
        removed = registry.remove_profile(args.profile_name)
        if json_mode:
            print(
                json.dumps(
                    {"ok": True, "action": "removed", "removed_profile": removed.name},
                    indent=2,
                    ensure_ascii=False,
                ),
                file=out,
            )
        else:
            print(f"Removed LLM profile '{removed.name}' from {registry.profiles_path}.", file=out)
        return 0

    if cmd == "fallback":
        state = registry.load_state()
        enabled = state.fallback_enabled
        if getattr(args, "enable", False):
            enabled = True
        elif getattr(args, "disable", False):
            enabled = False
        new_state = registry.configure_fallback(
            enabled=enabled,
            fallback_profiles=args.profiles,
        )
        if json_mode:
            print(
                json.dumps(
                    {"ok": True, "selection_state": new_state.to_dict()},
                    indent=2,
                    ensure_ascii=False,
                ),
                file=out,
            )
        else:
            print(
                f"Fallback {'ENABLED' if new_state.fallback_enabled else 'DISABLED'}: "
                f"{', '.join(new_state.fallback_profiles) or '(none)'}",
                file=out,
            )
        return 0

    if cmd == "status":
        effective_cfg = config.llm
        if getattr(args, "profiles_path", None) or getattr(args, "state_path", None):
            effective_cfg = replace(
                effective_cfg,
                profiles_path=getattr(args, "profiles_path", None) or effective_cfg.profiles_path,
                state_path=getattr(args, "state_path", None) or effective_cfg.state_path,
            )
        info = inspect_llm_configuration(
            effective_cfg,
            env_file=args.env_file or config.env_file,
        )
        profiles = registry.list_profiles()
        state = registry.load_state()
        if json_mode:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "config_source": config.config_source,
                        "resolved_llm": info,
                        "registry": {
                            "profiles_path": str(registry.profiles_path),
                            "state_path": str(registry.state_path),
                            "saved_profile_count": len(profiles),
                            "selection_state": state.to_dict(),
                        },
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                file=out,
            )
        else:
            print("=== LLM Status ===", file=out)
            print(f"Config Source:  {config.config_source}", file=out)
            print(f"Active Profile: {info['profile_name'] or '(none / env or defaults)'}", file=out)
            print(f"Provider ID:    {info['provider_id']} (protocol={info['protocol']})", file=out)
            print(f"Model:          {info['model'] or '(unset)'}", file=out)
            print(f"Base URL:       {info['api_base_url'] or '(default)'}", file=out)
            print(f"Local Endpoint: {info['is_local_endpoint']}", file=out)
            print(f"Cost Policy:    {info['cost_policy']}", file=out)
            print(f"JSON Mode:      {info['structured_output_mode']}", file=out)
            cred_status = (
                "not required (auth_mode=none)"
                if info["auth_mode"] == "none"
                else (
                    f"configured via {info['credential_source_env_var']}"
                    if info["credential_configured"]
                    else f"MISSING (checked {', '.join(info['credential_env_candidates'])})"
                )
            )
            print(f"Credentials:    {cred_status}", file=out)
            print(
                f"Budgets:        max_requests={info['max_requests']}, "
                f"max_total_tokens={info['max_total_tokens']} (note: token ceiling, not billing cap)",
                file=out,
            )
            print(
                f"Fallback:       {'ENABLED' if info['fallback_enabled'] else 'DISABLED'} "
                f"-> {', '.join(info['fallback_profiles']) or '(none)'}",
                file=out,
            )
        return 0

    if cmd == "models":
        if args.profile_name:
            prof = registry.get_profile(args.profile_name)
            eff_cfg = llm_config_from_profile(
                prof,
                profiles_path=registry.profiles_path,
                state_path=registry.state_path,
            )
        else:
            eff_cfg = replace(
                config.llm,
                provider=args.provider or config.llm.provider,
                protocol=args.protocol if args.protocol is not None else (
                    None if args.provider and args.provider != config.llm.provider else config.llm.protocol
                ),
                api_base_url=args.base_url if args.base_url is not None else (
                    None if args.provider and args.provider != config.llm.provider else config.llm.api_base_url
                ),
                api_key_env_var=args.api_key_env if args.api_key_env is not None else (
                    None if args.provider and args.provider != config.llm.provider else config.llm.api_key_env_var
                ),
                auth_mode=args.auth_mode if args.auth_mode is not None else (
                    None if args.provider and args.provider != config.llm.provider else config.llm.auth_mode
                ),
            )
        api_key, _ = resolve_api_key(eff_cfg, env_file=args.env_file or config.env_file)
        catalog = list_provider_models(
            provider_id=eff_cfg.provider,
            protocol=eff_cfg.resolved_protocol,
            base_url=eff_cfg.api_base_url or (
                get_provider_preset(eff_cfg.provider).default_base_url
                if get_provider_preset(eff_cfg.provider)
                else None
            ),
            api_key=api_key,
            auth_mode=eff_cfg.resolved_auth_mode,
            custom_headers=eff_cfg.custom_headers,
            timeout_seconds=eff_cfg.timeout_seconds,
            free_only=bool(args.free_only),
            limit=args.limit,
            urlopen_fn=urlopen_fn,
        )
        if json_mode:
            print(json.dumps({"ok": True, "catalog": catalog.to_dict()}, indent=2, ensure_ascii=False), file=out)
            return 0

        print(f"=== Provider Model Catalog: {catalog.provider_id} ===", file=out)
        print(f"Protocol:       {catalog.protocol}", file=out)
        print(f"Endpoint:       {catalog.endpoint_url or '(not supported)'}", file=out)
        print(f"Returned:       {len(catalog.models)} / {catalog.total_discovered} discovered", file=out)
        for warning in catalog.warnings:
            print(f"NOTE:           {warning}", file=out)
        for item in catalog.models:
            ctx = str(item.context_window)
            price = item.pricing_status
            if item.prompt_price_per_million_usd is not None:
                price = f"{price} (${item.prompt_price_per_million_usd}/1M in)"
            print(
                f"  - {item.model_id:45s} ctx={ctx:8s} pricing={price:24s} "
                f"json_mode={item.supports_structured_output}",
                file=out,
            )
        return 0

    if cmd == "test":
        if args.profile_name:
            prof = registry.get_profile(args.profile_name)
            eff_cfg = llm_config_from_profile(
                prof,
                profiles_path=registry.profiles_path,
                state_path=registry.state_path,
                allow_paid_consent=bool(args.allow_paid_consent),
            )
        else:
            eff_cfg = replace(
                config.llm,
                allow_paid_consent=bool(args.allow_paid_consent or config.llm.allow_paid_consent),
            )

        budget = LLMBudgetTracker(
            max_requests=max(4, min(6, eff_cfg.max_requests)),
            max_total_tokens=max(512, min(8192, eff_cfg.max_total_tokens)),
        )
        effective_env_file = args.env_file or config.env_file
        api_key, _ = resolve_api_key(eff_cfg, env_file=effective_env_file)
        provider = create_single_llm_provider(
            eff_cfg,
            env_file=effective_env_file,
            budget=budget,
            allow_mock=False,
            urlopen_fn=urlopen_fn,
            enforce_policy=False,
        )
        result = run_llm_preflight(
            provider,
            profile_name=eff_cfg.profile_name,
            api_key=api_key,
            auth_mode=eff_cfg.resolved_auth_mode,
            custom_headers=eff_cfg.custom_headers,
            cost_policy=eff_cfg.resolved_cost_policy,
            allow_paid_consent=eff_cfg.allow_paid_consent,
            check_catalog=not bool(args.skip_catalog),
            urlopen_fn=urlopen_fn,
        )
        if json_mode:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False), file=out)
            return 0 if result.ok else 8

        print("=== LLM Preflight Test ===", file=out)
        print(f"Profile:        {result.profile_name or '(direct)'}", file=out)
        print(f"Provider:       {result.provider_id} (protocol={result.protocol})", file=out)
        print(f"Model:          {result.model}", file=out)
        print(f"Accessible:     {result.endpoint_accessible}", file=out)
        print(f"Authenticated:  {result.authenticated}", file=out)
        print(f"Catalog Check:  {result.model_available}", file=out)
        print(f"Text Gen OK:    {result.text_generation_ok} ({result.text_latency_ms or 0:.1f} ms)", file=out)
        print(f"JSON Schema OK: {result.json_generation_ok} ({result.json_latency_ms or 0:.1f} ms)", file=out)
        if result.adapted_parameters:
            print(f"Adaptations:    {', '.join(result.adapted_parameters)}", file=out)
        print(f"Total Tokens:   {result.token_usage.get('total_tokens', 0)} (measured={result.token_usage.get('measured_tokens', {}).get('total_tokens', 0)})", file=out)
        for warning in result.warnings:
            print(f"WARNING:        {warning}", file=out)
        for err in result.errors:
            print(f"ERROR:          {err}", file=out)
        print(f"NOTICE:         {result.capability_disclaimer}", file=out)
        print(f"Preflight OK:   {'PASS' if result.ok else 'FAIL'}", file=out)
        return 0 if result.ok else 8

    raise LLMProviderError(f"Unsupported llm command: {cmd}", provider=config.llm.provider)
