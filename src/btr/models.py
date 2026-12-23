"""Model catalog and pricing loader combining ETag-cached `models.dev` specs with local `~/.btr/models.json` overrides."""
from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .config import btr_home, write_json_atomic

__all__ = [
    "BUILTIN_PROVIDER_DEFAULTS",
    "MODELS_DEV_URL",
    "ModelCost",
    "ModelSpec",
    "ProviderDefaults",
    "default_model_for_provider",
    "estimate_cost_usd",
    "load_model_catalog",
    "map_reasoning_effort",
    "models_cache_path",
    "models_override_path",
    "parse_models_dev_payload",
    "resolve_model_spec",
    "sync_models_dev_cache",
]

MODELS_DEV_URL = "https://models.dev/api.json"
DEFAULT_CACHE_TTL_S = 24 * 3600

_MODELS_DEV_PROVIDER_ALIASES: dict[str, str] = {
    "meta": "meta",
    "deepseek": "deepseek",
    "mimo": "xiaomi",
    "xiaomi": "xiaomi",
    "openai": "openai",
    "gemini": "google",
    "google": "google",
}


@dataclass(slots=True, frozen=True, kw_only=True)
class ModelCost:
    """Per-1M-token USD pricing for a model."""

    input: float = 0.0
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0

    def estimate_usd(
        self,
        *,
        input_tokens: int = 0,
        cached_tokens: int = 0,
        output_tokens: int = 0,
    ) -> float:
        """Compute USD cost using btr's convention (`cached_tokens` is a subset of `input_tokens`)."""
        uncached = max(0, input_tokens - cached_tokens)
        cached = max(0, cached_tokens)
        out = max(0, output_tokens)
        return (
            uncached * self.input
            + cached * self.cache_read
            + out * self.output
        ) / 1_000_000.0


@dataclass(slots=True, frozen=True, kw_only=True)
class ProviderDefaults:
    """Built-in endpoint and default model metadata for each first-class HTTP provider."""

    provider: str
    base_url: str
    api: str
    default_model: str
    models_dev_id: str
    base_url_env: tuple[str, ...] = ()


BUILTIN_PROVIDER_DEFAULTS: dict[str, ProviderDefaults] = {
    "meta": ProviderDefaults(
        provider="meta",
        base_url="https://api.meta.ai/v1",
        api="openai-completions",
        default_model="muse-spark-1.3",
        models_dev_id="meta",
        base_url_env=("BTR_META_BASE_URL", "META_BASE_URL"),
    ),
    "deepseek": ProviderDefaults(
        provider="deepseek",
        base_url="https://api.deepseek.com",
        api="openai-completions",
        default_model="deepseek-flash",
        models_dev_id="deepseek",
        base_url_env=("BTR_DEEPSEEK_BASE_URL", "DEEPSEEK_BASE_URL"),
    ),
    "mimo": ProviderDefaults(
        provider="mimo",
        base_url="https://api.xiaomimimo.com/v1",
        api="openai-completions",
        default_model="mimo-v2.6-flash",
        models_dev_id="xiaomi",
        base_url_env=("BTR_MIMO_BASE_URL", "MIMO_BASE_URL"),
    ),
    "openai": ProviderDefaults(
        provider="openai",
        base_url="https://api.openai.com/v1",
        api="openai-completions",
        default_model="gpt-5.2",
        models_dev_id="openai",
        base_url_env=("BTR_OPENAI_BASE_URL", "OPENAI_BASE_URL"),
    ),
    "gemini": ProviderDefaults(
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api="google-generative-ai",
        default_model="gemini-4-hydrogen",
        models_dev_id="google",
        base_url_env=("BTR_GEMINI_BASE_URL", "GEMINI_BASE_URL"),
    ),
}


@dataclass(slots=True, frozen=True, kw_only=True)
class ModelSpec:
    """Resolved model capabilities, endpoint, reasoning options, and pricing."""

    id: str
    provider: str
    name: str = ""
    api: str = "openai-completions"
    base_url: str = ""
    reasoning: bool = False
    supports_vision: bool = False
    context_window: int = 0
    max_tokens: int = 0
    cost: ModelCost = field(default_factory=ModelCost)
    thinking_level_map: tuple[tuple[str, str | None], ...] = ()
    reasoning_toggle: bool = False
    reasoning_efforts: tuple[str, ...] = ()
    env_vars: tuple[str, ...] = ()

    def thinking_map_dict(self) -> dict[str, str | None]:
        return dict(self.thinking_level_map)


# Offline fallback specs for key flagship models when neither models.dev cache nor models.json is present.
_BUILTIN_MODEL_SPECS: dict[tuple[str, str], ModelSpec] = {
    ("meta", "muse-spark-1.3"): ModelSpec(
        id="muse-spark-1.3",
        provider="meta",
        name="Muse Spark 1.3",
        api="openai-completions",
        base_url="https://api.meta.ai/v1",
        reasoning=True,
        supports_vision=True,
        context_window=1_048_576,
        max_tokens=131_072,
        cost=ModelCost(input=1.25, output=4.25, cache_read=0.15),
        reasoning_efforts=("minimal", "low", "medium", "high", "xhigh", "max"),
    ),
    ("meta", "muse-ember-1.1"): ModelSpec(
        id="muse-ember-1.1",
        provider="meta",
        name="Muse Ember 1.1",
        api="openai-completions",
        base_url="https://api.meta.ai/v1",
        reasoning=True,
        supports_vision=True,
        context_window=1_048_576,
        max_tokens=524_288,
        cost=ModelCost(input=0.07, output=0.35, cache_read=0.002),
        reasoning_efforts=("minimal", "low", "medium", "high", "xhigh", "max"),
    ),
    ("meta", "muse-spark-1.3-contributor"): ModelSpec(
        id="muse-spark-1.3-contributor",
        provider="meta",
        name="Muse Spark 1.3 (Contributor)",
        api="openai-completions",
        base_url="https://api.meta.ai/v1",
        reasoning=True,
        supports_vision=True,
        context_window=1_048_576,
        max_tokens=943_718,
        cost=ModelCost(input=0.1, output=0.2, cache_read=0.002),
        thinking_level_map=(("xhigh", "xhigh"),),
    ),
    ("deepseek", "deepseek-flash"): ModelSpec(
        id="deepseek-flash",
        provider="deepseek",
        name="DeepSeek V4.1 Flash",
        api="openai-completions",
        base_url="https://api.deepseek.com",
        reasoning=True,
        supports_vision=True,
        context_window=1_048_576,
        max_tokens=393_216,
        cost=ModelCost(input=0.15, output=0.6, cache_read=0.003),
        reasoning_toggle=True,
        reasoning_efforts=("low", "high", "max"),
    ),
    ("deepseek", "deepseek-v4-pro"): ModelSpec(
        id="deepseek-v4-pro",
        provider="deepseek",
        name="DeepSeek V4 Pro",
        api="openai-completions",
        base_url="https://api.deepseek.com",
        reasoning=True,
        supports_vision=False,
        context_window=1_048_576,
        max_tokens=393_216,
        cost=ModelCost(input=0.66, output=1.98, cache_read=0.022),
        reasoning_toggle=True,
        reasoning_efforts=("low", "high", "max"),
    ),
    ("mimo", "mimo-v2.6-flash"): ModelSpec(
        id="mimo-v2.6-flash",
        provider="mimo",
        name="MiMo V2.6 Flash",
        api="openai-completions",
        base_url="https://api.xiaomimimo.com/v1",
        reasoning=True,
        supports_vision=True,
        context_window=1_048_576,
        max_tokens=131_072,
        cost=ModelCost(input=0.14, output=0.28, cache_read=0.0028),
        reasoning_toggle=True,
    ),
    ("mimo", "mimo-v2.6-pro"): ModelSpec(
        id="mimo-v2.6-pro",
        provider="mimo",
        name="MiMo V2.6 Pro",
        api="openai-completions",
        base_url="https://api.xiaomimimo.com/v1",
        reasoning=True,
        supports_vision=True,
        context_window=1_048_576,
        max_tokens=131_072,
        cost=ModelCost(input=0.435, output=0.87, cache_read=0.0036),
        reasoning_toggle=True,
    ),
    ("gemini", "gemini-4-hydrogen"): ModelSpec(
        id="gemini-4-hydrogen",
        provider="gemini",
        name="Gemini 4 Hydrogen",
        api="google-generative-ai",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        reasoning=True,
        supports_vision=True,
        context_window=1_048_576,
        max_tokens=65_536,
        cost=ModelCost(input=1.5, output=7.5, cache_read=0.075),
        thinking_level_map=(
            ("none", None),
            ("off", None),
            ("minimal", None),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", None),
        ),
        reasoning_efforts=("low", "medium", "high", "xhigh"),
    ),
    ("gemini", "gemini-4-neon"): ModelSpec(
        id="gemini-4-neon",
        provider="gemini",
        name="Gemini 4 Neon",
        api="google-generative-ai",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        reasoning=True,
        supports_vision=True,
        context_window=1_048_576,
        max_tokens=65_536,
        cost=ModelCost(input=3.0, output=15.0, cache_read=0.15),
        thinking_level_map=(
            ("none", None),
            ("off", None),
            ("minimal", None),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", None),
        ),
        reasoning_efforts=("low", "medium", "high", "xhigh"),
    ),
}


def models_cache_path(home: Path | None = None) -> Path:
    return btr_home(home) / "models-cache.json"


def models_override_path(home: Path | None = None) -> Path:
    return btr_home(home) / "models.json"


def default_model_for_provider(provider: str) -> str:
    defaults = BUILTIN_PROVIDER_DEFAULTS.get(provider.strip().lower())
    return defaults.default_model if defaults is not None else ""


def _to_float(val: Any) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return 0.0


def _to_int(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return 0


def _parse_cost(raw: Any) -> ModelCost:
    if not isinstance(raw, Mapping):
        return ModelCost()
    cache_read = raw.get("cache_read")
    if cache_read is None:
        cache_read = raw.get("cacheRead")
    cache_write = raw.get("cache_write")
    if cache_write is None:
        cache_write = raw.get("cacheWrite")
    return ModelCost(
        input=_to_float(raw.get("input")),
        output=_to_float(raw.get("output")),
        cache_read=_to_float(cache_read),
        cache_write=_to_float(cache_write),
    )


def _infer_api_kind(provider: str, raw_api: Any, npm: Any) -> str:
    if isinstance(raw_api, str) and raw_api in (
        "openai-completions",
        "openai-responses",
        "google-generative-ai",
    ):
        return raw_api
    if isinstance(npm, str) and "google" in npm:
        return "google-generative-ai"
    defaults = BUILTIN_PROVIDER_DEFAULTS.get(provider)
    return defaults.api if defaults is not None else "openai-completions"


def parse_models_dev_payload(
    raw_data: Mapping[str, Any],
    *,
    include_providers: set[str] | None = None,
) -> dict[str, dict[str, ModelSpec]]:
    """Parse a `models.dev/api.json` payload into `{btr_provider: {model_id: ModelSpec}}`."""
    reverse_aliases: dict[str, list[str]] = {}
    for btr_prov, md_prov in _MODELS_DEV_PROVIDER_ALIASES.items():
        if btr_prov in BUILTIN_PROVIDER_DEFAULTS:
            reverse_aliases.setdefault(md_prov, []).append(btr_prov)

    catalog: dict[str, dict[str, ModelSpec]] = {}
    for md_prov_id, prov_obj in raw_data.items():
        if not isinstance(prov_obj, Mapping):
            continue
        target_providers = reverse_aliases.get(md_prov_id)
        if target_providers is None:
            if include_providers and md_prov_id in include_providers:
                target_providers = [md_prov_id]
            else:
                continue

        prov_url = str(prov_obj.get("api") or "").strip()
        prov_env = tuple(str(e) for e in (prov_obj.get("env") or ()) if isinstance(e, str) and e)
        prov_npm = prov_obj.get("npm")
        models_map = prov_obj.get("models")
        if not isinstance(models_map, Mapping):
            continue

        for btr_prov in target_providers:
            defaults = BUILTIN_PROVIDER_DEFAULTS.get(btr_prov)
            effective_url = prov_url or (defaults.base_url if defaults is not None else "")
            effective_api = _infer_api_kind(btr_prov, None, prov_npm)
            bucket = catalog.setdefault(btr_prov, {})

            for mid, raw_m in models_map.items():
                if not isinstance(mid, str) or not isinstance(raw_m, Mapping):
                    continue
                limit = raw_m.get("limit") if isinstance(raw_m.get("limit"), Mapping) else {}
                mod = raw_m.get("modalities") if isinstance(raw_m.get("modalities"), Mapping) else {}
                raw_in_mods = mod.get("input")
                in_mods = raw_in_mods if isinstance(raw_in_mods, list) else []
                supports_vision = "image" in in_mods

                reasoning_toggle = False
                efforts: list[str] = []
                raw_ropts = raw_m.get("reasoning_options")
                if isinstance(raw_ropts, list):
                    for opt in raw_ropts:
                        if not isinstance(opt, Mapping):
                            continue
                        otype = opt.get("type")
                        if otype == "toggle":
                            reasoning_toggle = True
                        elif otype == "effort" and isinstance(opt.get("values"), list):
                            efforts.extend(str(v) for v in opt["values"] if isinstance(v, str) and v)

                bucket[mid] = ModelSpec(
                    id=mid,
                    provider=btr_prov,
                    name=str(raw_m.get("name") or mid),
                    api=effective_api,
                    base_url=effective_url,
                    reasoning=bool(raw_m.get("reasoning")),
                    supports_vision=supports_vision,
                    context_window=_to_int(limit.get("context")),
                    max_tokens=_to_int(limit.get("output")),
                    cost=_parse_cost(raw_m.get("cost")),
                    reasoning_toggle=reasoning_toggle,
                    reasoning_efforts=tuple(dict.fromkeys(efforts)),
                    env_vars=prov_env,
                )
    return catalog


def _compact_models_dev_payload(raw_data: Mapping[str, Any], extra_providers: set[str] | None = None) -> dict[str, Any]:
    wanted = set(_MODELS_DEV_PROVIDER_ALIASES.values())
    if extra_providers:
        wanted.update(extra_providers)
    return {k: v for k, v in raw_data.items() if k in wanted and isinstance(v, Mapping)}


def sync_models_dev_cache(
    *,
    home: Path | None = None,
    url: str = MODELS_DEV_URL,
    timeout_s: float = 15.0,
    transport: Any = None,
) -> tuple[bool, str]:
    """Fetch `models.dev/api.json` using `If-None-Match` ETag caching into `<home>/models-cache.json`.

    Returns `(updated, status_note)`. Never raises on offline/network failure — degrades to cached/builtin specs.
    """
    cache_path = models_cache_path(home)
    cached_doc: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached_doc = loaded
        except (OSError, ValueError):
            cached_doc = {}

    headers: dict[str, str] = {"Accept": "application/json"}
    prev_etag = str(cached_doc.get("etag") or "").strip()
    if prev_etag:
        headers["If-None-Match"] = prev_etag

    try:
        import httpx
    except ImportError:
        return False, "httpx_unavailable"

    client_kwargs: dict[str, Any] = {"timeout": timeout_s}
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        with httpx.Client(**client_kwargs) as client:
            resp = client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        return False, f"offline:{exc}"

    now = int(time.time())
    if resp.status_code == 304 and cached_doc:
        cached_doc["fetched_at"] = now
        with contextlib.suppress(OSError):
            write_json_atomic(cache_path, cached_doc)
        return False, "not_modified"

    if resp.status_code != 200:
        return False, f"http_{resp.status_code}"

    try:
        payload = resp.json()
    except ValueError:
        return False, "invalid_json"
    if not isinstance(payload, Mapping):
        return False, "invalid_payload"

    compacted = _compact_models_dev_payload(payload)
    new_doc = {
        "etag": resp.headers.get("etag", ""),
        "fetched_at": now,
        "url": url,
        "providers": compacted,
    }
    try:
        write_json_atomic(cache_path, new_doc)
    except OSError as exc:
        return False, f"write_failed:{exc}"
    return True, "updated"


def _load_local_overrides(path: Path) -> dict[str, dict[str, ModelSpec]]:
    """Parse `~/.btr/models.json` (`{"providers": {"meta": {"baseUrl": ..., "models": [...]}}}`)."""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    if not isinstance(raw, Mapping):
        return {}
    providers_raw = raw.get("providers")
    if not isinstance(providers_raw, Mapping):
        return {}

    out: dict[str, dict[str, ModelSpec]] = {}
    for raw_prov_name, prov_cfg in providers_raw.items():
        if not isinstance(raw_prov_name, str) or not isinstance(prov_cfg, Mapping):
            continue
        prov_name = "gemini" if raw_prov_name.strip().lower() == "google" else raw_prov_name.strip().lower()
        defaults = BUILTIN_PROVIDER_DEFAULTS.get(prov_name)
        base_url = str(
            prov_cfg.get("baseUrl") or prov_cfg.get("base_url") or (defaults.base_url if defaults else "")
        ).strip()
        api_kind = _infer_api_kind(prov_name, prov_cfg.get("api"), None)
        models_raw = prov_cfg.get("models")
        if not isinstance(models_raw, list):
            continue
        bucket = out.setdefault(prov_name, {})
        for entry in models_raw:
            if not isinstance(entry, Mapping):
                continue
            mid = str(entry.get("id") or "").strip()
            if not mid:
                continue
            inputs = entry.get("input") if isinstance(entry.get("input"), list) else []
            raw_tmap = entry.get("thinkingLevelMap") or entry.get("thinking_level_map")
            tmap_items: list[tuple[str, str | None]] = []
            if isinstance(raw_tmap, Mapping):
                for k, v in raw_tmap.items():
                    tmap_items.append((str(k).lower(), str(v) if isinstance(v, str) else None))
            raw_efforts = entry.get("reasoningEfforts") or entry.get("reasoning_efforts")
            efforts = (
                tuple(str(v) for v in raw_efforts if isinstance(v, str) and v)
                if isinstance(raw_efforts, list)
                else ()
            )
            bucket[mid] = ModelSpec(
                id=mid,
                provider=prov_name,
                name=str(entry.get("name") or mid),
                api=_infer_api_kind(prov_name, entry.get("api") or api_kind, None),
                base_url=str(entry.get("baseUrl") or entry.get("base_url") or base_url).strip(),
                reasoning=bool(entry.get("reasoning")),
                supports_vision=("image" in inputs) or bool(entry.get("supports_vision")),
                context_window=_to_int(entry.get("contextWindow") or entry.get("context_window")),
                max_tokens=_to_int(entry.get("maxTokens") or entry.get("max_tokens")),
                cost=_parse_cost(entry.get("cost")),
                thinking_level_map=tuple(tmap_items),
                reasoning_toggle=bool(entry.get("reasoningToggle") or entry.get("reasoning_toggle")),
                reasoning_efforts=efforts,
            )
    return out


def _load_cached_models_dev(home: Path | None) -> dict[str, dict[str, ModelSpec]]:
    path = models_cache_path(home)
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    if not isinstance(doc, Mapping):
        return {}
    providers_raw = doc.get("providers")
    if not isinstance(providers_raw, Mapping):
        return {}
    return parse_models_dev_payload(providers_raw)


def load_model_catalog(
    *,
    home: Path | None = None,
    refresh: bool = False,
) -> dict[str, dict[str, ModelSpec]]:
    """Load merged catalog: built-in fallbacks <- ETag-cached `models.dev` <- `<home>/models.json` overrides."""
    if refresh:
        sync_models_dev_cache(home=home)

    merged: dict[str, dict[str, ModelSpec]] = {}
    for (prov, mid), spec in _BUILTIN_MODEL_SPECS.items():
        merged.setdefault(prov, {})[mid] = spec

    for prov, models in _load_cached_models_dev(home).items():
        bucket = merged.setdefault(prov, {})
        for mid, spec in models.items():
            # Keep built-in thinking_level_map when models.dev doesn't supply one.
            prev = bucket.get(mid)
            if prev is not None and not spec.thinking_level_map and prev.thinking_level_map:
                spec = replace(spec, thinking_level_map=prev.thinking_level_map)
            bucket[mid] = spec

    for prov, models in _load_local_overrides(models_override_path(home)).items():
        bucket = merged.setdefault(prov, {})
        for mid, spec in models.items():
            prev = bucket.get(mid)
            if prev is not None:
                bucket[mid] = replace(
                    spec,
                    reasoning_toggle=spec.reasoning_toggle or prev.reasoning_toggle,
                    reasoning_efforts=spec.reasoning_efforts or prev.reasoning_efforts,
                    env_vars=spec.env_vars or prev.env_vars,
                )
            else:
                bucket[mid] = spec

    return merged


def resolve_model_spec(
    provider: str,
    model_id: str | None = None,
    *,
    home: Path | None = None,
    base_url: str | None = None,
    refresh: bool = False,
) -> ModelSpec:
    """Resolve a `ModelSpec` for `(provider, model_id)` with env-var `base_url` override support."""
    norm_prov = "gemini" if provider.strip().lower() == "google" else provider.strip().lower()
    defaults = BUILTIN_PROVIDER_DEFAULTS.get(norm_prov)

    raw_model = (model_id or "").strip()
    if "/" in raw_model:
        prefix, tail = raw_model.split("/", 1)
        p_norm = "gemini" if prefix.strip().lower() == "google" else prefix.strip().lower()
        if p_norm == norm_prov and tail.strip():
            raw_model = tail.strip()
    if norm_prov == "gemini":
        raw_model = raw_model.removeprefix("models/")
    effective_model = raw_model or (defaults.default_model if defaults is not None else "")

    catalog = load_model_catalog(home=home, refresh=refresh)
    spec = catalog.get(norm_prov, {}).get(effective_model)
    if spec is None:
        spec = ModelSpec(
            id=effective_model,
            provider=norm_prov,
            name=effective_model,
            api=defaults.api if defaults is not None else "openai-completions",
            base_url=defaults.base_url if defaults is not None else "",
            supports_vision=(norm_prov == "gemini"),
        )

    resolved_url = (base_url or "").strip()
    if not resolved_url and defaults is not None:
        for env_var in defaults.base_url_env:
            env_val = os.environ.get(env_var)
            if env_val and env_val.strip():
                resolved_url = env_val.strip()
                break
    if resolved_url:
        spec = replace(spec, base_url=resolved_url.rstrip("/"))
    elif spec.base_url:
        spec = replace(spec, base_url=spec.base_url.rstrip("/"))
    return spec


def map_reasoning_effort(spec: ModelSpec, effort: str | None) -> tuple[str | None, bool | None]:
    """Map a `btr` `reasoning_effort` onto `(wire_effort, thinking_toggle_enabled)` for *spec*."""
    if effort is None:
        return None, None
    norm = effort.strip().lower()
    if not norm:
        return None, None

    tmap = spec.thinking_map_dict()
    if norm in ("none", "off"):
        if spec.reasoning_toggle:
            return None, False
        if norm in tmap:
            return tmap[norm], False
        if "off" in tmap:
            return tmap["off"], False
        return ("none" if "none" in spec.reasoning_efforts else None), False

    mapped: str | None
    if norm in tmap:
        mapped = tmap[norm]
    elif spec.reasoning_efforts:
        if norm in spec.reasoning_efforts:
            mapped = norm
        elif norm in ("minimal", "medium") and "low" in spec.reasoning_efforts:
            mapped = "low"
        elif norm in ("xhigh", "max") and "high" in spec.reasoning_efforts:
            mapped = "high"
        else:
            mapped = spec.reasoning_efforts[-1]
    else:
        mapped = norm

    toggle = True if spec.reasoning_toggle else None
    return mapped, toggle


def estimate_cost_usd(
    provider: str,
    model_id: str,
    *,
    input_tokens: int = 0,
    cached_tokens: int = 0,
    output_tokens: int = 0,
    home: Path | None = None,
) -> float:
    """Convenience helper estimating USD cost for a provider/model via the resolved catalog."""
    spec = resolve_model_spec(provider, model_id, home=home)
    return spec.cost.estimate_usd(
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
    )
