"""Pydantic v2 model catalog combining packaged defaults, ETag-cached `models.dev`, and `~/.btr/models.json`."""
from __future__ import annotations

import contextlib
import importlib.resources
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import btr_home, write_json_atomic

__all__ = [
    "BUILTIN_PROVIDER_DEFAULTS", "MODELS_DEV_URL", "ModelCost", "ModelSpec", "ProviderDefaults",
    "default_model_for_provider", "estimate_cost_usd", "load_model_catalog", "map_reasoning_effort",
    "models_cache_path", "models_override_path", "parse_models_dev_payload", "resolve_model_spec", "sync_models_dev_cache",
]

MODELS_DEV_URL = "https://models.dev/api.json"
DEFAULT_CACHE_TTL_S = 24 * 3600
_MODELS_DEV_PROVIDER_ALIASES = {"anthropic": "anthropic", "meta": "meta", "deepseek": "deepseek", "mimo": "xiaomi", "xiaomi": "xiaomi", "openai": "openai", "gemini": "google", "google": "google"}


class ModelCost(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    input: float = 0.0
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0

    @field_validator("input", "output", "cache_read", "cache_write", mode="before")
    @classmethod
    def _num(cls, v: Any) -> float:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0

    def estimate_usd(self, *, input_tokens: int = 0, cached_tokens: int = 0, output_tokens: int = 0) -> float:
        return (max(0, input_tokens - cached_tokens) * self.input + max(0, cached_tokens) * self.cache_read + max(0, output_tokens) * self.output) / 1_000_000.0


class ProviderDefaults(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    provider: str
    base_url: str
    api: str
    default_model: str
    models_dev_id: str
    base_url_env: tuple[str, ...] = ()


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    id: str
    provider: str
    name: str = ""
    api: str = "openai-completions"
    base_url: str = ""
    reasoning: bool = False
    supports_vision: bool = False
    context_window: int = 0
    max_tokens: int = 0
    cost: ModelCost = Field(default_factory=ModelCost)
    thinking_level_map: tuple[tuple[str, str | None], ...] = ()
    reasoning_toggle: bool = False
    reasoning_efforts: tuple[str, ...] = ()
    env_vars: tuple[str, ...] = ()

    @field_validator("context_window", "max_tokens", mode="before")
    @classmethod
    def _int_val(cls, v: Any) -> int:
        return v if isinstance(v, int) and not isinstance(v, bool) else 0

    def thinking_map_dict(self) -> dict[str, str | None]:
        return dict(self.thinking_level_map)


def _load_packaged_builtins() -> tuple[dict[str, ProviderDefaults], dict[tuple[str, str], ModelSpec]]:
    raw = json.loads(importlib.resources.files("btr").joinpath("builtin_models.json").read_text(encoding="utf-8"))
    providers = {k: ProviderDefaults.model_validate({"provider": k, **v}) for k, v in raw.get("providers", {}).items()}
    specs = {(s.provider, s.id): s for e in raw.get("models", ()) for s in (ModelSpec.model_validate(e),)}
    return providers, specs


BUILTIN_PROVIDER_DEFAULTS, _BUILTIN_MODEL_SPECS = _load_packaged_builtins()


def models_cache_path(home: Path | None = None) -> Path:
    return btr_home(home) / "models-cache.json"


def models_override_path(home: Path | None = None) -> Path:
    return btr_home(home) / "models.json"


def _norm_provider(provider: str) -> str:
    p = provider.strip().lower()
    return "gemini" if p == "google" else p


def default_model_for_provider(provider: str) -> str:
    return d.default_model if (d := BUILTIN_PROVIDER_DEFAULTS.get(_norm_provider(provider))) else ""


def _parse_cost(raw: Any) -> ModelCost:
    if not isinstance(raw, Mapping):
        return ModelCost()
    return ModelCost.model_validate({
        "input": raw.get("input"), "output": raw.get("output"),
        "cache_read": raw.get("cache_read") if raw.get("cache_read") is not None else raw.get("cacheRead"),
        "cache_write": raw.get("cache_write") if raw.get("cache_write") is not None else raw.get("cacheWrite"),
    })


def _infer_api_kind(provider: str, raw_api: Any, npm: Any) -> str:
    if isinstance(raw_api, str) and raw_api in ("anthropic-messages", "openai-completions", "openai-responses", "google-generative-ai"):
        return raw_api
    if isinstance(npm, str) and "anthropic" in npm:
        return "anthropic-messages"
    if isinstance(npm, str) and "google" in npm:
        return "google-generative-ai"
    return d.api if (d := BUILTIN_PROVIDER_DEFAULTS.get(provider)) else "openai-completions"


def parse_models_dev_payload(raw_data: Mapping[str, Any], *, include_providers: set[str] | None = None) -> dict[str, dict[str, ModelSpec]]:
    rev: dict[str, list[str]] = {}
    for btr_prov, md_prov in _MODELS_DEV_PROVIDER_ALIASES.items():
        if btr_prov in BUILTIN_PROVIDER_DEFAULTS:
            rev.setdefault(md_prov, []).append(btr_prov)
    catalog: dict[str, dict[str, ModelSpec]] = {}
    for md_prov_id, prov_obj in raw_data.items():
        if not isinstance(prov_obj, Mapping) or not isinstance(prov_obj.get("models"), Mapping):
            continue
        targets = rev.get(md_prov_id) or ([md_prov_id] if (include_providers and md_prov_id in include_providers) else None)
        if not targets:
            continue
        prov_url = str(prov_obj.get("api") or "").strip()
        prov_env = tuple(str(e) for e in (prov_obj.get("env") or ()) if isinstance(e, str) and e)
        for btr_prov in targets:
            d = BUILTIN_PROVIDER_DEFAULTS.get(btr_prov)
            eff_url, eff_api = prov_url or (d.base_url if d else ""), _infer_api_kind(btr_prov, None, prov_obj.get("npm"))
            bucket = catalog.setdefault(btr_prov, {})
            for mid, raw_m in prov_obj["models"].items():
                if not isinstance(mid, str) or not isinstance(raw_m, Mapping):
                    continue
                lim = raw_m["limit"] if isinstance(raw_m.get("limit"), Mapping) else {}
                mod = raw_m["modalities"] if isinstance(raw_m.get("modalities"), Mapping) else {}
                in_mods = mod["input"] if isinstance(mod.get("input"), list) else []
                toggle, efforts = False, []
                for opt in raw_m.get("reasoning_options") or ():
                    if isinstance(opt, Mapping):
                        if opt.get("type") == "toggle":
                            toggle = True
                        elif opt.get("type") == "effort" and isinstance(opt.get("values"), list):
                            efforts.extend(str(v) for v in opt["values"] if isinstance(v, str) and v)
                bucket[mid] = ModelSpec(
                    id=mid, provider=btr_prov, name=str(raw_m.get("name") or mid), api=eff_api, base_url=eff_url,
                    reasoning=bool(raw_m.get("reasoning")), supports_vision="image" in in_mods,
                    context_window=lim.get("context") or 0, max_tokens=lim.get("output") or 0, cost=_parse_cost(raw_m.get("cost")),
                    reasoning_toggle=toggle, reasoning_efforts=tuple(dict.fromkeys(efforts)), env_vars=prov_env,
                )
    return catalog


def sync_models_dev_cache(*, home: Path | None = None, url: str = MODELS_DEV_URL, timeout_s: float = 15.0, transport: Any = None) -> tuple[bool, str]:
    cache_path = models_cache_path(home)
    cached_doc: dict[str, Any] = {}
    if cache_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            if isinstance(loaded := json.loads(cache_path.read_text(encoding="utf-8")), dict):
                cached_doc = loaded
    headers = {"Accept": "application/json", **({"If-None-Match": et} if (et := str(cached_doc.get("etag") or "").strip()) else {})}
    try:
        import httpx
    except ImportError:
        return False, "httpx_unavailable"
    try:
        with httpx.Client(timeout=timeout_s, **({"transport": transport} if transport is not None else {})) as client:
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
    wanted = set(_MODELS_DEV_PROVIDER_ALIASES.values())
    try:
        write_json_atomic(cache_path, {"etag": resp.headers.get("etag", ""), "fetched_at": now, "url": url, "providers": {k: v for k, v in payload.items() if k in wanted and isinstance(v, Mapping)}})
    except OSError as exc:
        return False, f"write_failed:{exc}"
    return True, "updated"


def _load_json_dict(path: Path) -> Mapping[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, Mapping) else None
    except (OSError, UnicodeDecodeError, ValueError):
        return None


def _load_local_overrides(path: Path) -> dict[str, dict[str, ModelSpec]]:
    doc = _load_json_dict(path)
    if not (doc and isinstance(providers_raw := doc.get("providers"), Mapping)):
        return {}
    out: dict[str, dict[str, ModelSpec]] = {}
    for raw_prov, pcfg in providers_raw.items():
        if not isinstance(raw_prov, str) or not isinstance(pcfg, Mapping) or not isinstance(pcfg.get("models"), list):
            continue
        prov = _norm_provider(raw_prov)
        d = BUILTIN_PROVIDER_DEFAULTS.get(prov)
        base_url = str(pcfg.get("baseUrl") or pcfg.get("base_url") or (d.base_url if d else "")).strip()
        api_kind = _infer_api_kind(prov, pcfg.get("api"), None)
        bucket = out.setdefault(prov, {})
        for e in pcfg["models"]:
            if not isinstance(e, Mapping) or not (mid := str(e.get("id") or "").strip()):
                continue
            inputs = e["input"] if isinstance(e.get("input"), list) else []
            rtm = e.get("thinkingLevelMap") or e.get("thinking_level_map")
            reff = e.get("reasoningEfforts") or e.get("reasoning_efforts")
            bucket[mid] = ModelSpec(
                id=mid, provider=prov, name=str(e.get("name") or mid),
                api=_infer_api_kind(prov, e.get("api") or api_kind, None),
                base_url=str(e.get("baseUrl") or e.get("base_url") or base_url).strip(),
                reasoning=bool(e.get("reasoning")), supports_vision=("image" in inputs) or bool(e.get("supports_vision")),
                context_window=e.get("contextWindow") or e.get("context_window") or 0,
                max_tokens=e.get("maxTokens") or e.get("max_tokens") or 0, cost=_parse_cost(e.get("cost")),
                thinking_level_map=tuple((str(k).lower(), str(v) if isinstance(v, str) else None) for k, v in rtm.items()) if isinstance(rtm, Mapping) else (),
                reasoning_toggle=bool(e.get("reasoningToggle") or e.get("reasoning_toggle")),
                reasoning_efforts=tuple(str(v) for v in reff if isinstance(v, str) and v) if isinstance(reff, list) else (),
            )
    return out


def load_model_catalog(*, home: Path | None = None, refresh: bool = False) -> dict[str, dict[str, ModelSpec]]:
    if refresh:
        sync_models_dev_cache(home=home)
    merged: dict[str, dict[str, ModelSpec]] = {}
    for (prov, mid), spec in _BUILTIN_MODEL_SPECS.items():
        merged.setdefault(prov, {})[mid] = spec
    if (doc := _load_json_dict(models_cache_path(home))) and isinstance(pr := doc.get("providers"), Mapping):
        for prov, models in parse_models_dev_payload(pr).items():
            bucket = merged.setdefault(prov, {})
            for mid, spec in models.items():
                prev = bucket.get(mid)
                bucket[mid] = spec.model_copy(update={"thinking_level_map": prev.thinking_level_map}) if (prev and not spec.thinking_level_map and prev.thinking_level_map) else spec
    for prov, models in _load_local_overrides(models_override_path(home)).items():
        bucket = merged.setdefault(prov, {})
        for mid, spec in models.items():
            prev = bucket.get(mid)
            bucket[mid] = spec.model_copy(update={"reasoning_toggle": spec.reasoning_toggle or prev.reasoning_toggle, "reasoning_efforts": spec.reasoning_efforts or prev.reasoning_efforts, "env_vars": spec.env_vars or prev.env_vars}) if prev else spec
    return merged


def resolve_model_spec(provider: str, model_id: str | None = None, *, home: Path | None = None, base_url: str | None = None, refresh: bool = False) -> ModelSpec:
    norm_prov = _norm_provider(provider)
    d = BUILTIN_PROVIDER_DEFAULTS.get(norm_prov)
    raw_model = (model_id or "").strip()
    if "/" in raw_model:
        prefix, tail = raw_model.split("/", 1)
        if _norm_provider(prefix) == norm_prov and tail.strip():
            raw_model = tail.strip()
    if norm_prov == "gemini":
        raw_model = raw_model.removeprefix("models/")
    eff_model = raw_model or (d.default_model if d else "")
    spec = load_model_catalog(home=home, refresh=refresh).get(norm_prov, {}).get(eff_model) or ModelSpec(id=eff_model, provider=norm_prov, name=eff_model, api=d.api if d else "openai-completions", base_url=d.base_url if d else "", supports_vision=(norm_prov == "gemini"))
    resolved_url = (base_url or "").strip() or (next((v for ev in d.base_url_env if (v := (os.environ.get(ev) or "").strip())), "") if d else "")
    final_url = (resolved_url or spec.base_url).rstrip("/")
    return spec.model_copy(update={"base_url": final_url}) if final_url != spec.base_url else spec


def map_reasoning_effort(spec: ModelSpec, effort: str | None) -> tuple[str | None, bool | None]:
    if effort is None or not (norm := effort.strip().lower()):
        return None, None
    tmap = spec.thinking_map_dict()
    if norm in ("none", "off"):
        if spec.reasoning_toggle:
            return None, False
        if norm in tmap or "off" in tmap:
            return tmap.get(norm, tmap.get("off")), False
        return ("none" if "none" in spec.reasoning_efforts else None), False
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
    return mapped, (True if spec.reasoning_toggle else None)


def estimate_cost_usd(provider: str, model_id: str, *, input_tokens: int = 0, cached_tokens: int = 0, output_tokens: int = 0, home: Path | None = None) -> float:
    return resolve_model_spec(provider, model_id, home=home).cost.estimate_usd(input_tokens=input_tokens, cached_tokens=cached_tokens, output_tokens=output_tokens)
