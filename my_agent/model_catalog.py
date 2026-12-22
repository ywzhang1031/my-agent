"""Provider model discovery. Never send a prompt or follow an authenticated redirect."""

from __future__ import annotations

import http.client
import json
import re
import threading
import time
from dataclasses import asdict, replace
from typing import Any

from .config import ConfiguredModel, RuntimeConfig


REFRESH_SECONDS = 6 * 60 * 60
_ENDPOINTS = {
    "deepseek": ("https://api.deepseek.com", "https://api.deepseek.com/v1"),
    "openai": ("https://api.openai.com/v1",),
}
_EFFORTS = {"deepseek": ("low", "high", "max"), "openai": ("low", "medium", "high", "xhigh", "max")}
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_MAX_BYTES = 1_048_576
# Dated vendor documentation, not evidence of the backend for a particular request.
_RELEASE_NOTES = {
    ("deepseek-flash", "DeepSeek-V4.1-Flash"): "V4.1-Flash-1214 · 2026-12-14",
    ("deepseek-v4-pro", "DeepSeek-V4-Pro"): "V4-Pro-0813 · 2026-12-20",
}
# OpenAI lists IDs of unrelated products too. Only enable known Responses profiles.
_RESPONSES_MODELS = {
    "gpt-6.3-astra": ConfiguredModel("openai", "gpt-6.3-astra", "GPT-6.3 Astra", 1_050_000, 128_000),
}


def fetch_models(provider: str, base: str, key: str) -> list[dict]:
    if base not in _ENDPOINTS[provider]:
        raise ValueError("discovery requires an official endpoint")
    host, _, prefix = base.removeprefix("https://").partition("/")
    client = http.client.HTTPSConnection(host, timeout=5)
    try:
        client.request("GET", f"/{prefix}/models" if prefix else "/models",
                       headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
        response = client.getresponse()
        if response.status in (401, 403):
            raise PermissionError("authentication failed")
        if response.status != 200:
            raise OSError("catalog unavailable")
        raw = response.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("oversized model catalog")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("invalid model catalog")
        return payload["data"]
    finally:
        client.close()


def _positive(value: Any) -> int | None:
    return value if type(value) is int and 0 < value <= 100_000_000 else None


def _label(value: Any) -> str | None:
    return value if isinstance(value, str) and value.isprintable() and 0 < len(value) <= 128 else None


def _parse(provider: str, rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not _MODEL_ID.fullmatch(_label(row.get("id")) or ""):
            continue
        effort = row.get("effort")
        effort = effort if isinstance(effort, dict) else {}
        levels = effort.get("supported_levels")
        levels = [x for x in _EFFORTS[provider] if x in levels] if isinstance(levels, list) else []
        modalities = row.get("input_modalities")
        result[row["id"]] = {
            "name": _label(row.get("name")),
            "version": _label(row.get("version")),
            "context_window": _positive(row.get("context_window")),
            "max_output_tokens": _positive(row.get("max_output_tokens")),
            "input_modalities": [x for x in ("text", "image") if x in modalities] if isinstance(modalities, list) else [],
            "levels": levels,
            "default_level": effort.get("default_level") if effort.get("default_level") in levels else None,
        }
    if not result:
        raise ValueError("empty model catalog")
    return result


class ModelCatalog:
    """A process-local snapshot shared by all sessions and browser tabs."""

    def __init__(self, config: RuntimeConfig, *, base_url: str | None = None,
                 thinking: str | None = None, reasoning_effort: str | None = None):
        self.local = config
        self.base_url = base_url
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self._lock = threading.Lock()
        self._remote: dict[str, dict[str, dict]] = {}
        self._status: dict[str, dict] = {}
        self._extra: dict[str, dict[str, ConfiguredModel]] = {"deepseek": {}, "openai": {}}

    def _base(self, provider: str) -> str:
        return (self.base_url or self.local.providers[provider].base_url).rstrip("/")

    def credentials_changed(self, config: RuntimeConfig, provider: str) -> None:
        with self._lock:
            self.local = config
            self._remote.pop(provider, None)
            self._status.pop(provider, None)
            self._extra[provider].clear()

    def refresh(self, *, force: bool = False) -> None:
        with self._lock:
            for provider, endpoints in _ENDPOINTS.items():
                if provider not in self.local.providers:
                    continue
                base = self._base(provider)
                key = self.local.resolve_model(provider_id=provider).api_key
                if base not in endpoints or not key:
                    self._status[provider] = {"status": "custom" if base not in endpoints else "missing_key"}
                    continue
                previous = self._status.get(provider, {})
                now = int(time.time())
                age = now - previous.get("checked_at", 0)
                ttl = REFRESH_SECONDS if previous.get("status") == "ok" else 300
                if previous.get("checked_at") and 0 <= age < (5 if force else ttl):
                    continue
                try:
                    rows = _parse(provider, fetch_models(provider, base, key))
                except (OSError, ValueError, http.client.HTTPException, RecursionError) as error:
                    self._status[provider] = {
                        "status": "auth_error" if isinstance(error, PermissionError) else "unavailable",
                        "checked_at": now, "updated_at": previous.get("updated_at"),
                    }
                    continue
                self._remote[provider] = rows
                self._status[provider] = {"status": "ok", "checked_at": now, "updated_at": now}
                # A bare ID (notably OpenAI /models) is not evidence of tool or text support.
                if provider == "openai":
                    self._extra[provider].update({mid: m for mid, m in _RESPONSES_MODELS.items() if mid in rows})
                else:
                    for mid, meta in rows.items():
                        ctx, out = meta["context_window"], meta["max_output_tokens"]
                        if (mid.startswith("deepseek-") and mid not in self.local.providers[provider].models
                                and "text" in meta["input_modalities"] and meta["levels"]
                                and ctx and out and out < ctx):
                            self._extra[provider][mid] = ConfiguredModel(provider, mid, meta["name"] or mid, ctx, min(out, 64_000))

    def config(self) -> RuntimeConfig:
        providers = dict(self.local.providers)
        for pid, models in self._extra.items():
            if models:
                settings = providers[pid]
                providers[pid] = replace(settings, models={**models, **settings.models})
        return replace(self.local, providers=providers)

    def restore(self, provider: str, model_id: str, limits: dict) -> None:
        """Allow an existing discovered session to open without network access."""
        if provider not in _ENDPOINTS or self._base(provider) not in _ENDPOINTS[provider]:
            return
        if provider == "openai" and model_id in _RESPONSES_MODELS:
            self._extra[provider][model_id] = _RESPONSES_MODELS[model_id]
        ctx, out = _positive(limits.get("context")), _positive(limits.get("output"))
        if (provider == "deepseek" and model_id.startswith("deepseek-") and _MODEL_ID.fullmatch(model_id)
                and model_id not in self.local.providers["deepseek"].models
                and ctx and out and out < ctx):
            self._extra[provider].setdefault(model_id, ConfiguredModel(provider, model_id, model_id, ctx, out))

    def entries(self) -> list[dict]:
        config = self.config()
        entries = []
        for model in config.models():
            pid, mid = model.provider_id, model.model_id
            if pid not in _ENDPOINTS:
                continue
            options = config.providers[pid].options
            rows = self._remote.get(pid)
            meta = (rows or {}).get(mid, {})
            default = self.reasoning_effort or options.get("reasoning_effort") or meta.get("default_level") or (
                "high" if pid == "deepseek" else "medium")
            if pid == "deepseek" and (self.thinking or options.get("thinking")) == "disabled":
                default = "none"
            levels = meta.get("levels") or list(_EFFORTS[pid])
            if pid != "openai" or mid not in _RESPONSES_MODELS:
                levels = ["none", *levels]
            if default not in levels:
                default = meta.get("default_level") or next(level for level in levels if level != "none")
            entries.append({
                **asdict(model), "ref": model.ref,
                "description": meta.get("name") or model.description,
                "api": meta, "listed": mid in rows if rows is not None else None,
                "effort_levels": levels, "default_effort": default,
                "release_note": _RELEASE_NOTES.get((mid, meta.get("name"))) if not meta.get("version") else None,
                "discovery": self._status.get(pid, {"status": "local"}),
            })
        entries.sort(key=lambda m: m["ref"] != config.default_model)
        return entries
