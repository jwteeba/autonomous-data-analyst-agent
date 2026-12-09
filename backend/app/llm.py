"""
Pluggable LLM client.

Adding a new provider:
  1. Add an async `_complete_<name>` method to LLMClient.
  2. Register it in LLMClient._PROVIDERS with a default model string.
  3. Add the corresponding api_key / model fields to app/config.py.
  That's it — no other file needs to change.
"""

from __future__ import annotations

import json
from typing import Optional

try:
    import httpx
except ImportError:
    httpx = None

from app.config import settings

# ---------------------------------------------------------------------------
# Provider registry — maps provider key → default model
# To add a new LLM: add an entry here and a matching _complete_<key> method.
# ---------------------------------------------------------------------------
PROVIDERS: dict[str, str] = {
    "anthropic": settings.anthropic_model,
    "openai": settings.openai_model,
}

_ENV_KEYS: dict[str, Optional[str]] = {
    "anthropic": settings.anthropic_api_key,
    "openai": settings.openai_api_key,
}


class LLMClient:
    """
    Provider-agnostic LLM wrapper. Constructed once per request.
    `provider` selects the backend; `api_key` and `model` override env defaults.
    """

    def __init__(
        self,
        provider: str = "anthropic",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.provider_name = provider if provider in PROVIDERS else "anthropic"
        self.api_key = api_key or _ENV_KEYS.get(self.provider_name)
        self.model = model or PROVIDERS.get(self.provider_name, "")
        self.live = bool(self.api_key) and httpx is not None
        self.provider = (
            f"{self.provider_name}-live" if self.live else "rule-based-fallback"
        )
        self.error: Optional[str] = None

    async def complete(
        self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 1000
    ) -> str:
        if self.live:
            try:
                method = getattr(self, f"_complete_{self.provider_name}", None)
                if method is None:
                    raise NotImplementedError(
                        f"No implementation for provider '{self.provider_name}'"
                    )
                return await method(system, user, max_tokens=max_tokens)
            except Exception as e:
                self.live = False
                self.provider = "rule-based-fallback"
                self.error = str(e)
                return self._fallback(system, user, json_mode=json_mode)
        return self._fallback(system, user, json_mode=json_mode)

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    async def _complete_anthropic(
        self, system: str, user: str, *, max_tokens: int
    ) -> str:
        assert httpx is not None
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages", headers=headers, json=body
            )
            resp.raise_for_status()
            data = resp.json()
            return "".join(
                block.get("text", "")
                for block in data.get("content", [])
                if block.get("type") == "text"
            )

    async def _complete_openai(self, system: str, user: str, *, max_tokens: int) -> str:
        assert httpx is not None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "content-type": "application/json",
        }
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions", headers=headers, json=body
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    # ------------------------------------------------------------------
    # Fallback (no API key or live call failed)
    # ------------------------------------------------------------------

    def _fallback(self, system: str, user: str, *, json_mode: bool) -> str:
        text = (system + " " + user).lower()

        if "classify the analytical intent" in system.lower():
            plan = {
                "needs_sql": True,
                "needs_stats": any(
                    k in text
                    for k in [
                        "correlat",
                        "significan",
                        "confidence",
                        "hypothesis",
                        "regress",
                    ]
                ),
                "needs_forecast": any(
                    k in text for k in ["forecast", "predict", "next", "trend"]
                ),
                "needs_segmentation": any(
                    k in text for k in ["segment", "cohort", "churn", "retention"]
                ),
                "intent": "general_analysis",
                "reasoning": "rule-based fallback: keyword match on the question (no API key supplied)",
            }
            return json.dumps(plan)

        if json_mode:
            return json.dumps(
                {"note": "fallback LLM: no API key supplied", "content": []}
            )

        if self.error:
            return (
                f"[Live {self.provider_name} call failed ({self.error}) — degraded to the "
                "rule-based fallback. Check your API key and try again.]"
            )
        return (
            "[Generated by rule-based fallback — no API key was supplied for this request. "
            "Add one in the sidebar to enable live narrative generation.]"
        )


# Module-level singleton — used by nodes directly and patchable in tests.
llm_client: LLMClient = LLMClient()
