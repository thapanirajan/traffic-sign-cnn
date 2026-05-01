from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import httpx


class GroqDisabled(Exception):
    pass


@lru_cache(maxsize=1)
def _api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise GroqDisabled("GROQ_API_KEY not set")
    return key


async def generate_alert_text(
    *,
    label: str,
    message: str,
    confidence: float,
    mode: str = "driver",
    model: str | None = None,
) -> str:
    """
    Generate a short on-screen alert based on predicted traffic sign.
    Uses Groq's OpenAI-compatible endpoint.
    """

    api_key = _api_key()
    api_model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    system = (
        "You generate concise driving HUD alerts. "
        "Return plain text only. No markdown. No emojis. Max 1 sentence."
    )
    user = (
        f"Prediction: {message} (label {label}, confidence {confidence:.2f}). "
        f"Mode: {mode}. "
        "Generate an appropriate alert for the driver."
    )

    payload: dict[str, Any] = {
        "model": api_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "max_tokens": 60,
    }

    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        res.raise_for_status()
        data = res.json()

    try:
        content = data["choices"][0]["message"]["content"]
    except Exception:
        raise RuntimeError("Unexpected Groq response shape")

    return str(content).strip()

