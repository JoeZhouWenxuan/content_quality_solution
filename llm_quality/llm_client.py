from __future__ import annotations

import json
from typing import Any, Dict

import requests

from config import SETTINGS


class LLMClient:
    def __init__(self) -> None:
        if not SETTINGS.base_url or not SETTINGS.api_key:
            raise ValueError("OPENAI_BASE_URL and OPENAI_API_KEY must be set.")
        self.url = SETTINGS.base_url.rstrip("/") + "/chat/completions"

    def chat_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {SETTINGS.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": SETTINGS.model,
            "temperature": SETTINGS.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = requests.post(self.url, headers=headers, json=payload, timeout=SETTINGS.timeout_seconds)
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"]
        return json.loads(text)
