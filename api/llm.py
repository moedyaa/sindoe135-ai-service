"""Klien API generatif berformat OpenAI (POST {base_url}/chat/completions).

Format ini dipakai Gemini (endpoint kompatibel OpenAI), OpenAI/ChatGPT, OpenRouter, Novita,
dan banyak penyedia model open-weight seperti Hermes. Pindah penyedia cukup mengganti
LLM_BASE_URL, LLM_MODEL, dan LLM_API_KEY di .env tanpa mengubah kode.
"""

import logging

import requests

from .config import LLMConfig

logger = logging.getLogger("ai-service.llm")


class LLMError(Exception):
    """Pemanggilan AI gagal. `reason` singkat dan aman ditampilkan (tanpa kunci/isi prompt)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LLMClient:
    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg

    def chat(self, system: str, user: str) -> str:
        cfg = self._cfg
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        payload: dict = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        # Parameter opsional hanya dikirim jika diisi, karena tiap penyedia punya aturan sendiri.
        if cfg.max_tokens is not None:
            payload["max_tokens"] = cfg.max_tokens
        if cfg.reasoning_effort:
            payload["reasoning_effort"] = cfg.reasoning_effort

        try:
            response = requests.post(
                url,
                headers={"Authorization": f"Bearer {cfg.api_key}"},
                json=payload,
                timeout=cfg.timeout,
            )
        except requests.Timeout:
            raise LLMError("timeout") from None
        except requests.RequestException:
            raise LLMError("connection_error") from None

        if response.status_code != 200:
            logger.warning("LLM membalas HTTP %s", response.status_code)
            raise LLMError(f"http_{response.status_code}")

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError("bad_response") from None

        if not isinstance(content, str) or not content.strip():
            raise LLMError("empty_response")
        return content.strip()
