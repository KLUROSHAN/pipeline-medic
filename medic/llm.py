"""LLMService: talks to a local Ollama model, or to any OpenAI-compatible service."""
from __future__ import annotations

import json
import re

import requests


class LLMError(RuntimeError):
    pass


def parse_json(text: str) -> dict:
    """Read a JSON object from a model reply, even with extra text around it."""
    text = text.strip()
    try:
        value = json.loads(text)
    except ValueError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise LLMError("The model did not answer in JSON.") from None
        try:
            value = json.loads(match.group(0))
        except ValueError:
            raise LLMError("The model's JSON answer could not be read.") from None
    if not isinstance(value, dict):
        raise LLMError("The model's answer was not a JSON object.")
    return value


class LLMService:
    def __init__(self, settings, session: requests.Session | None = None):
        self.provider = settings.llm_provider
        self.model = settings.llm_model
        self.ollama_url = settings.ollama_url
        self.base_url = settings.llm_base_url
        self.api_key = settings.llm_api_key
        self.context = settings.llm_context
        self.session = session or requests.Session()

    def status(self) -> tuple[bool, str]:
        """(ready, message in plain words). Used by the web page and install.py."""
        if self.provider != "ollama":
            ready = bool(self.base_url)
            return ready, f"Online model {self.model}" if ready else "LLM_BASE_URL is empty in .env"
        try:
            response = self.session.get(f"{self.ollama_url}/api/tags", timeout=5)
            response.raise_for_status()
        except requests.RequestException:
            return False, "Ollama is not running. Open the Ollama app, then try again."
        names = [item.get("name", "") for item in response.json().get("models", [])]
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in names:
            return False, f"The model is not downloaded yet. Run: ollama pull {self.model}"
        return True, f"Local model {self.model}"

    def ask_json(self, prompt: str, schema: dict | None = None) -> dict:
        if self.provider == "ollama":
            return parse_json(self._ask_ollama(prompt, schema))
        return parse_json(self._ask_openai_compatible(prompt))

    def _ask_ollama(self, prompt: str, schema: dict | None) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": schema or "json",
            "options": {"temperature": 0.1, "num_ctx": self.context},
        }
        try:
            response = self.session.post(f"{self.ollama_url}/api/chat", json=body, timeout=600)
            response.raise_for_status()
        except requests.RequestException as error:
            raise LLMError(f"Could not reach Ollama: {error}") from error
        return response.json().get("message", {}).get("content", "")

    def _ask_openai_compatible(self, prompt: str) -> str:
        if not self.base_url:
            raise LLMError("LLM_BASE_URL is empty in .env")
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            response = self.session.post(
                f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=300
            )
            response.raise_for_status()
        except requests.RequestException as error:
            raise LLMError(f"Could not reach the online model: {error}") from error
        return response.json()["choices"][0]["message"]["content"]
