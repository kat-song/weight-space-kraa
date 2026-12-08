"""Send prompts to an LLM provider through an OpenAI-compatible chat API.

Providers:
- "openrouter": dry runs on free models (needs OPENROUTER_API_KEY).
- "azure": GPT-6 Astra on Microsoft Foundry, once access is granted (needs
  AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT, e.g.
  https://<resource>.openai.azure.com/openai/v1). The exact Foundry URL and
  deployment name are not confirmed yet; check them in the Foundry portal.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_FREE_MODEL = "nvidia/nemotron-3.5-super-vl:free"


@dataclass
class ChatClient:
    provider: str = "openrouter"
    model: str = DEFAULT_FREE_MODEL
    temperature: float | None = 0.1
    max_tokens: int = 131072  # the free Nemotron model's max_completion_tokens on OpenRouter
    reasoning: dict | None = field(default_factory=lambda: {"max_tokens": 96000})
    reasoning_effort: str | None = None  # e.g. "high" / "xhigh" (the blog's Codex setting); replaces `reasoning`
    timeout_s: int = 600
    retries: int = 4

    def _endpoint(self) -> tuple[str, dict]:
        if self.provider == "openrouter":
            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise RuntimeError("Set OPENROUTER_API_KEY (in weight-space-kraa/.env).")
            return "https://openrouter.ai/api/v1/chat/completions", {"Authorization": f"Bearer {key}"}
        if self.provider == "openrouter-algoverse":
            key = os.environ.get("ALGOVERSE_OPENROUTER_API_KEY")
            if not key:
                raise RuntimeError("Set ALGOVERSE_OPENROUTER_API_KEY (in weight-space-kraa/.env).")
            return "https://openrouter.ai/api/v1/chat/completions", {"Authorization": f"Bearer {key}"}
        if self.provider == "azure":
            key, base = os.environ.get("AZURE_OPENAI_API_KEY"), os.environ.get("AZURE_OPENAI_ENDPOINT")
            if not (key and base):
                raise RuntimeError("Set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT.")
            return base.rstrip("/") + "/chat/completions", {"api-key": key}
        raise ValueError(f"unknown provider {self.provider}")

    def chat(self, messages: list[dict]) -> dict:
        """Returns {"content", "usage", "model", "raw_finish_reason"}. Retries on rate limits and server errors."""
        url, auth = self._endpoint()
        payload = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort:
            if self.provider == "azure":
                payload["reasoning_effort"] = self.reasoning_effort
            else:
                payload["reasoning"] = {"effort": self.reasoning_effort}
        elif self.reasoning and self.provider == "openrouter":
            payload["reasoning"] = self.reasoning
        body = json.dumps(payload).encode()
        delay = 20
        for attempt in range(self.retries + 1):
            req = Request(url, data=body, method="POST", headers={"Content-Type": "application/json", **auth})
            try:
                with urlopen(req, timeout=self.timeout_s) as resp:
                    result = json.loads(resp.read().decode())
                if "error" in result:
                    raise RuntimeError(f"provider error: {result['error']}")
                choice = result["choices"][0]
                content = choice["message"].get("content") or ""
                if not content.strip() and attempt < self.retries:
                    time.sleep(delay)  # the blog's harness also retried empty replies
                    continue
                return {
                    "content": content,
                    "usage": result.get("usage", {}),
                    "model": result.get("model", self.model),
                    "raw_finish_reason": choice.get("finish_reason"),
                }
            except HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise RuntimeError(f"HTTP {e.code}: {detail}") from None
            except (URLError, TimeoutError) as e:
                if attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise RuntimeError(f"network error: {e}") from None
        raise RuntimeError("no non-empty reply after retries")
