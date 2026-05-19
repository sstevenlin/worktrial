"""Thin LLM client that supports a mock mode + file-based response cache.

The real implementation uses any OpenAI-compatible endpoint (OpenAI, vLLM,
TGI, Together, etc). Mock mode looks up canned responses by a deterministic
hash of (system, user) so the demo and tests are reproducible without keys.

The file-based cache lives at .cache/llm/<sha>.json. It is content-addressed
so repeated judge calls during iteration cost nothing. Delete the cache dir
to force re-evaluation.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional


@dataclass
class LLMResponse:
    text: str
    usage_tokens: int = 0
    model: str = ""
    cached: bool = False


@dataclass
class LLMClient:
    """Minimal chat client. Mock mode is the default for the demo + tests."""

    model: str = "gpt-4o-mini"
    mock: bool = True
    mock_responses: Dict[str, str] = field(default_factory=dict)
    mock_default: Optional[Callable[[str, str], str]] = None
    cache_dir: Optional[Path] = None
    timeout_s: float = 30.0
    max_retries: int = 2

    @classmethod
    def from_env(cls, cache_dir: Optional[Path] = None) -> "LLMClient":
        mock = os.getenv("ANALYST_RL_MOCK", "1") == "1"
        return cls(
            model=os.getenv("ANALYST_RL_MODEL", "gpt-4o-mini"),
            mock=mock,
            cache_dir=cache_dir,
        )

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> LLMResponse:
        key = self.mock_key(system, user, self.model, temperature, json_mode)

        if self.cache_dir is not None:
            cached = self._cache_get(key)
            if cached is not None:
                return LLMResponse(text=cached, model=self.model, cached=True)

        if self.mock:
            text = self._mock(system, user)
            if self.cache_dir is not None:
                self._cache_put(key, text)
            return LLMResponse(text=text, model="mock")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "openai not installed. `pip install openai` or run with "
                "ANALYST_RL_MOCK=1."
            ) from exc

        client = OpenAI(timeout=self.timeout_s, max_retries=self.max_retries)
        kwargs = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        out = LLMResponse(
            text=text,
            usage_tokens=resp.usage.total_tokens if resp.usage else 0,
            model=self.model,
        )
        if self.cache_dir is not None:
            self._cache_put(key, text)
        return out

    def _mock(self, system: str, user: str) -> str:
        key = self.mock_key(system, user)
        if key in self.mock_responses:
            return self.mock_responses[key]
        if self.mock_default is not None:
            return self.mock_default(system, user)
        return json.dumps({"_mock": True, "key": key, "note": "no canned response"})

    # ----- caching ---------------------------------------------------------

    def _cache_path(self, key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{key}.json"

    def _cache_get(self, key: str) -> Optional[str]:
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())["text"]
        except (json.JSONDecodeError, KeyError):
            return None

    def _cache_put(self, key: str, text: str) -> None:
        assert self.cache_dir is not None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_path(key).write_text(json.dumps({"text": text}))

    # ----- hashing ---------------------------------------------------------

    @staticmethod
    def mock_key(*parts) -> str:
        payload = "\n||\n".join(str(p) for p in parts)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]
