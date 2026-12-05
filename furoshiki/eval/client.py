"""One OpenAI-compatible client for Bedrock and local servers.

Using the same code path for the original (Bedrock) and the compressed model
(llama-server / vLLM / SGLang) keeps comparisons honest.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import yaml

PROFILE_DIR = Path(__file__).parent / "profiles"


@dataclass
class Profile:
    name: str
    base_url: str
    model: str
    api_key_env: str = ""
    region: str = ""
    reasoning_effort: str | None = None
    max_tokens: int = 4096
    temperature: float = 0.0
    timeout: float = 600.0

    @property
    def url(self) -> str:
        return self.base_url.format(region=self.region).rstrip("/")

    @property
    def api_key(self) -> str:
        if not self.api_key_env:
            return "none"
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"set {self.api_key_env} for profile {self.name}")
        return key


def load_profile(name_or_path: str) -> Profile:
    p = Path(name_or_path)
    if not p.exists():
        p = PROFILE_DIR / f"{name_or_path}.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    fields = Profile.__dataclass_fields__
    return Profile(**{k: v for k, v in d.items() if k in fields})


@dataclass
class ChatResult:
    text: str
    usage: dict
    latency_s: float
    raw: dict


def chat_message(prof: Profile, messages: list[dict], tools: list | None = None, **overrides) -> tuple[dict, dict]:
    """Like :func:`chat` but returns the raw assistant message (tool calls included) and usage."""
    if tools:
        overrides["tools"] = tools
        overrides.setdefault("tool_choice", "auto")
    res = chat(prof, messages, **overrides)
    return res.raw["choices"][0]["message"], res.usage


def chat(prof: Profile, messages: list[dict], **overrides) -> ChatResult:
    """POST /chat/completions with the standard library (no SDK dependency)."""
    body = {
        "model": prof.model,
        "messages": messages,
        "max_tokens": overrides.pop("max_tokens", prof.max_tokens),
        "temperature": overrides.pop("temperature", prof.temperature),
    }
    effort = overrides.pop("reasoning_effort", prof.reasoning_effort)
    if effort:
        body["reasoning_effort"] = effort
    body.update(overrides)
    req = urllib.request.Request(
        f"{prof.url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {prof.api_key}"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=prof.timeout) as r:
        raw = json.loads(r.read())
    msg = raw["choices"][0]["message"]
    return ChatResult(msg.get("content") or "", raw.get("usage", {}), time.time() - t0, raw)
