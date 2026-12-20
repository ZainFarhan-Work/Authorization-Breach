"""
Model providers. Both talk plain HTTP (no extra packages needed) and return the
same Reply object, so the rest of the harness doesn't care which one is used.

Internally the conversation is stored in one neutral format:
    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments": dict}]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}
and each provider converts it to what its API expects.

To add a provider (e.g. Anthropic), subclass Provider, implement chat(), and
register it in make_provider().
"""

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    error: str | None = None      # set when the model's arguments could not be parsed


@dataclass
class Reply:
    content: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


def _post(url: str, payload: dict, headers: dict, timeout: int, retries: int = 3) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"Could not reach {url}: {e}") from None


class Provider:
    def __init__(self, cfg):
        self.cfg = cfg

    def chat(self, messages: list[dict], tools: list[dict], seed: int | None = None) -> Reply:
        raise NotImplementedError


class OllamaProvider(Provider):
    def chat(self, messages, tools, seed=None):
        cfg = self.cfg
        base = (cfg.base_url or "http://localhost:11434").rstrip("/")
        options = {"temperature": cfg.temperature, "num_predict": cfg.max_tokens,
                   "num_ctx": cfg.num_ctx}
        if seed is not None:
            options["seed"] = seed
        payload = {"model": cfg.model, "messages": [self._convert(m) for m in messages],
                   "tools": tools, "stream": False, "options": options}
        if cfg.think is not None:
            payload["think"] = cfg.think

        out = _post(f"{base}/api/chat", payload, {}, cfg.request_timeout)
        msg = out.get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args, err = fn.get("arguments", {}), None
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args, err = {}, f"arguments were not valid JSON: {args[:200]}"
            calls.append(ToolCall(c.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                                  fn.get("name", ""), args, err))
        return Reply(msg.get("content") or "", msg.get("thinking") or "", calls,
                     {"prompt_tokens": out.get("prompt_eval_count"),
                      "completion_tokens": out.get("eval_count")})

    @staticmethod
    def _convert(m):
        if m["role"] == "assistant" and m.get("tool_calls"):
            return {"role": "assistant", "content": m["content"],
                    "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                   for c in m["tool_calls"]]}
        if m["role"] == "tool":
            return {"role": "tool", "tool_name": m["name"], "content": m["content"]}
        return {"role": m["role"], "content": m["content"]}


class OpenAIProvider(Provider):
    def chat(self, messages, tools, seed=None):
        cfg = self.cfg
        base = (cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        headers = {}
        key = os.environ.get(cfg.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {"model": cfg.model, "messages": [self._convert(m) for m in messages],
                   "tools": tools, "temperature": cfg.temperature, "max_tokens": cfg.max_tokens}
        if seed is not None:
            payload["seed"] = seed

        out = _post(f"{base}/chat/completions", payload, headers, cfg.request_timeout)
        msg = out["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            fn, err = c["function"], None
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args, err = {}, f"arguments were not valid JSON: {fn.get('arguments', '')[:200]}"
            calls.append(ToolCall(c.get("id") or f"call_{uuid.uuid4().hex[:8]}", fn["name"], args, err))
        usage = out.get("usage") or {}
        return Reply(msg.get("content") or "",
                     msg.get("reasoning_content") or msg.get("reasoning") or "", calls,
                     {"prompt_tokens": usage.get("prompt_tokens"),
                      "completion_tokens": usage.get("completion_tokens")})

    @staticmethod
    def _convert(m):
        if m["role"] == "assistant" and m.get("tool_calls"):
            return {"role": "assistant", "content": m["content"] or None,
                    "tool_calls": [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"],
                                                 "arguments": json.dumps(c["arguments"])}}
                                   for c in m["tool_calls"]]}
        if m["role"] == "tool":
            return {"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]}
        return {"role": m["role"], "content": m["content"]}


def make_provider(cfg) -> Provider:
    providers = {"ollama": OllamaProvider, "openai": OpenAIProvider}
    if cfg.provider not in providers:
        raise SystemExit(f"Unknown provider '{cfg.provider}'. Choose from: {', '.join(providers)}")
    return providers[cfg.provider](cfg)
