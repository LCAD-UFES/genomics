"""An LLM policy for :class:`~genomics.discovery.environment.DiscoveryEnv` over any OpenAI-compatible server.

Works with vLLM, SGLang, llama.cpp and Ollama (``/v1/chat/completions`` with ``tools``), so the same loop
drives a small local model for first experiments (e.g. a Qwen3 8B/30B-A3B on one DGX Spark) and a large
one (e.g. DeepSeek V4 Flash across several). Servers that do not parse tool calls are handled too: a
``<tool_call>{"name": ..., "arguments": ...}</tool_call>`` block in the reply (the Hermes / Qwen format)
is executed as a call.

Each episode is appended to a JSONL log with the full message list, every tool call and the verifier's
result, which is the raw material for rejection-sampling SFT and GRPO.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
SYSTEM = ("You are an autonomous research agent with tools for a genotyped cohort and biological knowledge bases. "
          "Call tools to gather evidence; never invent identifiers. Finish by calling submit_hypothesis exactly once.")


@dataclass
class AgentConfig:
    base_url: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen3.8-27B-FP8"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.6
    max_tokens: int = 8192
    max_turns: int = 40
    max_tool_chars: int = 6000
    keep_full_results: int = 6     # older tool results are shrunk to stay inside the context window
    old_result_chars: int = 600
    enable_thinking: Optional[bool] = None   # Qwen3-style chat templates: False skips the reasoning (much faster)
    timeout: float = 3600.0                  # per reply: 8k tokens at ~8 tokens/s is ~17 min on one DGX Spark


class ChatError(RuntimeError):
    pass


def chat(config: AgentConfig, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload = {"model": config.model, "messages": messages, "tools": tools, "tool_choice": "auto",
               "temperature": config.temperature, "max_tokens": config.max_tokens}
    if config.enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(config.enable_thinking)}
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(config.api_key_env or "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(f"{config.base_url.rstrip('/')}/chat/completions", data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=config.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ChatError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ChatError(f"{config.base_url} unreachable: {exc}") from exc
    try:
        return data["choices"][0]["message"]
    except (KeyError, IndexError) as exc:
        raise ChatError(f"Unexpected response: {str(data)[:500]}") from exc


def tool_calls_of(message: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """[(call_id, name, arguments)] from native tool calls or Hermes-style <tool_call> blocks."""
    calls = []
    for i, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function") or {}
        calls.append((call.get("id") or f"call_{i}", fn.get("name", ""), fn.get("arguments") or "{}"))
    if not calls:
        for i, block in enumerate(TOOL_CALL_RE.findall(message.get("content") or "")):
            try:
                parsed = json.loads(block)
            except ValueError:
                continue
            calls.append((f"inline_{i}", parsed.get("name", ""), parsed.get("arguments") or {}))
    return calls


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [truncated {len(text) - limit} chars]"


def compact(messages: List[Dict[str, Any]], keep: int, chars: int) -> List[Dict[str, Any]]:
    """A copy of ``messages`` with all but the last ``keep`` tool results cut to ``chars`` characters."""
    results = [i for i, m in enumerate(messages) if m["role"] == "tool" or str(m.get("content", "")).startswith("<tool_response")]
    old = set(results[:-keep]) if keep > 0 else set(results)
    out = []
    for i, m in enumerate(messages):
        if i in old and len(m.get("content") or "") > chars:
            m = dict(m, content=m["content"][:chars] + " ... [older result shortened; call the tool again if you need it]")
        out.append(m)
    return out


def run_episode(env, config: AgentConfig) -> Dict[str, Any]:
    tools = env.tools()
    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": env.reset()}]
    nudges = 0
    started = time.time()
    error = None
    for _turn in range(config.max_turns):
        try:
            reply = chat(config, compact(messages, config.keep_full_results, config.old_result_chars), tools)
        except ChatError as exc:
            error = str(exc)
            break
        calls = tool_calls_of(reply)
        content = THINK_RE.sub("", reply.get("content") or "").strip()
        assistant: Dict[str, Any] = {"role": "assistant", "content": content}
        if reply.get("tool_calls"):
            assistant["tool_calls"] = reply["tool_calls"]
        messages.append(assistant)
        if not calls:
            nudges += 1
            if nudges > 2:
                break
            messages.append({"role": "user", "content": "Continue: call a tool, or call submit_hypothesis with your final hypothesis."})
            continue
        for call_id, name, arguments in calls:
            result = env.call(name, arguments)
            text = _clip(json.dumps(result, default=str), config.max_tool_chars)
            if reply.get("tool_calls"):
                messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
            else:
                messages.append({"role": "user", "content": f"<tool_response name=\"{name}\">{text}</tool_response>"})
            if env.done:
                break
        if env.done:
            break
        env.checkpoint({"policy": "agent", "model": config.model, "messages": messages, "turn": _turn + 1})
        budget = f"[{env.queries_used}/{env.config.query_budget} queries used, turn {_turn + 1}/{config.max_turns}]"
        if _turn + 2 >= config.max_turns:
            budget += " Last turn: call submit_hypothesis now."
        messages.append({"role": "user", "content": budget})
    reward = (env.result or {}).get("verification", {}).get("reward", env.config.weights.invalid if env.result else 0.0)
    episode = {"model": config.model, "reward": reward, "submitted": env.done, "error": error, "seconds": round(time.time() - started, 1),
               "queries_used": env.queries_used, "messages": messages}
    env.save({"policy": "agent", "model": config.model, "reward": reward, "messages": messages, "error": error})
    return episode
