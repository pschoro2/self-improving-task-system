"""
LLM Client

Provides a unified interface to a Qwen 3.6 model (or any OpenAI-compatible
endpoint). Designed for:
  - Local vLLM serving Qwen 3.6
  - Ollama with OpenAI compat
  - Any OpenAI-compatible local server

The client is the single point of contact the meta-agent and feedback-agent
use to talk to the model. It logs every request for auditability.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI


@dataclass
class LLMResponse:
    """A structured LLM response with audit metadata."""
    content: str
    prompt_hash: str
    model: str
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    raw: dict = field(default_factory=dict)


class LLMClient:
    """
    OpenAI-compatible client for a local Qwen 3.6 deployment.
    Logs every call for the audit trail.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        model: str = "qwen3.6",
        default_max_tokens: int = 4096,
        default_temperature: float = 0.7,
        log_dir: Optional[Path] = None,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.log_dir = Path(log_dir) if log_dir else None

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_dir / "llm_calls.jsonl"
        else:
            self._log_file = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[list[str]] = None,
    ) -> LLMResponse:
        """
        Single-turn completion. Returns a structured LLMResponse.
        Logs the call to the audit log if log_dir is set.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        return self.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[list[str]] = None,
    ) -> LLMResponse:
        """
        Multi-turn chat completion.
        """
        max_tokens = max_tokens or self.default_max_tokens
        temperature = temperature if temperature is not None else self.default_temperature

        prompt_hash = self._hash_messages(messages)
        t0 = time.time()

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
        except Exception as e:
            # Log the failure for auditability
            self._log_call(messages, prompt_hash, error=str(e), latency_ms=int((time.time() - t0) * 1000))
            raise

        latency_ms = int((time.time() - t0) * 1000)

        choice = response.choices[0]
        result = LLMResponse(
            content=choice.message.content or "",
            prompt_hash=prompt_hash,
            model=response.model,
            latency_ms=latency_ms,
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
            finish_reason=choice.finish_reason or "unknown",
            raw={"id": response.id},
        )

        self._log_call(
            messages=messages,
            prompt_hash=prompt_hash,
            content=result.content,
            latency_ms=latency_ms,
            tokens=result.completion_tokens,
        )

        return result

    def complete_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0,
    ) -> tuple[dict, LLMResponse]:
        """
        Completion that must produce valid JSON. Retries once on parse failure.
        """
        response = self.complete(prompt, system=system, max_tokens=max_tokens, temperature=temperature)
        try:
            return json.loads(response.content), response
        except json.JSONDecodeError:
            # Retry with a stronger instruction
            retry_prompt = prompt + "\n\nIMPORTANT: Your entire response must be valid JSON. No markdown, no explanation."
            response = self.complete(retry_prompt, system=system, max_tokens=max_tokens, temperature=temperature)
            return json.loads(response.content), response

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def healthcheck(self) -> bool:
        """
        Verify the LLM endpoint is reachable and responsive.
        Returns True if a minimal completion succeeds.
        """
        try:
            self.complete("Reply with the single word 'ok'.", max_tokens=5, temperature=0.0)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _hash_messages(self, messages: list[dict[str, str]]) -> str:
        """Deterministic hash of the conversation history."""
        serialized = json.dumps(messages, sort_keys=True)
        return f"sha256:{hashlib.sha256(serialized.encode()).hexdigest()[:16]}"

    def _log_call(
        self,
        messages: list[dict[str, str]],
        prompt_hash: str,
        content: str = "",
        latency_ms: int = 0,
        tokens: int = 0,
        error: str = "",
    ) -> None:
        """Append a call record to the JSONL audit log."""
        if not self._log_file:
            return

        record = {
            "timestamp": time.time(),
            "model": self.model,
            "prompt_hash": prompt_hash,
            "num_messages": len(messages),
            "prompt_preview": messages[-1]["content"][:200] if messages else "",
            "response_preview": content[:200] if content else "",
            "latency_ms": latency_ms,
            "completion_tokens": tokens,
            "error": error,
        }
        with open(self._log_file, "a") as f:
            f.write(json.dumps(record) + "\n")
