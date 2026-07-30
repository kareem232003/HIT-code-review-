"""
Groq API Client for CodeReviewAI (Primary LLM Provider)
Wrapper for sending completion requests to Groq API endpoints.

Rate-limit / reliability handling:
  1. Proactive pacing - a minimum interval is enforced between outgoing
     calls so we stay under Groq's RPM cap before ever hitting a 429.
  2. Reactive backoff - delegated to the Groq SDK's own built-in retry
     logic, which already reads the real Retry-After header correctly.
     We configure it (sdk_max_retries) rather than re-implementing it.
  3. Request timeout - WITHOUT this, a stalled connection can hang the
     entire pipeline indefinitely (observed in practice: a run froze on
     one request with no error, requiring a manual Ctrl+C). A timeout
     turns that into a normal, catchable exception instead.
"""

import os
import time
import logging
import threading
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class GroqClient:
    """Primary LLM Provider Client using Groq API."""

    # Shared across all instances/threads so pacing is enforced globally.
    _lock = threading.Lock()
    _last_call_time: float = 0.0

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = "llama-3.1-8b-instant",
        min_interval_seconds: float = 6.1,
        max_tokens: int = 400,
        sdk_max_retries: int = 3,
        request_timeout_seconds: float = 45.0,
    ):
        """
        Limits for llama-3.1-8b-instant (Groq free tier):
          RPM: 30  |  RPD: 14,400  |  TPM: 6,000  |  TPD: 500,000

        Args:
            min_interval_seconds: minimum gap enforced between outgoing
                requests. Empirically derived from Phase 3 logs:
                avg 526 tokens/call → at 2.5s = 14,554 TPM (over 6K limit).
                6.1s = 9.8 calls/min × 526 tok = 5,155 TPM (safe, no 429s).
            max_tokens: completion token cap per request. Budget =
                TPM / RPM = 6000 / 30 = 200 tokens/request.
            sdk_max_retries: passed to the Groq SDK client - it already
                retries on 429/5xx honoring the real Retry-After header.
            request_timeout_seconds: hard ceiling on a single request. A
                stalled connection will raise instead of hanging forever.
        """
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.default_model = default_model
        self.min_interval_seconds = min_interval_seconds
        self.max_tokens = max_tokens
        self.client = None

        if self.api_key:
            try:
                from groq import Groq
                self.client = Groq(
                    api_key=self.api_key,
                    max_retries=sdk_max_retries,
                    timeout=request_timeout_seconds,
                )
            except ImportError:
                logger.warning("groq library not installed. Install via pip install groq.")
        else:
            logger.warning("GROQ_API_KEY is not configured in environment.")

    def _wait_for_slot(self) -> None:
        """Blocks just long enough to keep calls spaced under the RPM cap."""
        with GroqClient._lock:
            elapsed = time.time() - GroqClient._last_call_time
            remaining = self.min_interval_seconds - elapsed
            if remaining > 0:
                time.sleep(remaining)
            GroqClient._last_call_time = time.time()

    def generate(
        self,
        prompt: str,
        system_role: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        top_p: float = 0.9
    ) -> Dict[str, Any]:
        """Generates completion using Groq API. Pacing + timeout here; retry/backoff handled by the SDK."""
        if not self.client:
            raise RuntimeError("Groq client is not initialized or GROQ_API_KEY is missing.")

        model_name = model or self.default_model
        messages = []
        if system_role:
            messages.append({"role": "system", "content": system_role})
        messages.append({"role": "user", "content": prompt})

        self._wait_for_slot()
        start_time = time.time()
        
        for attempt in range(2):
            try:
                response = self.client.chat.completions.create(
                    messages=messages,
                    model=model_name,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=self.max_tokens,
                )
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str and attempt == 0:
                    if "tokens per day" in err_str or "TPD" in err_str:
                        logger.warning(f"Groq Daily TPD Quota Reached (500K Tokens/Day). Raising immediately without delay.")
                        raise e
                    import re
                    match = re.search(r"Please try again in (\d+\.?\d*)s", err_str)
                    wait_sec = float(match.group(1)) if match else 5.0
                    wait_sec = min(wait_sec + 1.0, 15.0)
                    logger.warning(f"Groq 429 RPM Rate Limit encountered. Waiting {wait_sec:.1f}s...")
                    time.sleep(wait_sec)
                else:
                    raise e

        latency = time.time() - start_time

        output_text = response.choices[0].message.content
        return {
            "provider": "Groq",
            "model": model_name,
            "response_text": output_text,
            "latency_seconds": round(latency, 4),
            "usage": {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            }
        }