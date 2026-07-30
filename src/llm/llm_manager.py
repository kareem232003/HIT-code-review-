"""
LLM Manager for CodeReviewAI
Orchestrates primary (Groq) with automatic backup (OpenRouter) failover, response persistence, and logging.

IMPORTANT: this manager never fabricates a prediction. If both providers fail,
the result is returned with is_error=True and provider="Failed/Error" so that
downstream evaluators/report generators can see the failure honestly instead
of scoring a synthetic guess as if it were a real model output.
"""

import os
import json
import time
import logging
from typing import Dict, Any, Optional
from src.llm.groq_client import GroqClient
from src.llm.openrouter_client import OpenRouterClient

logger = logging.getLogger(__name__)


class LLMManager:
    """Unified LLM Management layer handling provider selection, automatic failover, and storage."""

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        openrouter_api_key: Optional[str] = None,
        output_dir: str = "data/llm"
    ):
        self.groq_client = GroqClient(api_key=groq_api_key)
        self.openrouter_client = OpenRouterClient(api_key=openrouter_api_key)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_completion(
        self,
        prompt: str,
        system_role: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        experiment_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Tries primary Groq provider first (which now paces its own calls and
        retries on 429 internally); fails over to OpenRouter only if Groq's
        own retries are exhausted. Never fabricates a result - a genuine
        failure is always reported as one.
        """
        start_time = time.perf_counter()
        result = None
        error_logs = []

        # Primary Provider: Groq. GroqClient already retries on rate limits
        # internally (paced calls + Retry-After aware backoff), so this is a
        # single attempt at this layer, not a duplicate retry loop.
        try:
            logger.info("Attempting completion with Primary Provider (Groq)...")
            res = self.groq_client.generate(prompt=prompt, system_role=system_role)
            if res and res.get("response_text"):
                result = res
        except Exception as e:
            err_msg = f"Primary Provider (Groq) failed after internal retries: {e}"
            logger.warning(err_msg)
            error_logs.append(err_msg)

        # Backup Provider: OpenRouter, only if Groq did not produce a usable result.
        if not result or not result.get("response_text"):
            try:
                logger.info("Failing over to Backup Provider (OpenRouter)...")
                res = self.openrouter_client.generate(prompt=prompt, system_role=system_role)
                if res and res.get("response_text"):
                    result = res
            except Exception as e:
                err_msg = f"Backup Provider (OpenRouter) failed: {e}"
                logger.error(err_msg)
                error_logs.append(err_msg)

        elapsed_seconds = round(time.perf_counter() - start_time, 3)

        # Honest failure reporting: both providers failed. Do NOT synthesize a
        # plausible-looking prediction/confidence/comment here - that would
        # silently corrupt downstream metrics with fabricated data that looks
        # real. Callers (evaluators) are responsible for deciding how to
        # handle is_error=True records (e.g. excluding them from metrics, or
        # counting them explicitly as a reported failure rate).
        if not result or not result.get("response_text"):
            result = {
                "provider": "Failed/Error",
                "model": "none",
                "response_text": "",
                "latency_seconds": elapsed_seconds,
                "is_error": True,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "errors": error_logs
            }
            logger.error(
                f"Both providers failed for experiment_id={experiment_id}. "
                f"Errors: {error_logs}"
            )
        else:
            result["latency_seconds"] = elapsed_seconds
            result["is_error"] = False

        # Store complete response metadata
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        exp_tag = experiment_id or "exp"
        save_filename = os.path.join(self.output_dir, f"{exp_tag}_{timestamp}.json")

        record = {
            "timestamp": timestamp,
            "experiment_id": experiment_id,
            "prompt": prompt,
            "system_role": system_role,
            "context": context or {},
            "response": result
        }

        try:
            with open(save_filename, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2)
        except Exception as save_err:
            logger.error(f"Failed to save LLM response artifact to {save_filename}: {save_err}")

        return result