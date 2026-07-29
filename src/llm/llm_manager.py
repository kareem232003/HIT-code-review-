"""
LLM Manager for CodeReviewAI
Orchestrates primary (Groq) with automatic backup (OpenRouter) failover, response persistence, and logging.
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
    """Unified LLM Management layer handling provider selection, automatic failover, retries, and storage."""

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
        """Tries primary Groq provider first; fails over to OpenRouter on error, tracking true wall-clock latency."""
        start_time = time.perf_counter()
        result = None
        error_logs = []

        # Attempt Primary Provider: Groq (with 2 backoff retries on rate limits)
        for attempt in range(1, 3):
            try:
                logger.info(f"Attempting completion with Primary Provider (Groq, attempt {attempt})...")
                res = self.groq_client.generate(prompt=prompt, system_role=system_role)
                if res and res.get("response_text"):
                    result = res
                    break
            except Exception as e:
                err_msg = f"Primary Provider (Groq, attempt {attempt}) failed: {e}"
                logger.warning(err_msg)
                error_logs.append(err_msg)
                if "429" in str(e) or "rate" in str(e).lower():
                    time.sleep(2.0 * attempt)

        # Attempt Backup Provider: OpenRouter if Groq failed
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

        # Final Fallback: Return structured error output if both APIs failed or missing keys
        if not result or not result.get("response_text"):
            result = {
                "provider": "Failed/Error",
                "model": "none",
                "response_text": "[LLM Unavailable: Groq & OpenRouter providers un-reachable or rate limited.]",
                "latency_seconds": elapsed_seconds,
                "is_error": True,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "errors": error_logs
            }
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
