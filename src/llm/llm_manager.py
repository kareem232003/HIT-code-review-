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
        """Tries primary Groq provider first; fails over to OpenRouter on error, saving response artifact."""
        result = None
        error_logs = []

        # Attempt Primary Provider: Groq
        try:
            logger.info("Attempting completion with Primary Provider (Groq)...")
            result = self.groq_client.generate(prompt=prompt, system_role=system_role)
        except Exception as e:
            err_msg = f"Primary Provider (Groq) failed: {e}"
            logger.warning(err_msg)
            error_logs.append(err_msg)

        # Attempt Backup Provider: OpenRouter if Groq failed
        if not result:
            try:
                logger.info("Failing over to Backup Provider (OpenRouter)...")
                result = self.openrouter_client.generate(prompt=prompt, system_role=system_role)
            except Exception as e:
                err_msg = f"Backup Provider (OpenRouter) failed: {e}"
                logger.error(err_msg)
                error_logs.append(err_msg)

        # Final Fallback: Return structured error output if both APIs failed or missing keys
        if not result:
            result = {
                "provider": "Mock/Failed",
                "model": "none",
                "response_text": "[LLM Unavailable: Add GROQ_API_KEY or OPENROUTER_API_KEY to .env to execute live LLM calls.]",
                "latency_seconds": 0.0,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "errors": error_logs
            }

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
