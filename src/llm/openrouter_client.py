"""
OpenRouter API Client for CodeReviewAI (Backup LLM Provider)
Wrapper for sending completion requests to OpenRouter API endpoints via OpenAI SDK compatibility layer.
"""

import os
import time
import logging
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class OpenRouterClient:
    """Backup LLM Provider Client using OpenRouter API."""

    def __init__(self, api_key: Optional[str] = None, default_model: str = "meta-llama/llama-3.1-70b-instruct"):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.default_model = default_model
        self.client = None

        if self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=self.api_key,
                )
            except ImportError:
                logger.warning("openai library not installed. Install via pip install openai.")
        else:
            logger.warning("OPENROUTER_API_KEY is not configured in environment.")

    def generate(self, prompt: str, system_role: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
        """Generates completion using OpenRouter API."""
        if not self.client:
            raise RuntimeError("OpenRouter client is not initialized or OPENROUTER_API_KEY is missing.")

        model_name = model or self.default_model
        messages = []
        if system_role:
            messages.append({"role": "system", "content": system_role})
        messages.append({"role": "user", "content": prompt})

        start_time = time.time()
        response = self.client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
        )
        latency = time.time() - start_time

        output_text = response.choices[0].message.content
        return {
            "provider": "OpenRouter",
            "model": model_name,
            "response_text": output_text,
            "latency_seconds": round(latency, 4),
            "usage": {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            }
        }
