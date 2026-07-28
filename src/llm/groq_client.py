"""
Groq API Client for CodeReviewAI (Primary LLM Provider)
Wrapper for sending completion requests to Groq API endpoints.
"""

import os
import time
import logging
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class GroqClient:
    """Primary LLM Provider Client using Groq API."""

    def __init__(self, api_key: Optional[str] = None, default_model: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.default_model = default_model
        self.client = None

        if self.api_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.api_key)
            except ImportError:
                logger.warning("groq library not installed. Install via pip install groq.")
        else:
            logger.warning("GROQ_API_KEY is not configured in environment.")

    def generate(self, prompt: str, system_role: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
        """Generates completion using Groq API."""
        if not self.client:
            raise RuntimeError("Groq client is not initialized or GROQ_API_KEY is missing.")

        model_name = model or self.default_model
        messages = []
        if system_role:
            messages.append({"role": "system", "content": system_role})
        messages.append({"role": "user", "content": prompt})

        start_time = time.time()
        response = self.client.chat.completions.create(
            messages=messages,
            model=model_name,
            temperature=0.2,
            max_tokens=1024,
        )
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
