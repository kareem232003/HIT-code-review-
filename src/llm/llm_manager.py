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
import hashlib
import logging
from typing import Dict, Any, List, Optional
from src.llm.groq_client import GroqClient
from src.llm.openrouter_client import OpenRouterClient

logger = logging.getLogger(__name__)


class LLMManager:
    """Unified LLM Management layer handling provider selection, model routing, disk caching, and self-consistency sampling."""

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        openrouter_api_key: Optional[str] = None,
        output_dir: str = "data/llm"
    ):
        self.groq_client = GroqClient(api_key=groq_api_key)
        self.openrouter_client = OpenRouterClient(api_key=openrouter_api_key)
        self.output_dir = output_dir
        self.cache_dir = os.path.join(self.output_dir, "cache")
        self.improved_logs_dir = os.path.join(self.output_dir, "improved_logs")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.improved_logs_dir, exist_ok=True)

    def select_model_for_prompt(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> str:
        """Dynamic cost-aware model routing based on diff complexity and API quotas."""
        line_count = prompt.count("\n")
        if line_count > 25:
            model = "llama-3.3-70b-versatile"
        else:
            model = "llama-3.1-8b-instant"
        logger.info(f"Cost-Aware Routing: Selected '{model}' for prompt ({line_count} lines).")
        return model

    def generate_completion(
        self,
        prompt: str,
        system_role: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        experiment_id: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        top_p: float = 0.9,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Tries disk cache first if use_cache=True; then primary Groq provider;
        fails over to OpenRouter if Groq retries are exhausted.
        Supports temperature/top_p sampling and cost-aware dynamic routing.
        """
        target_model = model or self.select_model_for_prompt(prompt, context)

        # 1. Parameterized Disk Cache Lookup (key includes prompt, role, model, temp, top_p)
        raw_key_str = f"{system_role or ''}|||{prompt}|||{target_model}|||{temperature:.2f}|||{top_p:.2f}"
        cache_key = hashlib.sha256(raw_key_str.encode("utf-8")).hexdigest()
        cache_filename = os.path.join(self.cache_dir, f"{cache_key}.json")

        if use_cache and os.path.exists(cache_filename):
            try:
                with open(cache_filename, "r", encoding="utf-8") as f:
                    cached_record = json.load(f)
                    cached_resp = cached_record.get("response", {})
                    if cached_resp and not cached_resp.get("is_error", False):
                        logger.info(f"Loaded cached LLM response for key={cache_key[:10]} (Model: {target_model}, Temp: {temperature})...")
                        cached_resp["is_cached"] = True
                        return cached_resp
            except Exception as cache_err:
                logger.warning(f"Error reading cache file {cache_filename}: {cache_err}")

        start_time = time.perf_counter()
        result = None
        error_logs = []

        # Primary Provider: Groq
        try:
            logger.info(f"Attempting completion with Groq (Model: {target_model}, Temp: {temperature})...")
            res = self.groq_client.generate(
                prompt=prompt, system_role=system_role, model=target_model, temperature=temperature, top_p=top_p
            )
            if res and res.get("response_text"):
                result = res
        except Exception as e:
            err_msg = f"Primary Provider (Groq model={target_model}) failed: {e}"
            logger.warning(err_msg)
            error_logs.append(err_msg)
            # Automatic Fallback within Groq to llama-3.1-8b-instant if 70b hits daily token quota
            if target_model != "llama-3.1-8b-instant":
                try:
                    logger.info("Retrying with Groq fallback model 'llama-3.1-8b-instant' (500K TPD limit)...")
                    res = self.groq_client.generate(
                        prompt=prompt, system_role=system_role, model="llama-3.1-8b-instant", temperature=temperature, top_p=top_p
                    )
                    if res and res.get("response_text"):
                        result = res
                except Exception as e2:
                    error_logs.append(f"Fallback model llama-3.1-8b-instant failed: {e2}")

        # Backup Provider: OpenRouter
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

        if not result or not result.get("response_text"):
            result = {
                "provider": "Failed/Error",
                "model": target_model,
                "response_text": "",
                "latency_seconds": elapsed_seconds,
                "is_error": True,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "errors": error_logs
            }
            logger.error(f"Both providers failed for exp={experiment_id}, model={target_model}. Errors: {error_logs}")
        else:
            result["latency_seconds"] = elapsed_seconds
            result["is_error"] = False

        # Store complete response metadata in logs
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        exp_tag = experiment_id or "exp"
        save_filename = os.path.join(self.output_dir, f"{exp_tag}_{timestamp}.json")

        record = {
            "timestamp": timestamp,
            "cache_key": cache_key,
            "experiment_id": experiment_id,
            "prompt": prompt,
            "system_role": system_role,
            "model_requested": target_model,
            "temperature": temperature,
            "top_p": top_p,
            "context": context or {},
            "response": result
        }

        try:
            with open(save_filename, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2)
            if not result.get("is_error", False):
                with open(cache_filename, "w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2)
        except Exception as save_err:
            logger.error(f"Failed to save LLM response artifact/cache: {save_err}")

        return result

    def generate_self_consistency_samples(
        self,
        prompt: str,
        system_role: Optional[str] = None,
        n: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.9,
        context: Optional[Dict[str, Any]] = None,
        experiment_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Generates N stochastic responses for Self-Consistency Voting (temperature=0.7, top_p=0.9)."""
        logger.info(f"Generating N={n} Self-Consistency samples for prompt (Temp: {temperature}, Top-P: {top_p})...")
        samples = []
        for i in range(n):
            exp_id = f"{experiment_id or 'sc'}_sample_{i+1}"
            # Slightly vary prompt whitespace tag to get distinct generations if unseeded
            sample_prompt = f"{prompt}\n<!-- sample_id: {i+1} -->"
            res = self.generate_completion(
                prompt=sample_prompt,
                system_role=system_role,
                context=context,
                experiment_id=exp_id,
                temperature=temperature,
                top_p=top_p,
                use_cache=True
            )
            samples.append(res)

        # Log self-consistency sampling session
        log_file = os.path.join(self.improved_logs_dir, f"self_consistency_{time.strftime('%Y%m%d_%H%M%S')}.json")
        try:
            with open(log_file, "w", encoding="utf-8") as f:
                json.dump({"n_samples": n, "samples": samples}, f, indent=2)
        except Exception:
            pass

        return samples
