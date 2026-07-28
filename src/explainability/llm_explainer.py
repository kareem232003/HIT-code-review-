"""
LLM Decision Explainability & Prompt Audit Module for CodeReviewAI
Provides prompt structure analysis, provider failover audit, token consumption tracking, and rationale extraction.
"""

import json
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class LLMExplainer:
    """Explainer and audit logging engine for LLM-based Code Review experiments."""

    @staticmethod
    def audit_llm_response(llm_response_record: Dict[str, Any]) -> Dict[str, Any]:
        """Analyzes an LLM response payload for transparency, token efficiency, and provider status."""
        provider = llm_response_record.get("provider", "Unknown")
        model = llm_response_record.get("model", "Unknown")
        latency = llm_response_record.get("latency_seconds", 0.0)
        usage = llm_response_record.get("usage", {})
        response_text = llm_response_record.get("response_text", "")

        # Extract structured decision if present
        parsed_decision = None
        if "MERGE" in response_text.upper():
            parsed_decision = "MERGE"
        elif "REJECT" in response_text.upper() or "CLOSE" in response_text.upper():
            parsed_decision = "REJECT"

        audit_report = {
            "execution_transparency": {
                "provider_used": provider,
                "model_used": model,
                "response_latency_sec": latency,
                "tokens": {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0),
                }
            },
            "output_analysis": {
                "detected_decision": parsed_decision,
                "raw_response_length_chars": len(response_text),
                "is_fallback": provider in ("Mock/Failed", "none"),
            },
            "explainability_summary": (
                f"LLM inference completed via {provider} ({model}) in {latency}s. "
                f"Total tokens consumed: {usage.get('prompt_tokens', 0) + usage.get('completion_tokens', 0)}. "
                f"Detected decision: {parsed_decision or 'Review Feedback Only'}."
            )
        }

        logger.info(f"LLM Audit complete for provider {provider}.")
        return audit_report

    @staticmethod
    def generate_transparency_markdown_report(audit_report: Dict[str, Any]) -> str:
        """Formats audit dictionary into a human-readable Markdown transparency report."""
        exec_info = audit_report.get("execution_transparency", {})
        tokens = exec_info.get("tokens", {})
        output_info = audit_report.get("output_analysis", {})

        report = f"""
### LLM Execution Transparency Audit
- **Provider**: `{exec_info.get('provider_used')}`
- **Model**: `{exec_info.get('model_used')}`
- **Latency**: `{exec_info.get('response_latency_sec')} seconds`
- **Token Usage**:
  - Prompt Tokens: `{tokens.get('prompt_tokens')}`
  - Completion Tokens: `{tokens.get('completion_tokens')}`
  - Total Tokens: `{tokens.get('total_tokens')}`
- **Detected Decision**: `{output_info.get('detected_decision')}`
- **Fallback Status**: `{'YES (Mock/Error)' if output_info.get('is_fallback') else 'NO (Live API)'}`
"""
        return report.strip()
