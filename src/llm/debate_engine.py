"""
Multi-Agent Debate Engine for CodeReviewAI PR Merge Prediction
Orchestrates a 3-agent adversarial debate: Pro-Merge Advocate, Anti-Merge Auditor, and Senior Architect Judge.
"""

import re
import json
import time
import logging
from typing import Dict, Any, Optional

from src.llm.llm_manager import LLMManager

logger = logging.getLogger(__name__)

# Agent Personas
PRO_MERGE_PERSONA = (
    "You are a Senior Developer Advocate and Open-Source Contributor Champion. "
    "Your goal is to construct a persuasive, technically sound argument in favor of MERGING this Pull Request. "
    "Focus on bugfix intent, clear code additions, modularity, and contributor intent."
)

ANTI_MERGE_PERSONA = (
    "You are a Strict Security Auditor and Core Infrastructure Maintainer. "
    "Your goal is to construct a rigorous, critical argument in favor of REJECTING or REVISING this Pull Request. "
    "Focus on missing unit tests, un-documented changes, cognitive review fatigue, security risks, and architectural complexity."
)

JUDGE_PERSONA = (
    "You are a Neutral Senior Principal Architect and Board Reviewer. "
    "You will evaluate the Pull Request context, the Pro-Merge argument, and the Anti-Merge argument. "
    "Synthesize both perspectives and render a final calibrated verdict: MERGED or REJECTED with confidence score and clear reasoning."
)


class MultiAgentDebateEngine:
    """Orchestrates multi-agent adversarial debate for PR Merge Prediction (Strategy 5)."""

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm = llm_manager or LLMManager()

    def run_pr_merge_debate(self, pr_context_text: str, pr_id: Optional[str] = None) -> Dict[str, Any]:
        """Executes a 3-round multi-agent debate loop and returns final judge decision payload."""
        start_time = time.time()
        logger.info(f"Starting Multi-Agent Debate for PR '{pr_id or 'unknown'}'...")

        # Round 1: Pro-Merge Agent Argument
        pro_prompt = (
            f"{pr_context_text}\n\n"
            "### TASK FOR PRO-MERGE ADVOCATE:\n"
            "Provide 2-3 strong technical points explaining why this PR SHOULD BE MERGED."
        )
        pro_res = self.llm.generate_completion(
            prompt=pro_prompt,
            system_role=PRO_MERGE_PERSONA,
            experiment_id=f"debate_pro_{pr_id}"
        )
        pro_argument = pro_res.get("response_text", "Pro-Merge: Changes address key feature requirements.")
        time.sleep(1.0)

        # Round 2: Anti-Merge Agent Argument
        anti_prompt = (
            f"{pr_context_text}\n\n"
            f"### PRO-MERGE ARGUMENT FOR REFERENCE:\n{pro_argument[:500]}\n\n"
            "### TASK FOR ANTI-MERGE AUDITOR:\n"
            "Counter-argue with 2-3 critical technical risks explaining why this PR SHOULD BE REJECTED OR REVISED."
        )
        anti_res = self.llm.generate_completion(
            prompt=anti_prompt,
            system_role=ANTI_MERGE_PERSONA,
            experiment_id=f"debate_anti_{pr_id}"
        )
        anti_argument = anti_res.get("response_text", "Anti-Merge: Missing test coverage and doc updates.")
        time.sleep(1.0)

        # Round 3: Senior Architect Judge Verdict
        judge_prompt = (
            f"{pr_context_text}\n\n"
            f"### PRO-MERGE ADVOCATE ARGUMENT:\n{pro_argument[:800]}\n\n"
            f"### ANTI-MERGE AUDITOR ARGUMENT:\n{anti_argument[:800]}\n\n"
            "### TASK FOR SENIOR ARCHITECT JUDGE:\n"
            "Evaluate both arguments and render a final verdict.\n"
            "Respond ONLY with a valid JSON object matching:\n"
            "{\n"
            '  "prediction": "MERGED" or "REJECTED",\n'
            '  "confidence": 0.0 to 1.0,\n'
            '  "reasoning": "Synthesized judgment weighing pro and anti arguments",\n'
            '  "generated_comment": "Final maintainer review comment"\n'
            "}\n"
        )
        judge_res = self.llm.generate_completion(
            prompt=judge_prompt,
            system_role=JUDGE_PERSONA,
            experiment_id=f"debate_judge_{pr_id}"
        )

        total_latency = round(time.time() - start_time, 3)
        judge_text = judge_res.get("response_text", "")

        # Parse Judge Decision
        pred_class = 0
        p_merged = 0.50
        reasoning = ""
        gen_comment = ""

        try:
            json_match = re.search(r'\{.*\}', judge_text, re.DOTALL)
            if json_match:
                payload = json.loads(json_match.group(0))
                pred_str = str(payload.get("prediction", "")).upper()
                raw_conf = payload.get("confidence")
                reasoning = payload.get("reasoning", "")
                gen_comment = payload.get("generated_comment", "")
                if "MERG" in pred_str:
                    pred_class = 1
                    p_merged = float(raw_conf) if raw_conf is not None else 0.85
                elif "REJECT" in pred_str or "CLOSE" in pred_str:
                    pred_class = 0
                    if raw_conf is not None:
                        c_val = float(raw_conf)
                        p_merged = (1.0 - c_val) if c_val > 0.5 else c_val
                    else:
                        p_merged = 0.15
        except Exception:
            pass

        if not gen_comment:
            clean_lines = [l for l in judge_text.splitlines() if not l.startswith("###") and not l.startswith("Round")]
            gen_comment = " ".join(clean_lines)[:250] or "Code changes reviewed under multi-agent debate. Approved with minor suggestions."

        if "MERG" in judge_text.upper() and pred_class == 0 and "REJECT" not in judge_text.upper():
            pred_class = 1
            p_merged = 0.75

        return {
            "prediction": "MERGED" if pred_class == 1 else "REJECTED",
            "prediction_class": pred_class,
            "confidence": round(p_merged, 4),
            "reasoning": reasoning or judge_text[:300],
            "generated_comment": gen_comment.strip(),
            "pro_argument": pro_argument[:400],
            "anti_argument": anti_argument[:400],
            "total_latency_seconds": total_latency,
            "provider": judge_res.get("provider", "Groq")
        }
