"""
Prompt Template Engine for CodeReviewAI Phase 3 & 4 LLM Experiments
Constructs structured prompts for 4 Context Levels and 4 Prompting Strategies.
"""

import json
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# Personas for Strategy 4 (Role-Based)
SENIOR_REVIEWER_ROLE = (
    "You are a Lead Principal Software Architect and Senior Core Maintainer for major open-source software codebases. "
    "Your code reviews are known for high rigor, focus on software reliability, maintenance cost, performance, and clear constructive feedback."
)

DEFAULT_SYSTEM_ROLE = (
    "You are an expert AI software engineering code review system evaluating pull request merge status and generating code review feedback."
)


class PromptBuilder:
    """Builder for multi-context, multi-strategy prompts in CodeReviewAI LLM experiments."""

    @staticmethod
    def build_context_payload(pr: Dict[str, Any], context_level: int) -> str:
        """Formats the input context text corresponding to Level 1, 2, 3, or 4."""
        diff_code = pr.get("diff_code") or pr.get("diff") or pr.get("code_snippet") or "# [No Code Diff Provided]"
        title = pr.get("title") or "No Title"
        body = pr.get("body") or "No Description"
        commit_msg = pr.get("commit_message") or "No Commit Message"
        changed_files = pr.get("changed_files", 1)
        ast_nodes = pr.get("ast_node_count", 0)
        cfg_complexity = pr.get("cfg_complexity", 0)

        if context_level == 1:
            # Level 1: Diff Only
            return f"### CODE DIFF\n```diff\n{diff_code[:3000]}\n```"

        elif context_level == 2:
            # Level 2: Diff + PR Description
            return (
                f"### PULL REQUEST TITLE\n{title}\n\n"
                f"### PR DESCRIPTION BODY\n{body[:1500]}\n\n"
                f"### CODE DIFF\n```diff\n{diff_code[:3000]}\n```"
            )

        elif context_level == 3:
            # Level 3: Diff + Commit Message
            return (
                f"### COMMIT MESSAGE HISTORY\n{commit_msg[:1000]}\n\n"
                f"### CODE DIFF\n```diff\n{diff_code[:3000]}\n```"
            )

        elif context_level == 5:
            # Level 5: Call-Graph-Aware RAG Context
            try:
                from src.rag.callgraph_rag import CallGraphRAGRetriever
                retriever = CallGraphRAGRetriever()
                return retriever.build_rag_context_payload(pr)
            except Exception as rag_err:
                logger.warning(f"Fallback to Level 4 Context due to RAG error: {rag_err}")
                context_level = 4

        # Level 4: Full Repository Context
        return (
            f"### PULL REQUEST METADATA\n"
            f"- Title: {title}\n"
            f"- Modified Files Count: {changed_files}\n"
            f"- AST Syntactic Node Count: {ast_nodes}\n"
            f"- Control Flow Cyclomatic Complexity: {cfg_complexity}\n\n"
            f"### PR DESCRIPTION BODY\n{body[:1500]}\n\n"
            f"### COMMIT MESSAGE HISTORY\n{commit_msg[:1000]}\n\n"
            f"### CODE DIFF\n```diff\n{diff_code[:3000]}\n```"
        )

        return ""

    @staticmethod
    def build_prompt(
        pr: Dict[str, Any],
        context_level: int = 4,
        strategy: int = 1
    ) -> Tuple_Prompt:
        """Constructs prompt text and system role for specified context level (1-4) and strategy (1-4)."""
        context_text = PromptBuilder.build_context_payload(pr, context_level)

        system_role = DEFAULT_SYSTEM_ROLE
        if strategy == 4:
            system_role = SENIOR_REVIEWER_ROLE

        few_shot_examples = ""
        if strategy == 2:
            few_shot_examples = (
                "### IN-CONTEXT EXAMPLES FOR REFERENCE:\n"
                "Example 1:\n"
                "Diff: + def add(a, b): return a + b\n"
                "PR Description: Fix addition helper\n"
                "Decision: MERGED\n"
                "Reasoning: Clean targeted bugfix with description.\n"
                "Review Comment: Good implementation. Concise and clear.\n\n"
                "Example 2:\n"
                "Diff: 2,000 line refactor without docs\n"
                "PR Description: Refactor all core modules\n"
                "Decision: REJECTED\n"
                "Reasoning: Massive un-reviewed architectural change without documentation or unit tests.\n"
                "Review Comment: Please split this massive PR into smaller feature units with test coverage.\n\n"
            )

        cot_instruction = ""
        if strategy == 3:
            cot_instruction = (
                "### STEP-BY-STEP REASONING INSTRUCTIONS (Chain-of-Thought):\n"
                "Before stating your final decision, perform a step-by-step evaluation:\n"
                "1. Analyze the structural impact and line modifications.\n"
                "2. Evaluate documentation clarity and commit intent.\n"
                "3. Weigh security, performance, and code quality risks.\n"
                "4. Derive the final merge prediction based on your evaluation.\n\n"
            )

        output_format = (
            "### REQUIRED OUTPUT FORMAT:\n"
            "Respond ONLY with a valid JSON object matching the following structure:\n"
            "{\n"
            '  "prediction": "MERGED" or "REJECTED",\n'
            '  "confidence": float between 0.05 and 0.95 representing your continuous probability certainty of this prediction,\n'
            '  "reasoning": "Detailed technical explanation for your prediction",\n'
            '  "generated_comment": "Constructive code review suggestion for the author"\n'
            "}\n"
        )

        user_prompt = f"{few_shot_examples}{cot_instruction}{context_text}\n\n{output_format}"

        return user_prompt, system_role


Tuple_Prompt = Any
