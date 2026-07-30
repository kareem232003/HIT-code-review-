"""
Prompt Template Engine for CodeReviewAI Phase 3 & 4 LLM Experiments
Constructs structured prompts for 4 Context Levels and 4 Prompting Strategies.
"""

import json
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# Personas for Strategy 4 & Persona Ensemble
SENIOR_REVIEWER_ROLE = (
    "You are a Lead Principal Software Architect and Senior Core Maintainer for major open-source software codebases. "
    "Your code reviews are known for high rigor, focus on software reliability, maintenance cost, performance, and clear constructive feedback."
)

SECURITY_PERSONA = (
    "You are a Principal Application Security Engineer and Vulnerability Auditor. "
    "Your primary focus is identifying security vulnerabilities, injection risks, authentication flaws, data leaks, and input validation gaps."
)

PERFORMANCE_PERSONA = (
    "You are a Senior Performance Systems Engineer and Database Optimizer. "
    "Your primary focus is algorithmic complexity (Big-O), memory leaks, thread contention, unindexed queries, and resource bottlenecks."
)

MAINTAINER_PERSONA = (
    "You are a Lead Open-Source Code Maintainer and Software Architect. "
    "Your primary focus is software design architecture, backward compatibility, test coverage, and long-term codebase maintainability."
)

DEFAULT_SYSTEM_ROLE = (
    "You are an expert AI software engineering code review system evaluating pull request merge status and generating code review feedback."
)


class PromptBuilder:
    """Builder for multi-context, multi-strategy prompts in CodeReviewAI LLM experiments."""

    @staticmethod
    def build_context_payload(pr: Dict[str, Any], context_level: int) -> str:
        """Formats the input context text corresponding to Level 1, 2, 3, 4, or 5."""
        diff_code = (pr.get("diff_code") or pr.get("patch") or
                     pr.get("diff") or pr.get("code_snippet") or "# [No Code Diff Provided]")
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

    @staticmethod
    def build_prompt(
        pr: Dict[str, Any],
        context_level: int = 4,
        strategy: int = 1,
        few_shot_examples_data: Optional[List[Dict[str, Any]]] = None,
        retrieved_examples: Optional[List[Dict[str, Any]]] = None,
        persona: Optional[str] = None,
        reflection: bool = False
    ) -> Tuple_Prompt:
        """Constructs prompt text and system role for specified context level, strategy, personas, and reflection."""
        context_text = PromptBuilder.build_context_payload(pr, context_level)

        system_role = DEFAULT_SYSTEM_ROLE
        if persona == "security":
            system_role = SECURITY_PERSONA
        elif persona == "performance":
            system_role = PERFORMANCE_PERSONA
        elif persona == "maintainer":
            system_role = MAINTAINER_PERSONA
        elif strategy == 4:
            system_role = SENIOR_REVIEWER_ROLE

        few_shot_examples = ""
        # Prefer dynamic RAG retrieved examples if provided
        examples_source = retrieved_examples or few_shot_examples_data
        if strategy == 2 or retrieved_examples:
            if examples_source:
                ex_strings = []
                for idx, ex in enumerate(examples_source, 1):
                    m_str = "MERGED" if int(ex.get("merged", 0)) == 1 else "REJECTED"
                    title = ex.get("title", "No Title")
                    sim_score = ex.get("similarity_score")
                    sim_str = f" (Similarity: {sim_score:.2f})" if sim_score is not None else ""
                    diff_snippet = (ex.get("diff_code") or ex.get("patch") or "")[:200].replace("\n", " ")
                    comments = str(ex.get("human_review_comments") or "Approved.").split(" | ")[0][:150]
                    ex_strings.append(
                        f"Example {idx}{sim_str} [{m_str}]:\n"
                        f"Title: {title}\n"
                        f"Diff: {diff_snippet}\n"
                        f"Decision: {m_str}\n"
                        f"Review Comment: {comments}\n"
                    )
                few_shot_examples = (
                    "### IN-CONTEXT EXAMPLES FOR REFERENCE (Dynamically Retrieved from Training Set):\n"
                    + "\n".join(ex_strings) + "\n\n"
                )
            else:
                few_shot_examples = (
                    "### IN-CONTEXT EXAMPLES FOR REFERENCE:\n"
                    "Example 1 (MERGED):\n"
                    "Title: Fix NullPointerException in UserService.getById()\n"
                    "Diff: - return userRepo.findById(id); + return userRepo.findById(id).orElseThrow(() -> new EntityNotFoundException(id));\n"
                    "Decision: MERGED\n"
                    "Reasoning: Targeted single-line fix with correct exception handling. Small scope, clear intent, no side-effects.\n"
                    "Review Comment: Good defensive fix. Consider adding a unit test for the not-found case.\n\n"
                    "Example 2 (REJECTED):\n"
                    "Title: Refactor entire authentication module\n"
                    "Diff: 800+ lines changed across 12 files, no tests added\n"
                    "Decision: REJECTED\n"
                    "Reasoning: Massive scope with no test coverage or documentation. High regression risk without incremental review.\n"
                    "Review Comment: Please split into smaller PRs per feature. Add unit tests before merging auth changes.\n\n"
                )

        cot_instruction = ""
        if strategy == 3 or reflection:
            cot_instruction = (
                "### STEP-BY-STEP REASONING INSTRUCTIONS (Chain-of-Thought):\n"
                "Before stating your final decision, perform a step-by-step evaluation:\n"
                "1. Analyze code correctness, logic flow, and modified lines.\n"
                "2. Check for security vulnerabilities, injection risks, or resource leaks.\n"
                "3. Evaluate performance overhead, complexity, and database impact.\n"
                "4. Assess test coverage, documentation, and maintainability.\n"
                "5. Derive your final merge prediction and constructive review feedback.\n\n"
            )

        output_format = (
            "### REQUIRED STRUCTURED JSON OUTPUT FORMAT:\n"
            "Respond ONLY with a valid JSON object matching the following structure:\n"
            "{\n"
            '  "prediction": "MERGED" or "REJECTED",\n'
            '  "confidence": float between 0.05 and 0.95 representing your certainty of this prediction,\n'
            '  "reasoning_steps": ["step 1 analysis", "step 2 risk assessment", "step 3 conclusion"],\n'
            '  "generated_comment": "Constructive code review feedback for the author",\n'
            '  "issues": [{"severity": "high|medium|low", "file": "path/file.ext", "line": 1, "suggestion": "issue description"}],\n'
            '  "verdict": "approved" | "changes_requested" | "rejected"\n'
            "}\n"
        )

        user_prompt = f"{few_shot_examples}{cot_instruction}{context_text}\n\n{output_format}"
        return user_prompt, system_role

    @staticmethod
    def build_reflection_prompt(initial_response: str, pr: Dict[str, Any], context_level: int = 4) -> Tuple_Prompt:
        """Constructs Stage 2 Reflection prompt feeding Stage 1 reasoning back to the model."""
        context_text = PromptBuilder.build_context_payload(pr, context_level)
        system_role = "You are a Senior Meta-Reviewer and Quality Refinement Engine."

        user_prompt = (
            f"### STAGE 1 INITIAL ANALYSIS:\n{initial_response}\n\n"
            f"### PULL REQUEST CONTEXT:\n{context_text}\n\n"
            "### STAGE 2 SELF-REFLECTION INSTRUCTIONS:\n"
            "Review your Stage 1 analysis above carefully:\n"
            "1. Did you miss any subtle edge cases, security flaws, or regression risks?\n"
            "2. Were any of your initial assumptions overly strict or inaccurate?\n"
            "3. Refine your final merge prediction, continuous confidence probability, and code review comment.\n\n"
            "### REQUIRED STRUCTURED JSON OUTPUT FORMAT:\n"
            "Respond ONLY with a valid JSON object matching:\n"
            "{\n"
            '  "prediction": "MERGED" or "REJECTED",\n'
            '  "confidence": float between 0.05 and 0.95,\n'
            '  "reasoning_steps": ["reflection step 1", "reflection step 2"],\n'
            '  "generated_comment": "Refined constructive code review feedback",\n'
            '  "issues": [{"severity": "high|medium|low", "file": "path/file.ext", "line": 1, "suggestion": "issue suggestion"}],\n'
            '  "verdict": "approved" | "changes_requested" | "rejected"\n'
            "}\n"
        )
        return user_prompt, system_role


Tuple_Prompt = Any

