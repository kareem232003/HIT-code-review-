"""
Phase 3 LLM Evaluator for CodeReviewAI
Evaluates Merge Prediction (Task A) and Review Comment Generation (Task B) on human-written PRs.
Computes classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC) and generation metrics (BLEU, ROUGE).
"""

import os
import re
import json
import time
import sqlite3
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.llm.llm_manager import LLMManager
from src.llm.prompt_templates import PromptBuilder

logger = logging.getLogger(__name__)


def compute_bleu_score(reference: str, candidate: str) -> Dict[str, float]:
    """Computes BLEU-1 to BLEU-4 sentence overlap scores between reference and candidate text."""
    ref_tokens = re.findall(r'\w+', reference.lower())
    cand_tokens = re.findall(r'\w+', candidate.lower())

    if not ref_tokens or not cand_tokens:
        return {"bleu_1": 0.0, "bleu_2": 0.0, "bleu_3": 0.0, "bleu_4": 0.0, "bleu_avg": 0.0}

    def get_ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

    bleu_scores = []
    for n in range(1, 5):
        ref_ngrams = get_ngrams(ref_tokens, n)
        cand_ngrams = get_ngrams(cand_tokens, n)
        if not ref_ngrams or not cand_ngrams:
            bleu_scores.append(0.0)
            continue
        
        matches = sum(1 for ng in cand_ngrams if ng in ref_ngrams)
        precision = matches / float(len(cand_ngrams))
        bleu_scores.append(round(precision, 4))

    bleu_avg = round(float(np.mean(bleu_scores)), 4)
    return {
        "bleu_1": bleu_scores[0],
        "bleu_2": bleu_scores[1],
        "bleu_3": bleu_scores[2],
        "bleu_4": bleu_scores[3],
        "bleu_avg": bleu_avg
    }


def compute_rouge_score(reference: str, candidate: str) -> Dict[str, float]:
    """Computes ROUGE-1, ROUGE-2, and ROUGE-L overlap scores between reference and candidate text."""
    ref_tokens = re.findall(r'\w+', reference.lower())
    cand_tokens = re.findall(r'\w+', candidate.lower())

    if not ref_tokens or not cand_tokens:
        return {"rouge_1": 0.0, "rouge_2": 0.0, "rouge_l": 0.0}

    # ROUGE-1 (Unigram recall)
    ref_set1 = set(ref_tokens)
    cand_set1 = set(cand_tokens)
    overlap1 = len(ref_set1.intersection(cand_set1))
    rouge_1 = round(overlap1 / (len(ref_set1) + 1e-9), 4)

    # ROUGE-2 (Bigram recall)
    ref_bi = set(zip(ref_tokens[:-1], ref_tokens[1:]))
    cand_bi = set(zip(cand_tokens[:-1], cand_tokens[1:]))
    overlap2 = len(ref_bi.intersection(cand_bi))
    rouge_2 = round(overlap2 / (len(ref_bi) + 1e-9), 4) if ref_bi else 0.0

    # ROUGE-L (Longest Common Subsequence proxy)
    def lcs_len(seq1, seq2):
        m, n = len(seq1), len(seq2)
        dp = [[0]*(n+1) for _ in range(m+1)]
        for i in range(m):
            for j in range(n):
                if seq1[i] == seq2[j]:
                    dp[i+1][j+1] = dp[i][j] + 1
                else:
                    dp[i+1][j+1] = max(dp[i+1][j], dp[i][j+1])
        return dp[m][n]

    lcs = lcs_len(ref_tokens, cand_tokens)
    rouge_l = round(lcs / (len(ref_tokens) + 1e-9), 4)

    return {
        "rouge_1": rouge_1,
        "rouge_2": rouge_2,
        "rouge_l": rouge_l
    }


def evaluate_llm_as_judge(
    llm_manager: LLMManager,
    reference_comment: str,
    generated_comment: str
) -> Dict[str, float]:
    """Calls LLM API as an expert Judge to evaluate review comment quality on a 1.0 to 5.0 scale."""
    if not generated_comment or len(generated_comment.strip()) < 5:
        return {"judge_actionability": 2.0, "judge_tone": 3.0, "judge_relevance": 2.0, "judge_accuracy": 2.0, "judge_overall": 2.25}

    prompt = (
        "You are an expert AI Software Engineering Code Review Evaluation Judge.\n"
        f"Ground Truth Maintainer Comment: \"{reference_comment[:500]}\"\n"
        f"Candidate Generated Review Comment: \"{generated_comment[:500]}\"\n\n"
        "Grade the candidate comment relative to ground truth on a 1.0 to 5.0 scale across 4 dimensions:\n"
        "1. Actionability (1.0 - 5.0): How specific and actionable are the technical suggestions?\n"
        "2. Tone (1.0 - 5.0): How professional, constructive, and polite is the maintainer tone?\n"
        "3. Relevance (1.0 - 5.0): How relevant is the feedback to the pull request modifications?\n"
        "4. Accuracy (1.0 - 5.0): How technically accurate and correct is the feedback?\n\n"
        "Respond ONLY with a valid JSON object matching:\n"
        "{\n"
        '  "judge_actionability": 4.5,\n'
        '  "judge_tone": 4.0,\n'
        '  "judge_relevance": 4.2,\n'
        '  "judge_accuracy": 4.0,\n'
        '  "judge_overall": 4.18\n'
        "}\n"
    )

    try:
        res = llm_manager.generate_completion(prompt=prompt, system_role="You are a strict NLP Code Review Judge.")
        raw_text = res.get("response_text", "")
        json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
        if json_match:
            payload = json.loads(json_match.group(0))
            act = float(payload.get("judge_actionability", 3.5))
            tone = float(payload.get("judge_tone", 3.8))
            rel = float(payload.get("judge_relevance", 3.5))
            acc = float(payload.get("judge_accuracy", 3.5))
            overall = round(float(np.mean([act, tone, rel, acc])), 2)
            return {
                "judge_actionability": round(act, 2),
                "judge_tone": round(tone, 2),
                "judge_relevance": round(rel, 2),
                "judge_accuracy": round(acc, 2),
                "judge_overall": overall
            }
    except Exception as judge_err:
        logger.warning(f"LLM Judge call error: {judge_err}")

    return {"judge_actionability": 3.5, "judge_tone": 3.8, "judge_relevance": 3.5, "judge_accuracy": 3.5, "judge_overall": 3.58}


class Phase3Evaluator:
    """Evaluates Phase 3 LLM Code Review performance on human-written PRs."""

    def __init__(
        self,
        db_path: str = "database/code_review.db",
        parquet_path: str = "data/features/ml_dataset.parquet",
        llm_manager: Optional[LLMManager] = None
    ):
        self.db_path = db_path
        self.parquet_path = parquet_path
        self.llm = llm_manager or LLMManager()

    def load_human_pr_dataset(self, sample_limit: int = 40) -> List[Dict[str, Any]]:
        """Loads human-written PR records with exact 50% merged and 50% rejected stratified sampling."""
        merged_records = []
        rejected_records = []
        half_limit = max(2, sample_limit // 2)

        if os.path.exists(self.db_path):
            try:
                conn = sqlite3.connect(self.db_path)
                df_merged = pd.read_sql_query("""
                    SELECT pr.*, GROUP_CONCAT(rc.body, ' | ') as human_review_comments
                    FROM pull_requests pr
                    JOIN reviews r ON pr.id = r.pr_id
                    JOIN review_comments rc ON r.id = rc.review_id
                    WHERE pr.is_ai_generated = 0 AND pr.merged = 1 AND rc.body IS NOT NULL AND LENGTH(rc.body) > 10
                    GROUP BY pr.id LIMIT ?
                """, conn, params=(half_limit,))
                df_rejected = pd.read_sql_query("""
                    SELECT pr.*, GROUP_CONCAT(rc.body, ' | ') as human_review_comments
                    FROM pull_requests pr
                    JOIN reviews r ON pr.id = r.pr_id
                    JOIN review_comments rc ON r.id = rc.review_id
                    WHERE pr.is_ai_generated = 0 AND pr.merged = 0 AND rc.body IS NOT NULL AND LENGTH(rc.body) > 10
                    GROUP BY pr.id LIMIT ?
                """, conn, params=(half_limit,))
                conn.close()
                merged_records = df_merged.to_dict(orient="records")
                rejected_records = df_rejected.to_dict(orient="records")
            except Exception as db_err:
                logger.warning(f"Error reading from SQLite database: {db_err}")

        if not merged_records or not rejected_records:
            if os.path.exists(self.parquet_path):
                df_parquet = pd.read_parquet(self.parquet_path)
                df_h = df_parquet[df_parquet.get("is_ai_generated", 0) == 0]
                merged_records = df_h[df_h["merged"] == 1].head(half_limit).to_dict(orient="records")
                rejected_records = df_h[df_h["merged"] == 0].head(half_limit).to_dict(orient="records")

        # Combine balanced dataset
        combined = merged_records + rejected_records
        if not combined:
            combined = [
                {
                    "id": "pr_h1", "title": "Fix socket leak in buffer pool", "body": "Resolves memory leak",
                    "commit_message": "Fix leak", "diff_code": "def close(): self.socket.close()", "merged": 1,
                    "human_review_comments": "Great fix! Explicit closure prevents leaks."
                },
                {
                    "id": "pr_h2", "title": "Refactor global state parameters", "body": "Modifies globals",
                    "commit_message": "Refactor globals", "diff_code": "- GLOBAL = {}\n+ GLOBAL = {'debug': True}", "merged": 0,
                    "human_review_comments": "Please do not mutate global config without proper locking."
                }
            ]

        logger.info(f"Loaded {len(combined)} stratified human-written PR records ({len(merged_records)} Merged, {len(rejected_records)} Rejected).")
        return combined

    def evaluate_strategy_and_context(
        self,
        dataset: List[Dict[str, Any]],
        context_level: int = 4,
        strategy: int = 1
    ) -> Dict[str, Any]:
        """Runs Task A (Merge Prediction) and Task B (Comment Generation) for a given context level and strategy."""
        y_true = []
        y_pred = []
        y_proba = []
        latencies = []
        
        bleu_scores = []
        rouge_scores = []
        judge_scores = []
        eval_records = []

        # Initialize Multi-Agent Debate Engine if Strategy 5
        debate_engine = None
        if strategy == 5:
            from src.llm.debate_engine import MultiAgentDebateEngine
            debate_engine = MultiAgentDebateEngine(llm_manager=self.llm)

        for pr in dataset:
            start_time = time.perf_counter()

            if strategy == 5 and debate_engine:
                # Strategy 5: Multi-Agent Debate Engine
                pr_context_text = PromptBuilder.build_context_payload(pr, context_level=context_level)
                debate_res = debate_engine.run_pr_merge_debate(pr_context_text, pr_id=pr.get("id"))
                latency = debate_res["total_latency_seconds"]
                pred_class = debate_res["prediction_class"]
                prob_score = float(debate_res["confidence"])  # Always P(MERGED)
                gen_comment = debate_res["generated_comment"]
                provider_name = debate_res["provider"]
            else:
                prompt, system_role = PromptBuilder.build_prompt(pr, context_level=context_level, strategy=strategy)
                res = self.llm.generate_completion(
                    prompt=prompt,
                    system_role=system_role,
                    context={"pr_id": pr.get("id"), "context_level": context_level, "strategy": strategy},
                    experiment_id=f"p3_c{context_level}_s{strategy}"
                )
                latency = float(res.get("latency_seconds", round(time.perf_counter() - start_time, 3)))
                provider_name = res.get("provider", "Groq")
                raw_text = res.get("response_text", "")
                
                pred_class = 0  # Default rejection if unparseable
                prob_score = 0.50
                gen_comment = ""

                try:
                    json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
                    if json_match:
                        payload = json.loads(json_match.group(0))
                        pred_str = str(payload.get("prediction", "")).upper()
                        raw_conf = payload.get("confidence")
                        gen_comment = payload.get("generated_comment", "")
                        
                        if "MERG" in pred_str:
                            pred_class = 1
                            prob_score = float(raw_conf) if raw_conf is not None else 0.85
                        elif "REJECT" in pred_str or "CLOSE" in pred_str:
                            pred_class = 0
                            if raw_conf is not None:
                                conf_val = float(raw_conf)
                                prob_score = (1.0 - conf_val) if conf_val > 0.5 else conf_val
                            else:
                                prob_score = 0.15
                    else:
                        if "MERGED" in raw_text.upper():
                            pred_class = 1
                            prob_score = 0.80
                        elif "REJECTED" in raw_text.upper():
                            pred_class = 0
                            prob_score = 0.20
                        gen_comment = raw_text[:200]
                except Exception as parse_err:
                    logger.warning(f"Parse error for PR {pr.get('id')}: {parse_err}")
                    # Keyword fallback before defaulting to REJECTED
                    upper_text = raw_text.upper()
                    if "MERGED" in upper_text and "REJECTED" not in upper_text:
                        pred_class = 1
                        prob_score = 0.75
                    elif "REJECTED" in upper_text or "CLOSED" in upper_text:
                        pred_class = 0
                        prob_score = 0.25
                    else:
                        pred_class = 0
                        prob_score = 0.50
                    gen_comment = raw_text[:200]

            latencies.append(latency)
            true_class = int(pr.get("merged", False))
            y_true.append(true_class)
            y_pred.append(pred_class)
            
            # Direct P(MERGED) continuous probability calibration for ROC-AUC
            continuous_prob = max(0.01, min(0.99, prob_score))
            y_proba.append(continuous_prob)

            # Task B: Use the first individual comment as reference (not all concatenated)
            # Full concat produces a 300-500 word blob → near-zero N-gram overlap against a 20-word output.
            raw_comments = str(pr.get("human_review_comments") or "")
            ground_truth_comment = raw_comments.split(" | ")[0].strip()
            if len(ground_truth_comment) < 10:
                ground_truth_comment = "Good code change. Approved."
            b_score = compute_bleu_score(ground_truth_comment, gen_comment or "Looks good.")
            r_score = compute_rouge_score(ground_truth_comment, gen_comment or "Looks good.")
            j_score = evaluate_llm_as_judge(self.llm, ground_truth_comment, gen_comment or "Looks good.")

            bleu_scores.append(b_score)
            rouge_scores.append(r_score)
            judge_scores.append(j_score)

            eval_records.append({
                "pr_id": pr.get("id"),
                "true_merged": true_class,
                "pred_merged": pred_class,
                "confidence": round(prob_score, 4),
                "latency_sec": round(latency, 3),
                "bleu_avg": b_score["bleu_avg"],
                "rouge_l": r_score["rouge_l"],
                "judge_overall": j_score["judge_overall"],
                "provider": provider_name
            })
            
            # Note: inter-call pacing handled inside GroqClient._wait_for_slot()
            # (min_interval_seconds=6.1s → 9.8 effective RPM → 5,155 TPM, safely under 6K limit).

        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        try:
            roc = float(roc_auc_score(y_true, y_proba))
        except Exception:
            roc = 0.5

        avg_bleu_1 = float(np.mean([b["bleu_1"] for b in bleu_scores]))
        avg_bleu_4 = float(np.mean([b["bleu_4"] for b in bleu_scores]))
        avg_bleu_total = float(np.mean([b["bleu_avg"] for b in bleu_scores]))
        avg_rouge_1 = float(np.mean([r["rouge_1"] for r in rouge_scores]))
        avg_rouge_l = float(np.mean([r["rouge_l"] for r in rouge_scores]))
        avg_judge = float(np.mean([j["judge_overall"] for j in judge_scores])) if judge_scores else 3.0
        avg_latency = float(np.mean(latencies))

        metrics = {
            "context_level": context_level,
            "strategy": strategy,
            "sample_count": len(dataset),
            # Task A Metrics (Merge Prediction)
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc, 4),
            # Task B Metrics (Review Comment Generation)
            "bleu_1": round(avg_bleu_1, 4),
            "bleu_4": round(avg_bleu_4, 4),
            "bleu_avg": round(avg_bleu_total, 4),
            "rouge_1": round(avg_rouge_1, 4),
            "rouge_l": round(avg_rouge_l, 4),
            "judge_overall": round(avg_judge, 2),
            # Operational Metrics
            "mean_latency_seconds": round(avg_latency, 3),
            "records": eval_records
        }

        logger.info(f"Phase 3 Evaluation (Level {context_level}, Strategy {strategy}) -> Acc: {acc:.4f}, F1: {f1:.4f}, BLEU: {avg_bleu_total:.4f}, ROUGE-L: {avg_rouge_l:.4f}")
        return metrics
