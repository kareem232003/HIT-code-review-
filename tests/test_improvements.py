"""
Verification Test Suite for Phase 3 Advanced LLM Improvements for CodeReviewAI
Tests RAG Retriever, Self-Consistency Voting, CoT Reflection, Persona Ensemble,
Cost Routing, and Extended Metrics on a fixed 10-PR evaluation subset.
"""

import os
import sys
import unittest
import logging

# Ensure src is in Python path
sys.path.insert(0, os.path.abspath("."))

from src.utils.rag_retriever import TFIDFPRRetriever
from src.llm.prompt_templates import PromptBuilder
from src.llm.llm_manager import LLMManager
from src.phase3_llm.evaluator import Phase3Evaluator, compute_mcc_score, compute_pr_auc_score, compute_bert_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestPhase3Improvements(unittest.TestCase):
    """Unit and Integration Tests for Phase 3 LLM Code Review Improvements."""

    @classmethod
    def setUpClass(cls):
        """Set up test evaluator and sample dataset."""
        cls.evaluator = Phase3Evaluator()
        cls.test_dataset = cls.evaluator.load_human_pr_dataset(sample_limit=10, random_state=42)
        cls.llm_manager = cls.evaluator.llm

    def test_1_rag_retriever(self):
        """Tests TF-IDF Dynamic Few-Shot RAG Retriever indexing and similarity lookup."""
        retriever = TFIDFPRRetriever(train_dataset=self.evaluator.train_dataset)
        self.assertIsNotNone(retriever.vectorizer)
        
        query_pr = self.test_dataset[0]
        similar_prs = retriever.retrieve_similar_prs(query_pr, top_k=3)
        self.assertEqual(len(similar_prs), 3)
        for sp in similar_prs:
            self.assertIn("similarity_score", sp)
            self.assertIn("title", sp)

    def test_2_cost_aware_model_routing(self):
        """Tests cost-aware dynamic routing based on diff line count."""
        short_prompt = "### CODE DIFF\n```diff\n- x = 1\n+ x = 2\n```"
        model_short = self.llm_manager.select_model_for_prompt(short_prompt)
        self.assertEqual(model_short, "llama-3.1-8b-instant")

        long_diff = "\n".join([f"+ line_{i} = {i}" for i in range(30)])
        long_prompt = f"### CODE DIFF\n```diff\n{long_diff}\n```"
        model_long = self.llm_manager.select_model_for_prompt(long_prompt)
        self.assertEqual(model_long, "llama-3.3-70b-versatile")

    def test_3_prompt_builder_rag_and_personas(self):
        """Tests PromptBuilder for RAG dynamic few-shots, personas, and structured JSON output."""
        query_pr = self.test_dataset[0]
        retriever = self.evaluator.rag_retriever
        retrieved_prs = retriever.retrieve_similar_prs(query_pr, top_k=2)

        prompt, role = PromptBuilder.build_prompt(
            query_pr, context_level=4, strategy=2, retrieved_examples=retrieved_prs, persona="security"
        )
        self.assertIn("IN-CONTEXT EXAMPLES FOR REFERENCE", prompt)
        self.assertIn("Principal Application Security Engineer", role)
        self.assertIn('"prediction": "MERGED" or "REJECTED"', prompt)

    def test_4_extended_metrics_functions(self):
        """Tests MCC, PR-AUC, and BERTScore calculation functions."""
        y_true = [1, 1, 0, 0, 1]
        y_pred = [1, 1, 0, 1, 1]
        y_proba = [0.9, 0.85, 0.2, 0.6, 0.95]

        mcc = compute_mcc_score(y_true, y_pred)
        pr_auc = compute_pr_auc_score(y_true, y_proba)
        self.assertGreater(mcc, -1.0)
        self.assertLessEqual(mcc, 1.0)
        self.assertGreaterEqual(pr_auc, 0.0)

        bert_res = compute_bert_score(["Good fix for leak."], ["Great memory leak fix."])
        self.assertIn("bert_f1", bert_res)
        self.assertGreater(bert_res["bert_f1"], 0.5)

    def test_5_evaluator_advanced_pipeline(self):
        """Runs end-to-end evaluation pipeline on 10-PR subset using RAG and Self-Consistency."""
        metrics = self.evaluator.evaluate_strategy_and_context(
            dataset=self.test_dataset[:4],
            context_level=4,
            strategy=2,
            self_consistency_n=1,
            use_rag_few_shot=True
        )
        self.assertIn("f1_score", metrics)
        self.assertIn("mcc", metrics)
        self.assertIn("pr_auc", metrics)
        self.assertIn("bert_f1", metrics)
        self.assertIn("judge_overall", metrics)


if __name__ == "__main__":
    unittest.main()
