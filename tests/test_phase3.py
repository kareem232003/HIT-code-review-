"""
Unit Tests for Phase 3 LLM Code Review Modules
"""

import os
import pytest
from src.llm.prompt_templates import PromptBuilder
from src.phase3_llm.evaluator import Phase3Evaluator, compute_bleu_score, compute_rouge_score
from src.phase3_llm.runner import Phase3Runner


def test_prompt_builder():
    pr = {
        "id": "pr_test",
        "title": "Fix crash bug",
        "body": "Resolves memory leak",
        "commit_message": "Fix leak",
        "diff_code": "def fix(): pass",
        "changed_files": 2,
        "ast_node_count": 15,
        "cfg_complexity": 3
    }
    
    for lvl in range(1, 5):
        for strat in range(1, 5):
            prompt, role = PromptBuilder.build_prompt(pr, context_level=lvl, strategy=strat)
            assert len(prompt) > 0
            assert len(role) > 0
            if lvl == 1:
                assert "CODE DIFF" in prompt
            elif lvl == 4:
                assert "PULL REQUEST METADATA" in prompt


def test_bleu_and_rouge_computation():
    ref = "The code fix looks good and resolves memory leakage."
    cand = "Great fix! The code looks clean and resolves memory issues."
    
    bleu = compute_bleu_score(ref, cand)
    assert "bleu_avg" in bleu
    assert bleu["bleu_1"] >= 0.0

    rouge = compute_rouge_score(ref, cand)
    assert "rouge_1" in rouge
    assert "rouge_l" in rouge
    assert rouge["rouge_1"] >= 0.0


def test_phase3_evaluator():
    evaluator = Phase3Evaluator()
    dataset = evaluator.load_human_pr_dataset(sample_limit=2)
    assert len(dataset) > 0

    res = evaluator.evaluate_strategy_and_context(dataset, context_level=4, strategy=1)
    assert "accuracy" in res
    assert "bleu_avg" in res
    assert "rouge_l" in res
    assert res["sample_count"] == len(dataset)


def test_phase3_runner(tmp_path):
    out_dir = str(tmp_path / "vis")
    metrics_path = str(tmp_path / "llm_metrics.json")
    deliv_dir = str(tmp_path / "phase_3_deliverables")

    runner = Phase3Runner(
        output_dir=out_dir,
        metrics_output=metrics_path,
        deliverables_dir=deliv_dir
    )

    results = runner.run_phase3_pipeline(sample_limit=2)
    assert len(results) > 0
    assert os.path.exists(os.path.join(deliv_dir, "PHASE_3_REPORT.md"))
    assert os.path.exists(os.path.join(deliv_dir, "PHASE_3_REPORT.pdf"))
    assert os.path.exists(os.path.join(deliv_dir, "llm_metrics_phase3.json"))
