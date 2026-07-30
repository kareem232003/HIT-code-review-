"""
Unit Tests for Phase 2 Feature Extraction, ML Model Training, and Explainability Modules
"""

import os
import shutil
import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.features.extraction import compute_ast_features, compute_cfg_features, build_feature_dataframe
from src.explainability.ml_explainer import MLExplainer
from src.phase2_ml.trainer import MLTrainer


def test_compute_ast_features():
    snippet = "def add(a, b):\n    return a + b\n"
    res = compute_ast_features(snippet)
    assert "ast_node_count" in res
    assert "ast_depth" in res
    assert res["ast_node_count"] > 0
    assert res["ast_depth"] > 0

    empty_res = compute_ast_features("")
    assert empty_res["ast_node_count"] == 0
    assert empty_res["ast_depth"] == 0


def test_compute_cfg_features():
    snippet = "if x > 0:\n    y = 1\nelse:\n    y = 0\n"
    res = compute_cfg_features(snippet)
    assert "cfg_node_count" in res
    assert "cfg_edge_count" in res
    assert "cfg_complexity" in res
    assert res["cfg_node_count"] > 0

    empty_res = compute_cfg_features("")
    assert empty_res["cfg_node_count"] == 0
    assert empty_res["cfg_complexity"] == 0


def test_build_feature_dataframe():
    sample_prs = [
        {
            "id": "pr_1",
            "repository_id": "repo_1",
            "merged": True,
            "title": "Fix crash bug",
            "body": "Resolves issue with null pointer.",
            "commit_message": "Fix crash",
            "diff_code": "def fix(): pass",
            "additions": 10,
            "deletions": 2,
            "changed_files": 1,
            "is_ai_generated": False,
            "is_ai_reviewed": False,
        },
        {
            "id": "pr_2",
            "repository_id": "repo_1",
            "merged": False,
            "title": "Update README",
            "body": "Documentation update",
            "commit_message": "Docs",
            "diff_code": "",
            "additions": 5,
            "deletions": 0,
            "changed_files": 1,
            "is_ai_generated": True,
            "is_ai_reviewed": False,
        }
    ]
    df = build_feature_dataframe(sample_prs)
    assert len(df) == 2
    assert "ast_node_count" in df.columns
    assert "has_fix" in df.columns
    assert df.iloc[0]["has_fix"] == 1
    assert df.iloc[1]["is_ai_generated"] == 1


def test_ml_explainer_global_and_local(tmp_path):
    X = np.random.rand(20, 5)
    y = np.random.randint(0, 2, size=20)
    feature_names = [f"feat_{i}" for i in range(5)]
    
    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(X, y)

    explainer = MLExplainer(rf, feature_names)
    imp_df = explainer.get_global_feature_importance()
    assert len(imp_df) == 5
    assert "percentage" in imp_df.columns

    sample_pr = {f"feat_{i}": float(X[0, i]) for i in range(5)}
    explanation = explainer.explain_pr_prediction(sample_pr)
    assert "prediction" in explanation
    assert "merge_probability" in explanation
    assert "transparency_notes" in explanation

    plot_path = str(tmp_path / "local_exp.png")
    explainer.generate_local_explanation_plot(sample_pr, plot_path)
    assert os.path.exists(plot_path)


def test_ml_trainer_pipeline(tmp_path):
    # Create dummy parquet dataset
    df_data = pd.DataFrame({
        "ast_node_count": np.random.randint(5, 100, 30),
        "ast_depth": np.random.randint(1, 10, 30),
        "cfg_node_count": np.random.randint(2, 50, 30),
        "cfg_edge_count": np.random.randint(2, 50, 30),
        "cfg_complexity": np.random.randint(1, 10, 30),
        "additions": np.random.randint(10, 500, 30),
        "deletions": np.random.randint(0, 100, 30),
        "changed_files": np.random.randint(1, 10, 30),
        "total_changes": np.random.randint(10, 600, 30),
        "deletion_ratio": np.random.rand(30),
        "title_char_len": np.random.randint(10, 50, 30),
        "body_char_len": np.random.randint(20, 200, 30),
        "commit_msg_char_len": np.random.randint(10, 100, 30),
        "title_word_len": np.random.randint(2, 10, 30),
        "body_word_len": np.random.randint(5, 40, 30),
        "commit_msg_word_len": np.random.randint(2, 20, 30),
        "has_fix": np.random.randint(0, 2, 30),
        "has_test": np.random.randint(0, 2, 30),
        "has_refactor": np.random.randint(0, 2, 30),
        "is_ai_generated": [0] * 25 + [1] * 5,
        "is_ai_reviewed": [0] * 30,
        "merged": [1, 0] * 15
    })
    
    parquet_path = str(tmp_path / "test_dataset.parquet")
    output_dir = str(tmp_path / "vis")
    metrics_path = str(tmp_path / "metrics.json")
    deliv_dir = str(tmp_path / "deliverables")

    df_data.to_parquet(parquet_path, index=False)

    trainer = MLTrainer(
        parquet_path=parquet_path,
        output_dir=output_dir,
        metrics_output=metrics_path,
        deliverables_dir=deliv_dir
    )

    results = trainer.run_training_pipeline(filter_human_only=True)
    assert "RandomForest" in results
    assert "SVM" in results
    assert "LogisticRegression" in results
    assert "XGBoost" in results
    assert "LightGBM" in results
    assert os.path.exists(os.path.join(deliv_dir, "PHASE_2_REPORT.md"))
    assert os.path.exists(os.path.join(deliv_dir, "ml_dataset.parquet"))
    assert os.path.exists(os.path.join(deliv_dir, "ml_dataset.csv"))
    assert os.path.exists(os.path.join(deliv_dir, "ml_metrics.json"))
