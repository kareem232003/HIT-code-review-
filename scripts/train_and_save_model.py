"""
Train and Save Random Forest Model for CodeReviewAI PR Analysis MVP
Trains a Random Forest classifier on phase_2_deliverables/ml_dataset.parquet and saves
the serialized model and feature schema to checkpoints/
"""

import os
import json
import logging
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Feature columns matching Phase 2 definition
FEATURE_COLUMNS = [
    "ast_node_count",
    "ast_depth",
    "cfg_node_count",
    "cfg_edge_count",
    "cfg_complexity",
    "additions",
    "deletions",
    "changed_files",
    "total_changes",
    "deletion_ratio",
    "title_char_len",
    "body_char_len",
    "commit_msg_char_len",
    "title_word_len",
    "body_word_len",
    "commit_msg_word_len",
    "has_fix",
    "has_test",
    "has_refactor",
    "repo_pr_ordinal_rank",
    "avg_change_per_file",
    "doc_to_code_ratio",
    "commit_to_body_ratio",
    "ast_density",
    "cfg_density",
    "fix_deletion_interaction",
    "log_additions",
    "log_deletions",
    "log_total_changes",
    "log_ast_node_count",
    "log_cfg_node_count",
    "log_cfg_edge_count",
    "log_body_char_len",
    "log_commit_msg_char_len",
]

def main():
    dataset_path = "phase_2_deliverables/ml_dataset.parquet"
    if not os.path.exists(dataset_path):
        dataset_path = "phase_2_deliverables/ml_dataset.csv"

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"ML dataset not found at {dataset_path}")

    logger.info(f"Loading dataset from {dataset_path}...")
    if dataset_path.endswith(".parquet"):
        df = pd.read_parquet(dataset_path)
    else:
        df = pd.read_csv(dataset_path)

    # Filter features existing in dataframe
    available_features = [col for col in FEATURE_COLUMNS if col in df.columns]
    logger.info(f"Using {len(available_features)} feature columns.")

    if "merged" not in df.columns:
        raise KeyError("Target column 'merged' missing from dataset.")

    X = df[available_features].fillna(0.0)
    y = df["merged"].astype(int)

    logger.info(f"Dataset shape: {X.shape}, Class distribution: Merged={sum(y==1)}, Not Merged={sum(y==0)}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    logger.info("Training Random Forest Classifier...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    logger.info(f"Evaluation on Held-out Set: Accuracy={acc:.4f}, F1={f1:.4f}, ROC-AUC={auc:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    model_path = "checkpoints/trained_rf_model.joblib"
    features_path = "checkpoints/feature_names.json"

    joblib.dump(model, model_path)
    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(available_features, f, indent=2)

    logger.info(f"Model saved to {model_path}")
    logger.info(f"Feature list saved to {features_path}")

if __name__ == "__main__":
    main()
