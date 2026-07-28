"""
Phase 2 ML Model Training and Evaluation Pipeline for CodeReviewAI
Trains Random Forest, SVM, and Logistic Regression models to predict PR Merge Status.
Computes evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC) and feature importance.
"""

import os
import json
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Tuple, List

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.explainability.ml_explainer import MLExplainer

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "ast_node_count",
    "cfg_node_count",
    "cfg_edge_count",
    "additions",
    "deletions",
    "changed_files",
    "title_char_len",
    "body_char_len",
    "commit_msg_char_len",
    "title_word_len",
    "body_word_len",
    "is_ai_generated",
    "is_ai_reviewed",
]


class MLTrainer:
    """Trainer and evaluator for Phase 2 Machine Learning models."""

    def __init__(
        self,
        parquet_path: str = "data/features/ml_dataset.parquet",
        output_dir: str = "data/visualisations",
        metrics_output: str = "data/processed/ml_metrics.json"
    ):
        self.parquet_path = parquet_path
        self.output_dir = output_dir
        self.metrics_output = metrics_output
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.metrics_output), exist_ok=True)

    def run_training_pipeline(self) -> Dict[str, Any]:
        if not os.path.exists(self.parquet_path):
            raise FileNotFoundError(f"Feature dataset not found at {self.parquet_path}. Run feature extraction first.")

        df = pd.read_parquet(self.parquet_path)
        logger.info(f"Loaded {len(df)} feature records for ML training.")

        X = df[FEATURE_COLUMNS].fillna(0)
        y = df["merged"].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        models = {
            "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
            "SVM": SVC(probability=True, random_state=42),
            "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42)
        }

        results = {}
        trained_models = {}

        for name, model in models.items():
            if name == "RandomForest":
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]
            else:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_proba = model.predict_proba(X_test_scaled)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc = roc_auc_score(y_test, y_proba)

            results[name] = {
                "accuracy": round(float(acc), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4),
                "roc_auc": round(float(roc), 4),
            }
            trained_models[name] = model
            logger.info(f"Model {name} -> Accuracy: {acc:.4f}, F1: {f1:.4f}, ROC-AUC: {roc:.4f}")

        # Feature Importance Analysis using Random Forest
        rf_model = trained_models["RandomForest"]
        explainer = MLExplainer(rf_model, FEATURE_COLUMNS)
        imp_df = explainer.get_global_feature_importance()

        # Save feature importance chart
        plt.figure(figsize=(9, 5))
        sns.barplot(x="importance", y="feature", hue="feature", data=imp_df, palette="crest", legend=False)
        plt.title("Random Forest Feature Importance for PR Merge Prediction", fontsize=14, fontweight="bold")
        plt.xlabel("Gini Importance")
        plt.ylabel("Feature Name")
        plt.tight_layout()
        imp_plot_path = os.path.join(self.output_dir, "feature_importance.png")
        plt.savefig(imp_plot_path, dpi=300)
        plt.close()

        # Save ML model comparison chart
        df_res = pd.DataFrame(results).T.reset_index().rename(columns={"index": "model"})
        df_melt = pd.melt(df_res, id_vars=["model"], var_name="metric", value_name="score")
        plt.figure(figsize=(9, 5))
        sns.barplot(x="model", y="score", hue="metric", data=df_melt, palette="viridis")
        plt.title("ML Baseline Model Performance Metrics Comparison", fontsize=14, fontweight="bold")
        plt.ylim(0, 1.0)
        plt.ylabel("Score")
        plt.tight_layout()
        comp_plot_path = os.path.join(self.output_dir, "ml_model_comparison.png")
        plt.savefig(comp_plot_path, dpi=300)
        plt.close()

        # Save results JSON
        with open(self.metrics_output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Phase 2 ML evaluation complete. Saved metrics to {self.metrics_output}")
        return results
