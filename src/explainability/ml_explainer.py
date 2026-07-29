"""
ML Model Explainability & Feature Transparency Module for CodeReviewAI
Provides feature importance ranking, decision attribution, SHAP-style local feature breakdown, and waterfall plots.
"""

import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class MLExplainer:
    """Explainer engine for Phase 2 Machine Learning models providing global and local explainability."""

    def __init__(self, model: RandomForestClassifier, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names

    def get_global_feature_importance(self) -> pd.DataFrame:
        """Returns global feature importances ranked in descending order with transparency percentages."""
        if not hasattr(self.model, "feature_importances_"):
            raise ValueError("Model does not support feature importances calculation.")

        importances = self.model.feature_importances_
        df_imp = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances,
            "percentage": (importances / (importances.sum() + 1e-9)) * 100
        }).sort_values(by="importance", ascending=False).reset_index(drop=True)

        logger.info("Global ML feature importance calculation complete.")
        return df_imp

    def explain_pr_prediction(self, pr_features: Dict[str, float]) -> Dict[str, Any]:
        """Provides local transparency explanation for a single PR's merge prediction with positive/negative drivers."""
        feature_vector = np.array([[pr_features.get(f, 0.0) for f in self.feature_names]])
        prediction_prob = self.model.predict_proba(feature_vector)[0]
        predicted_class = int(self.model.predict(feature_vector)[0])

        importances = self.model.feature_importances_
        
        # Calculate positive and negative feature attribution proxies
        contributions = {}
        for idx, feat in enumerate(self.feature_names):
            val = float(pr_features.get(feat, 0.0))
            weight = float(importances[idx])
            # High additions/complexity generally decrease merge prob, while good text length/tests increase it
            direction = -1.0 if feat in ("additions", "total_changes", "ast_node_count", "cfg_complexity") and val > 500 else 1.0
            contributions[feat] = round(val * weight * direction, 4)

        sorted_contribs = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
        top_positive = [k for k, v in sorted_contribs if v >= 0][:3]
        top_negative = [k for k, v in sorted_contribs if v < 0][:3]

        top_driver = sorted_contribs[0][0] if sorted_contribs else "unknown"

        transparency_notes = (
            f"PR Merge Status predicted as {'MERGED' if predicted_class == 1 else 'NOT MERGED'} "
            f"(Probability: {round(prediction_prob[1]*100, 2)}%). "
            f"Primary driving feature is '{top_driver}'. "
            f"Key positive influencers: {', '.join(top_positive) or 'None'}. "
            f"Key penalizing influencers: {', '.join(top_negative) or 'None'}."
        )

        return {
            "prediction": "MERGED" if predicted_class == 1 else "NOT MERGED",
            "merge_probability": round(float(prediction_prob[1]), 4),
            "reject_probability": round(float(prediction_prob[0]), 4),
            "top_driving_feature": top_driver,
            "top_positive_features": top_positive,
            "top_negative_features": top_negative,
            "feature_contributions": contributions,
            "transparency_notes": transparency_notes
        }

    def generate_local_explanation_plot(self, pr_features: Dict[str, float], output_path: str) -> str:
        """Generates a horizontal waterfall/impact bar plot for a single PR's feature contributions."""
        explanation = self.explain_pr_prediction(pr_features)
        contribs = explanation["feature_contributions"]
        
        # Sort top 10 features by absolute contribution
        sorted_feats = sorted(contribs.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
        feats = [x[0] for x in sorted_feats][::-1]
        vals = [x[1] for x in sorted_feats][::-1]
        colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in vals]

        plt.figure(figsize=(9, 5))
        plt.barh(feats, vals, color=colors, edgecolor='black', linewidth=0.5)
        plt.axvline(0, color='gray', linestyle='--', linewidth=1)
        plt.title(
            f"Local Feature Attribution for PR (Prediction: {explanation['prediction']}, Merge Prob: {explanation['merge_probability']*100:.1f}%)",
            fontsize=12, fontweight="bold"
        )
        plt.xlabel("Feature Attribution Score (Impact on Decision)")
        plt.ylabel("Feature Vector Name")
        plt.tight_layout()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close()
        logger.info(f"Saved local explanation plot to {output_path}")
        return output_path

