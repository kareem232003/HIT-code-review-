"""
ML Model Explainability & Feature Transparency Module for CodeReviewAI
Provides feature importance ranking, decision attribution, and SHAP-style explanation breakdowns.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class MLExplainer:
    """Explainer engine for Phase 2 Machine Learning models."""

    def __init__(self, model: RandomForestClassifier, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names

    def get_global_feature_importance(self) -> pd.DataFrame:
        """Returns feature importances ranked in descending order with transparency percentages."""
        if not hasattr(self.model, "feature_importances_"):
            raise ValueError("Model does not support feature importances calculation.")

        importances = self.model.feature_importances_
        df_imp = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances,
            "percentage": (importances / importances.sum()) * 100
        }).sort_values(by="importance", ascending=False).reset_index(drop=True)

        logger.info("Global ML feature importance calculation complete.")
        return df_imp

    def explain_pr_prediction(self, pr_features: Dict[str, float]) -> Dict[str, Any]:
        """Provides local transparency explanation for a single PR's merge prediction."""
        feature_vector = np.array([[pr_features.get(f, 0.0) for f in self.feature_names]])
        prediction_prob = self.model.predict_proba(feature_vector)[0]
        predicted_class = int(self.model.predict(feature_vector)[0])

        # Compute per-feature impact proxy
        importances = self.model.feature_importances_
        feature_contributions = {}
        for idx, feat in enumerate(self.feature_names):
            val = pr_features.get(feat, 0.0)
            impact = val * importances[idx]
            feature_contributions[feat] = round(impact, 4)

        top_contributor = max(feature_contributions, key=feature_contributions.get)

        explanation = {
            "prediction": "MERGED" if predicted_class == 1 else "NOT MERGED",
            "merge_probability": round(float(prediction_prob[1]), 4),
            "reject_probability": round(float(prediction_prob[0]), 4),
            "top_driving_feature": top_contributor,
            "feature_contributions": feature_contributions,
            "transparency_notes": (
                f"PR merge prediction driven primarily by '{top_contributor}'. "
                f"Model estimated {round(prediction_prob[1]*100, 2)}% probability of merge success."
            )
        }

        return explanation
