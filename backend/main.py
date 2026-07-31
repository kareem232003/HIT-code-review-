"""
FastAPI Backend API for CodeReviewAI PR Analysis MVP
Exposes endpoints for analyzing GitHub Pull Requests, running ML merge prediction,
generating explainability drivers, executing LLM code reviews, and serving historical records.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware

from backend.pr_fetcher import PRFetcher, parse_repo_and_pr
from backend.db import init_db, save_analysis, get_recent_analyses
from src.features.extraction import build_feature_dataframe
from src.explainability.ml_explainer import MLExplainer
from src.llm.llm_manager import LLMManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="CodeReviewAI - PR Analysis API",
    description="AI-assisted GitHub Pull Request Analysis API providing Merge Prediction, Explainability, and LLM Code Review",
    version="1.0.0"
)

# Enable CORS for local dev and extension popup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# Global instances
pr_fetcher = PRFetcher()
llm_manager = LLMManager()

MODEL_PATH = "checkpoints/trained_rf_model.joblib"
FEATURES_PATH = "checkpoints/feature_names.json"

rf_model = None
feature_names = []

def load_ml_model():
    global rf_model, feature_names
    if os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_PATH):
        try:
            rf_model = joblib.load(MODEL_PATH)
            with open(FEATURES_PATH, "r", encoding="utf-8") as f:
                feature_names = json.load(f)
            logger.info(f"Successfully loaded trained ML model from {MODEL_PATH} ({len(feature_names)} features).")
            return
        except Exception as e:
            logger.warning(f"Error loading ML model from {MODEL_PATH}: {e}")

    # Train fallback baseline model if file does not exist yet
    logger.info("Training fast inline Random Forest baseline model...")
    dataset_path = "phase_2_deliverables/ml_dataset.parquet"
    if not os.path.exists(dataset_path):
        dataset_path = "phase_2_deliverables/ml_dataset.csv"

    if os.path.exists(dataset_path):
        df = pd.read_parquet(dataset_path) if dataset_path.endswith(".parquet") else pd.read_csv(dataset_path)
        base_cols = [
            "ast_node_count", "ast_depth", "cfg_node_count", "cfg_edge_count", "cfg_complexity",
            "additions", "deletions", "changed_files", "total_changes", "deletion_ratio",
            "title_char_len", "body_char_len", "commit_msg_char_len", "title_word_len",
            "body_word_len", "commit_msg_word_len", "has_fix", "has_test", "has_refactor",
            "repo_pr_ordinal_rank", "avg_change_per_file", "doc_to_code_ratio", "commit_to_body_ratio",
            "ast_density", "cfg_density", "fix_deletion_interaction",
            "log_additions", "log_deletions", "log_total_changes", "log_ast_node_count",
            "log_cfg_node_count", "log_cfg_edge_count", "log_body_char_len", "log_commit_msg_char_len"
        ]
        feature_names = [c for c in base_cols if c in df.columns]
        X = df[feature_names].fillna(0.0)
        y = df["merged"].astype(int)
        
        from sklearn.ensemble import RandomForestClassifier
        rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        rf_model.fit(X, y)
        os.makedirs("checkpoints", exist_ok=True)
        joblib.dump(rf_model, MODEL_PATH)
        with open(FEATURES_PATH, "w", encoding="utf-8") as f:
            json.dump(feature_names, f)
        logger.info("Inline Random Forest model trained and serialized.")
    else:
        logger.warning("No dataset found to train baseline ML model.")

@app.on_event("startup")
def startup_event():
    init_db()
    load_ml_model()

# --- Request / Response Models ---
class PRAnalysisRequest(BaseModel):
    repo_url: str = Field(..., example="facebook/react")
    pr_number: Optional[int] = Field(default=None, example=12345)

class PRAnalysisResponse(BaseModel):
    repo: str
    pr_number: int
    title: str
    author: str
    created_at: str
    merged_actual: Optional[bool] = None
    pr_summary: Dict[str, Any]
    model_decision: Dict[str, Any]
    explainability: Dict[str, Any]
    ai_review: Dict[str, Any]
    analyzed_at: str

# --- Helper Functions ---
def generate_human_friendly_explanation(explanation_data: Dict[str, Any], pr_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Converts raw feature attributions into user-friendly bullet points matching frontend design."""
    pos_factors = []
    neg_factors = []

    additions = pr_meta.get("additions", 0)
    deletions = pr_meta.get("deletions", 0)
    total_changes = additions + deletions
    title = pr_meta.get("title", "").lower()
    body = pr_meta.get("body", "").lower()

    # Small size
    if total_changes < 200:
        pos_factors.append("Small code change size (< 200 lines)")
    elif total_changes > 600:
        neg_factors.append(f"Large change size ({total_changes} lines)")

    # Tests indicator
    if "test" in title or "test" in body or "spec" in body:
        pos_factors.append("Includes unit test coverage / test updates")
    else:
        neg_factors.append("No explicit test keywords in title or description")

    # Clear description
    if len(body) > 100:
        pos_factors.append("Detailed PR description provided")
    else:
        neg_factors.append("Short or missing PR description")

    # Deletion ratio
    del_ratio = deletions / (total_changes + 1.0)
    if del_ratio > 0.6:
        neg_factors.append(f"High deletion ratio ({del_ratio*100:.1f}% code deleted)")
    elif "fix" in title or "bug" in title:
        pos_factors.append("Clear bug fix intent specified")

    top_pos = explanation_data.get("top_positive_features", [])
    top_neg = explanation_data.get("top_negative_features", [])

    return {
        "positive_factors": pos_factors or ["Reasonable complexity level", "Standard commit history"],
        "negative_factors": neg_factors or ["Code complexity increase"],
        "top_positive_features": top_pos,
        "top_negative_features": top_neg,
        "transparency_note": explanation_data.get("transparency_notes", "Explanation generated from feature importance attribution")
    }


def execute_llm_code_review(pr_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Generates structured LLM code review using Groq/OpenRouter with structured JSON schema."""
    title = pr_meta.get("title", "")
    body = pr_meta.get("body", "")
    diff = pr_meta.get("diff_code", "")[:4000]

    system_role = "You are an expert software reviewer. Analyze this pull request. Identify possible bugs, risks, and improvement suggestions."
    prompt = f"""
Analyze this GitHub Pull Request:

Title: {title}
Description: {body}

Diff Snippet:
```diff
{diff}
```

Provide your analysis in JSON format with exactly these keys:
{{
  "summary": "Short 2-sentence summary of what this PR does",
  "potential_issues": "Description of potential risks, edge cases, or bugs",
  "suggested_improvements": "Actionable suggestions to improve code quality or architecture",
  "severity": "Low" | "Medium" | "High"
}}
"""

    try:
        res = llm_manager.generate_completion(prompt=prompt, system_role=system_role, temperature=0.2)
        resp_text = res.get("response_text", "")

        # Try parsing JSON output
        import re
        json_match = re.search(r"\{.*\}", resp_text, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(0))
            return {
                "summary": parsed.get("summary", "PR review generated successfully."),
                "potential_issues": parsed.get("potential_issues", "No critical breaking changes detected."),
                "suggested_improvements": parsed.get("suggested_improvements", "Ensure all unit tests pass before merge."),
                "severity": parsed.get("severity", "Medium"),
                "provider": res.get("provider", "Groq")
            }
    except Exception as e:
        logger.warning(f"LLM review generation exception: {e}")

    # Rule-based structured fallback if API fails
    severity = "High" if pr_meta.get("additions", 0) > 500 or "fix" not in title.lower() else "Medium"
    return {
        "summary": f"PR '{title}' modifies {pr_meta.get('changed_files', 1)} files with +{pr_meta.get('additions', 0)} / -{pr_meta.get('deletions', 0)} lines.",
        "potential_issues": "Automated check: verify null checks and exception handling in modified functions.",
        "suggested_improvements": "Add explicit unit test coverage for edge case input parameters.",
        "severity": severity,
        "provider": "Rule-based Reviewer"
    }

# --- Routes ---
@app.get("/", response_class=HTMLResponse)
def index_page():
    static_file = "static/index.html"
    if os.path.exists(static_file):
        with open(static_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>CodeReviewAI API is running. Navigate to /api/health</h1>"

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": rf_model is not None,
        "feature_count": len(feature_names)
    }

@app.get("/api/history")
def list_history(limit: int = Query(default=20, ge=1, le=100)):
    return get_recent_analyses(limit=limit)

@app.post("/api/analyze-pr")
@app.post("/analyze-pr")
def analyze_pr(req: PRAnalysisRequest):
    owner, repo, pr_num = parse_repo_and_pr(req.repo_url, req.pr_number)
    full_repo = f"{owner}/{repo}"

    # 1. Fetch PR details
    pr_meta = pr_fetcher.fetch_pr_details(full_repo, pr_num)

    # 2. Extract features
    single_record = {
        "id": f"{full_repo}#{pr_num}",
        "repository_id": full_repo,
        "merged": pr_meta.get("merged", False),
        "title": pr_meta.get("title", ""),
        "body": pr_meta.get("body", ""),
        "diff_code": pr_meta.get("diff_code", ""),
        "additions": pr_meta.get("additions", 0),
        "deletions": pr_meta.get("deletions", 0),
        "changed_files": pr_meta.get("changed_files", 0),
        "created_at": pr_meta.get("created_at", ""),
        "commit_message": pr_meta.get("commit_message", "")
    }

    df_feats = build_feature_dataframe([single_record])
    feature_dict = df_feats.to_dict(orient="records")[0]

    # 3. ML Model Prediction & Explainability
    if rf_model is not None:
        explainer = MLExplainer(rf_model, feature_names)
        raw_explanation = explainer.explain_pr_prediction(feature_dict)
        pred_label = raw_explanation["prediction"]
        prob = raw_explanation["merge_probability"]
    else:
        # Fallback heuristic prediction if model not loaded
        pred_label = "MERGED" if pr_meta.get("additions", 0) < 300 else "NOT MERGED"
        prob = 0.82 if pred_label == "MERGED" else 0.45
        raw_explanation = {
            "prediction": pred_label,
            "merge_probability": prob,
            "top_positive_features": ["additions", "has_test"],
            "top_negative_features": ["cfg_complexity"],
            "transparency_notes": "Heuristic prediction fallback"
        }

    explanation_formatted = generate_human_friendly_explanation(raw_explanation, pr_meta)

    # 4. LLM Code Review
    ai_review = execute_llm_code_review(pr_meta)

    # 5. Build final output payload
    from datetime import datetime
    now_str = datetime.now().isoformat()

    response_data = {
        "repo": full_repo,
        "pr_number": pr_num,
        "title": pr_meta.get("title", ""),
        "author": pr_meta.get("author", "unknown"),
        "created_at": pr_meta.get("created_at", ""),
        "merged_actual": pr_meta.get("merged", None),
        "pr_summary": {
            "files": pr_meta.get("changed_files", 0),
            "additions": pr_meta.get("additions", 0),
            "deletions": pr_meta.get("deletions", 0),
            "total_changes": pr_meta.get("additions", 0) + pr_meta.get("deletions", 0)
        },
        "model_decision": {
            "prediction": "LIKELY MERGED" if pred_label == "MERGED" else "UNLIKELY MERGED",
            "raw_prediction": pred_label,
            "confidence": round(prob * 100, 1),
            "probability": prob
        },
        "explainability": explanation_formatted,
        "ai_review": ai_review,
        "analyzed_at": now_str
    }

    # 6. Save to SQLite database
    try:
        db_record = {
            "repo": full_repo,
            "pr_number": pr_num,
            "title": pr_meta.get("title", ""),
            "author": pr_meta.get("author", "unknown"),
            "prediction": response_data["model_decision"]["prediction"],
            "probability": prob,
            "explanation": explanation_formatted,
            "review": ai_review,
            "additions": pr_meta.get("additions", 0),
            "deletions": pr_meta.get("deletions", 0),
            "changed_files": pr_meta.get("changed_files", 0)
        }
        save_analysis(db_record)
    except Exception as e:
        logger.warning(f"Could not persist analysis record to SQLite: {e}")

    return response_data
