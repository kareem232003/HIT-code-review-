"""
Master CLI Entrypoint for CodeReviewAI
Allows executing research pipeline phases individually or sequentially.
Usage:
    python main.py --phase 1
    python main.py --phase 2
    python main.py --phase 3
    python main.py --phase 4
    python main.py --all
"""

import argparse
import logging
import os
import sys

# Configure production logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/collection.log"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("CodeReviewAI")


def run_phase_1():
    logger.info("=== Executing Phase 1: GitHub Data Collection via GraphQL API ===")
    import json
    from src.github.collector import GitHubCollector
    from src.phase1_mining.data_analyzer import DataAnalyzer

    collector = GitHubCollector()
    candidates_file = "data/repository_candidates.json"
    if os.path.exists(candidates_file):
        with open(candidates_file, "r", encoding="utf-8") as f:
            candidates = json.load(f)
        logger.info(f"Loaded {len(candidates)} candidate repositories from {candidates_file}.")
    else:
        candidates = collector.discover_repositories(min_stars=2000, min_prs=300, limit=5)

    for repo in candidates:
        logger.info(f"Collecting PRs for {repo['full_name']}...")
        collector.collect_repository_prs(owner=repo['owner'], name=repo['name'], target_pr_count=300)
    
    logger.info("=== Running Phase 1 Exploratory Data Analysis & Plot Generation ===")
    analyzer = DataAnalyzer()
    df = analyzer.load_dataset()
    stats = analyzer.compute_summary_statistics(df)
    plots = analyzer.generate_eda_plots(df)
    logger.info(f"Phase 1 Complete. Summary stats: {stats}. Generated plots: {plots}")


def run_phase_2():
    logger.info("=== Executing Phase 2: Feature Extraction & ML Model Training ===")
    import sqlite3
    import pandas as pd
    from src.features.extraction import build_feature_dataframe, save_feature_dataset
    from src.phase2_ml.trainer import MLTrainer

    conn = sqlite3.connect("database/code_review.db")
    df_prs = pd.read_sql_query("SELECT * FROM pull_requests", conn)
    conn.close()

    if len(df_prs) == 0:
        logger.warning("No PR records found in database. Run Phase 1 first.")
        return

    pr_records = df_prs.to_dict(orient="records")
    df_features = build_feature_dataframe(pr_records)
    save_feature_dataset(df_features, "data/features/ml_dataset.parquet")
    logger.info(f"Generated {len(df_features)} feature records in data/features/ml_dataset.parquet.")

    trainer = MLTrainer()
    metrics = trainer.run_training_pipeline()
    logger.info(f"Phase 2 Complete. ML baseline evaluation metrics: {metrics}")


def run_phase_3():
    logger.info("=== Executing Phase 3: LLM Code Review (Human Code) ===")
    from src.llm.llm_manager import LLMManager
    llm = LLMManager()
    prompt = "Predict if a human-written PR with title 'Fix crash' and 5 additions will be merged."
    res = llm.generate_completion(prompt=prompt, experiment_id="phase3_human")
    logger.info(f"Phase 3 LLM Completion Provider: {res.get('provider')}")
    logger.info("Phase 3 Complete.")


def run_phase_4():
    logger.info("=== Executing Phase 4: Enhanced LLM Code Review (AI Code) ===")
    from src.llm.llm_manager import LLMManager
    llm = LLMManager()
    prompt = "Review AI-generated code change under full repository context."
    res = llm.generate_completion(prompt=prompt, experiment_id="phase4_ai")
    logger.info(f"Phase 4 LLM Completion Provider: {res.get('provider')}")
    logger.info("Phase 4 Complete.")


def main():
    parser = argparse.ArgumentParser(description="CodeReviewAI Analysis Platform CLI")
    parser.add_argument("--phase", type=str, choices=["1", "2", "3", "4", "all"], default="all",
                        help="Select phase to execute (1, 2, 3, 4, or all)")
    args = parser.parse_args()

    if args.phase in ("1", "all"):
        run_phase_1()
    if args.phase in ("2", "all"):
        run_phase_2()
    if args.phase in ("3", "all"):
        run_phase_3()
    if args.phase in ("4", "all"):
        run_phase_4()


if __name__ == "__main__":
    main()
