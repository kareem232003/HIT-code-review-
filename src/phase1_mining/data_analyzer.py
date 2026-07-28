"""
Phase 1 Exploratory Data Analysis & Advanced Visualization Module for CodeReviewAI
Performs statistical analysis on collected PR datasets and generates publication-quality visualization figures.
"""

import os
import sqlite3
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# Set visualization aesthetics
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.sans-serif": "Arial", "figure.dpi": 300})


class DataAnalyzer:
    """Exploratory Data Analysis and Advanced Plot Generator for Phase 1."""

    def __init__(self, db_path: str = "database/code_review.db", output_dir: str = "data/visualisations"):
        self.db_path = db_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def load_dataset(self) -> pd.DataFrame:
        """Loads pull requests, repositories, reviews, and labels into a unified DataFrame."""
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Database not found at {self.db_path}. Run Phase 1 data collection first.")

        conn = sqlite3.connect(self.db_path)
        df_prs = pd.read_sql_query("""
            SELECT 
                pr.id, pr.repository_id, repo.name as repo_name, repo.language, pr.number, pr.title, pr.author, 
                pr.created_at, pr.closed_at, pr.merged, pr.additions, pr.deletions, 
                pr.changed_files, pr.is_ai_generated, pr.is_ai_reviewed,
                COUNT(DISTINCT r.id) as review_count,
                COUNT(DISTINCT rc.id) as comment_count
            FROM pull_requests pr
            LEFT JOIN repositories repo ON pr.repository_id = repo.id
            LEFT JOIN reviews r ON pr.id = r.pr_id
            LEFT JOIN review_comments rc ON r.id = rc.review_id
            GROUP BY pr.id
        """, conn)
        conn.close()

        # Compute resolution latency in hours
        created_dt = pd.to_datetime(df_prs["created_at"], errors="coerce")
        closed_dt = pd.to_datetime(df_prs["closed_at"], errors="coerce")
        df_prs["resolution_hours"] = (closed_dt - created_dt).dt.total_seconds() / 3600.0
        df_prs["resolution_hours"] = df_prs["resolution_hours"].fillna(0).clip(lower=0)

        logger.info(f"Loaded {len(df_prs)} pull request records for EDA.")
        return df_prs

    def compute_summary_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates quantitative statistics for Phase 1 analysis."""
        total_prs = len(df)
        merged_prs = int(df["merged"].sum()) if "merged" in df else 0
        unmerged_prs = total_prs - merged_prs
        merge_rate = (merged_prs / total_prs * 100) if total_prs > 0 else 0.0

        ai_generated_prs = int(df["is_ai_generated"].sum()) if "is_ai_generated" in df else 0
        ai_reviewed_prs = int(df["is_ai_reviewed"].sum()) if "is_ai_reviewed" in df else 0

        avg_resolution_merged = float(df[df["merged"] == 1]["resolution_hours"].median()) if merged_prs > 0 else 0.0
        avg_resolution_unmerged = float(df[df["merged"] == 0]["resolution_hours"].median()) if unmerged_prs > 0 else 0.0

        stats = {
            "total_pull_requests": total_prs,
            "merged_prs": merged_prs,
            "unmerged_prs": unmerged_prs,
            "merge_rate_percent": round(merge_rate, 2),
            "avg_additions": round(float(df["additions"].mean()), 2) if total_prs > 0 else 0.0,
            "avg_deletions": round(float(df["deletions"].mean()), 2) if total_prs > 0 else 0.0,
            "avg_changed_files": round(float(df["changed_files"].mean()), 2) if total_prs > 0 else 0.0,
            "avg_comments": round(float(df["comment_count"].mean()), 2) if total_prs > 0 else 0.0,
            "median_resolution_hours_merged": round(avg_resolution_merged, 2),
            "median_resolution_hours_unmerged": round(avg_resolution_unmerged, 2),
            "ai_generated_prs_count": ai_generated_prs,
            "ai_reviewed_prs_count": ai_reviewed_prs,
        }

        logger.info(f"Phase 1 Summary Stats: {stats}")
        return stats

    def generate_eda_plots(self, df: pd.DataFrame) -> List[str]:
        """Generates and saves 9 publication-quality statistical visualization charts."""
        saved_plots = []

        # 1. Merge Status Distribution Plot
        plt.figure(figsize=(7, 5))
        ax = sns.countplot(x="merged", hue="merged", data=df, palette="viridis", legend=False)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Not Merged", "Merged"])
        plt.title("Pull Request Merge Status Distribution", fontsize=14, fontweight="bold")
        plt.xlabel("Merge Status")
        plt.ylabel("Number of PRs")
        plt.tight_layout()
        path1 = os.path.join(self.output_dir, "merge_status_distribution.png")
        plt.savefig(path1)
        plt.close()
        saved_plots.append(path1)

        # 2. Review Comments Distribution Histogram
        plt.figure(figsize=(8, 5))
        sns.histplot(df["comment_count"], bins=20, kde=True, color="teal")
        plt.title("Distribution of Review Comments per PR", fontsize=14, fontweight="bold")
        plt.xlabel("Number of Review Comments")
        plt.ylabel("Frequency")
        plt.tight_layout()
        path2 = os.path.join(self.output_dir, "review_comment_distribution.png")
        plt.savefig(path2)
        plt.close()
        saved_plots.append(path2)

        # 3. PR Size (Additions + Deletions) vs Merge Status Boxplot
        df["total_changes"] = df["additions"] + df["deletions"]
        plt.figure(figsize=(8, 5))
        sns.boxplot(x="merged", y="total_changes", hue="merged", data=df, palette="Blues", showfliers=False, legend=False)
        plt.title("PR Size vs Merge Probability (Outliers Omitted)", fontsize=14, fontweight="bold")
        plt.xlabel("Merged Status (0 = Rejected, 1 = Merged)")
        plt.ylabel("Total Line Changes (Additions + Deletions)")
        plt.tight_layout()
        path3 = os.path.join(self.output_dir, "pr_size_vs_merge_status.png")
        plt.savefig(path3)
        plt.close()
        saved_plots.append(path3)

        # 4. AI-Generated vs Human-Generated PR Comparison
        plt.figure(figsize=(7, 5))
        ax = sns.countplot(x="is_ai_generated", hue="merged", data=df, palette="magma")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Human-Written", "AI-Generated"])
        plt.title("AI-Generated vs Human-Written PR Merge Outcome", fontsize=14, fontweight="bold")
        plt.xlabel("Code Author Type")
        plt.ylabel("Count")
        plt.legend(title="Merged", labels=["No", "Yes"])
        plt.tight_layout()
        path4 = os.path.join(self.output_dir, "ai_vs_human_comparison.png")
        plt.savefig(path4)
        plt.close()
        saved_plots.append(path4)

        # 5. Reviewer Count Distribution
        plt.figure(figsize=(8, 5))
        sns.histplot(df["review_count"], bins=15, kde=False, color="coral")
        plt.title("Distribution of Reviewers per Pull Request", fontsize=14, fontweight="bold")
        plt.xlabel("Number of Reviewers")
        plt.ylabel("PR Count")
        plt.tight_layout()
        path5 = os.path.join(self.output_dir, "reviewer_workload.png")
        plt.savefig(path5)
        plt.close()
        saved_plots.append(path5)

        # 6. Resolution Latency Boxplot (Hours to Resolution)
        plt.figure(figsize=(8, 5))
        sns.boxplot(x="merged", y="resolution_hours", hue="merged", data=df[df["resolution_hours"] < 168], palette="PuBu", showfliers=False, legend=False)
        plt.title("PR Resolution Time in Hours (Merged vs Rejected)", fontsize=14, fontweight="bold")
        plt.xlabel("Merged Status (0 = Rejected, 1 = Merged)")
        plt.ylabel("Resolution Time (Hours)")
        plt.tight_layout()
        path6 = os.path.join(self.output_dir, "resolution_time_analysis.png")
        plt.savefig(path6)
        plt.close()
        saved_plots.append(path6)

        # 7. Cross-Language PR Merge Rate Comparison
        if "language" in df and df["language"].nunique() > 1:
            plt.figure(figsize=(9, 5))
            lang_df = df.groupby("language")["merged"].mean().reset_index()
            lang_df["merge_rate_pct"] = lang_df["merged"] * 100
            ax = sns.barplot(x="language", y="merge_rate_pct", hue="language", data=lang_df, palette="rocket", legend=False)
            plt.title("PR Merge Rate (%) Across Programming Languages", fontsize=14, fontweight="bold")
            plt.xlabel("Programming Language")
            plt.ylabel("Merge Rate (%)")
            plt.tight_layout()
            path7 = os.path.join(self.output_dir, "language_cross_comparison.png")
            plt.savefig(path7)
            plt.close()
            saved_plots.append(path7)

        # 8. Inter-Feature Correlation Heatmap
        plt.figure(figsize=(9, 7))
        num_cols = ["merged", "additions", "deletions", "changed_files", "comment_count", "review_count", "resolution_hours", "is_ai_generated"]
        corr = df[num_cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True)
        plt.title("Inter-Feature Correlation Heatmap Matrix", fontsize=14, fontweight="bold")
        plt.tight_layout()
        path8 = os.path.join(self.output_dir, "correlation_heatmap.png")
        plt.savefig(path8)
        plt.close()
        saved_plots.append(path8)

        # 9. AI vs Human Resolution Latency Comparison
        plt.figure(figsize=(8, 5))
        sns.boxplot(x="is_ai_generated", y="resolution_hours", hue="is_ai_generated", data=df[df["resolution_hours"] < 168], palette="YlGnBu", showfliers=False, legend=False)
        plt.title("Resolution Latency: AI-Generated vs Human PRs", fontsize=14, fontweight="bold")
        plt.xlabel("Author Type (0 = Human, 1 = AI-Generated)")
        plt.ylabel("Resolution Time (Hours)")
        plt.tight_layout()
        path9 = os.path.join(self.output_dir, "ai_resolution_latency.png")
        plt.savefig(path9)
        plt.close()
        saved_plots.append(path9)

        logger.info(f"Generated {len(saved_plots)} visualization plots in {self.output_dir}")
        return saved_plots
