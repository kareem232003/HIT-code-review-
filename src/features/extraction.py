"""
Feature Extraction Layer for CodeReviewAI
Extracts structural AST node counts/depth, CFG graph complexity, modification features, and textual features.
Saves feature matrices to data/features/ml_dataset.parquet and exports to CSV.
"""

import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from src.preprocessing.cleaning import clean_text

logger = logging.getLogger(__name__)


def extract_code_from_diff(diff_code: str) -> str:
    """Extracts added and modified code lines from raw unified diff text."""
    if not diff_code or not diff_code.strip():
        return ""
    code_lines = []
    for line in diff_code.splitlines():
        # Ignore diff header metadata lines
        if line.startswith("---") or line.startswith("+++") or line.startswith("@@") or line.startswith("diff --git"):
            continue
        # Extract added lines (remove leading +)
        if line.startswith("+"):
            code_lines.append(line[1:])
        elif not line.startswith("-"):
            # Context line
            code_lines.append(line)
    return "\n".join(code_lines)


def compute_ast_features(diff_code: str) -> Dict[str, int]:
    """Counts AST nodes and computes tree depth for code snippets extracted from diffs."""
    clean_code = extract_code_from_diff(diff_code)
    if not clean_code or not clean_code.strip():
        return {"ast_node_count": 0, "ast_depth": 0}
    try:
        import ast
        tree = ast.parse(clean_code)
        nodes = list(ast.walk(tree))
        
        def get_depth(node) -> int:
            children = list(ast.iter_child_nodes(node))
            if not children:
                return 1
            return 1 + max(get_depth(c) for c in children)

        depth = get_depth(tree)
        return {"ast_node_count": len(nodes), "ast_depth": depth}
    except Exception:
        # Fallback structural estimation based on code tokens and indentation block depth
        lines = [l for l in clean_code.splitlines() if l.strip()]
        words = clean_code.split()
        max_indent = 1
        for l in lines:
            indent = (len(l) - len(l.lstrip())) // 4 + 1
            if indent > max_indent:
                max_indent = indent
        return {"ast_node_count": max(len(words), len(lines)), "ast_depth": max_indent}


def compute_cfg_features(diff_code: str) -> Dict[str, int]:
    """Constructs a Control Flow Graph (CFG) using networkx and computes nodes, edges, and cyclomatic complexity."""
    clean_code = extract_code_from_diff(diff_code)
    if not clean_code or not clean_code.strip():
        return {"cfg_node_count": 0, "cfg_edge_count": 0, "cfg_complexity": 0}
    try:
        import networkx as nx
        lines = [line.strip() for line in clean_code.splitlines() if line.strip()]
        G = nx.DiGraph()
        for i in range(len(lines)):
            G.add_node(i, label=lines[i][:20])
            if i > 0:
                G.add_edge(i - 1, i)
            if any(lines[i].startswith(kw) or f" {kw} " in lines[i] for kw in ("if", "elif", "else", "for", "while", "except", "def", "class", "switch", "case", "return", "catch")):
                if i + 2 < len(lines):
                    G.add_edge(i, i + 2)
        n = G.number_of_nodes()
        e = G.number_of_edges()
        complexity = max(0, e - n + 2) if n > 0 else 0
        return {"cfg_node_count": n, "cfg_edge_count": e, "cfg_complexity": complexity}
    except Exception:
        return {"cfg_node_count": 0, "cfg_edge_count": 0, "cfg_complexity": 0}


def build_feature_dataframe(pr_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Builds a standardized feature matrix from collected PR records."""
    df_temp = pd.DataFrame(pr_records)
    
    # Calculate repo-level ordinal timeline rank
    if "repository_id" in df_temp.columns and "id" in df_temp.columns:
        if "created_at" in df_temp.columns:
            df_temp = df_temp.sort_values(by=["repository_id", "created_at", "id"]).reset_index(drop=True)
        else:
            df_temp = df_temp.sort_values(by=["repository_id", "id"]).reset_index(drop=True)
        
        df_temp["repo_pr_ordinal_rank"] = df_temp.groupby("repository_id").cumcount() + 1
        repo_counts = df_temp.groupby("repository_id")["repo_pr_ordinal_rank"].transform("max")
        df_temp["repo_pr_ordinal_rank"] = (df_temp["repo_pr_ordinal_rank"] / (repo_counts + 1e-9)).round(4)
    else:
        df_temp["repo_pr_ordinal_rank"] = 0.5

    pr_records_sorted = df_temp.to_dict(orient="records")
    rows = []
    for pr in pr_records_sorted:
        title_raw = pr.get("title") or ""
        body_raw = pr.get("body") or ""
        commit_msg_raw = pr.get("commit_message") or ""
        diff_code = pr.get("diff_code") or ""

        title_clean = clean_text(title_raw)
        body_clean = clean_text(body_raw)
        commit_msg = clean_text(commit_msg_raw)

        ast_stats = compute_ast_features(diff_code)
        cfg_stats = compute_cfg_features(diff_code)

        additions = int(pr.get("additions") or 0)
        deletions = int(pr.get("deletions") or 0)
        changed_files = int(pr.get("changed_files") or 0)
        total_changes = additions + deletions
        deletion_ratio = round(deletions / (total_changes + 1.0), 4)

        title_char_len = len(title_clean)
        body_char_len = len(body_clean)
        commit_msg_char_len = len(commit_msg)

        combined_text_lower = (title_clean + " " + body_clean).lower()
        has_fix = 1 if "fix" in combined_text_lower or "bug" in combined_text_lower else 0
        has_test = 1 if "test" in combined_text_lower or "spec" in combined_text_lower else 0
        has_refactor = 1 if "refactor" in combined_text_lower or "clean" in combined_text_lower else 0

        # Engineered features with zero-division guards
        avg_change_per_file = round(total_changes / (changed_files + 1.0), 4)
        doc_to_code_ratio = round((title_char_len + body_char_len) / (total_changes + 1.0), 4)
        commit_to_body_ratio = round(commit_msg_char_len / (body_char_len + 1.0), 4)
        ast_density = round(ast_stats["ast_node_count"] / (total_changes + 1.0), 4)
        cfg_density = round(cfg_stats["cfg_node_count"] / (total_changes + 1.0), 4)
        fix_deletion_interaction = round(has_fix * deletion_ratio, 4)

        # Log1p transforms for skewed features
        log_additions = round(float(np.log1p(additions)), 4)
        log_deletions = round(float(np.log1p(deletions)), 4)
        log_total_changes = round(float(np.log1p(total_changes)), 4)
        log_ast_node_count = round(float(np.log1p(ast_stats["ast_node_count"])), 4)
        log_cfg_node_count = round(float(np.log1p(cfg_stats["cfg_node_count"])), 4)
        log_cfg_edge_count = round(float(np.log1p(cfg_stats["cfg_edge_count"])), 4)
        log_body_char_len = round(float(np.log1p(body_char_len)), 4)
        log_commit_msg_char_len = round(float(np.log1p(commit_msg_char_len)), 4)

        row = {
            "pr_id": pr.get("id"),
            "repository_id": pr.get("repository_id"),
            "merged": int(pr.get("merged") or False),
            "repo_pr_ordinal_rank": pr.get("repo_pr_ordinal_rank", 0.5),
            # Structural Features
            "ast_node_count": ast_stats["ast_node_count"],
            "ast_depth": ast_stats["ast_depth"],
            "cfg_node_count": cfg_stats["cfg_node_count"],
            "cfg_edge_count": cfg_stats["cfg_edge_count"],
            "cfg_complexity": cfg_stats["cfg_complexity"],
            # Modification Features
            "additions": additions,
            "deletions": deletions,
            "changed_files": changed_files,
            "total_changes": total_changes,
            "deletion_ratio": deletion_ratio,
            # Textual Features
            "title_char_len": title_char_len,
            "body_char_len": body_char_len,
            "commit_msg_char_len": commit_msg_char_len,
            "title_word_len": len(title_clean.split()),
            "body_word_len": len(body_clean.split()),
            "commit_msg_word_len": len(commit_msg.split()),
            "has_fix": has_fix,
            "has_test": has_test,
            "has_refactor": has_refactor,
            # Engineered Features
            "avg_change_per_file": avg_change_per_file,
            "doc_to_code_ratio": doc_to_code_ratio,
            "commit_to_body_ratio": commit_to_body_ratio,
            "ast_density": ast_density,
            "cfg_density": cfg_density,
            "fix_deletion_interaction": fix_deletion_interaction,
            # Log1p Skew Transformations
            "log_additions": log_additions,
            "log_deletions": log_deletions,
            "log_total_changes": log_total_changes,
            "log_ast_node_count": log_ast_node_count,
            "log_cfg_node_count": log_cfg_node_count,
            "log_cfg_edge_count": log_cfg_edge_count,
            "log_body_char_len": log_body_char_len,
            "log_commit_msg_char_len": log_commit_msg_char_len,
            # Metadata Flags
            "is_ai_generated": int(pr.get("is_ai_generated") or False),
            "is_ai_reviewed": int(pr.get("is_ai_reviewed") or False),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def extract_features_from_db(db_path: str = "database/code_review.db") -> pd.DataFrame:
    """Queries database using SQL JOIN across pull_requests and commits to construct complete feature matrix."""
    import sqlite3
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found at {db_path}")

    conn = sqlite3.connect(db_path)
    df_pr = pd.read_sql_query("""
        SELECT 
            pr.id, pr.repository_id, pr.merged, pr.title, pr.body, pr.diff_code,
            pr.additions, pr.deletions, pr.changed_files, pr.created_at,
            pr.is_ai_generated, pr.is_ai_reviewed,
            COALESCE(GROUP_CONCAT(c.message, ' '), '') as commit_message
        FROM pull_requests pr
        LEFT JOIN commits c ON pr.id = c.pr_id
        GROUP BY pr.id
        ORDER BY pr.repository_id, pr.created_at ASC, pr.id ASC
    """, conn)
    conn.close()

    records = df_pr.to_dict(orient="records")
    logger.info(f"Loaded {len(records)} PR records from database with joined commit messages.")
    return build_feature_dataframe(records)


def save_feature_dataset(df: pd.DataFrame, output_path: str = "data/features/ml_dataset.parquet") -> None:
    """Saves feature dataframe to parquet and csv file formats."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    csv_path = output_path.replace(".parquet", ".csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved feature dataset with {len(df)} rows to {output_path} and {csv_path}")


