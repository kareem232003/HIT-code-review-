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
    rows = []
    for pr in pr_records:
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

        combined_text_lower = (title_clean + " " + body_clean).lower()
        has_fix = 1 if "fix" in combined_text_lower or "bug" in combined_text_lower else 0
        has_test = 1 if "test" in combined_text_lower or "spec" in combined_text_lower else 0
        has_refactor = 1 if "refactor" in combined_text_lower or "clean" in combined_text_lower else 0

        row = {
            "pr_id": pr.get("id"),
            "repository_id": pr.get("repository_id"),
            "merged": int(pr.get("merged") or False),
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
            "title_char_len": len(title_clean),
            "body_char_len": len(body_clean),
            "commit_msg_char_len": len(commit_msg),
            "title_word_len": len(title_clean.split()),
            "body_word_len": len(body_clean.split()),
            "commit_msg_word_len": len(commit_msg.split()),
            "has_fix": has_fix,
            "has_test": has_test,
            "has_refactor": has_refactor,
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
            pr.additions, pr.deletions, pr.changed_files,
            pr.is_ai_generated, pr.is_ai_reviewed,
            COALESCE(GROUP_CONCAT(c.message, ' '), '') as commit_message
        FROM pull_requests pr
        LEFT JOIN commits c ON pr.id = c.pr_id
        GROUP BY pr.id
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


