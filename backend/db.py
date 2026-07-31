"""
SQLite Database Layer for PR Analysis History
Stores analyzed GitHub PRs, model merge predictions, confidence scores, and LLM review comments.
"""

import os
import json
import sqlite3
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = "database/app_history.db"

def init_db(db_path: str = DB_PATH) -> None:
    """Initializes SQLite database table for PR analysis records."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pr_analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            repo TEXT NOT NULL,
            pr_number INTEGER NOT NULL,
            title TEXT,
            author TEXT,
            prediction TEXT NOT NULL,
            probability REAL NOT NULL,
            explanation_json TEXT,
            review_json TEXT,
            additions INTEGER DEFAULT 0,
            deletions INTEGER DEFAULT 0,
            changed_files INTEGER DEFAULT 0,
            analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()
    logger.info(f"Initialized SQLite history database at {db_path}")

def save_analysis(record: Dict[str, Any], db_path: str = DB_PATH) -> int:
    """Saves a completed PR analysis record into the SQLite database."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    explanation_str = json.dumps(record.get("explanation", {}), ensure_ascii=False)
    review_str = json.dumps(record.get("review", {}), ensure_ascii=False)
    
    cursor.execute("""
        INSERT INTO pr_analyses (
            repo, pr_number, title, author, prediction, probability,
            explanation_json, review_json, additions, deletions, changed_files
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record.get("repo", ""),
        int(record.get("pr_number", 0)),
        record.get("title", ""),
        record.get("author", "unknown"),
        record.get("prediction", "UNKNOWN"),
        float(record.get("probability", 0.0)),
        explanation_str,
        review_str,
        int(record.get("additions", 0)),
        int(record.get("deletions", 0)),
        int(record.get("changed_files", 0))
    ))
    
    inserted_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logger.info(f"Saved analysis record #{inserted_id} for {record.get('repo')} PR #{record.get('pr_number')}")
    return inserted_id

def get_recent_analyses(limit: int = 20, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves recent PR analysis records from SQLite."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT * FROM pr_analyses ORDER BY analyzed_at DESC LIMIT ?
    """, (limit,))
    
    rows = cursor.fetchall()
    results = []
    for r in rows:
        item = dict(r)
        try:
            item["explanation"] = json.loads(item["explanation_json"]) if item.get("explanation_json") else {}
        except Exception:
            item["explanation"] = {}
        try:
            item["review"] = json.loads(item["review_json"]) if item.get("review_json") else {}
        except Exception:
            item["review"] = {}
            
        item.pop("explanation_json", None)
        item.pop("review_json", None)
        results.append(item)
        
    conn.close()
    return results
