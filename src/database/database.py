"""
SQLite Database Management Layer for CodeReviewAI
Handles connection initialization, table DDL creation, and transactional batch inserts.
"""

import os
import sqlite3
import logging
from typing import List, Optional
from src.database.models import (
    Repository,
    PullRequest,
    Commit,
    Review,
    ReviewComment,
    Label,
)

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = os.path.join("database", "code_review.db")


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Creates directory if needed and returns a sqlite3 connection with WAL enabled."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initializes normalized tables in the SQLite database if they do not exist."""
    conn = get_connection(db_path)
    cursor = conn.cursor()

    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS repositories (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        owner TEXT NOT NULL,
        language TEXT,
        stars INTEGER DEFAULT 0,
        forks INTEGER DEFAULT 0,
        created_at TEXT,
        updated_at TEXT,
        pr_count INTEGER DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS pull_requests (
        id TEXT PRIMARY KEY,
        repository_id TEXT NOT NULL,
        number INTEGER NOT NULL,
        title TEXT NOT NULL,
        body TEXT,
        author TEXT,
        created_at TEXT NOT NULL,
        closed_at TEXT,
        merged BOOLEAN NOT NULL DEFAULT 0,
        merged_at TEXT,
        additions INTEGER DEFAULT 0,
        deletions INTEGER DEFAULT 0,
        changed_files INTEGER DEFAULT 0,
        url TEXT,
        is_ai_generated BOOLEAN DEFAULT 0,
        is_ai_reviewed BOOLEAN DEFAULT 0,
        diff_code TEXT,
        FOREIGN KEY (repository_id) REFERENCES repositories(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS commits (
        id TEXT PRIMARY KEY,
        pr_id TEXT NOT NULL,
        author TEXT,
        message TEXT,
        timestamp TEXT,
        FOREIGN KEY (pr_id) REFERENCES pull_requests(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS reviews (
        id TEXT PRIMARY KEY,
        pr_id TEXT NOT NULL,
        reviewer TEXT,
        state TEXT,
        body TEXT,
        timestamp TEXT,
        FOREIGN KEY (pr_id) REFERENCES pull_requests(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS review_comments (
        id TEXT PRIMARY KEY,
        review_id TEXT NOT NULL,
        body TEXT,
        file_path TEXT,
        line_number INTEGER,
        timestamp TEXT,
        FOREIGN KEY (review_id) REFERENCES reviews(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS labels (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pr_id TEXT NOT NULL,
        label_name TEXT NOT NULL,
        FOREIGN KEY (pr_id) REFERENCES pull_requests(id) ON DELETE CASCADE
    );
    """)

    # Schema migration: Add diff_code column if table existed without it
    cursor.execute("PRAGMA table_info(pull_requests);")
    columns = [info[1] for info in cursor.fetchall()]
    if "diff_code" not in columns:
        cursor.execute("ALTER TABLE pull_requests ADD COLUMN diff_code TEXT;")

    conn.commit()
    conn.close()
    logger.info(f"Database initialized successfully at {db_path}")


def insert_repository(repo: Repository, db_path: str = DEFAULT_DB_PATH) -> None:
    """Inserts or updates a repository record."""
    conn = get_connection(db_path)
    with conn:
        conn.execute("""
            INSERT INTO repositories (id, name, owner, language, stars, forks, created_at, updated_at, pr_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                stars=excluded.stars,
                forks=excluded.forks,
                updated_at=excluded.updated_at,
                pr_count=excluded.pr_count
        """, (repo.id, repo.name, repo.owner, repo.language, repo.stars, repo.forks, repo.created_at, repo.updated_at, repo.pr_count))
    conn.close()


def insert_pull_requests_batch(
    prs: List[PullRequest],
    commits: List[Commit],
    reviews: List[Review],
    review_comments: List[ReviewComment],
    labels: List[Label],
    db_path: str = DEFAULT_DB_PATH
) -> None:
    """Batch inserts pull requests and associated objects inside a single transaction."""
    conn = get_connection(db_path)
    with conn:
        conn.executemany("""
            INSERT OR REPLACE INTO pull_requests 
            (id, repository_id, number, title, body, author, created_at, closed_at, merged, merged_at, additions, deletions, changed_files, url, is_ai_generated, is_ai_reviewed, diff_code)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [(pr.id, pr.repository_id, pr.number, pr.title, pr.body, pr.author, pr.created_at, pr.closed_at, pr.merged, pr.merged_at, pr.additions, pr.deletions, pr.changed_files, pr.url, pr.is_ai_generated, pr.is_ai_reviewed, pr.diff_code) for pr in prs])

        conn.executemany("""
            INSERT OR REPLACE INTO commits (id, pr_id, author, message, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, [(c.id, c.pr_id, c.author, c.message, c.timestamp) for c in commits])

        conn.executemany("""
            INSERT OR REPLACE INTO reviews (id, pr_id, reviewer, state, body, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [(r.id, r.pr_id, r.reviewer, r.state, r.body, r.timestamp) for r in reviews])

        conn.executemany("""
            INSERT OR REPLACE INTO review_comments (id, review_id, body, file_path, line_number, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [(rc.id, rc.review_id, rc.body, rc.file_path, rc.line_number, rc.timestamp) for rc in review_comments])

        conn.executemany("""
            INSERT INTO labels (pr_id, label_name)
            VALUES (?, ?)
        """, [(lbl.pr_id, lbl.label_name) for lbl in labels])

    conn.close()
    logger.info(f"Successfully inserted batch of {len(prs)} PRs into database.")
