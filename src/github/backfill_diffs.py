"""
GitHub PR Code Diff Backfill Engine for CodeReviewAI
Iterates over pull request records in SQLite database, fetches raw unified code diffs
via GitHub REST API, and updates pull_requests.diff_code in database/code_review.db.
"""

import os
import time
import logging
import sqlite3
import requests
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "database/code_review.db"


session = requests.Session()
adapter = requests.adapters.HTTPAdapter(pool_connections=60, pool_maxsize=60)
session.mount("https://", adapter)
session.mount("http://", adapter)
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5"
})


def fetch_pr_diff(owner: str, repo: str, pr_number: int, token: Optional[str] = None, max_retries: int = 3) -> str:
    """
    Fetches raw unified diff string for a PR from public GitHub web diff URL.
    Endpoint: https://github.com/{owner}/{repo}/pull/{pr_number}.diff
    """
    diff_url = f"https://github.com/{owner}/{repo}/pull/{pr_number}.diff"
    
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(diff_url, timeout=15, allow_redirects=True)
            if resp.status_code == 200:
                text = resp.text
                if not text.startswith("<!DOCTYPE html>"):
                    return text
            elif resp.status_code == 404:
                logger.warning(f"PR {owner}/{repo}#{pr_number} diff not found (HTTP 404).")
                return ""
            elif resp.status_code == 429:
                time.sleep(5 * attempt)
            else:
                time.sleep(attempt)
        except Exception as err:
            logger.debug(f"Attempt {attempt} error for {owner}/{repo}#{pr_number}: {err}")
            time.sleep(attempt)

    return ""


def backfill_all_diffs(db_path: str = DEFAULT_DB_PATH, batch_size: int = 50, max_workers: int = 50) -> None:
    """
    Backfills diff_code for all pull_requests in SQLite database using concurrent ThreadPoolExecutor.
    """
    if not os.path.exists(db_path):
        logger.error(f"Database file not found at {db_path}")
        return

    from src.database.database import init_db
    init_db(db_path)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Get PRs missing diff_code
    cursor.execute("""
        SELECT pr.id, pr.number, repo.owner, repo.name
        FROM pull_requests pr
        JOIN repositories repo ON pr.repository_id = repo.id
        WHERE pr.diff_code IS NULL OR pr.diff_code = '' OR pr.diff_code = '# [No Code Diff Provided]'
    """)
    rows = cursor.fetchall()
    total_missing = len(rows)

    logger.info(f"Found {total_missing} pull requests missing diff_code.")
    if total_missing == 0:
        logger.info("All pull requests already have diff_code populated!")
        conn.close()
        return

    count = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def fetch_worker(row):
        pr_id, pr_num, owner, repo_name = row
        diff_text = fetch_pr_diff(owner, repo_name, pr_num)
        if len(diff_text) > 100000:
            diff_text = diff_text[:100000] + "\n... [Diff Truncated at 100KB]"
        return pr_id, diff_text

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i in range(0, total_missing, batch_size):
            chunk = rows[i:i + batch_size]
            futures = [executor.submit(fetch_worker, r) for r in chunk]
            updated_batch = []
            for future in as_completed(futures):
                try:
                    pr_id, diff_text = future.result()
                    if diff_text:
                        updated_batch.append((diff_text, pr_id))
                except Exception as e:
                    logger.warning(f"Error in fetch worker: {e}")

            if updated_batch:
                cursor.executemany("UPDATE pull_requests SET diff_code = ? WHERE id = ?", updated_batch)
                conn.commit()
                count += len(updated_batch)
                logger.info(f"Progress: {count}/{total_missing} diffs backfilled into database.")
            
            time.sleep(0.2)

    conn.close()
    logger.info(f"Successfully finished backfilling diff_code for {count} PRs.")


if __name__ == "__main__":
    backfill_all_diffs()
