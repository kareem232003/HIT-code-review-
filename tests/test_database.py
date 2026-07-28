"""
Unit Tests for Database Operations in CodeReviewAI
"""

import os
import unittest
from src.database.database import init_db, get_connection, insert_repository, insert_pull_requests_batch
from src.database.models import Repository, PullRequest, Commit, Review, ReviewComment, Label

TEST_DB_PATH = "tests/test_code_review.db"


class TestDatabase(unittest.TestCase):

    def setUp(self):
        if os.path.exists(TEST_DB_PATH):
            os.remove(TEST_DB_PATH)
        init_db(TEST_DB_PATH)

    def tearDown(self):
        try:
            if os.path.exists(TEST_DB_PATH):
                os.remove(TEST_DB_PATH)
        except OSError:
            pass

    def test_init_db(self):
        conn = get_connection(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()

        self.assertIn("repositories", tables)
        self.assertIn("pull_requests", tables)
        self.assertIn("commits", tables)
        self.assertIn("reviews", tables)
        self.assertIn("review_comments", tables)
        self.assertIn("labels", tables)

    def test_insert_repository_and_prs(self):
        repo = Repository(
            id="R_123",
            name="test-repo",
            owner="test-owner",
            language="Python",
            stars=5000,
            forks=200,
            created_at="2024-01-01T00:00:00Z",
            updated_at="2024-01-02T00:00:00Z",
            pr_count=300
        )
        insert_repository(repo, db_path=TEST_DB_PATH)

        pr = PullRequest(
            id="PR_1",
            repository_id="R_123",
            number=1,
            title="Fix bug in parser",
            body="Fixes #10",
            author="alice",
            created_at="2024-01-01T12:00:00Z",
            closed_at="2024-01-01T14:00:00Z",
            merged=True,
            merged_at="2024-01-01T14:00:00Z",
            additions=10,
            deletions=2,
            changed_files=1,
            url="https://github.com/test-owner/test-repo/pull/1",
            is_ai_generated=False,
            is_ai_reviewed=False
        )
        insert_pull_requests_batch([pr], [], [], [], [], db_path=TEST_DB_PATH)

        conn = get_connection(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT title, merged FROM pull_requests WHERE id='PR_1'")
        row = cursor.fetchone()
        conn.close()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], "Fix bug in parser")
        self.assertEqual(row[1], 1)


if __name__ == "__main__":
    unittest.main()
