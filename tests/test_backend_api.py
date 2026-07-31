"""
Unit tests for FastAPI Backend API endpoints and PR Analysis workflow.
"""

import unittest
from fastapi.testclient import TestClient
from backend.main import app

class TestPRAnalysisAPI(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)

    def test_health_check(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "healthy")

    def test_analyze_pr_endpoint(self):
        payload = {
            "repo_url": "facebook/react",
            "pr_number": 12345
        }
        response = self.client.post("/api/analyze-pr", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        
        self.assertIn("repo", data)
        self.assertEqual(data["repo"], "facebook/react")
        self.assertEqual(data["pr_number"], 12345)
        self.assertIn("model_decision", data)
        self.assertIn("confidence", data["model_decision"])
        self.assertIn("explainability", data)
        self.assertIn("ai_review", data)
        self.assertIn("summary", data["ai_review"])

    def test_history_endpoint(self):
        response = self.client.get("/api/history")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 1)

if __name__ == "__main__":
    unittest.main()
