"""
Unit Tests for LLM Manager in CodeReviewAI
"""

import os
import shutil
import unittest
from src.llm.llm_manager import LLMManager

TEST_LLM_DIR = "tests/test_llm_output"


class TestLLMManager(unittest.TestCase):

    def setUp(self):
        if os.path.exists(TEST_LLM_DIR):
            shutil.rmtree(TEST_LLM_DIR)

    def tearDown(self):
        if os.path.exists(TEST_LLM_DIR):
            shutil.rmtree(TEST_LLM_DIR)

    def test_llm_manager_fallback(self):
        # Test without live API keys to verify mock fallback behavior
        manager = LLMManager(groq_api_key=None, openrouter_api_key=None, output_dir=TEST_LLM_DIR)
        res = manager.generate_completion(prompt="Test prompt", experiment_id="unit_test")

        self.assertIsNotNone(res)
        self.assertIn("provider", res)
        self.assertIn("response_text", res)
        self.assertTrue(os.path.exists(TEST_LLM_DIR))
        self.assertEqual(len(os.listdir(TEST_LLM_DIR)), 1)


if __name__ == "__main__":
    unittest.main()
