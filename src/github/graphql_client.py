"""
GitHub GraphQL Client for CodeReviewAI
Handles POST requests to GitHub GraphQL API with rate limiting, exponential backoff retries, and error handling.
"""

import os
import time
import logging
import requests
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

GITHUB_GRAPHQL_URL = "https://api.github.com/graphql"


class GitHubGraphQLClient:
    """Client for executing GraphQL queries against GitHub API."""

    def __init__(self, token: Optional[str] = None):
        self.token = token or os.getenv("GITHUB_TOKEN")
        if not self.token:
            logger.warning("GITHUB_TOKEN is not set. Unauthenticated requests will fail.")
        
        self.session = requests.Session()
        if self.token:
            self.session.headers.update({
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github.v4+json",
                "User-Agent": "CodeReviewAI-Client"
            })

    def execute_query(
        self,
        query: str,
        variables: Optional[Dict[str, Any]] = None,
        max_retries: int = 5,
        backoff_factor: float = 2.0
    ) -> Dict[str, Any]:
        """Executes a GraphQL query payload with rate limit & backoff handling."""
        payload = {"query": query}
        if variables:
            payload["variables"] = variables

        for attempt in range(1, max_retries + 1):
            try:
                response = self.session.post(GITHUB_GRAPHQL_URL, json=payload, timeout=30)
                
                # Check HTTP Rate Limit / Abuse Detection (403/429)
                if response.status_code in (403, 429):
                    reset_time = int(response.headers.get("X-RateLimit-Reset", time.time() + 60))
                    sleep_sec = max(reset_time - int(time.time()), 5)
                    logger.warning(f"Rate limited (HTTP {response.status_code}). Sleeping for {sleep_sec} seconds...")
                    time.sleep(sleep_sec)
                    continue

                if response.status_code >= 500:
                    sleep_sec = backoff_factor ** attempt
                    logger.warning(f"GitHub API Server Error (HTTP {response.status_code}). Retrying in {sleep_sec}s...")
                    time.sleep(sleep_sec)
                    continue

                response.raise_for_status()
                data = response.json()

                if "errors" in data:
                    logger.error(f"GraphQL Errors returned: {data['errors']}")
                    # If rate limited inside GraphQL errors payload
                    for err in data["errors"]:
                        if "RATE_LIMITED" in err.get("type", "") or "rate limit" in err.get("message", "").lower():
                            sleep_sec = backoff_factor ** attempt * 5
                            logger.warning(f"GraphQL Rate Limit encountered. Sleeping {sleep_sec}s...")
                            time.sleep(sleep_sec)
                            break
                    else:
                        raise RuntimeError(f"GraphQL Error: {data['errors']}")

                return data.get("data", {})

            except (requests.RequestException, RuntimeError) as e:
                logger.error(f"Attempt {attempt}/{max_retries} failed: {e}")
                if attempt == max_retries:
                    raise e
                time.sleep(backoff_factor ** attempt)

        raise RuntimeError("Exceeded maximum retries for GitHub GraphQL request.")
