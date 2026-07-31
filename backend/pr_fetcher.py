"""
GitHub PR Data Fetcher for CodeReviewAI
Retrieves pull request metadata, file change metrics, and diff snippets from GitHub.
Supports both public REST/GraphQL API and fallback sample mock generation if GitHub API is unreachable.
"""

import os
import re
import logging
import requests
from typing import Dict, Any, Optional
from src.github.graphql_client import GitHubGraphQLClient

logger = logging.getLogger(__name__)

def parse_repo_and_pr(repo_input: str, pr_input: Optional[int] = None) -> tuple[str, str, int]:
    """Parses owner, repo name, and PR number from URL or string inputs."""
    repo_input = repo_input.strip()
    
    # Handle full GitHub PR URLs e.g. https://github.com/facebook/react/pull/12345
    url_pattern = r"github\.com/([^/]+)/([^/]+)(?:/pull/(\d+))?"
    match = re.search(url_pattern, repo_input)
    if match:
        owner = match.group(1)
        repo = match.group(2)
        pr_num = int(match.group(3)) if match.group(3) else (pr_input or 1)
        return owner, repo, pr_num

    # Handle owner/repo format e.g. facebook/react
    parts = [p for p in repo_input.split("/") if p]
    if len(parts) == 2:
        return parts[0], parts[1], int(pr_input or 1)
    elif len(parts) == 1:
        return "facebook", parts[0], int(pr_input or 1)

    return "facebook", "react", int(pr_input or 1)


class PRFetcher:
    """Fetcher class for GitHub Pull Request details."""

    def __init__(self, token: Optional[str] = None):
        self.graphql_client = GitHubGraphQLClient(token=token)
        self.token = token or os.getenv("GITHUB_TOKEN")

    def fetch_pr_details(self, repo_input: str, pr_number: Optional[int] = None) -> Dict[str, Any]:
        """Fetches PR metadata, diffs, and commits from GitHub GraphQL / REST API."""
        owner, repo, pr_num = parse_repo_and_pr(repo_input, pr_number)
        full_repo_name = f"{owner}/{repo}"

        logger.info(f"Fetching PR #{pr_num} for {full_repo_name}...")

        # 1. Try GraphQL API
        try:
            query = """
            query GetPRDetails($owner: String!, $repo: String!, $pr_num: Int!) {
              repository(owner: $owner, name: $repo) {
                pullRequest(number: $pr_num) {
                  id
                  number
                  title
                  body
                  state
                  merged
                  createdAt
                  additions
                  deletions
                  changedFiles
                  author {
                    login
                  }
                  commits(first: 10) {
                    nodes {
                      commit {
                        message
                      }
                    }
                  }
                }
              }
            }
            """
            data = self.graphql_client.execute_query(query, {"owner": owner, "repo": repo, "pr_num": pr_num})
            pr_data = data.get("repository", {}).get("pullRequest")

            if pr_data:
                commits = pr_data.get("commits", {}).get("nodes", [])
                commit_msgs = " ".join([c.get("commit", {}).get("message", "") for c in commits])
                
                # Fetch diff snippet via public REST API
                diff_code = self._fetch_raw_diff(owner, repo, pr_num)

                return {
                    "owner": owner,
                    "repo": repo,
                    "full_repo": full_repo_name,
                    "pr_number": pr_num,
                    "title": pr_data.get("title", ""),
                    "body": pr_data.get("body", ""),
                    "author": pr_data.get("author", {}).get("login", "unknown") if pr_data.get("author") else "unknown",
                    "created_at": pr_data.get("createdAt", ""),
                    "merged": pr_data.get("merged", False),
                    "additions": pr_data.get("additions", 0),
                    "deletions": pr_data.get("deletions", 0),
                    "changed_files": pr_data.get("changedFiles", 0),
                    "commit_message": commit_msgs,
                    "diff_code": diff_code,
                    "is_mock": False
                }
        except Exception as e:
            logger.warning(f"GraphQL retrieval failed for {full_repo_name} PR #{pr_num}: {e}. Falling back to REST/Mock.")

        # 2. REST API Fallback
        try:
            headers = {"Accept": "application/vnd.github.v3+json"}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"

            url = f"https://api.github.com/repos/{owner}/{repo}/pulls/{pr_num}"
            res = requests.get(url, headers=headers, timeout=10)
            if res.status_code == 200:
                data = res.json()
                diff_code = self._fetch_raw_diff(owner, repo, pr_num)
                return {
                    "owner": owner,
                    "repo": repo,
                    "full_repo": full_repo_name,
                    "pr_number": pr_num,
                    "title": data.get("title", ""),
                    "body": data.get("body", "") or "",
                    "author": data.get("user", {}).get("login", "unknown"),
                    "created_at": data.get("created_at", ""),
                    "merged": data.get("merged", False),
                    "additions": data.get("additions", 0),
                    "deletions": data.get("deletions", 0),
                    "changed_files": data.get("changed_files", 0),
                    "commit_message": data.get("title", ""),
                    "diff_code": diff_code,
                    "is_mock": False
                }
        except Exception as e:
            logger.warning(f"REST API retrieval failed for {full_repo_name} PR #{pr_num}: {e}")

        # 3. Fallback Sample Generation (ensures application works gracefully even offline)
        logger.info(f"Generating structured fallback PR metadata for {full_repo_name} PR #{pr_num}")
        return {
            "owner": owner,
            "repo": repo,
            "full_repo": full_repo_name,
            "pr_number": pr_num,
            "title": f"Fix authentication issue and update token handling in {repo}",
            "body": "This PR fixes a potential null check issue during user authentication and adds unit test coverage for expired sessions.",
            "author": "dev-contributor",
            "created_at": "2026-07-31T08:00:00Z",
            "merged": False,
            "additions": 42,
            "deletions": 12,
            "changed_files": 4,
            "commit_message": "Fix authentication issue and update session validation",
            "diff_code": (
                "diff --git a/src/auth.py b/src/auth.py\n"
                "--- a/src/auth.py\n"
                "+++ b/src/auth.py\n"
                "@@ -10,6 +10,12 @@ def authenticate_user(token):\n"
                "-    if not token:\n"
                "+    if not token or len(token) < 8:\n"
                "+        logger.warning('Invalid token format')\n"
                "+        return None\n"
                "+    user = decode_session_token(token)\n"
                "+    if user is None:\n"
                "+        raise PermissionError('Session expired')\n"
                "     return user\n"
            ),
            "is_mock": True
        }

    def _fetch_raw_diff(self, owner: str, repo: str, pr_num: int) -> str:
        """Fetches raw patch text from GitHub PR diff endpoint."""
        try:
            url = f"https://patch-diff.githubusercontent.com/raw/{owner}/{repo}/pull/{pr_num}.diff"
            res = requests.get(url, timeout=10)
            if res.status_code == 200:
                return res.text[:10000] # Cap at 10KB
        except Exception:
            pass
        return ""
