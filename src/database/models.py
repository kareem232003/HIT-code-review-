"""
Database Models for CodeReviewAI
Defines dataclasses corresponding to relational SQLite tables:
- repositories
- pull_requests
- commits
- reviews
- review_comments
- labels
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Repository:
    """Represents a GitHub repository."""
    id: str
    name: str
    owner: str
    language: str
    stars: int
    forks: int
    created_at: str
    updated_at: str
    pr_count: int


@dataclass
class PullRequest:
    """Represents a GitHub Pull Request."""
    id: str
    repository_id: str
    number: int
    title: str
    body: str
    author: str
    created_at: str
    closed_at: Optional[str]
    merged: bool
    merged_at: Optional[str]
    additions: int
    deletions: int
    changed_files: int
    url: str
    is_ai_generated: bool = False
    is_ai_reviewed: bool = False
    diff_code: Optional[str] = None


@dataclass
class Commit:
    """Represents a commit within a Pull Request."""
    id: str
    pr_id: str
    author: str
    message: str
    timestamp: str


@dataclass
class Review:
    """Represents a code review decision on a Pull Request."""
    id: str
    pr_id: str
    reviewer: str
    state: str
    body: str
    timestamp: str


@dataclass
class ReviewComment:
    """Represents an inline code review comment."""
    id: str
    review_id: str
    body: str
    file_path: Optional[str]
    line_number: Optional[int]
    timestamp: str


@dataclass
class Label:
    """Represents a label assigned to a Pull Request."""
    id: Optional[int]
    pr_id: str
    label_name: str
