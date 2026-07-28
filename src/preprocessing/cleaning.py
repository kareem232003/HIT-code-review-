"""
Data Cleaning & Text Preprocessing Module for CodeReviewAI
Handles text normalization for PR titles, bodies, commit messages, and code diff parsing.
"""

import re
from typing import Dict, Any, List, Optional


def clean_text(text: Optional[str]) -> str:
    """Normalizes text by removing HTML comments, markdown images, and trailing whitespace."""
    if not text:
        return ""
    # Strip HTML comments <!-- ... -->
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Strip markdown images ![alt](url)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # Collapse multiple newlines
    text = re.sub(r"\n\s*\n", "\n\n", text)
    return text.strip()


def parse_diff_stats(diff_text: str) -> Dict[str, Any]:
    """Parses raw Git unified diff text to count added lines, deleted lines, and modified files."""
    if not diff_text:
        return {"added_lines": 0, "deleted_lines": 0, "modified_files": 0}

    added = 0
    deleted = 0
    files = set()

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            files.add(line[6:])
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            deleted += 1

    return {
        "added_lines": added,
        "deleted_lines": deleted,
        "modified_files": len(files)
    }
