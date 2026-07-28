# DEV RULES - Intelligent Software Engineering AI Code Review Analysis Platform

This document specifies coding standards, directory organization, error handling, testing, and workflow guidelines for `CodeReviewAI`.

---

## 1. Code Style & Architecture

1. **Python 3.10+ Compatibility**: Use modern Python features including type hinting (`from typing import List, Dict, Optional, Tuple, Any`).
2. **Clean Architecture & Decoupling**: Keep API interaction (`src/github/`), data storage (`src/database/`), LLM inference (`src/llm/`), and feature engineering (`src/features/`) strictly isolated.
3. **No Hardcoded Values**: All API keys, tokens, timeout limits, batch sizes, retry counts, and default database paths must be retrieved from environment variables (`.env`) or central configuration (`config.py`).
4. **Docstrings & Comments**: Every module, class, and function must include Google-style docstrings describing parameters, return values, exceptions raised, and example usage.

---

## 2. API & Network Interaction Rules (GitHub GraphQL & LLMs)

1. **Strict Use of GitHub GraphQL API**: All GitHub data retrieval (discovery, repositories, PRs, commits, reviews, comments, diffs) MUST use GitHub GraphQL API queries (`POST https://api.github.com/graphql`).
2. **Rate Limit & Exponential Backoff**: GraphQL requests must monitor `rateLimit` in responses and header metadata (`X-RateLimit-Reset`). If rate limited, sleep until reset time or apply exponential backoff (e.g., 2, 4, 8, 16... seconds).
3. **Automatic Fallback for LLMs**:
   - Primary LLM: **Groq API** (`src/llm/groq_client.py`).
   - Backup LLM: **OpenRouter API** (`src/llm/openrouter_client.py`).
   - If Groq returns rate-limit, timeout, or authentication error, automatically failover to OpenRouter without breaking pipeline execution. Log all fallbacks to `logs/collection.log`.

---

## 3. Reliability & Checkpointing Rules

1. **Checkpoint Frequency**: During PR extraction, progress MUST be checkpointed every 10 PRs per repository.
2. **Resumable State**: Save checkpoint files to `checkpoints/<repo_owner>_<repo_name>_checkpoint.json`. On restart, reload the last successful PR cursor and resume seamlessly.
3. **Raw Data Immutability**: Never overwrite raw GraphQL API responses stored in `data/raw/`.

---

## 4. Documentation Maintenance

1. Whenever a major function is added or modified, update `FUNCTION_WIKI.md` with:
   - Function Name
   - Location
   - Purpose
   - Parameters
   - Return Values
   - Dependencies
   - Example Usage
2. Keep `CODE_WIKI.md` updated with system architectural decisions and progress.

---

## 5. Testing & Quality Assurance

1. Write unit tests in `tests/` for all parsers, database operations, GraphQL response handlers, and feature extractors.
2. Test commands must run cleanly via `pytest tests/`.
