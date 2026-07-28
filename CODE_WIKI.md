# CODE WIKI - Intelligent Software Engineering AI Code Review Analysis Platform (`CodeReviewAI`)

Welcome to the Code Wiki for the `CodeReviewAI` platform. This document outlines the system architecture, data pipeline, database schemas, and overall progress.

---

## 1. System Overview & Architecture

`CodeReviewAI` is a research-grade platform designed for mining GitHub repositories, analyzing code review practices, engineering ML features, and evaluating Large Language Model (LLM) performance on code review tasks (Merge Prediction & Comment Generation).

### System Diagram

```
+-----------------------------------------------------------------------------------+
|                                 GitHub GraphQL API                                |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                              src/github/collector.py                              |
|          (Repository Discovery, PR Collector with Resumable Checkpointing)        |
+-----------------------------------------------------------------------------------+
                                          |
                     +--------------------+--------------------+
                     |                                         |
                     v                                         v
         +-----------------------+                 +-----------------------+
         |     data/raw/*.json   |                 | database/code_review  |
         | (Versioned Raw JSON)  |                 |    (SQLite Engine)    |
         +-----------------------+                 +-----------------------+
                                                               |
                                                               v
                                                   +-----------------------+
                                                   | src/phase1_mining/    |
                                                   |    data_analyzer.py   |
                                                   +-----------------------+
                                                               |
                                                               v
                                                   +-----------------------+
                                                   | data/visualisations/  |
                                                   |    (*.png EDA plots)  |
                                                   +-----------------------+
```

---

## 2. Directory Structure

```
f:\Projects\Python\China code review\
├── .env                              # Environment secrets (GITHUB_TOKEN, GROQ_API_KEY, OPENROUTER_API_KEY)
├── .gitignore                        # Git ignore rules
├── requirements.txt                  # Python dependencies
├── CODE_WIKI.md                      # Architecture & project decisions
├── DEV_RULES.md                      # Development standards & rules
├── PROJECT_GOALS.md                  # Detailed project & experiment goals
├── FUNCTION_WIKI.md                  # Comprehensive function documentation
├── RUN_GUIDE.md                      # Complete execution & user run guide
├── data/
│   ├── raw/                          # Original GitHub GraphQL JSON responses & discovery results
│   ├── processed/                    # Cleaned PR datasets
│   ├── features/                     # Machine learning feature tables (ml_dataset.parquet)
│   ├── llm/                          # LLM experiment contexts, prompts, and outputs
│   └── visualisations/               # EDA statistical plots (merge rates, PR size, AI vs human, workload)
├── database/
│   └── code_review.db                # Relational SQLite database
├── logs/
│   └── collection.log                # Production logging output
├── checkpoints/                      # Per-repository resumable extraction state (saved every 10 PRs)
├── notebooks/
│   ├── 01_data_collection.ipynb      # GitHub discovery & collection execution
│   ├── 02_EDA.ipynb                  # Exploratory Data Analysis & visualisations
│   ├── 03_feature_engineering.ipynb  # AST/CFG & text vectorization
│   ├── 04_ML_experiments.ipynb       # SVM, Random Forest, Logistic Regression experiments
│   └── 05_LLM_experiments.ipynb      # Phases 3 & 4 LLM experiments
├── src/
│   ├── github/                       # GraphQL client, queries, discovery & collection pipeline
│   ├── phase1_mining/                # Phase 1: EDA data analyzer & plot generator
│   ├── database/                     # SQLite ORM models & connection/batch execution
│   ├── llm/                          # Groq primary & OpenRouter backup abstraction layer
│   ├── preprocessing/                # Text cleaning & diff parser
│   ├── features/                     # AST parsing, CFG builder, feature matrix builder
│   └── explainability/               # ML feature attribution & LLM transparency audit engine
└── tests/                            # Unit tests for core modules
```

---

## 3. Database Schema

The SQLite database (`database/code_review.db`) follows a normalized relational structure:

- **`repositories`**: Stores repository metadata (ID, Name, Owner, Language, Stars, Forks, Timestamps, PR Count).
- **`pull_requests`**: Stores pull request metadata (ID, Repository ID, PR Number, Title, Body, Author, Timestamps, Merged status, Line Additions/Deletions, Changed Files Count, AI PR flag, AI Reviewer flag).
- **`commits`**: Stores commit metadata linked to PRs (`pr_id`, Author, Message, Timestamp).
- **`reviews`**: Stores PR review decisions (`pr_id`, Reviewer, State, Body, Timestamp).
- **`review_comments`**: Stores line-level review comments (`review_id`, Body, File Path, Line Number, Timestamp).
- **`labels`**: Stores labels associated with PRs (`pr_id`, Label Name).

---

## 4. Progress Log

- **Phase 1 Infrastructure & Mining (COMPLETE)**:
  - GitHub GraphQL query engine & client with rate-limiting and backoff retries created.
  - Candidate discovery algorithm implemented (`data/repository_candidates.json`).
  - Resumable PR data collection pipeline with checkpointing every 10 PRs implemented.
  - Relational SQLite schema initialized (`database/code_review.db`).
  - Exploratory Data Analysis & visualization plot generator completed (`src/phase1_mining/data_analyzer.py`).
  - Unit tests updated and passing.
