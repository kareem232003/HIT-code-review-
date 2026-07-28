# FUNCTION WIKI - Intelligent Software Engineering AI Code Review Analysis Platform

This document catalogs all core functions in `CodeReviewAI`. Every major function added or modified in the project must be documented here.

---

## Catalog Index

- [GitHub GraphQL Client (`src/github/graphql_client.py`)](#github-graphql-client)
- [GitHub Collector & Discovery (`src/github/collector.py`)](#github-collector--discovery)
- [Data Analyzer & EDA (`src/phase1_mining/data_analyzer.py`)](#data-analyzer--eda)
- [Database Manager (`src/database/database.py`)](#database-manager)
- [LLM Manager (`src/llm/llm_manager.py`)](#llm-manager)
- [Preprocessing Cleaning (`src/preprocessing/cleaning.py`)](#preprocessing-cleaning)
- [Feature Extraction (`src/features/extraction.py`)](#feature-extraction)
- [ML Explainer (`src/explainability/ml_explainer.py`)](#ml-explainer)
- [LLM Explainer (`src/explainability/llm_explainer.py`)](#llm-explainer)

---

## GitHub GraphQL Client

### `execute_query`
- **Location**: `src/github/graphql_client.py`
- **Purpose**: Sends a GraphQL query payload to GitHub API with automatic authorization headers, rate limit handling, and retry backoff.
- **Parameters**:
  - `query` (`str`): The GraphQL query string.
  - `variables` (`Optional[Dict[str, Any]]`): Query variables dictionary.
- **Return Values**: `Dict[str, Any]` (JSON response data payload).
- **Dependencies**: `requests`, `.env` (`GITHUB_TOKEN`), `logs/collection.log`.
- **Example Usage**:
  ```python
  client = GitHubGraphQLClient()
  res = client.execute_query(SEARCH_REPOS_QUERY, {"query": "stars:>5000", "first": 10})
  ```

---

## GitHub Collector & Discovery

### `discover_repositories`
- **Location**: `src/github/collector.py`
- **Purpose**: Queries GitHub GraphQL API to find candidate repositories matching star, PR count, and activity criteria.
- **Parameters**:
  - `min_stars` (`int`): Minimum stargazers threshold (default `2000`).
  - `min_prs` (`int`): Minimum PR count threshold (default `300`).
  - `limit` (`int`): Number of candidates to return (default `10`).
  - `output_file` (`str`): Target JSON file path (default `data/repository_candidates.json`).
- **Return Values**: `List[Dict[str, Any]]`.
- **Example Usage**:
  ```python
  collector = GitHubCollector()
  candidates = collector.discover_repositories(min_stars=2000, min_prs=300, limit=5)
  ```

### `collect_repository_prs`
- **Location**: `src/github/collector.py`
- **Purpose**: Fetches PR dataset for a specified repository in pages, saving raw GraphQL responses, populating SQLite tables, and saving progress checkpoints every 10 PRs.
- **Parameters**:
  - `owner` (`str`): Repository owner username/org.
  - `name` (`str`): Repository name.
  - `target_pr_count` (`int`): Target number of PRs to extract (default `300`).
- **Return Values**: `None`.
- **Example Usage**:
  ```python
  collector.collect_repository_prs(owner="tiangolo", name="fastapi", target_pr_count=300)
  ```

---

## Data Analyzer & EDA

### `load_dataset`
- **Location**: `src/phase1_mining/data_analyzer.py`
- **Purpose**: Queries SQLite database (`database/code_review.db`) to build a unified DataFrame of pull requests, reviews, and review comment counts.
- **Parameters**: None.
- **Return Values**: `pd.DataFrame`.
- **Example Usage**:
  ```python
  analyzer = DataAnalyzer()
  df = analyzer.load_dataset()
  ```

### `compute_summary_statistics`
- **Location**: `src/phase1_mining/data_analyzer.py`
- **Purpose**: Computes summary statistics (merge rate %, average additions/deletions, AI PR counts, review comment averages).
- **Parameters**: `df` (`pd.DataFrame`).
- **Return Values**: `Dict[str, Any]` summary dictionary.
- **Example Usage**:
  ```python
  stats = analyzer.compute_summary_statistics(df)
  ```

### `generate_eda_plots`
- **Location**: `src/phase1_mining/data_analyzer.py`
- **Purpose**: Generates and saves 5 statistical plots (merge status distribution, review comment histogram, PR size boxplot, AI vs human comparison, reviewer workload) to `data/visualisations/`.
- **Parameters**: `df` (`pd.DataFrame`).
- **Return Values**: `List[str]` list of saved plot filepaths.
- **Example Usage**:
  ```python
  plots = analyzer.generate_eda_plots(df)
  ```

---

## Database Manager

### `init_db`
- **Location**: `src/database/database.py`
- **Purpose**: Connects to SQLite database at `database/code_review.db` and executes table creation DDL statements if tables do not exist.
- **Parameters**: `db_path` (`Optional[str]`): Path to SQLite database file.
- **Return Values**: `None`.
- **Dependencies**: `sqlite3`, `src/database/models.py`.
- **Example Usage**:
  ```python
  init_db()
  ```

---

## LLM Manager

### `generate_completion`
- **Location**: `src/llm/llm_manager.py`
- **Purpose**: Dispatches prompt to primary LLM (Groq API); falls back to OpenRouter API upon error/rate-limit, logging full context and saving response artifact.
- **Parameters**:
  - `prompt` (`str`): Prompt text.
  - `context` (`Optional[Dict[str, Any]]`): Context payload (diffs, PR body, options).
  - `system_role` (`Optional[str]`): Optional system instruction.
- **Return Values**: `Dict[str, Any]` containing `provider`, `model`, `response_text`, `latency_seconds`, `timestamp`.
- **Dependencies**: `groq_client.py`, `openrouter_client.py`, `.env`.
- **Example Usage**:
  ```python
  llm = LLMManager()
  out = llm.generate_completion(prompt="Predict merge status: ...", context={"diff": "..."})
  ```

---

## ML Explainer

### `get_global_feature_importance`
- **Location**: `src/explainability/ml_explainer.py`
- **Purpose**: Calculates feature importance percentages for Random Forest models and returns a ranked dataframe.
- **Parameters**: None.
- **Return Values**: `pd.DataFrame` containing `feature`, `importance`, `percentage`.
- **Dependencies**: `scikit-learn`, `pandas`.

---

## LLM Explainer

### `audit_llm_response`
- **Location**: `src/explainability/llm_explainer.py`
- **Purpose**: Audits an LLM completion payload for token counts, response latency, provider failover status, and decision extraction.
- **Parameters**: `llm_response_record` (`Dict[str, Any]`): LLM response dictionary.
- **Return Values**: `Dict[str, Any]` audit dictionary.
