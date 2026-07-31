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
- [PR Analysis Backend API (`backend/main.py`)](#pr-analysis-backend-api)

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

## Feature Extraction

### `compute_ast_features`
- **Location**: `src/features/extraction.py`
- **Purpose**: Parses Python code diff snippets using `ast` / `tree-sitter` fallback to extract total node count and maximum AST tree depth.
- **Parameters**:
  - `code_snippet` (`str`): Python code string.
- **Return Values**: `Dict[str, int]` containing `ast_node_count` and `ast_depth`.
- **Dependencies**: `ast`.
- **Example Usage**:
  ```python
  stats = compute_ast_features("def add(a, b):\n return a + b\n")
  ```

### `compute_cfg_features`
- **Location**: `src/features/extraction.py`
- **Purpose**: Constructs a Control Flow Graph (CFG) using `networkx` to calculate nodes, edges, and cyclomatic graph complexity.
- **Parameters**:
  - `code_snippet` (`str`): Code snippet string.
- **Return Values**: `Dict[str, int]` containing `cfg_node_count`, `cfg_edge_count`, `cfg_complexity`.
- **Dependencies**: `networkx`.

### `build_feature_dataframe`
- **Location**: `src/features/extraction.py`
- **Purpose**: Transforms raw PR records into a 19-dimensional tabular DataFrame with AST, CFG, modification, textual, and indicator features.
- **Parameters**:
  - `pr_records` (`List[Dict[str, Any]]`): List of pull request record dictionaries.
- **Return Values**: `pd.DataFrame`.

---

## ML Trainer & Pipeline

### `run_training_pipeline`
- **Location**: `src/phase2_ml/trainer.py`
- **Purpose**: Loads feature vectors, filters human-written PRs, trains Random Forest, SVM, and Logistic Regression models, evaluates baseline performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC), computes explainability rankings, generates 5 statistical plots, and exports the complete deliverables package to `phase_2_deliverables/`.
- **Parameters**:
  - `filter_human_only` (`bool`): Whether to filter out AI-generated PRs (default `True`).
- **Return Values**: `Dict[str, Any]` metrics evaluation dictionary.

---

## ML Explainer

### `get_global_feature_importance`
- **Location**: `src/explainability/ml_explainer.py`
- **Purpose**: Calculates Random Forest Gini feature importances and returns a ranked dataframe with percentage weights.
- **Parameters**: None.
- **Return Values**: `pd.DataFrame` containing `feature`, `importance`, `percentage`.
- **Dependencies**: `scikit-learn`, `pandas`.

### `explain_pr_prediction`
- **Location**: `src/explainability/ml_explainer.py`
- **Purpose**: Provides local instance transparency explanation for a single PR feature vector, identifying top positive and penalizing driving features.
- **Parameters**:
  - `pr_features` (`Dict[str, float]`): Single PR feature dictionary.
- **Return Values**: `Dict[str, Any]` containing `prediction`, `merge_probability`, `top_driving_feature`, `top_positive_features`, `top_negative_features`, `feature_contributions`, `transparency_notes`.

### `generate_local_explanation_plot`
- **Location**: `src/explainability/ml_explainer.py`
- **Purpose**: Renders and saves a horizontal waterfall feature impact plot for a single PR instance.
- **Parameters**:
  - `pr_features` (`Dict[str, float]`): PR feature dictionary.
  - `output_path` (`str`): Target PNG file path.
- **Return Values**: `str` file path.

---

## LLM Explainer

### `audit_llm_response`
- **Location**: `src/explainability/llm_explainer.py`
- **Purpose**: Audits an LLM completion payload for token counts, response latency, provider failover status, and decision extraction.
- **Parameters**: `llm_response_record` (`Dict[str, Any]`): LLM response dictionary.
- **Return Values**: `Dict[str, Any]` audit dictionary.

---

## PR Analysis Backend API

### `analyze_pr`
- **Location**: `backend/main.py`
- **Purpose**: Primary FastAPI endpoint (`POST /api/analyze-pr`) executing end-to-end PR analysis pipeline: fetches PR metadata, extracts 34 AST/CFG/Diff features, predicts merge status via Random Forest model, computes feature attributions, generates LLM code review, and saves result to SQLite.
- **Parameters**:
  - `req` (`PRAnalysisRequest`): Request payload containing `repo_url` and `pr_number`.
- **Return Values**: `PRAnalysisResponse` containing PR summary, model decision & confidence %, explainability drivers, AI code review, and timestamp.

### `list_history`
- **Location**: `backend/main.py`
- **Purpose**: Endpoint (`GET /api/history`) serving historical PR analysis records from SQLite `app_history.db`.
- **Parameters**:
  - `limit` (`int`): Maximum records to retrieve (default `20`).
- **Return Values**: `List[Dict[str, Any]]` list of past analyses.

### `save_analysis`
- **Location**: `backend/db.py`
- **Purpose**: Inserts completed PR analysis payload into SQLite database table `pr_analyses`.
- **Parameters**: `record` (`Dict[str, Any]`): Analysis record dictionary.
- **Return Values**: `int` (Inserted primary key ID).


