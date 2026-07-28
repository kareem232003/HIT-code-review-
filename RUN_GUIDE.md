# RUN GUIDE - Intelligent Software Engineering AI Code Review Analysis Platform

Welcome to the **Run Guide** for `CodeReviewAI`. This document provides a complete, step-by-step walkthrough to setup, run, test, and analyze the platform.

---

## 1. Environment Setup

### Step 1.1: Activate Virtual Environment
Open your terminal inside `f:\Projects\Python\China code review` and activate the virtual environment:

**PowerShell (Windows)**:
```powershell
.\venv\Scripts\Activate.ps1
```

**Command Prompt (cmd)**:
```cmd
venv\Scripts\activate.bat
```

### Step 1.2: Install / Update Dependencies
To ensure all required libraries (including `shap`, `lime`, `tree-sitter`, `groq`, `openai`, `tqdm`, `jupyter`) are installed:

```bash
pip install -r requirements.txt
```

---

## 2. API Credentials Configuration

Create or update the `.env` file in the project root (`f:\Projects\Python\China code review\.env`):

```env
# GitHub Personal Access Token (Required for Phase 1 GraphQL data collection)
GITHUB_TOKEN=your_github_personal_access_token_here

# Groq API Key (Primary LLM Provider for Phases 3 & 4)
GROQ_API_KEY=your_groq_api_key_here

# OpenRouter API Key (Backup LLM Provider for automatic failover)
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

> **Note**: If `GROQ_API_KEY` or `OPENROUTER_API_KEY` are not set, the platform will safely operate in **Mock/Fallback Mode** for offline testing without crashing.

---

## 3. Running Unit Tests

Run the unit test suite to verify database initialization, GraphQL collectors, LLM failover, and feature extraction:

```bash
python -m unittest discover tests
```

Or, if `pytest` is installed in your environment:
```bash
pytest tests/
```

---

## 4. Running the Main CLI Pipeline (`main.py`)

You can execute the entire pipeline or individual research phases via `main.py`:

### Execute All Phases (End-to-End)
```bash
python main.py --phase all
```

### Execute Phase 1: GitHub Data Collection via GraphQL API
Finds candidate open-source repositories and extracts PRs, commits, reviews, comments, and AI tags. Saves output to `data/repository_candidates.json` and `database/code_review.db`.
```bash
python main.py --phase 1
```

### Execute Phase 2: Feature Extraction & ML Experiments
Parses AST node counts, CFG graph complexity, modification metrics, and textual lengths, saving the dataset to `data/features/ml_dataset.parquet`.
```bash
python main.py --phase 2
```

### Execute Phase 3: LLM Code Review for Human Code
Evaluates LLM merge predictions and code review comments using Groq (or OpenRouter backup) on human-written PRs.
```bash
python main.py --phase 3
```

### Execute Phase 4: Enhanced LLM Review for AI Code
Evaluates LLM performance under augmented software engineering contexts on AI-generated PRs.
```bash
python main.py --phase 4
```

---

## 5. Running Interactive Research Notebooks (`notebooks/`)

Launch Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```
Or:
```bash
jupyter lab
```

Navigate to `notebooks/` and run the research notebooks sequentially:

1. **`01_data_collection.ipynb`**: Demonstrates GraphQL repository discovery and PR dataset mining.
2. **`02_EDA.ipynb`**: Exploratory Data Analysis (merge rates, PR size distributions, reviewer workloads, AI PR detection).
3. **`03_feature_engineering.ipynb`**: AST node counting (`tree-sitter`) and CFG graph generation (`networkx`).
4. **`04_ML_experiments.ipynb`**: Trains Random Forest, SVM, and Logistic Regression models with feature importance visualizations.
5. **`05_LLM_experiments.ipynb`**: Runs LLM code review experiments across 4 context granularities and prompt strategies.

---

## 6. Transparency, Explainability & Audit Logs

### System Logging
All network events, GraphQL rate limits, checkpoint updates, and LLM failover logs are recorded in real-time at:
```
logs/collection.log
```

### Resumable Checkpoints
If data collection stops unexpectedly, the collector resumes seamlessly from:
```
checkpoints/<repo_owner>_<repo_name>_checkpoint.json
```

### Raw Data Immutability
All raw GraphQL API responses are stored without modification under:
```
data/raw/
```

### LLM Response Audit Artifacts
Every LLM prompt execution, context object, provider failover status, latency, and token count is saved to:
```
data/llm/
```

### Explainability Engine Usage
Import the explainability tools in your scripts or notebooks:

```python
from src.explainability.ml_explainer import MLExplainer
from src.explainability.llm_explainer import LLMExplainer

# 1. ML Feature Transparency
explainer = MLExplainer(model=rf_model, feature_names=feature_cols)
importance_df = explainer.get_global_feature_importance()
print(importance_df)

# 2. LLM Execution Audit Report
audit_report = LLMExplainer.audit_llm_response(llm_response)
markdown_report = LLMExplainer.generate_transparency_markdown_report(audit_report)
print(markdown_report)
```

---

## 7. Troubleshooting

- **Rate Limit Hit on GitHub API**: The client automatically pauses until `X-RateLimit-Reset`. Ensure your `GITHUB_TOKEN` in `.env` is valid.
- **Groq API Fails**: The system automatically switches to OpenRouter. If both fail, it logs the exception and returns a structured mock response so your pipeline never crashes.
- **Database Reset**: To re-initialize the database, delete `database/code_review.db` and run `python main.py --phase 1`.
