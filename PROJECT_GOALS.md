# PROJECT GOALS - Intelligent Software Engineering AI Code Review Analysis Platform

This document defines the research goals, experimental phases, expected outcomes, and evaluation criteria for `CodeReviewAI`.

---

## Overall Goal

To design and build a research-grade, production-quality AI software engineering data mining and evaluation platform that collects, parses, structures, and analyzes GitHub repository code reviews, ML feature representations, and Large Language Model (LLM) review performance.

---

## Phase Goals & Outcomes

### Phase 1: GitHub Data Collection & Exploratory Data Analysis (EDA)
- **Goal**: Implement repository discovery and pull request data extraction via GitHub GraphQL API.
- **Targets**: Extract 300 PRs per repository across 5 large open-source projects (total 1,500 PRs), saving raw responses to `data/raw/` and relational records to `database/code_review.db`.
- **EDA Analysis**:
  - PR Merge Rate & PR size vs merge probability.
  - Review comment distribution, reviewer workload, and label distribution.
  - Identification of AI-generated PRs (commit signatures, bot tags) and AI reviewers.
  - Interactive visualization charts (bar charts, pie charts, histograms).

### Phase 2: Feature Engineering & Machine Learning Baseline
- **Goal**: Filter human-written PRs and extract structural, modification, and textual feature vectors.
- **Targets**: Build AST (`tree-sitter`) node counts and CFG (`networkx`) representations. Store feature matrix to `data/features/ml_dataset.parquet`.
- **ML Models**: Train Support Vector Machines (SVM), Random Forests, and Logistic Regression models to predict PR Merge Status.
- **Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Random Forest Feature Importance ranking.

### Phase 3: LLM-Based Code Review Experiments (Human-Written Code)
- **Goal**: Evaluate zero-shot, few-shot, Chain-of-Thought (CoT), and role-based prompts across 4 context levels (Diff only, Diff + PR Desc, Diff + Commit Msg, Full Context).
- **LLM Infrastructure**: Primary provider Groq API with failover backup OpenRouter API.
- **Tasks**:
  1. **Merge Prediction**: Binary outcome prediction + reasoning.
  2. **Review Comment Generation**: Code review suggestion generation.
- **Evaluation**: Accuracy, Precision, Recall, F1 (Merge Prediction), BLEU & ROUGE (Comment Generation), and Inference Time (seconds).

### Phase 4: AI Code Review Improvement & Evaluation (AI-Generated Code)
- **Goal**: Optimize software engineering context (repository-level context, call graphs, related functions, issue descriptions) and prompt optimization strategies (Self-Reflection, Multi-turn) for AI-generated code.
- **Targets**: Evaluate model accuracy and review comment quality on AI-generated PRs.
- **Comparative Analysis**: Comparative benchmark matrix across Phase 2 (ML), Phase 3 (LLM Human), and Phase 4 (LLM AI).

---

## Future Extensibility & Databricks Readiness

The pipeline architecture is designed with clean data abstraction layers (Raw JSON -> SQLite -> Parquet feature tables -> Model Evaluation), allowing seamless future migration to Delta Lake, PySpark, MLflow, and Databricks.
