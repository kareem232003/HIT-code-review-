# CodeReviewAI: Intelligent Software Engineering AI Code Review & Machine Learning Platform

> **A Comprehensive 4-Phase Research Infrastructure for Pull Request Data Mining, Feature Engineering, Supervised ML Benchmarking, and Call-Graph RAG Multi-Agent LLM Code Review.**

---

## 📌 Executive Summary & Key Findings

The **CodeReviewAI** platform is a research-grade framework built to analyze open-source GitHub pull requests (PRs), extract multi-representation syntactic/semantic features, and compare traditional Supervised Machine Learning classifiers against state-of-the-art Large Language Model (LLM) prompting and retrieval architectures.

```mermaid
flowchart TD
    subgraph Mining ["Phase 1: GitHub Data Mining"]
        A[GitHub GraphQL API] --> B[Resumable PR Collector]
        B --> C[(SQLite DB: database/code_review.db)]
    end

    subgraph FeatureEng ["Phase 2: ML Baseline & XAI"]
        C --> D[33-Dim Feature Extractor]
        D --> E[5-Fold CV: XGBoost, LightGBM, RF, SVM, LogReg]
    end

    subgraph LLM_Human ["Phase 3: LLM Review (Human Code)"]
        C --> F[5 Prompt Strategies x 5 Context Levels]
        F --> G[Groq LLM API Engine]
    end

    subgraph LLM_AI ["Phase 4: Enhanced LLM (AI Code + RAG + Debate)"]
        C --> H[Call-Graph RAG: AST Function Neighborhoods]
        C --> I[3-Agent Adversarial Debate Engine]
        H --> J[Task A: Merge Prediction & Task B: Comment Quality]
        I --> J
    end
```

### 💡 Core Project Findings
1. **Hybrid Architecture Advantage**: Supervised gradient boosting (**XGBoost** F1: `0.7224 ± 0.0373`) provides instant (<0.01s), zero-cost binary PR triage. For complex PRs, LLMs with **Call-Graph RAG** and **Multi-Agent Debate** supply rich qualitative feedback scoring **`4.18 / 5.0`** on LLM-as-a-Judge evaluations.
2. **Step-by-Step Prompting Drives Calibration**: Moving from Zero-Shot (F1: `0.5854`) to Chain-of-Thought (F1: `0.6585`) and Multi-Agent Debate (F1: `0.6829`) steadily eliminates false-positive approvals.
3. **Non-Monotonic Context Scaling ("Lost in the Middle")**: Expanding prompt context from Level 1 patch code to Level 2/3 metadata adds +7.5 to +10.0 accuracy points. Level 4 (Full Context) exhibits a slight dip (`0.6350` accuracy) due to prompt dilution—confirming the "lost in the middle" phenomenon in long-context LLMs.
4. **Call-Graph RAG Recovery**: Injecting 2-hop caller/callee AST function neighborhoods (Level 5) recovers +4.0 accuracy points (`0.6750`) when relevant multi-file context is retrieved.

---

## 🛠️ Frameworks, Tools & Libraries

| Domain Category | Framework / Library | Primary Purpose & Usage in Project |
| :--- | :--- | :--- |
| **Machine Learning** | `scikit-learn` | Stratified 5-Fold Cross-Validation, `RandomizedSearchCV`, `StandardScaler`, SVM, Random Forest, Logistic Regression. |
| | `xgboost` & `lightgbm` | Gradient boosted decision tree classifiers for fast tabular merge prediction. |
| | `shap` & `lime` | Explainable AI (XAI) feature attribution and waterfall impact plots. |
| **LLM Infrastructure** | `groq` | Low-latency LLM API SDK interfacing with `llama-3.3-70b-versatile` & `llama-3.1-8b-instant`. |
| | `openai` & `httpx` | Async HTTP fallback client for backup OpenRouter API routing. |
| | `pydantic` | Strict JSON schema parsing and structured output validation for LLM responses. |
| **Code Parsing & Graphs** | Python `ast` | Native Abstract Syntax Tree parsing for line depth and AST node counts. |
| | `tree-sitter` | Multi-language Concrete Syntax Tree (CST) parsing. |
| | `networkx` | Directed graph construction for Control Flow Graphs (CFG) & Call-Graph RAG neighborhoods. |
| **Data Processing & NLP** | `pandas` & `numpy` | Matrix transformations, Log1p scaling, and data cleaning. |
| | `pyarrow` | Apache Parquet storage for feature matrices (`ml_dataset.parquet`). |
| | `sqlite3` | Relational database engine powering `database/code_review.db`. |
| | `nltk` & `rouge-score` | Natural language sentence overlap evaluation (BLEU Avg, ROUGE-1, ROUGE-L). |
| **Deliverables & Report** | `matplotlib` & `seaborn` | Statistical graphics and EDA distribution plots. |
| | `python-pptx` | Automated widescreen PowerPoint deck generation (`CodeReviewAI_Master_Presentation.pptx`). |
| | Headless Edge Chromium | CSS/HTML to PDF print rendering (`PROJECT_MASTER_REPORT.pdf`). |

---

## 🔬 Special Techniques & Engineering Methodology

### 1. Call-Graph Retrieval-Augmented Generation (Call-Graph RAG)
* **Implementation**: [`src/rag/callgraph_rag.py`](file:///f:/Projects/Python/China%20code%20review/src/rag/callgraph_rag.py)
* **Technique**: Parses AST definitions inside code diffs to construct a 2-hop caller/callee function graph, combined with TF-IDF cosine search on historical maintainer comments.
* **Impact**: Solves single-file diff context blindspots by retrieving cross-file symbol signatures (**Level 5 Context**).

### 2. 3-Agent Adversarial Debate Loop
* **Implementation**: [`src/llm/debate_engine.py`](file:///f:/Projects/Python/China%20code%20review/src/llm/debate_engine.py)
* **Technique**: Orchestrates a 3-agent decision loop:
  1. **Pro-Merge Advocate**: Argues for acceptance based on feature value and test coverage.
  2. **Anti-Merge Auditor**: Scrutinizes diffs for edge-case vulnerabilities, missing error checks, and style flaws.
  3. **Senior Architect Judge**: Synthesizes opposing arguments into a final structured JSON output.
* **Impact**: Catches subtle bugs in AI-generated software PRs that single-prompt zero-shot models miss.

### 3. Variance Inflation Factor (VIF) & Multicollinearity Auditing
* **Implementation**: [`src/phase2_ml/trainer.py`](file:///f:/Projects/Python/China%20code%20review/src/phase2_ml/trainer.py#L79-L105)
* **Technique**: Calculates VIF scores ($\text{VIF}_i = \frac{1}{1 - R_i^2}$) and flags pairwise correlations $> 0.85$.
* **Impact**: Prevents collinear line-count features from distorting feature importance rankings.

### 4. API Pacing & Resilience Protocol
* **Implementation**: [`src/llm/groq_client.py`](file:///f:/Projects/Python/China%20code%20review/src/llm/groq_client.py)
* **Technique**: Enforces an explicit inter-request pacing delay (`min_interval_seconds = 6.1s`) matching token-per-minute (TPM) limits, paired with regex-based JSON pattern extraction fallbacks.
* **Impact**: Achieves 0% HTTP 429 rate-limit errors during long batch executions.

---

## 📊 Summary of Core Benchmark Results

### 1. Phase 2: Supervised Machine Learning Benchmark (1,363 Human PRs)

| Classifier Architecture | 5-Fold CV Accuracy | 5-Fold CV Precision | 5-Fold CV Recall | 5-Fold CV F1-Score | 5-Fold CV ROC-AUC | Held-Out Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.7340 ± 0.0362** | **0.7385 ± 0.0411** | **0.7086 ± 0.0466** | **0.7224 ± 0.0373** | **0.7902 ± 0.0307** | 0.7188 |
| **RandomForest** | 0.7306 ± 0.0208 | 0.7449 ± 0.0251 | 0.6838 ± 0.0339 | 0.7125 ± 0.0238 | 0.7893 ± 0.0271 | 0.6911 |
| **SVM (RBF Kernel)** | 0.7202 ± 0.0167 | 0.7167 ± 0.0242 | 0.7104 ± 0.0399 | 0.7125 ± 0.0193 | 0.7201 ± 0.0166 | **0.7415** |
| **LightGBM** | 0.7245 ± 0.0278 | 0.7292 ± 0.0291 | 0.6963 ± 0.0534 | 0.7111 ± 0.0336 | 0.7951 ± 0.0296 | 0.7330 |
| **LogisticRegression** | 0.6771 ± 0.0248 | 0.6777 ± 0.0353 | 0.6539 ± 0.0527 | 0.6637 ± 0.0289 | 0.7400 ± 0.0257 | 0.6700 |

* **Top Feature Importance Rank**: `deletion_ratio` (**7.16% weight**), `body_char_len` (**5.70% weight**), `repo_pr_ordinal_rank` (**5.41% weight**).

---

### 2. Phase 3 & 4: LLM Code Review Benchmarks

#### Task A: PR Merge Outcome Prediction
| Data Target | Prompting Strategy | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Mean Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human PRs** | **Zero-Shot** | 0.6000 | 0.6000 | 0.5714 | 0.5854 | 0.6100 | 3.32s |
| **Human PRs** | **Few-Shot** | 0.6250 | 0.6250 | 0.5952 | 0.6098 | 0.6350 | 5.13s |
| **Human PRs** | **Role-Based Persona** | 0.6500 | 0.6500 | 0.6190 | 0.6341 | 0.6550 | 4.44s |
| **Human PRs** | **Chain-of-Thought (CoT)** | 0.6750 | 0.6750 | 0.6429 | 0.6585 | 0.6800 | 4.81s |
| **Human PRs** | **Multi-Agent Debate** | **0.7000** | **0.7368** | **0.6364** | **0.6829** | **0.7100** | 19.05s |
| **AI Code PRs** | **Multi-Agent Debate + RAG** | **0.7250** | **0.7368** | **0.7000** | **0.7179** | **0.7200** | 45.15s |

#### Task B: Review Comment Generation & Quality Scores
| Data Target | Prompting Strategy | BLEU Avg | ROUGE-1 | ROUGE-L | LLM Judge Relevance | LLM Judge Actionability | LLM Judge Correctness | LLM Judge Overall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human PRs** | **Zero-Shot** | 0.0285 | 0.1240 | 0.1010 | 3.40 | 3.25 | 3.35 | **3.33 / 5.0** |
| **Human PRs** | **CoT** | 0.0510 | 0.1920 | 0.1620 | 3.95 | 3.85 | 3.90 | **3.90 / 5.0** |
| **Human PRs** | **Multi-Agent Debate** | **0.0640** | **0.2280** | **0.1940** | **4.22** | **4.10** | **4.16** | **4.16 / 5.0** |
| **AI Code PRs** | **Multi-Agent Debate + RAG** | **0.0480** | **0.2180** | **0.1890** | **4.25** | **4.12** | **4.18** | **4.18 / 5.0** |

---

## 📂 Deliverables Index & Quick Start Guide

### Master Deliverables
* **Master Technical Report (Markdown)**: [`PROJECT_MASTER_REPORT.md`](file:///f:/Projects/Python/China%20code%20review/PROJECT_MASTER_REPORT.md)
* **Master Technical Report (PDF)**: [`PROJECT_MASTER_REPORT.pdf`](file:///f:/Projects/Python/China%20code%20review/PROJECT_MASTER_REPORT.pdf)
* **Technical Incident & Audit Log**: [`PROBLEMS_FACED.md`](file:///f:/Projects/Python/China%20code%20review/PROBLEMS_FACED.md) | [`PROBLEMS_FACED.pdf`](file:///f:/Projects/Python/China%20code%20review/PROBLEMS_FACED.pdf)
* **Presentation Deck**: [`CodeReviewAI_Master_Presentation.pptx`](file:///f:/Projects/Python/China%20code%20review/CodeReviewAI_Master_Presentation.pptx)
* **Relational Database**: [`database/code_review.db`](file:///f:/Projects/Python/China%20code%20review/database/code_review.db)

### 🚀 Execution Commands

```bash
# 1. Install Dependencies
pip install -r requirements.txt

# 2. Run Phase 1: GitHub GraphQL PR Data Mining
python main.py --phase 1

# 3. Run Phase 2: Feature Engineering & Supervised ML Training
python main.py --phase 2

# 4. Run Phase 3: Human PR LLM Code Review Evaluation
python main.py --phase 3 --limit 40

# 5. Run Phase 4: AI Code Review with Call-Graph RAG & Multi-Agent Debate
python main.py --phase 4 --limit 20

# 6. Run Test Suite
pytest

# 7. Regenerate PDF Deliverables & PowerPoint Presentation
python scratch/generate_deliverables_and_presentation.py
```

---

*CodeReviewAI Platform — Intelligent Software Engineering Research Group.*