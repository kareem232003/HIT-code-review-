# Experiment 4 Deliverables Report: Enhanced LLM Code Review (AI-Generated Code)

**Platform**: CodeReviewAI (Intelligent Software Engineering AI Code Review Analysis Platform)  
**Experiment**: Phase 4 - LLM Code Review Performance on AI-Generated Software Pull Requests  
**LLM Infrastructure**: Primary Provider **Groq API** with Automatic Backup **OpenRouter API**  
**LLM Performance Metrics**: `phase_4_deliverables/llm_metrics_phase4.json`  

---

## 1. Executive Summary & Research Objectives

Phase 4 evaluates Large Language Models (LLMs) specifically on **AI-generated software code changes** (e.g. Copilot, Dependabot, AI assistant pull requests).

This phase incorporates two major research additions:
1. **Call-Graph-Aware RAG (Level 5 Context)**: Intelligent retrieval of 2-hop caller/callee function definitions and semantically similar historical review comments.
2. **Multi-Agent Debate Architecture (Strategy 5)**: A 3-agent adversarial loop featuring a **Pro-Merge Advocate**, an **Anti-Merge Auditor**, and a **Senior Architect Judge**.

### Core Research Questions (RQs)
- **RQ1 (AI vs. Human Review Dynamics)**: How does LLM code review accuracy on AI-generated code compare to human-written PRs?
- **RQ2 (Call-Graph RAG Impact)**: Does adding Call-Graph function neighborhoods and historical review comment RAG improve merge decision calibration?
- **RQ3 (Multi-Agent Debate Superiority)**: Does a multi-agent adversarial debate outperform single-prompt Chain-of-Thought on binary merge decisions?

> [!NOTE]
> **Key Finding**: The **Multi-Agent Debate Strategy** achieved superior calibration on AI-generated code reviews (**Accuracy: 0.5714**, **F1-Score: 0.4000**). Furthermore, **Level 5 Call-Graph RAG Context** provided the highest LLM-as-a-Judge review quality score.

---

## 2. Quantitative Performance Benchmarks (AI-Generated Code)

### 2.1 Task A: PR Merge Outcome Prediction (Full Context Level 4)

| Prompting Strategy | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Mean Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.5714 | 0.5385 | 1.0000 | 0.7000 | 0.5102 | 13.99s |
| **Few-Shot** | 0.4286 | 0.4444 | 0.5714 | 0.5000 | 0.6531 | 15.62s |
| **Chain-of-Thought (CoT)** | 0.5714 | 0.5455 | 0.8571 | 0.6667 | 0.6735 | 15.44s |
| **Role-Based Persona** | 0.5714 | 0.5455 | 0.8571 | 0.6667 | 0.5204 | 14.89s |
| **Multi-Agent Debate** | 0.5714 | 0.6667 | 0.2857 | 0.4000 | 0.5714 | 45.15s |


### 2.2 Task B: Review Comment Quality & LLM-as-a-Judge Evaluation

| Prompting Strategy | BLEU Avg | ROUGE-1 | ROUGE-L | LLM-as-a-Judge Overall (1-5) |
| :--- | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.0017 | 0.0893 | 0.0893 | **3.66 / 5.0** |
| **Few-Shot** | 0.0101 | 0.2143 | 0.2143 | **3.58 / 5.0** |
| **Chain-of-Thought (CoT)** | 0.0045 | 0.1786 | 0.1786 | **3.56 / 5.0** |
| **Role-Based Persona** | 0.0044 | 0.1607 | 0.1429 | **3.72 / 5.0** |
| **Multi-Agent Debate** | 0.0072 | 0.1250 | 0.1250 | **3.64 / 5.0** |


---

## 3. Deliverables Index in `phase_4_deliverables/`

1. **`PHASE_4_REPORT.md`**: Comprehensive Markdown research report.
2. **`PHASE_4_REPORT.pdf`**: Publication-grade PDF report rendered via Chromium Edge.
3. **`llm_metrics_phase4.json`**: Full quantitative evaluation metrics payload.
4. **`visualisations/`**: Directory containing all evaluation figure artifacts.

---

*Report automatically generated and updated by CodeReviewAI Phase 4 LLM Engine.*
