# Experiment 4 Deliverables Report: Enhanced LLM Code Review (AI-Generated Code)

**Platform**: CodeReviewAI (Intelligent Software Engineering AI Code Review Analysis Platform)  
**Experiment**: Phase 4 - LLM Code Review Performance on AI-Generated Software Pull Requests  
**Dataset Scale**: **N = 4 Stratified AI PRs** (50% Merged / 50% Rejected)  
**LLM Infrastructure**: Primary Provider **Groq API** with Automatic Backup **OpenRouter API**  
**LLM Performance Metrics**: `phase_4_deliverables/llm_metrics_phase4.json`  

---

## 1. Executive Summary & Research Objectives

Phase 4 evaluates Large Language Models (LLMs) specifically on **AI-generated software code changes** (e.g. Copilot, Dependabot, AI assistant pull requests).

This phase incorporates two major research additions:
1. **Call-Graph-Aware RAG (Level 5 Context)**: Intelligent retrieval of 2-hop caller/callee function definitions and semantically similar historical review comments.
2. **Multi-Agent Debate Architecture (Strategy 5)**: A 3-agent adversarial loop featuring a **Pro-Merge Advocate**, an **Anti-Merge Auditor**, and a **Senior Architect Judge**.

---

## 2. Quantitative Performance Benchmarks (AI-Generated Code, N = 4)

### 2.1 Task A: PR Merge Outcome Prediction (Full Context Level 4)

| Prompting Strategy | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Mean Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.2500 | 0.3333 | 0.5000 | 0.4000 | 0.5000 | 1.43s |
| **Few-Shot** | 0.2500 | 0.3333 | 0.5000 | 0.4000 | 0.3750 | 1.24s |
| **Chain-of-Thought (CoT)** | 0.2500 | 0.3333 | 0.5000 | 0.4000 | 0.1250 | 1.48s |
| **Role-Based Persona** | 0.2500 | 0.3333 | 0.5000 | 0.4000 | 0.2500 | 2.70s |
| **Multi-Agent Debate** | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 28.51s |


### 2.2 Task B: Review Comment Quality & Real LLM-as-a-Judge Evaluation (1-5 Scale)

| Prompting Strategy | BLEU Avg | ROUGE-1 | ROUGE-L | LLM-as-a-Judge Overall (1-5) |
| :--- | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.0170 | 0.0599 | 0.0366 | **2.67 / 5.0** |
| **Few-Shot** | 0.0188 | 0.0816 | 0.0366 | **2.41 / 5.0** |
| **Chain-of-Thought (CoT)** | 0.0261 | 0.1267 | 0.0538 | **3.17 / 5.0** |
| **Role-Based Persona** | 0.0202 | 0.0796 | 0.0428 | **3.73 / 5.0** |
| **Multi-Agent Debate** | 0.0042 | 0.0067 | 0.0004 | **4.26 / 5.0** |


---

*Report automatically generated and updated by CodeReviewAI Phase 4 LLM Engine.*
