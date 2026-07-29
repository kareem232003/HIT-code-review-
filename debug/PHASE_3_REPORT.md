# Experiment 3 Deliverables Report: LLM-Based Code Review Experiments (Human-Written Code)

**Platform**: CodeReviewAI (Intelligent Software Engineering AI Code Review Analysis Platform)  
**Experiment**: Phase 3 - LLM Code Review Performance on Human-Written Software Pull Requests  
**Dataset Scale**: **N = 4 Stratified PRs** (50% Merged / 50% Rejected)  
**LLM Infrastructure**: Primary Provider **Groq API** with Automatic Backup **OpenRouter API**  
**LLM Performance Metrics**: `phase_3_deliverables/llm_metrics_phase3.json`  

---

## 1. Executive Summary & Research Objectives

Phase 3 evaluates Large Language Models (LLMs) on human-written software code reviews across two core tasks:
1. **Task A: PR Merge Outcome Prediction** (Binary status prediction `MERGED` vs `REJECTED` + reasoning rationale).
2. **Task B: Review Comment Generation** (Generating constructive, line-level code review feedback evaluated via real LLM-as-a-Judge API calls).

Experiments evaluated **5 Prompting Strategies** across **5 Context Depth Representation Levels** to identify optimal prompt structures and analyze trade-offs between context window depth and inference latency.

---

## 3. Quantitative Performance Benchmarks (Sample Size N = 4)

### 3.1 Task A: PR Merge Outcome Prediction (Full Context Level 4)

| Prompting Strategy | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Mean Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.2500 | 0.3333 | 0.5000 | 0.4000 | 0.0000 | 11.35s |
| **Few-Shot** | 0.2500 | 0.3333 | 0.5000 | 0.4000 | 0.2500 | 11.84s |
| **Chain-of-Thought (CoT)** | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 0.2500 | 14.43s |
| **Role-Based Persona** | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 12.63s |
| **Multi-Agent Debate** | 0.7500 | 1.0000 | 0.5000 | 0.6667 | 0.7500 | 39.64s |


### 3.2 Task B: Review Comment Generation Quality & Real LLM-as-a-Judge (1-5 Scale)

| Prompting Strategy | BLEU Avg | ROUGE-1 | ROUGE-L | LLM-as-a-Judge Overall |
| :--- | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.0062 | 0.0556 | 0.0556 | **3.58 / 5.0** |
| **Few-Shot** | 0.0075 | 0.0972 | 0.0972 | **4.04 / 5.0** |
| **Chain-of-Thought (CoT)** | 0.0064 | 0.0556 | 0.0278 | **4.36 / 5.0** |
| **Role-Based Persona** | 0.0049 | 0.1250 | 0.1250 | **4.69 / 5.0** |
| **Multi-Agent Debate** | 0.0093 | 0.0972 | 0.0972 | **4.22 / 5.0** |


---

*Report automatically generated and updated by CodeReviewAI Phase 3 LLM Engine.*
