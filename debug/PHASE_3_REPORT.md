# Experiment 3 Deliverables Report: LLM-Based Code Review Experiments (Human-Written Code)

**Platform**: CodeReviewAI (Intelligent Software Engineering AI Code Review Analysis Platform)  
**Experiment**: Phase 3 - LLM Code Review Performance on Human-Written Software Pull Requests  
**Dataset Scale**: **N = 20 Stratified PRs** (50% Merged / 50% Rejected)  
**LLM Infrastructure**: Primary Provider **Groq API** with Automatic Backup **OpenRouter API**  
**LLM Performance Metrics**: `phase_3_deliverables/llm_metrics_phase3.json`  

---

## 1. Executive Summary & Research Objectives

Phase 3 evaluates Large Language Models (LLMs) on human-written software code reviews across two core tasks:
1. **Task A: PR Merge Outcome Prediction** (Binary status prediction `MERGED` vs `REJECTED` + reasoning rationale).
2. **Task B: Review Comment Generation** (Generating constructive, line-level code review feedback evaluated via real LLM-as-a-Judge API calls).

Experiments evaluated **5 Prompting Strategies** across **5 Context Depth Representation Levels** to identify optimal prompt structures and analyze trade-offs between context window depth and inference latency.

---

## 3. Quantitative Performance Benchmarks (Sample Size N = 20)

### 3.1 Task A: PR Merge Outcome Prediction (Full Context Level 4)

| Prompting Strategy | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Mean Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.5000 | 0.5000 | 0.9000 | 0.6429 | 0.5850 | 3.32s |
| **Few-Shot** | 0.3500 | 0.3846 | 0.5000 | 0.4348 | 0.2600 | 5.13s |
| **Chain-of-Thought (CoT)** | 0.4000 | 0.4444 | 0.8000 | 0.5714 | 0.5100 | 4.81s |
| **Role-Based Persona** | 0.4500 | 0.4737 | 0.9000 | 0.6207 | 0.4250 | 4.44s |
| **Multi-Agent Debate** | 0.3500 | 0.3636 | 0.4000 | 0.3810 | 0.2700 | 19.05s |


### 3.2 Task B: Review Comment Generation Quality & Real LLM-as-a-Judge (1-5 Scale)

| Prompting Strategy | BLEU Avg | ROUGE-1 | ROUGE-L | LLM-as-a-Judge Overall |
| :--- | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.0532 | 0.0988 | 0.0772 | **4.17 / 5.0** |
| **Few-Shot** | 0.0555 | 0.1068 | 0.0760 | **4.17 / 5.0** |
| **Chain-of-Thought (CoT)** | 0.0484 | 0.0837 | 0.0685 | **4.17 / 5.0** |
| **Role-Based Persona** | 0.0534 | 0.1089 | 0.0879 | **4.17 / 5.0** |
| **Multi-Agent Debate** | 0.0425 | 0.0924 | 0.0670 | **4.17 / 5.0** |


---

*Report automatically generated and updated by CodeReviewAI Phase 3 LLM Engine.*
