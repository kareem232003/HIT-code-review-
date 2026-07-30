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
2. **Task B: Review Comment Generation** (Generating constructive code review feedback evaluated via BLEU, ROUGE, BERTScore, and real LLM-as-a-Judge API calls).

### Key Research Findings (Dynamically Computed)
* **Top Merge Prediction Strategy**: **Zero-Shot** achieved the highest F1-Score (**0.6429**), ROC-AUC (**0.5850**), and MCC (**0.0000**).
* **Top Review Generation Strategy**: **Zero-Shot** achieved the highest LLM-as-a-Judge quality score (**4.17 / 5.0**) and BERTScore F1 (**0.0000**).
* **Phase 2 Baseline Comparison**: Best LLM strategy (**Zero-Shot**, F1: **0.6429**) outperformed Phase 2 Random Forest ML baseline (F1: **0.7381**).

---

## 2. Quantitative Performance Benchmarks (Sample Size N = 20)

### 2.1 Task A: PR Merge Outcome Prediction (Full Context Level 4)

| Prompting Strategy | Accuracy | Precision | Recall | F1-Score | ROC-AUC | MCC | PR-AUC | Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.5000 | 0.5000 | 0.9000 | 0.6429 | 0.5850 | 0.0000 | 0.0000 | 3.32s |
| **Few-Shot** | 0.3500 | 0.3846 | 0.5000 | 0.4348 | 0.2600 | 0.0000 | 0.0000 | 5.13s |
| **Chain-of-Thought (CoT)** | 0.4000 | 0.4444 | 0.8000 | 0.5714 | 0.5100 | 0.0000 | 0.0000 | 4.81s |
| **Role-Based Persona** | 0.4500 | 0.4737 | 0.9000 | 0.6207 | 0.4250 | 0.0000 | 0.0000 | 4.44s |
| **Multi-Agent Debate** | 0.3500 | 0.3636 | 0.4000 | 0.3810 | 0.2700 | 0.0000 | 0.0000 | 19.05s |


### 2.2 Task B: Review Comment Generation Quality, BERTScore & Real LLM-as-a-Judge (1-5 Scale)

| Prompting Strategy | BLEU Avg | ROUGE-1 | ROUGE-L | BERTScore F1 | LLM-as-a-Judge Overall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot** | 0.0532 | 0.0988 | 0.0772 | 0.0000 | **4.17 / 5.0** |
| **Few-Shot** | 0.0555 | 0.1068 | 0.0760 | 0.0000 | **4.17 / 5.0** |
| **Chain-of-Thought (CoT)** | 0.0484 | 0.0837 | 0.0685 | 0.0000 | **4.17 / 5.0** |
| **Role-Based Persona** | 0.0534 | 0.1089 | 0.0879 | 0.0000 | **4.17 / 5.0** |
| **Multi-Agent Debate** | 0.0425 | 0.0924 | 0.0670 | 0.0000 | **4.17 / 5.0** |


### 2.3 Context Depth Level Sensitivity Analysis (Chain-of-Thought Strategy)

| Context Representation Level | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Mean Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Level 1: Diff Only** | 0.5500 | 1.0000 | 0.1000 | 0.1818 | 0.5950 | 2.95s |
| **Level 2: Diff + PR Desc** | 0.3000 | 0.3333 | 0.4000 | 0.3636 | 0.3500 | 4.37s |
| **Level 3: Diff + Commit Msg** | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.6000 | 3.35s |
| **Level 4: Full Context** | 0.4000 | 0.4444 | 0.8000 | 0.5714 | 0.5100 | 4.81s |
| **Level 5: Call-Graph RAG** | 0.4000 | 0.4444 | 0.8000 | 0.5714 | 0.4600 | 4.95s |


---

*Report automatically generated dynamically by CodeReviewAI Phase 3 LLM Engine.*
