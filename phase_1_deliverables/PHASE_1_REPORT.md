# Experiment 1 Deliverables Report: GitHub Data Mining & EDA

**Platform**: CodeReviewAI (Intelligent Software Engineering AI Code Review Analysis Platform)  
**Experiment**: Phase 1 - GitHub Data Mining & Exploratory Data Analysis  
**Database**: `phase_1_deliverables/code_review.db`  
**Dataset Export**: `phase_1_deliverables/pull_requests_dataset.csv`  

---

## 1. Overview & Objectives

Experiment 1 focuses on building an automated data acquisition system using the **GitHub GraphQL API** to mine high-star open-source software codebases, extract pull request (PR) lifecycle metadata, commit histories, review comments, and reviewer workloads, and perform Exploratory Data Analysis (EDA).

---

## 2. Selected Repositories & Mining Scope

The candidate discovery system filtered out non-code / markdown list repositories to select 5 active open-source software codebases meeting the criteria ($\ge 300$ PRs per repository):

| Repository | Owner | Language | Total PRs Mined | Merged PRs | Avg Additions | Avg Deletions |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `square/okhttp` | square | Code | 300 | 208 | 81.3 | 28.18 |
| `facebook/react` | facebook | Code | 300 | 91 | 248.74 | 104.69 |
| `fastapi/fastapi` | fastapi | Code | 300 | 175 | 160.32 | 47.0 |
| `tauri-apps/tauri` | tauri-apps | Code | 300 | 163 | 661.22 | 188.11 |
| `gin-gonic/gin` | gin-gonic | Code | 300 | 108 | 3480.03 | 30.64 |


---

## 3. Quantitative Summary Statistics

* **Total Pull Requests Analyzed**: **1500**
* **PR Merge Outcome**:
  * **Merged PRs**: **745** (49.67%)
  * **Unmerged / Rejected PRs**: **755** (50.33%)
* **Code Modifications**:
  * **Average Additions**: 926.32 lines
  * **Average Deletions**: 79.72 lines
  * **Average Changed Files**: 6.99 files per PR
* **Code Review & Feedback**:
  * **Average Review Comments**: 0.58 comments per PR
* **AI Assistance Detection**:
  * **AI-Generated PRs Identified**: **623** (41.53%)
  * **AI-Reviewed PRs Identified**: **53** (3.53%)

---

## 4. Deliverables Index in `phase_1_deliverables/`

1. **`code_review.db`**: Relational SQLite database with normalized schema (`repositories`, `pull_requests`, `commits`, `reviews`, `review_comments`, `labels`).
2. **`pull_requests_dataset.csv`**: Full tabular CSV dataset export.
3. **`repository_candidates.json`**: Filtered candidate repository metadata.
4. **`summary_statistics.json`**: Complete metrics payload.
5. **`visualisations/`**:
   * `merge_status_distribution.png`: Merge probability distribution chart.
   * `review_comment_distribution.png`: Histogram of review comment count per PR.
   * `pr_size_vs_merge_status.png`: Boxplot showing PR size (line changes) vs merge status.
   * `ai_vs_human_comparison.png`: Comparison bar chart of AI-assisted vs human PR merge rates.
   * `reviewer_workload.png`: Reviewer distribution histogram.

---

*Report generated automatically by CodeReviewAI Phase 1 Pipeline.*
