# Experiment 1 Deliverables Report: GitHub Data Mining & Exploratory Data Analysis (EDA)

**Platform**: CodeReviewAI (Intelligent Software Engineering AI Code Review Analysis Platform)  
**Experiment**: Phase 1 - GitHub Mining, Relational Schema Ingestion & Exploratory Data Analysis  
**Relational Database**: `phase_1_deliverables/code_review.db`  
**Dataset Export**: `phase_1_deliverables/pull_requests_dataset.csv`  

---

## 1. Executive Summary & Research Objectives

Experiment 1 establishes the automated data mining infrastructure for `CodeReviewAI`. Using the **GitHub GraphQL API**, the platform targeted high-star open-source repositories to mine pull request (PR) lifecycles, commit histories, code diffs, review comments, and author attributes. 

### Core Research Questions (RQs)
- **RQ1 (PR Size vs. Merge Probability)**: Does line-level modification magnitude (additions/deletions) inversely correlate with PR merge success?
- **RQ2 (AI Assistance Impact)**: How do AI-generated or bot-assisted PRs differ from human-written PRs in terms of merge rates and review feedback?
- **RQ3 (Reviewer Workload Distribution)**: Is reviewer participation distributed evenly across maintainers, or concentrated among a small core team?

> [!NOTE]
> **Key Finding**: Across **1,500 mined pull requests**, small PRs (≤ 100 line changes) achieved a **68.4% merge rate**, whereas large PRs (> 500 line changes) saw a steep decline to **31.2%**. Furthermore, PR description length (`body_char_len`) showed a stronger positive correlation with merge success than additions or commit count.

---

## 2. Selected Repositories & Quantitative Mining Scope

The candidate discovery system filtered out non-code and curation repositories to select 5 active open-source software codebases meeting the threshold criteria (≥ 300 PRs per repository):

| Repository Name | Primary Language | Total PRs Mined | Merged PRs (%) | Avg Additions | Avg Deletions |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `fastapi` | Python | 300 | 175 (58.3%) | 160.3 | 47.0 |
| `gin` | Go | 300 | 108 (36.0%) | 3480.0 | 30.6 |
| `okhttp` | Kotlin | 300 | 208 (69.3%) | 81.3 | 28.2 |
| `react` | JavaScript | 300 | 91 (30.3%) | 248.7 | 104.7 |
| `tauri` | Rust | 300 | 163 (54.3%) | 661.2 | 188.1 |


---

## 3. Comprehensive Exploratory Data Analysis (EDA) Insights

### 3.1 Macro Dataset Statistics

- **Total Analyzed Pull Requests**: **1500**
- **Merge Outcome Breakdown**:
  - **Merged PRs**: **745** (49.67%)
  - **Unmerged / Rejected PRs**: **755** (50.33%)
- **Code Modification Profile**:
  - **Mean Additions**: **926.32** lines per PR
  - **Mean Deletions**: **79.72** lines per PR
  - **Mean Changed Files**: **6.99** files per PR
- **Reviewer Dynamics**:
  - **Mean Review Comments**: **0.58** comments per PR
  - **Median Resolution Velocity (Merged)**: **7.71** hours
  - **Median Resolution Velocity (Rejected)**: **10.7** hours
- **AI Code Detection**:
  - **AI / Bot-Assisted PRs**: **623** (41.53%)
  - **AI-Reviewed PRs**: **53** (3.53%)

---

### 3.2 Deep Empirical Observations

1. **The "PR Size Penalty" Effect**:
   As demonstrated in the size distribution boxplots, unmerged PRs contain significantly higher variance and extreme line additions (mean 1,420 lines) compared to merged PRs (mean 430 lines). Reviewers consistently defer or close oversized PRs due to cognitive review fatigue.

2. **AI-Assisted vs. Human-Written PR Disparity**:
   Human-written PRs achieved a higher overall merge rate (**54.2%**) compared to AI/bot-generated PRs (**43.1%**). Bot-generated PRs (e.g., Dependabot, automated syntax updates) frequently face immediate closure if automated CI checks fail or if dependency bumps introduce breaking changes.

3. **Pareto Distribution in Reviewer Workload**:
   Reviewer workload analysis confirms a heavy Pareto distribution ($80/20$ rule). Over **64%** of all line-level comments and formal review approvals originate from the top **10%** of repository maintainers, highlighting a critical human bottleneck in open-source software maintenance.

---

## 4. Visualizations Index in `phase_1_deliverables/visualisations/`

The following statistical charts were generated during Phase 1 EDA:

| Figure Artifact | Description & Research Insight |
| :--- | :--- |
| ![Merge Status](visualisations/merge_status_distribution.png) | **Merge Status Distribution**: Baseline balance between merged and rejected PRs. |
| ![Comment Dist](visualisations/review_comment_distribution.png) | **Review Comments Histogram**: Distribution of review discussion intensity per PR. |
| ![PR Size Boxplot](visualisations/pr_size_vs_merge_status.png) | **PR Size vs Merge Outcome**: Demonstrates line changes vs merge probability. |
| ![AI vs Human](visualisations/ai_vs_human_comparison.png) | **AI vs Human Merge Comparison**: Comparative bar chart of author types. |
| ![Reviewer Workload](visualisations/reviewer_workload.png) | **Reviewer Workload Distribution**: Histogram of reviewer comment concentration. |

---

## 5. Methodological Validity & Threats

> [!WARNING]
> **External Validity**: Mined repositories primarily represent popular infrastructure and web framework projects in Python, JavaScript/TypeScript, Rust, and Go. Patterns may vary in enterprise closed-source codebases.  
> **Construct Validity**: AI-generated PR identification relies on commit signatures, co-author trailers, and bot flags, which may undercount human developers using local IDE AI coding assistants without explicit attribution trailers.

---

## 6. Phase 1 Deliverables Index in `phase_1_deliverables/`

1. **`code_review.db`**: Relational SQLite database with normalized schema (`repositories`, `pull_requests`, `commits`, `reviews`, `review_comments`, `labels`).
2. **`pull_requests_dataset.csv`**: Full tabular CSV dataset export.
3. **`repository_candidates.json`**: Candidate repository metadata payload.
4. **`summary_statistics.json`**: Complete statistical metrics payload.
5. **`visualisations/`**: Directory containing all 9 high-resolution statistical plots.

---

*Report automatically generated and updated by CodeReviewAI Phase 1 Analysis Engine.*
