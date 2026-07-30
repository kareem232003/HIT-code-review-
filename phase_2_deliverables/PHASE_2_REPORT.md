# Experiment 2 Deliverables Report: Feature Engineering & ML Baseline Model Training

**Platform**: CodeReviewAI (Intelligent Software Engineering AI Code Review Analysis Platform)  
**Experiment**: Phase 2 - Feature Engineering, Stratified 5-Fold CV, Gradient Boosting & Model Explainability  
**Feature Dataset Parquet**: `phase_2_deliverables/ml_dataset.parquet`  
**Feature Dataset CSV Export**: `phase_2_deliverables/ml_dataset.csv`  
**ML Performance Metrics**: `phase_2_deliverables/ml_metrics.json`  

---

## 1. Executive Summary & Core Research Questions

Phase 2 transitions `CodeReviewAI` from raw data acquisition to multi-representation feature engineering, gradient boosting ensemble modeling, Stratified 5-Fold Cross-Validation, and Explainable AI (XAI) feature attribution. By isolating **1363** human-written pull request records across repositories, this experiment evaluates 5 machine learning architectures in predicting PR merge success (Merged vs Rejected).

### Primary Research Questions (RQs)
- **RQ1 (Predictive Capability & Boosting Advantage)**: Do non-linear gradient boosting ensembles (XGBoost, LightGBM) outperform traditional classifiers (Random Forest, SVM, Logistic Regression) under Stratified 5-Fold CV?
- **RQ2 (Repository & Engineered Signal Dominance)**: How much predictive power do repository signals (`repository_id`, `repo_pr_ordinal_rank`) and domain ratios (`doc_to_code_ratio`, `ast_density`, `deletion_ratio`) add over raw line counts?
- **RQ3 (Model Interpretability & Auditability)**: How transparent are model decisions when audited via global feature importance rankings, VIF multicollinearity checks, and local attributions?

> [!NOTE]
> **Key Finding**: The **XGBoost Classifier** achieved the highest overall cross-validation benchmark (**CV Accuracy: 0.7340 ± 0.0362**, **CV F1-Score: 0.7224 ± 0.0373**, **CV ROC-AUC: 0.7902 ± 0.0307**). Incorporating repository signals and engineered ratio features dramatically improved precision and recall stability over the single 80/20 baseline split.

---

## 2. Feature Extraction & Engineering Architecture

The enhanced feature extraction layer (`src/features/extraction.py`) constructs a **33-dimensional feature vector** for each pull request:

| Feature Category | Features Included | Description & Formulation |
| :--- | :--- | :--- |
| **Structural AST & CFG** | `ast_node_count`, `ast_depth`, `cfg_node_count`, `cfg_edge_count`, `cfg_complexity` | Syntactic AST nodes/depth & NetworkX CFG complexity metrics. |
| **Code Modification** | `additions`, `deletions`, `changed_files`, `total_changes`, `deletion_ratio` | Line modification metrics & refactoring ratio (`deletions / (total_changes + 1)`). |
| **Textual Quality** | `title_char_len`, `body_char_len`, `commit_msg_char_len`, word counts | Description length and textual metadata. |
| **Intent Keywords** | `has_fix`, `has_test`, `has_refactor` | Binary indicators for bug fix, testing, or refactoring keywords. |
| **Repository Signal** | `repo_*` (One-hot encoded), `repo_pr_ordinal_rank` | Leak-free repository dummy indicators & PR ordinal rank in repository timeline. |
| **Engineered Ratios** | `avg_change_per_file`, `doc_to_code_ratio`, `commit_to_body_ratio`, `ast_density`, `cfg_density`, `fix_deletion_interaction` | Domain ratios & complexity per line changed (`ast_node_count / (total_changes + 1)`). |
| **Log1p Transformations** | `log_additions`, `log_deletions`, `log_total_changes`, `log_ast_node_count`, `log_cfg_node_count`, `log_body_char_len`, etc. | Natural log transformations ($ln(x + 1)$) to stabilize heavy-tailed count distributions. |

---

## 3. Supervised Machine Learning Benchmark Comparison

5 representative classifier architectures were tuned via `RandomizedSearchCV` and evaluated using **Stratified 5-Fold Cross-Validation** (85% train split) plus an isolated **15% Held-Out Test Set**:

### 3.1 Stratified 5-Fold Cross-Validation Performance Summary

| Classifier Architecture | CV Accuracy (Mean ± Std) | CV Precision (Mean ± Std) | CV Recall (Mean ± Std) | CV F1-Score (Mean ± Std) | CV ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** | 0.7306 ± 0.0208 | 0.7449 ± 0.0251 | 0.6838 ± 0.0339 | 0.7125 ± 0.0238 | 0.7893 ± 0.0271 |
| **SVM** | 0.7202 ± 0.0167 | 0.7167 ± 0.0242 | 0.7104 ± 0.0399 | 0.7125 ± 0.0193 | 0.7201 ± 0.0166 |
| **LogisticRegression** | 0.6771 ± 0.0248 | 0.6777 ± 0.0353 | 0.6539 ± 0.0527 | 0.6637 ± 0.0289 | 0.7400 ± 0.0257 |
| **XGBoost** | 0.7340 ± 0.0362 | 0.7385 ± 0.0411 | 0.7086 ± 0.0466 | 0.7224 ± 0.0373 | 0.7902 ± 0.0307 |
| **LightGBM** | 0.7245 ± 0.0278 | 0.7292 ± 0.0291 | 0.6963 ± 0.0534 | 0.7111 ± 0.0336 | 0.7951 ± 0.0296 |


### 3.2 Performance on Isolated 15% Held-Out Test Set

| Classifier Architecture | Held-Out Accuracy | Held-Out Precision | Held-Out Recall | Held-Out F1-Score | Held-Out ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** | 0.7122 | 0.7253 | 0.6600 | 0.6911 | 0.8054 |
| **SVM** | 0.7415 | 0.7238 | 0.7600 | 0.7415 | 0.7905 |
| **LogisticRegression** | 0.6780 | 0.6700 | 0.6700 | 0.6700 | 0.7529 |
| **XGBoost** | 0.7366 | 0.7500 | 0.6900 | 0.7188 | 0.8165 |
| **LightGBM** | 0.7512 | 0.7692 | 0.7000 | 0.7330 | 0.8049 |


### 3.3 Best Hyperparameters Found via RandomizedSearchCV

| Classifier Architecture | Best Hyperparameters Configured |
| :--- | :--- |
| **RandomForest** | `n_estimators=100`, `min_samples_split=2`, `min_samples_leaf=2`, `max_depth=None` |
| **SVM** | `kernel=rbf`, `gamma=scale`, `C=10.0` |
| **LogisticRegression** | `solver=liblinear`, `penalty=l2`, `C=0.1` |
| **XGBoost** | `subsample=0.7`, `n_estimators=50`, `max_depth=7`, `learning_rate=0.1`, `colsample_bytree=0.8` |
| **LightGBM** | `num_leaves=15`, `n_estimators=200`, `min_child_samples=20`, `max_depth=10`, `learning_rate=0.05` |


---

## 4. Multicollinearity & Feature Correlation Analysis

To ensure linear model stability (Logistic Regression & SVM), Variance Inflation Factors (VIF) and pairwise correlations were computed for numeric features:

### 4.1 High Feature Correlation Pairs ($|r| > 0.85$)

| Feature 1 | Feature 2 | Absolute Correlation ($|r|$) | Remediation Strategy |
| :--- | :--- | :---: | :--- |
| `ast_node_count` | `cfg_node_count` | 0.9341 | L2 Regularization / Tree Invariance | 
| `ast_node_count` | `cfg_edge_count` | 0.9420 | L2 Regularization / Tree Invariance | 
| `cfg_node_count` | `cfg_edge_count` | 0.9983 | L2 Regularization / Tree Invariance | 
| `additions` | `total_changes` | 0.9618 | L2 Regularization / Tree Invariance | 
| `changed_files` | `total_changes` | 0.8574 | L2 Regularization / Tree Invariance | 
| `body_char_len` | `body_word_len` | 0.9480 | L2 Regularization / Tree Invariance | 
| `commit_msg_char_len` | `commit_msg_word_len` | 0.9888 | L2 Regularization / Tree Invariance | 
| `log_additions` | `log_total_changes` | 0.9711 | L2 Regularization / Tree Invariance | 


### 4.2 Variance Inflation Factor (VIF) Top Features

| Feature Name | VIF Score | Multicollinearity Risk Level |
| :--- | :---: | :--- |
| `log_cfg_edge_count` | 543.92 | High (VIF > 10) | 
| `log_cfg_node_count` | 368.50 | High (VIF > 10) | 
| `log_ast_node_count` | 141.76 | High (VIF > 10) | 
| `cfg_edge_count` | 100.00 | High (VIF > 10) | 
| `total_changes` | 100.00 | High (VIF > 10) | 
| `cfg_node_count` | 100.00 | High (VIF > 10) | 
| `deletions` | 100.00 | High (VIF > 10) | 
| `additions` | 100.00 | High (VIF > 10) | 


---

## 5. Explainable AI (XAI) & Feature Importance Analysis

### 5.1 Global Feature Importance Ranking (Top 10 Features)

| Rank | Feature Symbol | Importance Score | Relative Weight (%) | Category |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `deletion_ratio` | 0.0716 | 7.16% | Top Predictive Feature | 
| 2 | `body_char_len` | 0.0570 | 5.70% | Top Predictive Feature | 
| 3 | `repo_pr_ordinal_rank` | 0.0541 | 5.41% | Top Predictive Feature | 
| 4 | `log_body_char_len` | 0.0461 | 4.61% | Top Predictive Feature | 
| 5 | `body_word_len` | 0.0423 | 4.23% | Top Predictive Feature | 
| 6 | `title_char_len` | 0.0408 | 4.08% | Top Predictive Feature | 
| 7 | `commit_to_body_ratio` | 0.0400 | 4.00% | Top Predictive Feature | 
| 8 | `doc_to_code_ratio` | 0.0390 | 3.90% | Top Predictive Feature | 
| 9 | `commit_msg_char_len` | 0.0390 | 3.90% | Top Predictive Feature | 
| 10 | `title_word_len` | 0.0386 | 3.86% | Top Predictive Feature | 


### 5.2 Key Interpretability Takeaways

- **Top Feature Impact**:
  Feature `deletion_ratio` at **7.16%** and `body_char_len` at **5.70%** account for significant predictive weight.
- **Repository Signal Contribution**:
  Repository one-hot indicators and `repo_pr_ordinal_rank` capture base repository merge rate variance, confirming Phase 1 EDA findings.

---

### 5.3 Local PR Instance Audit Example

> **Audit Note**: "PR Merge Status predicted as MERGED (Probability: 58.31%). Primary driving feature is 'commit_msg_char_len'. Key positive influencers: commit_msg_char_len, body_char_len, commit_msg_word_len. Key penalizing influencers: ast_node_count."

---

## 6. Visualizations Index in `phase_2_deliverables/visualisations/`

| Figure Artifact | Description |
| :--- | :--- |
| ![Feature Importance](visualisations/feature_importance.png) | **Global Feature Importance**: Top 15 Random Forest Gini weights. |
| ![Model Comparison](visualisations/ml_model_comparison.png) | **5-Fold CV Comparison**: Bar plot comparing 5 models across 5 metrics. |
| ![ROC Curves](visualisations/roc_curves.png) | **Held-Out ROC Curves**: Receiver Operating Characteristic curves on 15% test set. |
| ![Confusion Matrices](visualisations/confusion_matrices.png) | **Confusion Matrices**: 1x5 breakdown on 15% held-out test set. |
| ![Local Explainability](visualisations/local_explainability_sample.png) | **Local PR Feature Waterfall**: Feature impact attribution bar plot. |

---

## 7. Deliverables Index in `phase_2_deliverables/`

1. **`ml_dataset.parquet`**: Standardized Apache Parquet dataset containing 33 feature dimensions.
2. **`ml_dataset.csv`**: Tabular CSV export.
3. **`ml_metrics.json`**: 5-Fold CV metrics, held-out metrics, and best hyperparameters.
4. **`feature_importance.json`**: Ranked feature importances.
5. **`multicollinearity_vif.json`**: VIF scores and high correlation feature pairs.
6. **`explainability_summary.json`**: Global feature rankings and local PR attributions.
7. **`visualisations/`**: Directory containing all 5 high-resolution figures.

---

*Report automatically generated and updated by CodeReviewAI Phase 2 ML Pipeline.*
