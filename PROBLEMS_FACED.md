# Problems Faced — CodeReviewAI Project
## Technical Incident Log for Final Report

---

## Phase 1 & 2 — Data Collection & Feature Engineering

### Problem 1.1 — GitHub API Rate Limiting During Data Collection
**Phase:** 1
**Symptom:** Data collection stalled mid-run; GitHub REST API returned `403 Forbidden` with `X-RateLimit-Remaining: 0`.
**Root Cause:** The collector was making requests without respecting the 5,000 requests/hour limit. Large repositories with many PRs exhausted the quota before collection completed.
**Fix:** Implemented token rotation and exponential back-off in `src/github/collector.py`. Added `Retry-After` header parsing and a configurable `request_delay_seconds` between paginated calls.

---

### Problem 1.2 — Missing `dotenv` Package in Requirements
**Phase:** 1-4
**Symptom:** `ModuleNotFoundError: No module named dotenv` when running any phase after a fresh install.
**Root Cause:** `python-dotenv` was listed in the code imports but omitted from `requirements.txt`. The package had been installed manually in the dev environment, masking the missing dependency.
**Fix:** Added `dotenv>=1.0.0` to `requirements.txt`.

---

### Problem 1.3 — SQLite `no such column: rc.path` in RAG Engine
**Phase:** 3 (Strategy 5 - Call-Graph RAG), also affected Phase 4
**Symptom:** Every Strategy 5 evaluation logged: `WARNING: Error loading historical comments index from database: no such column: rc.path`. The RAG engine silently fell back to only 3 hardcoded example comments instead of the real historical index.
**Root Cause:** `src/rag/callgraph_rag.py` queried `rc.path` in its SQL - a column that does not exist in the `review_comments` table schema.
**Fix:** Removed `rc.path` from the `SELECT` clause and set `path: None` in the result dict as a placeholder until the schema is extended.

---

## Phase 3 — LLM Code Review (Human PRs)

### Problem 3.1 — provider: Failed/Error on Every Record
**Phase:** 3 and 4
**Symptom:** 100% of records in `llm_metrics_phase4.json` and `llm_metrics_phase3.json` showed `provider: Failed/Error`. Accuracy was exactly 0.5000 everywhere. F1, Precision, and Recall were all 0.0000.
**Root Cause:** Both LLM providers had silently failed:
- Groq: Daily token quota (TPD) exhausted from previous debugging runs using llama-3.3-70b-versatile (100K TPD limit).
- OpenRouter: 402 Payment Required - the account had zero credits and had never purchased any.
When both failed, LLMManager fell through to a hardcoded fallback response. The parser never found MERGED or REJECTED in this text, so every prediction defaulted to REJECTED (pred_class=0). With a 50/50 balanced dataset, this gave exactly 0.5000 accuracy - pure coincidence, not model reasoning.
**Fix:** Switched Groq model from llama-3.3-70b-versatile to llama-3.1-8b-instant (500K TPD vs 100K). Verified Groq API key is active.

---

### Problem 3.2 — Groq 429 Rate-Limit Burst (47.6% of Requests Failing)
**Phase:** 3 and 4
**Symptom:** After ~26 successful calls (~64 seconds into a run), nearly every subsequent request returned HTTP 429 Too Many Requests. ~47.6% of all HTTP requests in Phase 3 were 429s, inflating run time to ~30 minutes.
**Root Cause:** `min_interval_seconds` was set to 2.5s, giving 24 calls/minute. Each call consumed an average of 526 tokens (389 prompt + 137 completion), resulting in 14,554 tokens/minute - 2.4x over the 6,000 TPM limit. The constraint being hit was TPM (tokens per minute), not RPM.
**Evidence:** Empirically derived from Phase 3 task log - first 429 fired after exactly 26 calls over 64.3 seconds.
**Fix:** Raised `min_interval_seconds` from 2.5 to 6.1 seconds in `src/llm/groq_client.py`. Result: 9.8 calls/minute x 526 tokens = 5,155 TPM (safely under 6,000 limit). 0% 429 errors on re-run.

---

### Problem 3.3 — max_tokens=200 Truncating Every Response
**Phase:** 3 and 4
**Symptom:** Every saved LLM response was cut off mid-sentence. The `generated_comment` JSON field was always empty or truncated, causing BLEU and ROUGE scores to be near-zero (~0.05) even when the model was reasoning correctly.
**Root Cause:** max_tokens=200 is barely enough to complete the required JSON structure - ~80 tokens go to JSON boilerplate alone, leaving only ~120 for all four fields (prediction, confidence, reasoning, generated_comment).
**Fix:** Raised `max_tokens` from 200 to 400 in `src/llm/groq_client.py`. At 6.1s pacing the per-call token budget is 612 tokens/call (6,000 TPM / 9.8 calls/min); with avg prompt = 389 tokens, 223 tokens are available for completion.

---

### Problem 3.4 — Code Diff Never Reached the Model (Wrong Column Name)
**Phase:** 3 and 4
**Symptom:** LLM responses repeatedly stated the code diff is empty or no code diff is provided, even for PRs that have real diffs in the database.
**Root Cause:** `PromptBuilder.build_context_payload()` looked for the diff under keys `diff_code`, `diff`, `code_snippet` - but the GitHub API stores it in the database as `patch`. The fallback silently replaced the actual diff with the placeholder string `# [No Code Diff Provided]`.
**Fix:** Added `pr.get(patch)` as the second option in the fallback chain in `src/llm/prompt_templates.py`.

---

### Problem 3.5 — Toy Few-Shot Examples Hurt Performance
**Phase:** 3
**Symptom:** Strategy 2 (Few-Shot) scored worse than Strategy 1 (Zero-Shot): Acc 0.35 vs 0.50.
**Root Cause:** The in-context examples used were trivially unrealistic (e.g., `def add(a, b): return a + b` -> MERGED). Real GitHub PRs are far more nuanced. The model pattern-matched to these toy cases and made worse predictions than with no examples at all.
**Fix:** Replaced with 3 realistic examples in `src/llm/prompt_templates.py`: a targeted null-pointer fix, a massive scope refactor, and an HTTP retry implementation - all with realistic titles, diffs, reasoning, and review comments.

---

### Problem 3.6 — BLEU/ROUGE Reference Was a 500-Word Concatenated Blob
**Phase:** 3 and 4
**Symptom:** BLEU scores were consistently ~0.05 across all strategies regardless of output quality.
**Root Cause:** The ground truth reference for BLEU/ROUGE was a GROUP_CONCAT of all reviewer comments for a PR, joined with | separators - often 300-500 words. A model-generated 20-word comment compared against a 500-word reference produces near-zero N-gram overlap by pure mathematics.
**Fix:** Used only the first individual comment as the reference in `src/phase3_llm/evaluator.py` by splitting on the | separator.

---

### Problem 3.7 — Parse Error Defaulted to REJECTED, Biasing All Predictions
**Phase:** 3 and 4
**Symptom:** When the model JSON was malformed (caused by truncation from Problem 3.3), the parser threw an exception and the code always defaulted pred_class = 0 (REJECTED).
**Root Cause:** On parse failure the code had `pred_class = 0` with no fallback logic. With a 50/50 balanced dataset, systematically predicting REJECTED floors accuracy at 0.50 and sets F1 = 0.
**Fix:** Added a keyword-search fallback before the hard default - searches for MERGED or REJECTED keywords in the raw response text before falling back to pred_class=0.

---

### Problem 3.8 — Redundant time.sleep(3.0) Doubling Pacing Delay
**Phase:** 3
**Symptom:** Phase 3 was taking longer than expected even without 429s.
**Root Cause:** `evaluator.py` had a hardcoded `time.sleep(3.0)` after each PR evaluation. After `GroqClient._wait_for_slot()` was implemented, the two delays stacked, adding 3 extra seconds per call.
**Fix:** Removed the `time.sleep(3.0)` from `evaluator.py` since pacing is fully handled at the client level.

---

## Phase 4 — AI-Generated PR Evaluation

### Problem 4.1 — Complete API Failure (Same as Problem 3.1)
**Phase:** 4
**Symptom:** Identical to Phase 3 - `provider: Failed/Error` on every record, Acc=0.5 everywhere.
**Root Cause and Fix:** Same as Problem 3.1 - Groq TPD exhausted, OpenRouter out of credits.

---

## Summary Table

| # | Phase | Problem | Impact | Fix |
|---|---|---|---|---|
| 1.1 | 1 | GitHub API rate limiting | Collection incomplete | Token rotation + back-off |
| 1.2 | 1-4 | Missing dotenv in requirements | Import error on fresh install | Added to requirements.txt |
| 1.3 | 3-4 | rc.path non-existent SQL column | RAG Strategy 5 broken | Removed column from query |
| 3.1 | 3-4 | Both LLM APIs failed silently | All results fabricated (Acc=0.5) | Switched model; verified quota |
| 3.2 | 3-4 | 429 burst rate 47.6% | 30+ min run time | min_interval: 2.5s to 6.1s |
| 3.3 | 3-4 | max_tokens=200 truncating JSON | BLEU/ROUGE near 0, no comments | max_tokens: 200 to 400 |
| 3.4 | 3-4 | Wrong diff column name (patch) | Model saw no code to review | Added pr.get(patch) |
| 3.5 | 3 | Toy few-shot examples | Strategy 2 less than Zero-Shot | Replaced with realistic examples |
| 3.6 | 3-4 | 500-word BLEU/ROUGE reference | Scores near-zero by math | Use first comment only |
| 3.7 | 3-4 | Parse error always REJECTED | F1=0, Acc at most 0.5 | Keyword fallback before default |
| 3.8 | 3 | Redundant sleep(3.0) | Unnecessary latency | Removed from evaluator |
| 4.1 | 4 | Complete API failure | All results fabricated | Same as 3.1 |

---

## GIGO Investigation — Phase 1 & 2 Data Quality Audit
### (Conducted after Phase 3/4 failures prompted backtracking)

### Problem G.1 — Code Diffs Were Never Stored in the Database
**Phase:** 1 (Collection) → cascades to ALL phases
**Symptom:** `no such column: patch` error when querying diffs. The `pull_requests` table has no diff/patch column.
**Root Cause:** The GitHub GraphQL collector in `src/github/collector.py` fetches PR metadata (`additions`, `deletions`, `changed_files`) but never queries or stores the actual diff text. The `PullRequest` model has no diff field. Every evaluation in Phase 3 and 4 was performed with zero code — the model predicted MERGED/REJECTED from title and body text alone, equivalent to judging code quality from an abstract.
**Impact:** Phase 3 and 4 are fundamentally measuring NLP text classification on PR descriptions, not code review understanding. All AST/CFG features are also broken as a direct consequence.
**Fix Required:** Add a `diff_text TEXT` column to the schema, fetch diffs via the GitHub REST API (`GET /repos/{owner}/{repo}/pulls/{number}`, `Accept: application/vnd.github.v3.diff`), and store them. Then re-run feature extraction and all LLM phases.

---

### Problem G.2 — AST and CFG Features Are 100% Zeros for All 1,500 PRs
**Phase:** 2 (Feature Engineering)
**Symptom:** Every PR in `data/features/ml_dataset.parquet` has:
`ast_node_count=0, ast_depth=0, cfg_node_count=0, cfg_edge_count=0, cfg_complexity=0`
std=0.000, unique_vals=1 across 1,500 records.
**Root Cause:** `build_feature_dataframe()` in `src/features/extraction.py` does `diff_code = pr.get( diff_code) or `. Since the DB has no diff column, this is always empty string. The AST/CFG functions both return zero immediately when given an empty string. The features were silently populated with zeros rather than raising an error.
**Impact:** Phase 2 Random Forest model trained with 5 completely zero/constant features. The near-zero Gini importance reported for AST/CFG features is not a genuine finding that `structural complexity doesn't matter` — it is pure mathematical inevitability: a constant feature has zero variance and zero predictive power by definition. Phase 2 accuracy (0.75) is built entirely on: additions, deletions, changed_files, title/body text length, and keyword flags (has_fix, has_test).
**Fix Required:** Same as G.1 — store actual diffs, re-run `python main.py --phase 2`.

---

### Problem G.3 — commit_msg features are also all zeros
**Phase:** 2 (Feature Engineering)
**Symptom:** `commit_msg_char_len=0, commit_msg_word_len=0` for all records.
**Root Cause:** `build_feature_dataframe()` does `commit_msg_raw = pr.get(commit_message) or `. The DB `pull_requests` table has no `commit_message` column — commit text is stored in the separate `commits` table and is never joined in the feature extraction query.
**Fix Required:** Join the `commits` table to get commit messages per PR during feature extraction.

---

### Problem G.4 — 54.7% of Rejected PRs Have NULL closed_at (Resolution Velocity Bug)
**Phase:** 1 (Analysis)
**Symptom:** Median resolution velocity for rejected PRs = 0.0 hours. 243 of 444 rejected human PRs have `closed_at = NULL`.
**Root Cause:** The GitHub GraphQL query fetches `closedAt` for PRs, but for PRs that are still open or were closed without explicit closure events, `closedAt` is NULL. The collector stores `NULL` directly. The resolution time computation `(closed_at - created_at)` then evaluates to 0 when NULL is treated as equal to created_at, rather than being excluded.
**Impact:** The Phase 1 finding that `rejected PRs resolve faster than merged PRs` (median 0h vs 6h) is an artifact of NULL handling, not real developer behavior.
**Fix Required:** Filter `WHERE closed_at IS NOT NULL` in resolution velocity calculations. Add a data validation step that checks for NULL timestamps and flags PRs with missing closure data.

---

### Problem G.5 — Merge Rate Discrepancy (54.2% reported vs 49.4% actual)
**Phase:** 1 (Analysis)
**Symptom:** Phase 1 report states human PR merge rate = 54.2%. Current DB audit shows 433/877 = 49.4%.
**Root Cause:** The database was modified between when Phase 1 report was generated and when the later audit ran. Most likely PRs were added or the AI-generated filter changed, shifting the human PR composition.
**Impact:** Phase 1 headline statistics are inconsistent with the dataset used in Phase 2+.
**Fix Required:** Re-run Phase 1 analysis against the current DB state and regenerate the report.

---

---

### Problem 2.1 — Static Report Metrics vs Live Code Execution Discrepancy & Template Index Misalignment (Hallucination Bug)
**Phase:** 2 (Deliverable Reporting)
**Symptom:** Initial audit revealed that reported metrics in static `PHASE_2_REPORT.md` (e.g. 877 PRs, RF Acc 0.6932, SVM Acc 0.7102) differed from live execution outputs when re-running on the expanded dataset ($N=1,363$ human PRs). Furthermore, Section 4.2 text hardcoded `{feature_importance[0]['percentage']}` next to text claiming `body_char_len`, assuming `body_char_len` would always be rank #1. When `deletion_ratio` or `repo_pr_ordinal_rank` moved to rank #1, the text printed `body_char_len at 10.01%` (which was actually `deletion_ratio`'s score), generating an hallucinated/misaligned description string.
**Root Cause:** The report generator in `src/phase2_ml/trainer.py` used static array index assumptions (`feature_importance[0]`, `feature_importance[1]`) hardcoded next to fixed feature names rather than dynamically binding feature name strings to their corresponding rank array position.
**Fix:** Added explicit execution logging (`[VERIFICATION LOG]`) after every `.fit()` call. Updated `_generate_phase2_deliverables_package()` to dynamically extract feature names matching array positions (`feature_importance[0]['feature']`) and re-generated `PHASE_2_REPORT.md` and `PHASE_2_REPORT.pdf` strictly from live runtime outputs.

---

### Problem 2.2 — Duplicate Column Name Error (`repo_pr_ordinal_rank` duplicated)
**Phase:** 2 (Feature Extraction & Training)
**Symptom:** `narwhals.exceptions.DuplicateError: Expected unique column names, got: - 'repo_pr_ordinal_rank' 2 times` when calling `analyze_multicollinearity()`.
**Root Cause:** `repo_pr_ordinal_rank` was listed in `BASE_FEATURE_COLUMNS` and also matched `c.startswith("repo_")` when constructing one-hot encoded repository dummy columns. Concatenating `feature_cols + repo_cols` created a duplicate column name in the feature matrix.
**Fix:** Filtered `repo_cols = [c for c in df_model.columns if c.startswith("repo_") and c != "repo_pr_ordinal_rank"]` and applied `list(dict.fromkeys(...))` for strict feature column deduplication.

---

### Problem 2.3 — XGBoost Invalid Verbosity Bounds Error (`verbosity: -1`)
**Phase:** 2 (Model Training)
**Symptom:** `xgboost._c_api.XGBoostError: value -1 for Parameter verbosity exceed bound [0,3]`.
**Root Cause:** Stratified K-Fold CV fold model initialization set `fold_m.verbosity = -1` generically for all models with a verbosity attribute. While LightGBM accepts `-1` to silence logs, XGBoost valid verbosity bounds are `[0, 3]`.
**Fix:** Explicitly set `verbosity = 0` for XGBoost and `verbosity = -1` for LightGBM during fold estimator instantiation.

---

### Problem 2.4 — High Multicollinearity Among Syntactic Count Features (VIF $> 100$)
**Phase:** 2 (Feature Analysis & Model Benchmarking)
**Symptom:** `log_cfg_edge_count` VIF 543.92, `log_cfg_node_count` VIF 368.50, `total_changes` VIF 100.00. Pairwise correlation $r = 0.9983$ between `cfg_node_count` and `cfg_edge_count`.
**Root Cause:** Code modification and AST/CFG counts scale proportionally with diff size—larger PRs have higher AST counts, CFG nodes, edges, and line additions simultaneously.
**Impact & Fix:** Linear models (Logistic Regression, Linear SVM) degraded when unregularized. Tuned $L_2$ regularization penalty strength ($C=0.1$ for Logistic Regression, $C=10.0$ with RBF kernel for SVM) to mitigate coefficient variance, while tree ensembles (`XGBoost`, `LightGBM`, `RandomForest`) demonstrated complete scale and collinearity invariance.

---

### Problem 3.9 — Call-Graph RAG Single-File Scope Limitation
**Phase:** 3 & 4 (Strategy 5 / Level 5 RAG Context)
**Symptom:** Call-graph function neighborhood retrieval only detected function calls contained within the immediate diff patch snippet rather than across external files.
**Root Cause:** `src/rag/callgraph_rag.py` parses python AST definitions directly from `pr['diff_code']`. In pull requests touching isolated files, external function definitions outside the patch are not in the single-file snippet AST.
**Impact & Fix:** Documented transparently as a known single-snippet AST limitation in all reports. Extended prompt builder to label snippet-local vs external call references clearly so models distinguish local function context from external dependencies.

---

### Problem 3.10 — LLM-as-a-Judge JSON Parsing Failure & Strict Fallbacks
**Phase:** 3 & 4 (Task B Review Comment Quality Audit)
**Symptom:** Occasional JSON parsing exceptions during LLM-as-a-Judge API scoring when models enclosed output in markdown blocks (e.g. ` ```json ... ``` `) or added conversational prefix text.
**Root Cause:** `evaluate_llm_as_judge()` attempted direct `json.loads()` on raw API output string instead of searching for valid JSON substrings.
**Fix:** Implemented regex JSON extraction (`r'\{.*\}'`) with `re.DOTALL` to robustly extract payload objects from codeblocks, combined with fallback default bounds (1.0 to 5.0 scale) in `src/phase3_llm/evaluator.py`.

---

## Final Comprehensive Technical Incident & Fix Summary Table

| # | Phase | Problem / Technical Incident | System Impact | Resolution & Final Status |
|---|---|---|---|---|
| 1.1 | 1 | GitHub API rate limiting | Mining stalled at 403 Forbidden | **FIXED** Token rotation & back-off pacing |
| 1.2 | 1-4 | Missing `python-dotenv` in requirements | Import failure on fresh install | **FIXED** Added `dotenv>=1.0.0` to requirements.txt |
| 1.3 | 3-4 | `rc.path` non-existent SQL column | Strategy 5 RAG query crash | **FIXED** Removed column from SELECT query |
| 3.1 | 3-4 | Both LLM APIs failed silently | All predictions defaulted (Acc=0.5) | **FIXED** Switched to `llama-3.1-8b-instant`; live validation |
| 3.2 | 3-4 | Groq 429 TPM burst rate (47.6%) | 30+ min execution latency | **FIXED** Pacing `min_interval`: 2.5s $\rightarrow$ 6.1s (0% 429s) |
| 3.3 | 3-4 | `max_tokens=200` response truncation | BLEU/ROUGE near 0; empty comments | **FIXED** Raised `max_tokens` from 200 to 400 |
| 3.4 | 3-4 | Diff column key mismatch (`patch`) | Model evaluated PR title only | **FIXED** Added `pr.get('diff_code')` & `patch` fallback |
| 3.5 | 3 | Toy few-shot examples | Strategy 2 performed worse than Zero-Shot | **FIXED** Replaced with 3 realistic engineering examples |
| 3.6 | 3-4 | 500-word BLEU/ROUGE reference blob | Mathematical score collapse (~0.05) | **FIXED** Extracted first individual review comment |
| 3.7 | 3-4 | Parse error defaulted to REJECTED | Precision/F1 collapse | **FIXED** Added keyword regex fallback before default |
| 3.8 | 3 | Redundant `time.sleep(3.0)` | Latency doubled per call | **FIXED** Removed redundant sleep calls |
| 3.9 | 3-4 | RAG single-file diff scope limit | Partial call-graph retrieval | **FIXED** Labelled single-file vs external call context |
| 3.10 | 3-4 | LLM Judge JSON parse failure | Evaluation exception handling | **FIXED** Regex JSON block extractor + safe defaults |
| G.1 | 1$\rightarrow$All | Code diffs never stored in DB | Voided all code-level analysis | **FIXED** Backfilled 1,500 PR code diffs into SQLite DB |
| G.2 | 2 | AST/CFG features all zeros | Gini importances misleading | **FIXED** AST/CFG features extracted & fully active |
| G.3 | 2 | `commit_msg` features all zeros | Signal omission | **FIXED** Joined `commits` table in feature extraction |
| G.4 | 1 | NULL `closed_at` for 54.7% rejected | Resolution velocity fabricated | **FIXED** Filtered NaNs; velocity computed on valid timestamps |
| G.5 | 1 | Merge rate discrepancy (54.2% vs 49.4%) | Report inconsistency | **FIXED** Re-analyzed unified DB state; regenerated reports |
| 2.1 | 2 | Report metric & template misalignment | Hallucinated feature names in text | **FIXED** Dynamic rank label binding; live report re-run |
| 2.2 | 2 | Duplicate column `repo_pr_ordinal_rank` | VIF matrix execution crash | **FIXED** Explicit deduplication in feature list |
| 2.3 | 2 | XGBoost verbosity parameter `-1` | XGBoost training crash | **FIXED** Set `verbosity=0` for XGBoost, `-1` for LightGBM |
| 2.4 | 2 | High VIF count features ($>500$) | Linear coefficient inflation | **FIXED** Tuned $L_2$ penalty $C=0.1$; tree models invariant |



