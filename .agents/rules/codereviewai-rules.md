---
trigger: always_on
---

# CodeReviewAI Project Rules

This is a university course project (Intelligent Software Engineering: Code Review) built across 4 experiment phases: (1) GitHub data mining, (2) traditional ML baseline (merge prediction), (3) LLM-based review on human-written code, (4) enhanced LLM review on AI-generated code with Call-Graph RAG + Multi-Agent Debate. Reports must stay aligned with the lab guide's required deliverables for each phase.

---

## Known History — Treat as Standing Risk, Not a One-Time Fix

This repo has previously shipped reports describing results the code never produced:
* A Phase 2 report claimed 3 trained ML models (RandomForest/SVM/LogisticRegression) when only 1 was actually imported and fit.
* `llm_manager.py` previously fabricated MERGED/REJECTED predictions, confidence scores, and judge scores via keyword-matching when both LLM providers failed, labeling them `is_error: False` as if real.
* `phase3_llm/evaluator.py` has previously contained duplicate/dead class and method definitions from unclean edits.
* A report claimed "Role-Based Persona achieved the highest ROUGE-L" for a value that was not actually the highest in its own table.
Do not assume any of this has been fully resolved just because a fix was applied once — verify freshly each time.

---

## LLM Infrastructure Specifics

* **Primary provider:** Groq, model `llama-3.3-70b-versatile` by default. This model has a low daily budget (1K requests/day, 100K tokens/day) and **on-demand billing is active on this account** (real money is being charged) — watch usage. `llama-3.1-8b-instant` has much higher daily limits (14.4K RPD / 500K TPD) and has incurred $0 so far; confirm with the user before assuming which model to use for a given run, and note in any report which model actually produced the results.
* **Backup provider:** OpenRouter — **this account currently has zero credits and will return HTTP 402 on every call.** Do not treat "failover to OpenRouter" as a working safety net until credits are confirmed to exist; if both providers fail, report it honestly rather than assuming failover covered it.
* **Rate-limit handling:** rely on the Groq SDK's own built-in retry/backoff (configured via `max_retries` and `timeout` on the client, which correctly reads real `Retry-After` headers) rather than a custom duplicate retry loop stacked on top of it.
* **Sample size:** `sample_limit` has defaulted to 15 (≈7 per class) in `Phase3Runner`/`Phase4Runner`, producing high-variance metrics. The underlying DB holds 877 human-written PRs — increase sample size meaningfully (e.g. 40-60+) once rate limits are under control, and always report actual N and class balance next to any metrics table.

---

## Task-Specific Notes

* **Call-Graph RAG** (`src/rag/callgraph_rag.py`): currently only detects function calls *within the same diff snippet*, not true cross-file/multi-hop traversal of the repository. Do not describe this as full repository-level call-graph retrieval in any report unless it's actually been extended to read other files.
* **Multi-Agent Debate** (`src/llm/debate_engine.py`): 3-agent adversarial loop (Pro-Merge Advocate, Anti-Merge Auditor, Senior Architect Judge). Extraction of the final comment for BLEU/ROUGE scoring must come from the Judge's structured JSON output, not the raw multi-turn transcript.
* **"LLM-as-a-Judge" scoring:** confirm this is an actual API call to a model, not a keyword/length-based heuristic function dressed up with that name. If it's heuristic, label it honestly (e.g. "Heuristic Comment Score") rather than "LLM-as-a-Judge."
* **Provider/Failure Transparency:** every Phase 3/4 run's output must show sample size, class balance, and provider distribution (Groq vs OpenRouter vs Failed) per strategy — never buried inside an aggregate accuracy/F1 number alone.
* **AST/CFG feature extraction** (Phase 2): before attributing low Gini importance to `ast_node_count`/`cfg_complexity`/etc., check `df[[...]].describe()` for near-zero standard deviation, which would indicate broken/constant extraction rather than genuinely low predictive value.