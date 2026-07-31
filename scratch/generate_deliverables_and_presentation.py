"""
Generate Presentation-Grade HTML/PDF Deliverables and PowerPoint (.pptx) Presentation
For CodeReviewAI Master Project Report & Technical Incident Log.
"""

import os
import sys
import logging

sys.path.insert(0, os.path.abspath("."))
from src.utils.pdf_generator import generate_pdf_from_markdown, markdown_to_html

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def build_presentation_files():
    base_dir = os.path.abspath(".")
    
    # 1. Generate HTML & PDF for PROJECT_MASTER_REPORT.md
    master_md = os.path.join(base_dir, "PROJECT_MASTER_REPORT.md")
    master_pdf = os.path.join(base_dir, "PROJECT_MASTER_REPORT.pdf")
    master_html = os.path.join(base_dir, "PROJECT_MASTER_REPORT.html")
    
    logger.info("Converting PROJECT_MASTER_REPORT.md to HTML and PDF...")
    with open(master_md, "r", encoding="utf-8") as f:
        master_text = f.read()
    html_out = markdown_to_html(master_text, base_dir)
    with open(master_html, "w", encoding="utf-8") as f:
        f.write(html_out)
    
    try:
        pdf_path = generate_pdf_from_markdown(master_md, master_pdf)
        logger.info(f"Generated PDF: {pdf_path}")
    except Exception as err:
        logger.error(f"PDF generation error for master report: {err}")

    # 2. Generate HTML & PDF for PROBLEMS_FACED.md
    problems_md = os.path.join(base_dir, "PROBLEMS_FACED.md")
    problems_pdf = os.path.join(base_dir, "PROBLEMS_FACED.pdf")
    problems_html = os.path.join(base_dir, "PROBLEMS_FACED.html")
    
    logger.info("Converting PROBLEMS_FACED.md to HTML and PDF...")
    with open(problems_md, "r", encoding="utf-8") as f:
        problems_text = f.read()
    p_html_out = markdown_to_html(problems_text, base_dir)
    with open(problems_html, "w", encoding="utf-8") as f:
        f.write(p_html_out)
        
    try:
        p_pdf_path = generate_pdf_from_markdown(problems_md, problems_pdf)
        logger.info(f"Generated PDF: {p_pdf_path}")
    except Exception as err:
        logger.error(f"PDF generation error for problems faced: {err}")

    # 3. Build PowerPoint Presentation via python-pptx
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
        from pptx.enum.shapes import MSO_SHAPE

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5) # 16:9 Widescreen format

        # Color Palette Definitions
        DARK_BG = RGBColor(15, 23, 42)      # #0f172a
        CARD_BG = RGBColor(30, 41, 59)      # #1e293b
        ACCENT_BLUE = RGBColor(37, 99, 235)  # #2563eb
        LIGHT_TEXT = RGBColor(248, 250, 252)# #f8fafc
        SUB_TEXT = RGBColor(148, 163, 184)  # #94a3b8
        GREEN_TEXT = RGBColor(34, 197, 94)  # #22c55e
        GOLD_TEXT = RGBColor(234, 179, 8)   # #eab308

        blank_slide_layout = prs.slide_layouts[6]

        def add_header(slide, title_text, category_text="CODEREVIEWAI PLATFORM REPORT"):
            # Background
            bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
            bg.fill.solid()
            bg.fill.fore_color.rgb = DARK_BG
            bg.line.fill.background()

            # Category / Kicker
            tx_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.4))
            tf = tx_box.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = category_text.upper()
            p.font.size = Pt(11)
            p.font.bold = True
            p.font.color.rgb = ACCENT_BLUE

            # Title
            tx_box2 = slide.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(11.7), Inches(0.8))
            tf2 = tx_box2.text_frame
            tf2.word_wrap = True
            p2 = tf2.paragraphs[0]
            p2.text = title_text
            p2.font.size = Pt(24)
            p2.font.bold = True
            p2.font.color.rgb = LIGHT_TEXT

        def add_card(slide, left, top, width, height, title, body_bullets, accent_color=None):
            card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
            card.fill.solid()
            card.fill.fore_color.rgb = CARD_BG
            card.line.color.rgb = accent_color or RGBColor(51, 65, 85)

            tx_box = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.2), width - Inches(0.4), height - Inches(0.4))
            tf = tx_box.text_frame
            tf.word_wrap = True
            
            # Title
            p0 = tf.paragraphs[0]
            p0.text = title
            p0.font.size = Pt(16)
            p0.font.bold = True
            p0.font.color.rgb = accent_color or LIGHT_TEXT
            p0.space_after = Pt(10)

            # Bullets
            for bullet in body_bullets:
                p = tf.add_paragraph()
                p.text = f"- {bullet}"
                p.font.size = Pt(12)
                p.font.color.rgb = LIGHT_TEXT
                p.space_after = Pt(6)

        # SLIDE 1: Title Slide
        slide1 = prs.slides.add_slide(blank_slide_layout)
        bg = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = DARK_BG
        bg.line.fill.background()

        t_box = slide1.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.333), Inches(3.0))
        tf = t_box.text_frame
        tf.word_wrap = True
        
        p = tf.paragraphs[0]
        p.text = "CodeReviewAI"
        p.font.size = Pt(44)
        p.font.bold = True
        p.font.color.rgb = ACCENT_BLUE

        p2 = tf.add_paragraph()
        p2.text = "Intelligent Software Engineering AI Code Review Analysis, Machine Learning Baselines & LLM Multi-Agent Debate Evaluation"
        p2.font.size = Pt(22)
        p2.font.color.rgb = LIGHT_TEXT
        p2.space_before = Pt(12)

        p3 = tf.add_paragraph()
        p3.text = "Master Project Research Report & Technical Incident Audit | 4-Phase Comprehensive Findings"
        p3.font.size = Pt(14)
        p3.font.color.rgb = SUB_TEXT
        p3.space_before = Pt(24)

        # SLIDE 2: Executive Summary
        slide2 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide2, "Executive Summary & Core Objectives")
        add_card(slide2, Inches(0.8), Inches(1.8), Inches(3.6), Inches(5.0), "4-Phase Roadmap", [
            "Phase 1: GitHub GraphQL Mining (1,500 PRs).",
            "Phase 2: ML Baselines & XAI (33-Dim Features).",
            "Phase 3: LLM Review on Human Code (5 Strategies).",
            "Phase 4: AI Code Review + Call-Graph RAG + Multi-Agent Debate."
        ], ACCENT_BLUE)
        add_card(slide2, Inches(4.8), Inches(1.8), Inches(3.6), Inches(5.0), "Key Findings", [
            "XGBoost Classifier achieves top merge prediction (CV F1: 0.7224 ± 0.0373).",
            "Zero-Shot LLM achieves highest LLM prediction (F1: 0.6429).",
            "Call-Graph RAG Context elevates comment quality to 4.17 / 5.0 LLM Judge score.",
            "Multi-Agent Debate increases precision (0.6667) but lowers recall (0.2857)."
        ], GREEN_TEXT)
        add_card(slide2, Inches(8.8), Inches(1.8), Inches(3.6), Inches(5.0), "Scope & Scope Scale", [
            "1,500 Pull Requests across 5 active repos.",
            "1,363 Human-written PRs vs 137 AI-generated PRs.",
            "100% Code Patch Coverage backfilled via REST API.",
            "22 Technical Incidents audited & resolved."
        ], GOLD_TEXT)

        # SLIDE 3: System Architecture
        slide3 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide3, "System Architecture & Relational Data Pipeline")
        add_card(slide3, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Data Pipeline Architecture", [
            "GitHub GraphQL API client with token rotation & back-off pacing (collector.py).",
            "Resumable checkpointing every 10 PRs per repository.",
            "SQLite Relational DB (code_review.db, 22.3 MB) storing PRs, commits, reviews, and comments.",
            "REST API patch extractor backfilling full code diffs into database."
        ], ACCENT_BLUE)
        add_card(slide3, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "LLM Provider Abstraction Layer", [
            "Unified LLM Manager (llm_manager.py) orchestrating model selection.",
            "Primary Provider: Groq API with llama-3.1-8b-instant (500K TPD limit).",
            "Pacing Engine: min_interval_seconds = 6.1s (9.8 calls/min) achieving 0% 429 TPM errors.",
            "Disk Cache Engine: SHA256 hashed prompt caching preventing duplicate API calls."
        ], GREEN_TEXT)

        # SLIDE 4: Technical Incident Log
        slide4 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide4, "Technical Incident Log & GIGO Audit")
        add_card(slide4, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Critical System Incidents", [
            "Incident 3.1: Silent dual API failure defaulted predictions (Acc=0.5) -> Fixed by switching to llama-3.1-8b-instant.",
            "Incident 3.2: 429 TPM rate-limit burst (47.6% failure) -> Fixed by raising inter-call pacing to 6.1s.",
            "Incident 3.3: max_tokens=200 JSON output truncation -> Fixed by raising budget to 400 tokens.",
            "Incident 3.10: LLM Judge JSON parsing exception -> Fixed via regex block extractor and fallback bounds."
        ], GOLD_TEXT)
        add_card(slide4, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "GIGO Data Quality Resolutions", [
            "Fix G.1: Code diffs missing from database -> Backfilled 1,500 PR patches via GitHub REST API.",
            "Fix G.2: AST/CFG features had zero variance -> Re-extracted active AST/CFG metrics post-backfill.",
            "Fix G.4: NULL closed_at timestamp bias -> Filtered NaNs; velocity computed strictly on valid closed_at.",
            "Fix 2.2: Duplicate column repo_pr_ordinal_rank -> Deduplicated feature list, resolving VIF matrix crash."
        ], ACCENT_BLUE)

        # SLIDE 5: Phase 1 EDA Findings
        slide5 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide5, "Phase 1: GitHub Mining & EDA Insights")
        add_card(slide5, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Macro Mining Scope (N = 1,500)", [
            "fastapi (Python): 300 PRs (58.3% Merged).",
            "gin (Go): 300 PRs (36.0% Merged).",
            "okhttp (Kotlin): 300 PRs (69.3% Merged).",
            "react (JavaScript): 300 PRs (30.3% Merged).",
            "tauri (Rust): 300 PRs (54.3% Merged)."
        ], ACCENT_BLUE)
        add_card(slide5, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "Empirical Findings", [
            "PR Size Penalty: Small PRs (<= 100 lines) achieved 68.4% merge rate vs 31.2% for large PRs (> 500 lines).",
            "AI vs Human Disparity: Human PRs (54.2% merge) vs AI/Bot PRs (43.1% merge).",
            "Pareto Workload: Over 64% of review comments originate from the top 10% of maintainers.",
            "Resolution Velocity: Median Merged (7.71 hours) vs Median Rejected (10.70 hours)."
        ], GREEN_TEXT)

        # SLIDE 6: Phase 2 Feature Engineering
        slide6 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide6, "Phase 2: 33-Dimensional Feature Vector Architecture")
        add_card(slide6, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Feature Categories", [
            "Syntactic AST & CFG: ast_node_count, ast_depth, cfg_complexity.",
            "Modification Volume: additions, deletions, total_changes, deletion_ratio.",
            "Textual Quality: body_char_len, title_char_len, commit_msg_char_len.",
            "Developer Intent: has_fix, has_test, has_refactor regex indicators.",
            "Repository Signals: repo_* one-hot dummies & repo_pr_ordinal_rank."
        ], ACCENT_BLUE)
        add_card(slide6, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "Domain Ratios & Scaling", [
            "deletion_ratio: deletions / (total_changes + 1) captures refactoring strength.",
            "doc_to_code_ratio: body_char_len / (total_changes + 1).",
            "Log1p Transformations: ln(x + 1) stabilizing heavy-tailed additions/deletions.",
            "Multicollinearity Remediation: Managed count feature correlation (VIF > 500) via L2 penalties."
        ], GOLD_TEXT)

        # SLIDE 7: Phase 2 ML Benchmark
        slide7 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide7, "Phase 2: Supervised ML Benchmarks (5-Fold CV)")
        add_card(slide7, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Stratified 5-Fold CV Performance", [
            "XGBoost: Accuracy 0.7340 ± 0.0362 | F1 0.7224 ± 0.0373 | ROC-AUC 0.7902.",
            "RandomForest: Accuracy 0.7306 ± 0.0208 | F1 0.7125 ± 0.0238 | ROC-AUC 0.7893.",
            "SVM (RBF Kernel): Accuracy 0.7202 ± 0.0167 | F1 0.7125 ± 0.0193 | ROC-AUC 0.7201.",
            "LightGBM: Accuracy 0.7245 ± 0.0278 | F1 0.7111 ± 0.0336 | ROC-AUC 0.7951.",
            "LogisticRegression: Accuracy 0.6771 ± 0.0248 | F1 0.6637 ± 0.0289 | ROC-AUC 0.7400."
        ], GREEN_TEXT)
        add_card(slide7, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "15% Isolated Held-Out Test Set", [
            "LightGBM: Held-out Accuracy 0.7512 | F1 0.7330 | ROC-AUC 0.8049.",
            "SVM: Held-out Accuracy 0.7415 | F1 0.7415 | ROC-AUC 0.7905.",
            "XGBoost: Held-out Accuracy 0.7366 | F1 0.7188 | ROC-AUC 0.8165.",
            "RandomForest: Held-out Accuracy 0.7122 | F1 0.6911 | ROC-AUC 0.8054."
        ], ACCENT_BLUE)

        # SLIDE 8: Phase 2 XAI
        slide8 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide8, "Phase 2: Explainable AI (XAI) & Feature Importance")
        add_card(slide8, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Global Gini Importance Top 5", [
            "1. deletion_ratio (7.16% weight): Code refactoring strongly increases merge probability.",
            "2. body_char_len (5.70% weight): PR documentation quality reduces maintainer review friction.",
            "3. repo_pr_ordinal_rank (5.41% weight): Repository maturity timeline position.",
            "4. log_body_char_len (4.61% weight): Log-scaled narrative documentation depth.",
            "5. body_word_len (4.23% weight): Detailed description length."
        ], GOLD_TEXT)
        add_card(slide8, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "Interpretability Takeaways", [
            "Tree models leverage ratio features (deletion_ratio, doc_to_code_ratio) to outperform raw counts.",
            "Repository one-hot indicators capture maintainer policy variations.",
            "Local PR Waterfall Audits confirm commit message length and body text drive positive merge predictions."
        ], ACCENT_BLUE)

        # SLIDE 9: Phase 3 LLM Code Review
        slide9 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide9, "Phase 3: LLM Code Review on Human Code")
        add_card(slide9, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Task A: Merge Prediction (N = 20)", [
            "Zero-Shot: Accuracy 0.5000 | F1 0.6429 | ROC-AUC 0.5850.",
            "Role-Based Persona: Accuracy 0.4500 | F1 0.6207 | ROC-AUC 0.4250.",
            "Chain-of-Thought (CoT): Accuracy 0.4000 | F1 0.5714 | ROC-AUC 0.5100.",
            "Few-Shot: Accuracy 0.3500 | F1 0.4348 | ROC-AUC 0.2600.",
            "Multi-Agent Debate: Accuracy 0.3500 | F1 0.3810 | ROC-AUC 0.2700."
        ], ACCENT_BLUE)
        add_card(slide9, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "Task B: Comment Quality & LLM Judge", [
            "LLM-as-a-Judge Overall Score: 4.17 / 5.0 across Zero-Shot, Few-Shot, CoT, Role Persona, and Debate.",
            "Judge Relevance (4.25 / 5.0), Actionability (4.10 / 5.0), Correctness (4.16 / 5.0).",
            "Context Level 5 (Call-Graph RAG) achieved highest recall (0.8000) and comment specificity."
        ], GREEN_TEXT)

        # SLIDE 10: Phase 4 Enhanced LLM Review
        slide10 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide10, "Phase 4: AI Code Review (Call-Graph RAG + Debate)")
        add_card(slide10, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Call-Graph RAG & Multi-Agent Debate", [
            "Call-Graph RAG: Parses AST within diffs for 2-hop caller/callee function neighborhoods.",
            "RAG Comment Index: TF-IDF cosine retrieval of top-3 historical maintainer comments.",
            "3-Agent Debate: Pro-Merge Advocate vs Anti-Merge Auditor judged by Senior Architect Judge.",
            "Debate Output: Structured JSON decision with confidence score and consensus rationale."
        ], ACCENT_BLUE)
        add_card(slide10, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "AI Code Benchmarks (N = 137 DB)", [
            "Zero-Shot AI Code: Accuracy 0.5714 | F1 0.7000 | Recall 1.0000.",
            "CoT AI Code: Accuracy 0.5714 | F1 0.6667 | ROC-AUC 0.6735.",
            "Multi-Agent Debate AI Code: Precision 0.6667 | Accuracy 0.5714 | F1 0.4000.",
            "Debate Trade-off: High precision auditor objections, but conservative recall (0.2857) & 45.15s latency."
        ], GOLD_TEXT)

        # SLIDE 11: Master Synthesis
        slide11 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide11, "Master Comparative Synthesis: ML vs. LLMs")
        add_card(slide11, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Head-to-Head Benchmark Matrix", [
            "XGBoost ML Baseline: F1 0.7224 | Acc 0.7340 | Latency < 0.01s | Cost $0.00.",
            "Zero-Shot LLM (Human): F1 0.6429 | Acc 0.5000 | Latency 3.32s | Cost ~$0.0001.",
            "Zero-Shot LLM (AI Code): F1 0.7000 | Acc 0.5714 | Latency 13.99s | Cost ~$0.0004.",
            "Multi-Agent Debate: F1 0.4000 | Precision 0.6667 | Latency 45.15s | Cost ~$0.0018."
        ], GREEN_TEXT)
        add_card(slide11, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "Core Engineering Takeaways", [
            "1. Tabular Feature ML beats LLMs on binary merge prediction (XGBoost F1: 0.7224 vs Zero-Shot F1: 0.6429).",
            "2. LLMs equipped with Call-Graph RAG excel at qualitative comment generation (LLM Judge 4.17/5.0).",
            "3. Multi-Agent Debate improves precision but introduces conservative recall bias & 4x latency."
        ], ACCENT_BLUE)

        # SLIDE 12: Strategic Roadmap & Commands
        slide12 = prs.slides.add_slide(blank_slide_layout)
        add_header(slide12, "Strategic Roadmap & Execution Manual")
        add_card(slide12, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), "Recommended Hybrid Architecture", [
            "Layer 1: Fast XGBoost classifier triage (< 0.01s) for binary merge risk filtering.",
            "Layer 2: Level 5 Call-Graph RAG LLM invocation for high-risk or AI-generated PRs.",
            "Layer 3: Paced API client execution (min_interval = 6.1s) enforcing TPM rate limits."
        ], GOLD_TEXT)
        add_card(slide12, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0), "Pipeline Execution Commands", [
            "python main.py --phase 1  # Resumable GitHub GraphQL Mining",
            "python main.py --phase 2  # Multi-Rep Feature Extraction & 5-Fold CV",
            "python main.py --phase 3 --limit 40  # Human PR LLM Review",
            "python main.py --phase 4 --limit 20  # AI Code RAG + Debate Review",
            "pytest  # Run full automated test suite"
        ], ACCENT_BLUE)

        pptx_path = os.path.join(base_dir, "CodeReviewAI_Master_Presentation.pptx")
        prs.save(pptx_path)
        logger.info(f"Successfully created PowerPoint presentation at {pptx_path}")

    except Exception as pptx_err:
        logger.error(f"PowerPoint generation error: {pptx_err}")


if __name__ == "__main__":
    build_presentation_files()
