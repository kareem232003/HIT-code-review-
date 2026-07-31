"""
PDF Generator Utility for CodeReviewAI Reports
Converts Markdown reports to aesthetically styled HTML and renders publication-ready PDF deliverables using Chromium (Edge).
"""

import os
import re
import logging
import subprocess
import markdown
from typing import Optional

logger = logging.getLogger(__name__)

EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS_STYLES = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

@page {
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
}

body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #1e293b;
    line-height: 1.6;
    font-size: 13px;
    background-color: #ffffff;
    margin: 0;
    padding: 0;
}

/* Header Banner */
.header-banner {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    color: #ffffff;
    padding: 24px 28px;
    border-radius: 12px;
    margin-bottom: 24px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
}

.header-banner h1 {
    color: #ffffff;
    font-size: 22px;
    font-weight: 800;
    margin: 0 0 10px 0;
    border: none;
    padding: 0;
    letter-spacing: -0.5px;
}

.header-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 11px;
    color: #94a3b8;
}

.header-badge {
    background: rgba(255, 255, 255, 0.12);
    color: #f1f5f9;
    padding: 4px 10px;
    border-radius: 20px;
    font-weight: 500;
    border: 1px solid rgba(255, 255, 255, 0.15);
}

/* Headings */
h1 {
    font-size: 20px;
    font-weight: 800;
    color: #0f172a;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 8px;
    margin-top: 28px;
    margin-bottom: 16px;
    letter-spacing: -0.3px;
}

h2 {
    font-size: 16px;
    font-weight: 700;
    color: #1e293b;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 6px;
    margin-top: 24px;
    margin-bottom: 14px;
}

h3 {
    font-size: 14px;
    font-weight: 600;
    color: #334155;
    margin-top: 18px;
    margin-bottom: 10px;
}

/* Stat KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 12px;
    margin: 20px 0;
}

.kpi-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
}

.kpi-value {
    font-size: 22px;
    font-weight: 800;
    color: #2563eb;
    margin-bottom: 4px;
}

.kpi-label {
    font-size: 11px;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Page Break Controls */
h1, h2, h3 {
    page-break-after: avoid;
    break-after: avoid;
}

.figure-container, .alert, blockquote {
    page-break-inside: avoid;
    break-inside: avoid;
}

/* Tables */
table {
    width: 100%;
    border-collapse: collapse;
    margin: 14px 0;
    font-size: 10px;
    border: 1px solid #cbd5e1;
    page-break-inside: auto;
}

tr {
    page-break-inside: avoid;
    break-inside: avoid;
}

th {
    background-color: #f1f5f9;
    color: #1e293b;
    font-weight: 700;
    text-align: left;
    padding: 6px 7px;
    border: 1px solid #cbd5e1;
    font-size: 10px;
    line-height: 1.35;
}

td {
    padding: 6px 7px;
    border: 1px solid #e2e8f0;
    color: #334155;
    font-size: 9.5px;
    line-height: 1.35;
}

tr:nth-child(even) td {
    background-color: #f8fafc;
}

/* Callout Alerts */
.alert {
    padding: 12px 16px;
    border-radius: 8px;
    margin: 16px 0;
    font-size: 12px;
    line-height: 1.5;
    page-break-inside: avoid;
}

.alert-note {
    background-color: #eff6ff;
    border-left: 4px solid #3b82f6;
    color: #1e40af;
}

.alert-tip {
    background-color: #f0fdf4;
    border-left: 4px solid #22c55e;
    color: #166534;
}

.alert-important {
    background-color: #fefce8;
    border-left: 4px solid #eab308;
    color: #854d0e;
}

.alert-warning {
    background-color: #fff1f2;
    border-left: 4px solid #f43f5e;
    color: #9f1239;
}

/* Figures & Images */
.figure-container {
    text-align: center;
    margin: 20px 0;
    page-break-inside: avoid;
}

img {
    max-width: 100%;
    height: auto;
    border-radius: 8px;
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.08);
    border: 1px solid #e2e8f0;
}

.figure-caption {
    font-size: 11px;
    color: #64748b;
    font-style: italic;
    margin-top: 6px;
}

/* Code & Pre */
code {
    font-family: 'JetBrains Mono', monospace;
    background-color: #f1f5f9;
    color: #0f172a;
    padding: 2px 5px;
    border-radius: 4px;
    font-size: 11px;
}

pre {
    background-color: #0f172a;
    color: #f8fafc;
    padding: 12px 16px;
    border-radius: 8px;
    overflow-x: auto;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    line-height: 1.45;
    page-break-inside: avoid;
}

pre code {
    background: none;
    color: inherit;
    padding: 0;
}

/* Footer */
.report-footer {
    margin-top: 30px;
    padding-top: 12px;
    border-top: 1px solid #e2e8f0;
    font-size: 10px;
    color: #94a3b8;
    text-align: center;
}
"""


def clean_math_and_symbols(text: str) -> str:
    """Replaces raw TeX math strings with clean, readable unicode symbols for Markdown & HTML."""
    text = re.sub(r'\$\\le\s*(\d+)\$', r'≤ \1', text)
    text = re.sub(r'\$\\le\s*', '≤ ', text)
    text = re.sub(r'\$\\ge\s*(\d+)\$', r'≥ \1', text)
    text = re.sub(r'\$\\ge\s*', '≥ ', text)
    text = re.sub(r'\$>\s*(\d+)\$', r'> \1', text)
    text = re.sub(r'\$<\s*(\d+)\$', r'< \1', text)
    text = re.sub(r'\$G=\(V,E\)\$', 'G = (V, E)', text)
    text = re.sub(r'\$M = E - V \+ 2\$', 'M = E - V + 2', text)
    text = re.sub(r'\$E - N \+ 2\$', 'E - N + 2', text)
    text = re.sub(r'\$\\frac\{.*?\}\{.*?\}\$', 'deletions / (total_changes + 1)', text)
    text = re.sub(r'\$80/20\$', '80/20', text)
    return text


def convert_markdown_alerts(md_text: str) -> str:
    """Converts GitHub Markdown alerts (> [!NOTE], > [!WARNING], etc.) into HTML styled callouts with full inner markdown parsing."""
    pattern = r'>\s*\[\!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*\n((?:>.*\n?)+)'
    
    def process_block(m):
        atype = m.group(1).lower()
        lines = m.group(2).splitlines()
        clean_lines = [re.sub(r'^>\s*', '', l) for l in lines]
        raw_body = '\n'.join(clean_lines)
        raw_body = clean_math_and_symbols(raw_body)
        # Parse inner markdown formatting (bold, code, italics)
        parsed_html = markdown.markdown(raw_body, extensions=['tables', 'fenced_code', 'sane_lists'])
        if parsed_html.startswith("<p>") and parsed_html.endswith("</p>"):
            parsed_html = parsed_html[3:-4]
        return f'<div class="alert alert-{atype}"><strong>{atype.upper()}:</strong> {parsed_html}</div>\n'

    return re.sub(pattern, process_block, md_text)


def markdown_to_html(md_text: str, base_dir: str) -> str:
    """Converts Markdown report string to full HTML document with embedded CSS."""
    # Clean raw TeX math strings to clean unicode
    md_text = clean_math_and_symbols(md_text)
    
    # Convert GitHub alert blockquotes
    md_processed = convert_markdown_alerts(md_text)

    # Transform image relative paths to absolute file:/// URIs for Edge renderer
    def replace_img_path(match):
        alt = match.group(1)
        src = match.group(2)
        if not src.startswith("http") and not src.startswith("file:"):
            abs_src = os.path.abspath(os.path.join(base_dir, src))
            src_uri = "file:///" + abs_src.replace("\\", "/")
        else:
            src_uri = src
        return f'<div class="figure-container"><img src="{src_uri}" alt="{alt}"><div class="figure-caption">{alt}</div></div>'

    md_processed = re.sub(r'!\[(.*?)\]\((.*?)\)', replace_img_path, md_processed)

    # Convert MD to HTML
    html_body = markdown.markdown(
        md_processed,
        extensions=['tables', 'fenced_code', 'toc', 'sane_lists']
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>CodeReviewAI Report</title>
    <style>{CSS_STYLES}</style>
</head>
<body>
    {html_body}
    <div class="report-footer">
        Generated automatically by CodeReviewAI Intelligent Analysis Engine
    </div>
</body>
</html>"""
    return full_html



def generate_pdf_from_markdown(md_file_path: str, output_pdf_path: str) -> str:
    """Converts Markdown report file to PDF using headless Edge browser."""
    abs_md_path = os.path.abspath(md_file_path)
    if not os.path.exists(abs_md_path):
        raise FileNotFoundError(f"Markdown report not found at {abs_md_path}")

    base_dir = os.path.dirname(abs_md_path)
    with open(abs_md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    html_content = markdown_to_html(md_text, base_dir)
    temp_html_path = abs_md_path.replace(".md", "_temp.html")
    with open(temp_html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    abs_output_pdf = os.path.abspath(output_pdf_path)
    os.makedirs(os.path.dirname(abs_output_pdf), exist_ok=True)

    if not os.path.exists(EDGE_PATH):
        raise FileNotFoundError(f"Microsoft Edge executable not found at {EDGE_PATH}")

    # Format input HTML as absolute file URI for Chromium Edge
    html_uri = "file:///" + temp_html_path.replace("\\", "/")

    cmd = [
        EDGE_PATH,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={abs_output_pdf}",
        html_uri
    ]

    logger.info(f"Rendering PDF via Edge: {abs_output_pdf}")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if os.path.exists(temp_html_path):
        try:
            os.remove(temp_html_path)
        except Exception:
            pass

    if os.path.exists(abs_output_pdf) and os.path.getsize(abs_output_pdf) > 0:
        logger.info(f"Successfully generated PDF report at {abs_output_pdf}")
        return abs_output_pdf
    else:
        raise RuntimeError(f"Edge PDF generation failed with code {result.returncode}: {result.stderr}")

