"""
Generate Publication-Grade PDF and HTML for README.md
Converts README.md to HTML with styled callouts, tables, typography, and renders README.pdf via Edge.
"""

import os
import sys
import logging

sys.path.insert(0, os.path.abspath("."))
from src.utils.pdf_generator import generate_pdf_from_markdown, markdown_to_html

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def build_readme_pdf():
    base_dir = os.path.abspath(".")
    readme_md = os.path.join(base_dir, "README.md")
    readme_pdf = os.path.join(base_dir, "README.pdf")
    readme_html = os.path.join(base_dir, "README.html")

    logger.info("Converting README.md to HTML and PDF...")
    with open(readme_md, "r", encoding="utf-8") as f:
        readme_text = f.read()

    # Generate HTML content
    html_out = markdown_to_html(readme_text, base_dir)
    with open(readme_html, "w", encoding="utf-8") as f:
        f.write(html_out)

    try:
        pdf_path = generate_pdf_from_markdown(readme_md, readme_pdf)
        logger.info(f"Successfully generated README PDF at: {pdf_path}")
    except Exception as err:
        logger.error(f"Error generating README PDF: {err}")
        raise err

if __name__ == "__main__":
    build_readme_pdf()
