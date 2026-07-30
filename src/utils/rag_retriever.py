"""
TF-IDF Dynamic Few-Shot RAG Retriever for CodeReviewAI Phase 3
Retrieves Top-K semantically similar training PRs (with merge status & maintainer review comments)
to construct dynamic, contextually relevant few-shot prompts.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class TFIDFPRRetriever:
    """Dynamic Few-Shot RAG Retriever using TF-IDF and Cosine Similarity over training PRs."""

    def __init__(self, train_dataset: Optional[List[Dict[str, Any]]] = None):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.train_dataset: List[Dict[str, Any]] = []
        if train_dataset:
            self.fit(train_dataset)

    def fit(self, train_dataset: List[Dict[str, Any]]) -> None:
        """Indexes training dataset PRs by extracting combined text features (title, body, diff)."""
        if not train_dataset:
            logger.warning("Empty training dataset passed to TFIDFPRRetriever.")
            return

        self.train_dataset = train_dataset
        corpus = []
        for pr in train_dataset:
            title = str(pr.get("title") or "")
            body = str(pr.get("body") or "")
            diff_code = str(pr.get("diff_code") or pr.get("patch") or "")[:500]
            text = f"{title} {body} {diff_code}"
            corpus.append(text)

        self.vectorizer = TfidfVectorizer(max_features=2000, stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        logger.info(f"TFIDFPRRetriever indexed {len(train_dataset)} training PRs for dynamic few-shot retrieval.")

    def retrieve_similar_prs(self, query_pr: Dict[str, Any], top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieves Top-K most similar training PRs for a given query PR."""
        if not self.vectorizer or self.tfidf_matrix is None or not self.train_dataset:
            logger.warning("Retriever not fitted or empty dataset; returning empty retrieved list.")
            return []

        title = str(query_pr.get("title") or "")
        body = str(query_pr.get("body") or "")
        diff_code = str(query_pr.get("diff_code") or query_pr.get("patch") or "")[:500]
        query_text = f"{title} {body} {diff_code}"

        try:
            query_vec = self.vectorizer.transform([query_text])
            similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]
            
            # Sort indices by descending similarity
            sorted_indices = np.argsort(similarities)[::-1]
            retrieved = []
            query_id = query_pr.get("id")

            for idx in sorted_indices:
                candidate = self.train_dataset[idx]
                # Avoid retrieving the exact same PR if present in index
                if query_id and candidate.get("id") == query_id:
                    continue

                item = candidate.copy()
                item["similarity_score"] = round(float(similarities[idx]), 4)
                retrieved.append(item)

                if len(retrieved) >= top_k:
                    break

            return retrieved
        except Exception as err:
            logger.error(f"Error retrieving similar PRs: {err}")
            return self.train_dataset[:top_k]
