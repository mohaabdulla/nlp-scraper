"""Environmental scandal detection using TF-IDF sentence embeddings and cosine distance."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .text_processing import lemmatize_tokens
except ImportError:
    from text_processing import lemmatize_tokens


SCANDAL_KEYWORDS = [
    "pollution",
    "deforestation",
    "contamination",
    "ecological damage",
    "emissions violation",
    "toxic waste",
    "spill",
    "carbon emissions",
    "chemical spill",
    "oil spill",
    "waste disposal",
    "environmental lawsuit",
    "environmental violation",
    "hazardous waste",
    "water contamination",
]


class ScandalDetector:
    def split_sentences(self, text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [part.strip() for part in parts if part.strip()]

    def _candidate_sentences(self, headline: str, body: str, organizations: Iterable[str]) -> List[str]:
        organization_list = [organization.lower() for organization in organizations if organization]
        sentences = self.split_sentences(f"{headline} {body}")
        if not organization_list:
            return sentences[:5]

        candidates = []
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(organization in sentence_lower for organization in organization_list):
                candidates.append(sentence)
        return candidates or sentences[:5]

    def detect_scandal(self, headline: str, body: str, organizations: Iterable[str]) -> Dict[str, object]:
        candidate_sentences = self._candidate_sentences(headline, body, organizations)
        if not candidate_sentences:
            return {
                "scandal_distance": 1.0,
                "scandal_similarity": 0.0,
                "matched_keywords": [],
                "matched_sentence": "",
            }

        corpus = SCANDAL_KEYWORDS + candidate_sentences
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=False,
            tokenizer=lemmatize_tokens,
            token_pattern=None,
        )
        matrix = vectorizer.fit_transform(corpus)
        keyword_matrix = matrix[: len(SCANDAL_KEYWORDS)]
        sentence_matrix = matrix[len(SCANDAL_KEYWORDS) :]

        keyword_centroid = np.asarray(keyword_matrix.mean(axis=0)).reshape(1, -1)
        similarities = cosine_similarity(sentence_matrix, keyword_centroid).ravel()

        best_index = int(np.argmax(similarities))
        best_similarity = float(similarities[best_index])
        matched_sentence = candidate_sentences[best_index]

        sentence_lower = matched_sentence.lower()
        matched_keywords = [keyword for keyword in SCANDAL_KEYWORDS if keyword in sentence_lower]

        return {
            "scandal_distance": float(1.0 - best_similarity),
            "scandal_similarity": best_similarity,
            "matched_keywords": matched_keywords,
            "matched_sentence": matched_sentence,
        }
