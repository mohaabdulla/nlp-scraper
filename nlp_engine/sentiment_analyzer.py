"""Sentiment analysis using NLTK VADER."""

from __future__ import annotations

from typing import Dict

from nltk.sentiment import SentimentIntensityAnalyzer


class SentimentAnalyzer:
    def __init__(self) -> None:
        self.analyzer = SentimentIntensityAnalyzer()

    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        if not text.strip():
            return {"positive": 0.0, "negative": 0.0, "neutral": 1.0, "compound": 0.0}
        scores = self.analyzer.polarity_scores(text)
        return {
            "positive": float(scores["pos"]),
            "negative": float(scores["neg"]),
            "neutral": float(scores["neu"]),
            "compound": float(scores["compound"]),
        }

    def analyze_article_sentiment(self, headline: str, body: str) -> Dict[str, float]:
        headline_scores = self.analyze_sentiment(headline)
        body_scores = self.analyze_sentiment(body)
        compound = (headline_scores["compound"] + body_scores["compound"]) / 2
        return {
            "headline": headline_scores["compound"],
            "body": body_scores["compound"],
            "overall": compound,
        }
