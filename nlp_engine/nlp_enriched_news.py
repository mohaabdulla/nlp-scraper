"""Run the NLP enrichment pipeline on the stored article set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
import uuid

import pandas as pd
from tqdm import tqdm

try:
    from .entity_detector import EntityDetector
    from .scandal_detector import ScandalDetector
    from .sentiment_analyzer import SentimentAnalyzer
    from .topic_classifier import MODEL_PATH, TopicClassifier
except ImportError:
    from entity_detector import EntityDetector
    from scandal_detector import ScandalDetector
    from sentiment_analyzer import SentimentAnalyzer
    from topic_classifier import MODEL_PATH, TopicClassifier


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "articles.json"
OUTPUT_PATH = REPO_ROOT / "results" / "enhanced_news.csv"
SUMMARY_PATH = REPO_ROOT / "results" / "processing_summary.txt"
ARTICLE_LIMIT = 300


class NLPEngine:
    def __init__(self) -> None:
        self.topic_classifier = TopicClassifier.load_model(MODEL_PATH)
        self.entity_detector = EntityDetector()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.scandal_detector = ScandalDetector()

    def process_article(self, article: Dict[str, object]) -> Dict[str, object]:
        headline = str(article.get("headline", ""))
        body = str(article.get("body", ""))
        url = str(article.get("url", ""))
        combined_text = f"{headline} {body}".strip()

        entities = self.entity_detector.extract_from_article(headline, body)
        organizations = entities["all_organizations"]

        topic, _confidence = self.topic_classifier.predict(combined_text)
        sentiment = self.sentiment_analyzer.analyze_article_sentiment(headline, body)
        scandal = self.scandal_detector.detect_scandal(headline, body, organizations)

        return {
            "unique_id": article.get("unique_id") or str(uuid.uuid4()),
            "url": url,
            "date_scraped": article.get("date_scraped")
            or str(article.get("fetch_date", ""))[:10]
            or article.get("published_at")
            or article.get("date_published"),
            "headline": headline,
            "body": body,
            "org": organizations,
            "topics": [topic],
            "sentiment": float(sentiment["overall"]),
            "scandal_distance": float(scandal["scandal_distance"]),
            "top_10": False,
        }

    def process_articles(self, articles: List[Dict[str, object]]) -> List[Dict[str, object]]:
        enriched: List[Dict[str, object]] = []
        for article in tqdm(articles, desc="Enriching articles"):
            enriched.append(self.process_article(article))
        return self._flag_top_10(enriched)

    def _flag_top_10(self, articles: List[Dict[str, object]]) -> List[Dict[str, object]]:
        ranked = sorted(enumerate(articles), key=lambda item: item[1]["scandal_distance"])
        top_indexes = {index for index, _article in ranked[:10]}
        for index, article in enumerate(articles):
            article["top_10"] = index in top_indexes
        return articles


def load_articles(path: Path = DATA_PATH, limit: int = ARTICLE_LIMIT) -> List[Dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        raw_articles = json.load(handle)

    deduped: List[Dict[str, object]] = []
    seen_urls = set()
    for article in raw_articles:
        url = article.get("url")
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        deduped.append(article)

    deduped.sort(key=lambda article: str(article.get("published_at") or article.get("date_scraped") or ""), reverse=True)
    return deduped[:limit]


def save_results(articles: List[Dict[str, object]], output_path: Path = OUTPUT_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "unique_id",
        "url",
        "date_scraped",
        "headline",
        "body",
        "org",
        "topics",
        "sentiment",
        "scandal_distance",
        "top_10",
    ]
    dataframe = pd.DataFrame(articles, columns=columns)
    dataframe.to_csv(output_path, index=False)

    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        handle.write("NLP Processing Summary\n")
        handle.write("======================\n\n")
        handle.write(f"Total Articles Processed: {len(dataframe)}\n")
        handle.write(f"Unique URLs: {dataframe['url'].nunique()}\n")
        handle.write(f"Average Sentiment: {dataframe['sentiment'].mean():.4f}\n")
        handle.write(f"Top 10 Scandal Flags: {int(dataframe['top_10'].sum())}\n\n")
        handle.write("Topic Distribution:\n")
        for topic, count in dataframe["topics"].apply(lambda values: values[0] if values else "Unknown").value_counts().items():
            handle.write(f"  {topic}: {count}\n")


def main() -> None:
    articles = load_articles()
    if len(articles) != ARTICLE_LIMIT:
        raise RuntimeError(f"Expected {ARTICLE_LIMIT} articles, found {len(articles)}.")

    engine = NLPEngine()
    enriched_articles = engine.process_articles(articles)
    save_results(enriched_articles)

    print(f"Processed {len(enriched_articles)} articles")
    print(f"Saved results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
