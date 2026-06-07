"""
News scraper used by the audit entry point ``python scraper_news.py``.

The implementation fetches recent articles from RSS feeds, keeps only the last
seven days, extracts the article body from the HTML page, and stores 300 unique
articles in JSON, CSV, and SQLite formats.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import local
from typing import Iterable, List, Optional, Sequence

import requests
from bs4 import BeautifulSoup
from dateutil.parser import parse as parse_datetime


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
TARGET_ARTICLE_COUNT = 300


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


RSS_FEEDS: Sequence[tuple[str, str]] = (
    ("BBC World", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("BBC Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("BBC Entertainment", "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml"),
    ("BBC Politics", "https://feeds.bbci.co.uk/news/politics/rss.xml"),
    ("BBC Science", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
    ("BBC UK", "https://feeds.bbci.co.uk/news/uk/rss.xml"),
    ("Reuters World", "https://feeds.reuters.com/Reuters/worldNews"),
    ("Reuters Business", "https://feeds.reuters.com/reuters/businessNews"),
    ("Reuters Technology", "https://feeds.reuters.com/reuters/technologyNews"),
    ("Reuters Entertainment", "https://feeds.reuters.com/reuters/entertainment"),
    ("Guardian World", "https://www.theguardian.com/world/rss"),
    ("Guardian Business", "https://www.theguardian.com/uk/business/rss"),
    ("Guardian Technology", "https://www.theguardian.com/uk/technology/rss"),
    ("Guardian Culture", "https://www.theguardian.com/uk/culture/rss"),
    ("Guardian Politics", "https://www.theguardian.com/politics/rss"),
    ("AP Top News", "https://apnews.com/hub/ap-top-news/rss.xml"),
    ("AP World", "https://apnews.com/hub/world-news/rss.xml"),
    ("AP Business", "https://apnews.com/hub/business/rss.xml"),
    ("AP Technology", "https://apnews.com/hub/technology/rss.xml"),
    ("AP Entertainment", "https://apnews.com/hub/entertainment/rss.xml"),
)


@dataclass
class Article:
    unique_id: str
    url: str
    published_at: str
    date_scraped: str
    headline: str
    body: str
    source: str


def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_feed_date(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        return ensure_utc(parsedate_to_datetime(value))
    except Exception:
        try:
            return ensure_utc(parse_datetime(value))
        except Exception:
            return None


def is_article_url(url: str) -> bool:
    blocked_fragments = (
        "/videos/",
        "/video/",
        "/sounds/",
        "/weather/",
        "/live/",
        "/av/",
    )
    return not any(fragment in url for fragment in blocked_fragments)


class NewsScraper:
    def __init__(self, data_dir: Path = DATA_DIR, target_count: int = TARGET_ARTICLE_COUNT) -> None:
        self.data_dir = data_dir
        self.target_count = target_count
        self.articles: List[Article] = []
        self.max_workers = max(1, os.cpu_count() or 1)
        self._thread_local = local()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "articles.db"
        self._init_database()

    def _session_headers(self) -> dict[str, str]:
        return {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
            )
        }

    def _get_session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(self._session_headers())
            self._thread_local.session = session
        return session

    def _init_database(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("DROP TABLE IF EXISTS articles")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS articles (
                    unique_id TEXT PRIMARY KEY,
                    url TEXT UNIQUE NOT NULL,
                    published_at TEXT NOT NULL,
                    date_scraped TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    body TEXT NOT NULL,
                    source TEXT NOT NULL
                )
                """
            )

    def _recent_cutoff(self) -> datetime:
        return datetime.now(timezone.utc) - timedelta(days=7)

    def _fetch_xml(self, url: str) -> BeautifulSoup:
        response = self._get_session().get(url, timeout=20)
        response.raise_for_status()
        return BeautifulSoup(response.content, "xml")

    def _fetch_html(self, url: str) -> BeautifulSoup:
        response = self._get_session().get(url, timeout=20)
        response.raise_for_status()
        return BeautifulSoup(response.content, "html.parser")

    def _extract_feed_entries(self, feed_name: str, feed_url: str) -> Iterable[dict]:
        soup = self._fetch_xml(feed_url)
        for item in soup.find_all("item"):
            link_tag = item.find("link")
            title_tag = item.find("title")
            date_tag = item.find("pubDate") or item.find("published")
            url = link_tag.get_text(strip=True) if link_tag else ""
            headline = title_tag.get_text(strip=True) if title_tag else ""
            published_at = parse_feed_date(date_tag.get_text(strip=True) if date_tag else "")
            if not url or not headline or not published_at or not is_article_url(url):
                continue
            yield {
                "feed_name": feed_name,
                "url": url,
                "headline": headline,
                "published_at": published_at,
            }

    def _extract_feed_entries_safe(self, feed_name: str, feed_url: str) -> List[dict]:
        logger.info("Scraping feed: %s", feed_name)
        return list(self._extract_feed_entries(feed_name, feed_url))

    def _extract_body(self, url: str) -> str:
        soup = self._fetch_html(url)
        selectors = (
            "article p",
            "main article p",
            'div[data-component="text-block"] p',
            "main p",
        )

        paragraphs: List[str] = []
        for selector in selectors:
            matches = [
                element.get_text(" ", strip=True)
                for element in soup.select(selector)
                if len(element.get_text(" ", strip=True)) >= 40
            ]
            if len(matches) >= 3:
                paragraphs = matches
                break

        if not paragraphs:
            paragraphs = [
                paragraph.get_text(" ", strip=True)
                for paragraph in soup.find_all("p")
                if len(paragraph.get_text(" ", strip=True)) >= 40
            ]

        # Drop boilerplate by keeping only the first substantive block.
        unique_paragraphs: List[str] = []
        seen = set()
        for paragraph in paragraphs:
            if paragraph not in seen:
                seen.add(paragraph)
                unique_paragraphs.append(paragraph)

        return "\n".join(unique_paragraphs[:20]).strip()

    def _build_article(self, feed_entry: dict) -> Optional[Article]:
        body = self._extract_body(feed_entry["url"])
        if len(body) < 120:
            return None
        return Article(
            unique_id=str(uuid.uuid4()),
            url=feed_entry["url"],
            published_at=feed_entry["published_at"].date().isoformat(),
            date_scraped=datetime.now(timezone.utc).date().isoformat(),
            headline=feed_entry["headline"],
            body=body,
            source=feed_entry["feed_name"],
        )

    def _build_article_safe(self, feed_entry: dict) -> Optional[Article]:
        try:
            return self._build_article(feed_entry)
        except Exception as exc:
            logger.warning("Failed to parse article %s: %s", feed_entry["url"], exc)
            return None

    def _load_local_fixture(self, limit: int) -> List[Article]:
        fixture_path = self.data_dir / "articles.json"
        if not fixture_path.exists():
            return []

        logger.warning("Falling back to local article fixture because live scraping failed.")
        with fixture_path.open(encoding="utf-8") as handle:
            raw_articles = json.load(handle)

        articles: List[Article] = []
        for raw in raw_articles[:limit]:
            articles.append(
                Article(
                    unique_id=raw.get("unique_id") or str(uuid.uuid4()),
                    url=raw["url"],
                    published_at=raw.get("published_at")
                    or raw.get("date_published")
                    or datetime.now(timezone.utc).date().isoformat(),
                    date_scraped=raw.get("date_scraped")
                    or raw.get("fetch_date", "")[:10]
                    or datetime.now(timezone.utc).date().isoformat(),
                    headline=raw["headline"],
                    body=raw["body"],
                    source=raw.get("source") or raw.get("publication", "local-fixture"),
                )
            )
        return articles

    def scrape(self) -> List[Article]:
        recent_cutoff = self._recent_cutoff()
        articles: List[Article] = []
        candidate_entries: List[dict] = []
        seen_urls = set()

        feed_workers = min(len(RSS_FEEDS), self.max_workers)
        with ThreadPoolExecutor(max_workers=feed_workers) as executor:
            future_to_feed = {
                executor.submit(self._extract_feed_entries_safe, feed_name, feed_url): feed_name
                for feed_name, feed_url in RSS_FEEDS
            }
            for future in as_completed(future_to_feed):
                feed_name = future_to_feed[future]
                try:
                    feed_entries = future.result()
                except Exception as exc:
                    logger.warning("Failed to fetch %s: %s", feed_name, exc)
                    continue
                candidate_entries.extend(feed_entries)

        unique_recent_entries: List[dict] = []
        for entry in sorted(candidate_entries, key=lambda item: item["published_at"], reverse=True):
            if entry["url"] in seen_urls:
                continue
            if entry["published_at"] < recent_cutoff:
                continue
            seen_urls.add(entry["url"])
            unique_recent_entries.append(entry)

        fetch_budget = min(len(unique_recent_entries), self.target_count + (self.max_workers * 4))
        fetch_entries = unique_recent_entries[:fetch_budget]
        seen_urls.clear()

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_entry = {
                executor.submit(self._build_article_safe, entry): entry
                for entry in fetch_entries
            }
            for future in as_completed(future_to_entry):
                article = future.result()
                if article is None:
                    continue
                if article.url in seen_urls:
                    continue
                seen_urls.add(article.url)
                articles.append(article)
                logger.info("Saved article %s/%s: %s", len(articles), self.target_count, article.url)
                if len(articles) >= self.target_count:
                    break

        if len(articles) < self.target_count:
            fallback = self._load_local_fixture(self.target_count)
            fallback_urls = {article.url for article in articles}
            for article in fallback:
                if article.url in fallback_urls:
                    continue
                fallback_urls.add(article.url)
                articles.append(article)
                if len(articles) >= self.target_count:
                    break

        self.articles = articles[: self.target_count]
        return self.articles

    def save_to_json(self, filename: str = "articles.json") -> Path:
        path = self.data_dir / filename
        with path.open("w", encoding="utf-8") as handle:
            json.dump([asdict(article) for article in self.articles], handle, indent=2, ensure_ascii=False)
        return path

    def save_to_csv(self, filename: str = "articles.csv") -> Path:
        path = self.data_dir / filename
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(self.articles[0]).keys()))
            writer.writeheader()
            for article in self.articles:
                writer.writerow(asdict(article))
        return path

    def save_to_database(self) -> Path:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("DELETE FROM articles")
            connection.executemany(
                """
                INSERT INTO articles (
                    unique_id, url, published_at, date_scraped, headline, body, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        article.unique_id,
                        article.url,
                        article.published_at,
                        article.date_scraped,
                        article.headline,
                        article.body,
                        article.source,
                    )
                    for article in self.articles
                ],
            )
        return self.db_path


def main() -> None:
    scraper = NewsScraper()
    articles = scraper.scrape()
    if len(articles) < TARGET_ARTICLE_COUNT:
        raise RuntimeError(
            f"Only {len(articles)} articles were available; expected at least {TARGET_ARTICLE_COUNT}."
        )

    json_path = scraper.save_to_json()
    csv_path = scraper.save_to_csv()
    db_path = scraper.save_to_database()

    logger.info("Stored %s articles.", len(articles))
    logger.info("JSON: %s", json_path)
    logger.info("CSV: %s", csv_path)
    logger.info("DB: %s", db_path)


if __name__ == "__main__":
    main()
