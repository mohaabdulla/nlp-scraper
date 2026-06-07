"""Shared text preprocessing helpers."""

from __future__ import annotations

import re
from typing import List

from nltk.stem import WordNetLemmatizer


_LEMMATIZER = WordNetLemmatizer()


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def lemmatize_token(token: str) -> str:
    # Apply verb then noun lemmatization to reduce common inflections.
    token = _LEMMATIZER.lemmatize(token, "v")
    token = _LEMMATIZER.lemmatize(token, "n")
    return token


def lemmatize_tokens(text: str) -> List[str]:
    normalized = normalize_text(text)
    return [lemmatize_token(token) for token in normalized.split() if token]


def lemmatize_text(text: str) -> str:
    return " ".join(lemmatize_tokens(text))
