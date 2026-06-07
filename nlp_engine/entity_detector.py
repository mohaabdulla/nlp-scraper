"""Organization extraction with SpaCy when available and regex fallback otherwise."""

from __future__ import annotations

import re
from typing import Dict, List


try:
    import spacy
except Exception:
    spacy = None


ORG_SUFFIXES = (
    "Inc",
    "Corp",
    "Corporation",
    "Ltd",
    "LLC",
    "Group",
    "Company",
    "Co",
    "PLC",
    "Bank",
    "Airlines",
    "Motors",
    "Systems",
    "Technologies",
)

KNOWN_ORGS = (
    "Apple",
    "Microsoft",
    "Google",
    "Amazon",
    "Meta",
    "Tesla",
    "OpenAI",
    "Nvidia",
    "Intel",
    "IBM",
    "Reuters",
    "BBC",
    "NASA",
    "FIFA",
    "NATO",
    "UN",
    "EU",
    "CNN",
    "Disney",
    "Netflix",
)


class EntityDetector:
    def __init__(self) -> None:
        self.nlp = None
        if spacy is not None:
            for model_name in ("en_core_web_sm", "en_core_web_md"):
                try:
                    self.nlp = spacy.load(model_name)
                    break
                except Exception:
                    continue

    def _extract_with_spacy(self, text: str) -> List[str]:
        if self.nlp is None:
            return []
        doc = self.nlp(text)
        return [entity.text.strip() for entity in doc.ents if entity.label_ == "ORG"]

    def _extract_with_patterns(self, text: str) -> List[str]:
        organizations: List[str] = []

        for org in KNOWN_ORGS:
            if re.search(rf"\b{re.escape(org)}\b", text, flags=re.IGNORECASE):
                organizations.append(org)

        suffix_pattern = "|".join(re.escape(suffix) for suffix in ORG_SUFFIXES)
        compound_pattern = re.compile(
            rf"\b(?:[A-Z][A-Za-z&.-]*\s){{0,3}}(?:{suffix_pattern})\b"
        )
        organizations.extend(match.group(0).strip() for match in compound_pattern.finditer(text))

        acronym_pattern = re.compile(r"\b[A-Z]{2,6}\b")
        organizations.extend(match.group(0) for match in acronym_pattern.finditer(text))

        deduped: List[str] = []
        seen = set()
        for org in organizations:
            cleaned = org.strip(" ,.;:")
            if len(cleaned) < 2:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(cleaned)
        return deduped

    def extract_org_entities(self, text: str) -> List[str]:
        found = self._extract_with_spacy(text)
        if not found:
            found = self._extract_with_patterns(text)
        return found

    def extract_from_article(self, headline: str, body: str) -> Dict[str, object]:
        headline_orgs = self.extract_org_entities(headline)
        body_orgs = self.extract_org_entities(body)

        merged: List[str] = []
        seen = set()
        for org in headline_orgs + body_orgs:
            key = org.lower()
            if key not in seen:
                seen.add(key)
                merged.append(org)

        return {
            "headline_organizations": headline_orgs,
            "body_organizations": body_orgs,
            "all_organizations": merged,
            "organization_count": len(merged),
        }
