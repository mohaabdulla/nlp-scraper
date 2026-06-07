# NLP-enriched News Intelligence Platform

## Overview

This project scrapes 300 recent news articles, enriches them with organization detection, topic classification, sentiment analysis, and environmental scandal scoring, then stores the final 300-row deliverable in `results/enhanced_news.csv`.

## Repository Structure

```text
project
.
├── data
│   ├── News_Category_Dataset_v3.json
│   ├── articles.csv
│   ├── articles.db
│   ├── articles.json
│   ├── topic_classifier_test.csv
│   └── topic_classifier_train.csv
├── nlp_enriched_news.py
├── nlp_engine
│   ├── entity_detector.py
│   ├── nlp_enriched_news.py
│   ├── scraper_news.py
│   ├── scandal_detector.py
│   ├── sentiment_analyzer.py
│   ├── text_processing.py
│   └── topic_classifier.py
├── README.md
├── requirements.txt
├── results
│   ├── enhanced_news.csv
│   ├── learning_curves.png
│   ├── processing_summary.txt
│   ├── topic_classifier.pkl
│   └── training_model.py
└── scraper_news.py
```

## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

If the SpaCy model is unavailable, the pipeline falls back to regex-based organization detection.

## Usage

Scrape and store 300 articles:

```bash
python scraper_news.py
```

Train the topic classifier and create learning curves:

```bash
python results/training_model.py
```

Run NLP enrichment on the stored 300 articles:

```bash
python nlp_enriched_news.py
```

## Topic Classifier

The classifier is trained only on the 5 required topics:

- `Tech`
- `Sport`
- `Business`
- `Entertainment`
- `Politics`

The training script builds balanced train and test CSV files from `data/News_Category_Dataset_v3.json`, saves the fitted model to `results/topic_classifier.pkl`, and saves learning curves to `results/learning_curves.png`.

Before TF-IDF vectorization, the text is normalized and lemmatized with NLTK `WordNetLemmatizer`. The TF-IDF vectorizer then builds the vocabulary-to-column mapping internally through its fitted `vocabulary_` dictionary.

## Scandal Detection

Environmental scandal detection uses sentence-level TF-IDF embeddings and cosine similarity:

1. Split each article into sentences.
2. Keep sentences that mention detected organizations.
3. Build TF-IDF vectors for the candidate sentences and the environmental scandal keyword set.
4. Compute cosine similarity between each candidate sentence and the keyword centroid.
5. Save `scandal_distance = 1 - best_similarity`.
6. Flag the 10 lowest-distance articles with `top_10 = True`.

This approach was chosen because it is deterministic, offline, lightweight, and auditable without requiring large external embedding downloads.

## Final CSV Schema

`results/enhanced_news.csv` contains exactly these columns:

- `unique_id`
- `url`
- `date_scraped`
- `headline`
- `body`
- `org`
- `topics`
- `sentiment`
- `scandal_distance`
- `top_10`
