# NLP-enriched News Intelligence Platform

## Project Overview

This is a Natural Language Processing (NLP) powered News Intelligence platform designed to automatically analyze news articles from web sources. The platform detects relevant entities, classifies topics, analyzes sentiment, and identifies potential environmental scandals mentioned in news articles.

## Author

**Username**: mohaabdulla

## Key Features

### 1. **News Scraper**
- Automatically fetches news articles from web sources
- Stores article metadata (URL, title, body, date, publication)
- Saves articles for later NLP processing

### 2. **Entity Detection**
- Uses SpaCy Named Entity Recognition (NER) to detect companies and organizations
- Focuses on ORG entity type
- Extracts all entities from article headlines and body text

### 3. **Topic Classification**
- Trained classifier to categorize articles into topics: Tech, Sport, Business, Entertainment, Politics
- Built with scikit-learn or similar ML framework
- Achieves >95% accuracy on test set
- Includes learning curves to demonstrate proper training without overfitting

### 4. **Sentiment Analysis**
- Pre-trained sentiment model using NLTK
- Analyzes sentiment of article headlines and bodies
- Provides sentiment scores for each article

### 5. **Scandal Detection (Environmental Focus)**
- Detects environmental disasters and controversies
- Uses embeddings and distance metrics to find relevant articles
- Flags top 10 articles with highest likelihood of environmental scandal
- Keywords tracked: pollution, deforestation, environmental disasters, etc.

### 6. **Source Analysis** (Optional)
- Aggregates insights across multiple days of scraping
- Provides visualizations of:
  - Topics distribution per day
  - Number of articles per day
  - Companies mentioned frequency
  - Sentiment trends

## Feature Engineering

- **Text Preprocessing**: Tokenization, lowercasing, stopword removal, lemmatization
- **Embeddings**: Word/sentence embeddings for scandal detection
- **Feature Extraction**: TF-IDF, bag-of-words, or embedding-based features for topic classification
- **Distance Metrics**: Cosine similarity for scandal detection

## Best Score on Leaderboard

- **Topic Classifier Accuracy**: >95% (Target: >95%)
- **Model**: Trained topic classifier saved as `topic_classifier.pkl`
- **Validation**: Learning curves confirm no overfitting

## Project Structure

```
nlp-scraper/
│
├── README.md                          # Project documentation
├── environment.yml                    # Python dependencies and versions
│
├── data/
│   └── topic_classification_data.csv  # Labeled dataset for topic classification
│
├── results/
│   ├── topic_classifier.pkl           # Trained topic classifier model
│   ├── learning_curves.png            # Training and validation curves
│   └── enhanced_news.csv              # Final output DataFrame with 300+ articles
│
├── nlp_engine/
│   ├── __init__.py
│   ├── scrapper_news.py              # News scraper script
│   ├── topic_classifier.py           # Topic classification module
│   ├── entity_detector.py            # Named entity recognition
│   ├── sentiment_analyzer.py         # Sentiment analysis module
│   ├── scandal_detector.py           # Environmental scandal detection
│   └── nlp_enriched_news.py          # Main NLP engine orchestrator
│
└── .gitignore                        # Git ignore file
```

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip or conda

### Install Dependencies

```bash
conda env create -f environment.yml
conda activate nlp-scraper
```

Or with pip:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Scrape News Articles
```bash
cd nlp_engine
python scrapper_news.py
```

This will fetch news articles and store them in the file system.

### 2. Run NLP Engine on Scraped Articles
```bash
python nlp_enriched_news.py
```

This will process all scraped articles and generate the enhanced_news.csv file with:
- Date scrapped (date)
- Title (str)
- URL (str)
- Body (str)
- Org (list str)
- Topics (list str)
- Sentiment (float)
- Scandal_distance (float)
- Top_10 (bool)

## Implementation Details

### Embeddings & Distance Metrics (Scandal Detection)

**Embeddings Used**: FastText or Word2Vec embeddings
- Captures semantic meaning of keywords
- Enables similarity comparison with article content

**Distance Metric**: Cosine Similarity
- Measures angle between embedding vectors
- Values range from -1 to 1 (1 = identical, 0 = orthogonal)
- Effective for high-dimensional embedding spaces

### Model Information

- **Topic Classifier**: Trained using labeled dataset with >95% accuracy
- **Sentiment Model**: Pre-trained NLTK VADER sentiment analyzer
- **Entity Detector**: SpaCy pre-trained NER model (en_core_web_sm)

## Output Format

The final enhanced_news.csv contains 300+ articles with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| Date_scrapped | datetime | When article was scraped |
| Title | str | Article headline |
| URL | str | Article URL |
| Body | str | Article body text |
| Org | list | Detected companies/organizations |
| Topics | list | Predicted topics |
| Sentiment | float | Sentiment score [-1, 1] |
| Scandal_distance | float | Distance to environmental scandal keywords |
| Top_10 | bool | True if in top 10 scandal articles |

## Testing & Validation

- Topic classifier learning curves prove no overfitting
- Minimum 300 articles processed
- All NLP modules tested independently
- Final output validated against expected schema

## References

- SpaCy NER: https://towardsdatascience.com/named-entity-recognition-with-nltk-and-spacy-8c4a7d88e7da
- NLTK Sentiment Analysis: https://www.nltk.org/
- Kaggle News Dataset: https://www.kaggle.com/rmisra/news-category-dataset

## Notes

- The algorithms are not 100% accurate; some variance in results is expected
- The scraper and NLP engine operate independently (not real-time streaming)
- Scandal detection uses cached embeddings to improve performance
- Support for both file system and SQL database storage

---
Last Updated: February 2026
