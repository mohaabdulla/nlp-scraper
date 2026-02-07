# NLP-enriched News Intelligence Platform - TODO List

## Phase 1: Project Setup & Validation

### 1.1 Project Structure ✓
- [x] Create `/data` directory
- [x] Create `/results` directory
- [x] Create `/nlp_engine` directory
- [x] Create `README.md` file
- [x] Create `environment.yml` file
- [x] Verify structure matches specifications

### 1.2 README.md Validation (✓ COMPLETED)
- [x] Provide project introduction and overview
- [x] Include author username (mohaabdulla)
- [x] Document all features implemented
- [x] Explain feature engineering approach
- [x] Show target best score on leaderboard (>95% accuracy)
- [x] Include installation and usage instructions
- [x] Explain embeddings choice and distance metric

### 1.3 Environment & Dependencies (✓ COMPLETED)
- [x] List all required libraries with versions
- [x] Include web scraping libraries (requests, beautifulsoup4, selenium)
- [x] Include NLP libraries (spacy, nltk, scikit-learn)
- [x] Include embedding libraries (fasttext, gensim)
- [x] Include data processing (pandas, numpy, scipy)
- [x] Include visualization (matplotlib, seaborn)
- [x] Include model persistence (joblib, pickle)
- [x] Include database support (sqlalchemy, sqlite3)

---

## Phase 2: News Scraper Implementation

### 2.1 Scraper Module Development
- [ ] Create `nlp_engine/scrapper_news.py`
- [ ] Implement news source selection (choose reliable website)
- [ ] Build HTML parsing logic using BeautifulSoup
- [ ] Extract: URL, headline, body, date, publication source
- [ ] Implement file system storage (organized by date)
- [ ] Add optional SQL database storage
- [ ] Implement error handling and retry logic
- [ ] Add request headers and user-agent rotation

### 2.2 Scraper Testing
- [ ] Run: `python scrapper_news.py`
- [ ] Fetch 3 test documents successfully
- [ ] Verify files are stored correctly
- [ ] Check that script runs without errors
- [ ] Verify data format (URL, headline, body, date)

### 2.3 Scraper Scaling to 300 Articles
- [ ] Run scraper to fetch 300+ articles
- [ ] Verify all articles stored correctly
- [ ] Document execution time and performance
- [ ] Ensure no duplicate URLs
- [ ] Check data quality and completeness

---

## Phase 3: Topic Classifier Implementation

### 3.1 Dataset Preparation
- [ ] Place `topic_classification_data.csv` in `/data` directory
- [ ] Verify dataset contains labeled examples for 5 topics:
  - Tech
  - Sport
  - Business
  - Entertainment
  - Politics
- [ ] Check data quality and label distribution
- [ ] Split into train/test sets (80/20 or 70/30)

### 3.2 Topic Classifier Development
- [ ] Create `nlp_engine/topic_classifier.py`
- [ ] Implement text preprocessing pipeline:
  - Tokenization
  - Lowercasing
  - Stopword removal
  - Lemmatization
- [ ] Feature extraction (TF-IDF or embeddings)
- [ ] Train classifier (SVM, Naive Bayes, or Neural Network)
- [ ] Implement hyperparameter tuning
- [ ] Save trained model as `results/topic_classifier.pkl`
- [ ] Create preprocessing pipeline wrapper for easy inference

### 3.3 Model Validation
- [ ] Generate learning curves (train vs validation loss)
- [ ] Save `results/learning_curves.png`
- [ ] Verify no overfitting (curves should not diverge significantly)
- [ ] Achieve test accuracy >95%
- [ ] Test model loading and prediction functionality

### 3.4 Learning Curves Analysis
- [ ] [ ] Ensure curves show proper convergence
- [ ] Verify training and validation curves follow similar trends
- [ ] Confirm model not overfitting to training data
- [ ] Document findings in README

---

## Phase 4: Entity Detection Module

### 4.1 Entity Detector Development
- [ ] Create `nlp_engine/entity_detector.py`
- [ ] Download SpaCy NER model: `python -m spacy download en_core_web_sm`
- [ ] Implement entity extraction logic
- [ ] Filter for ORG entities (companies and organizations)
- [ ] Extract entities from article headlines and body
- [ ] Return structured list of detected entities
- [ ] Handle special cases and edge cases

### 4.2 Entity Detection Testing
- [ ] Test on sample articles
- [ ] Verify company names are correctly identified
- [ ] Check for false positives/negatives
- [ ] Validate output format

---

## Phase 5: Sentiment Analysis Module

### 5.1 Sentiment Analyzer Development
- [ ] Create `nlp_engine/sentiment_analyzer.py`
- [ ] Use pre-trained NLTK VADER sentiment analyzer
- [ ] Analyze sentiment of article headlines
- [ ] Analyze sentiment of article body text
- [ ] Return sentiment scores (positive, negative, neutral)
- [ ] Optional: Implement text preprocessing before analysis

### 5.2 Sentiment Analysis Testing
- [ ] Test on sample articles
- [ ] Verify sentiment scores are reasonable
- [ ] Check that headlines and body sentiments differ appropriately
- [ ] Validate output format (float values)

---

## Phase 6: Scandal Detection Module

### 6.1 Scandal Detector Development
- [ ] Create `nlp_engine/scandal_detector.py`
- [ ] Define environmental disaster keywords:
  - pollution
  - deforestation
  - environmental disaster
  - contamination
  - ecological damage
  - emissions violation
  - toxic waste
  - spill
  - carbon emissions
  - environmental scandal
- [ ] Verify keywords are not ambiguous
- [ ] Use FastText or Word2Vec embeddings
- [ ] Compute embeddings for keywords
- [ ] For each article:
  - Extract sentences containing detected entities
  - Compute embeddings for these sentences
  - Calculate cosine similarity to scandal keywords
  - Save distance metrics
- [ ] Flag top 10 articles with highest scandal likelihood
- [ ] Implement caching for embeddings (optional)

### 6.2 Scandal Detection Documentation
- [ ] Document embedding choice and rationale
  - Why FastText/Word2Vec?
  - What pre-trained model used?
- [ ] Document distance metric choice
  - Why cosine similarity?
  - How is it calculated?
- [ ] Update README with detailed explanations

### 6.3 Scandal Detection Testing
- [ ] Test on sample articles
- [ ] Verify scandal distances are computed correctly
- [ ] Check that top 10 flagging works properly
- [ ] Validate output format (float values, boolean flags)

---

## Phase 7: Main NLP Engine Orchestrator

### 7.1 NLP Engine Script Development
- [ ] Create `nlp_engine/nlp_enriched_news.py`
- [ ] Implement main orchestration logic:
  1. Load all scraped articles
  2. For each article:
     - Clean/preprocess document (optional)
     - Detect entities
     - Classify topic
     - Analyze sentiment
     - Detect scandals
     - Collect results
- [ ] Implement progress reporting for each step
- [ ] Implement optional caching for intermediate results
- [ ] Handle errors gracefully with logging

### 7.2 Output DataFrame Creation
- [ ] Create pandas DataFrame with 300+ rows
- [ ] Ensure all required columns:
  - `Date_scrapped` (datetime)
  - `Title` (str)
  - `URL` (str)
  - `Body` (str)
  - `Org` (list of str)
  - `Topics` (list of str)
  - `Sentiment` (float)
  - `Scandal_distance` (float)
  - `Top_10` (bool)
- [ ] Save to `results/enhanced_news.csv`
- [ ] Verify data integrity

---

## Phase 8: Testing & Validation (3 Articles)

### 8.1 Single Article Pipeline Test
- [ ] Run: `python nlp_enriched_news.py` (on 3 sample articles)
- [ ] Verify script executes without errors
- [ ] Check console output format matches expected:

```
Enriching <URL>:

Cleaning document ... (optional)

---------- Detect entities ----------
Detected <X> companies which are <company_1> and <company_2>

---------- Topic detection ----------
Text preprocessing ...
The topic of the article is: <topic>

---------- Sentiment analysis ----------
Text preprocessing ... (optional)
The title which is <title> is <sentiment>
The body of the article is <sentiment>

---------- Scandal detection ----------
Computing embeddings and distance ...
Environmental scandal detected for <entity>
```

### 8.2 Output Quality Analysis (3 Articles)
- [ ] Analyze detected topics for relevance
  - Are topics appropriate for the article?
  - Are predictions accurate?
- [ ] Analyze sentiment scores for relevance
  - Do sentiments match article tone?
  - Are scores reasonable (-1 to 1)?
- [ ] Analyze scandal detection for relevance
  - If scandal detected, is it valid?
  - Are distance scores reasonable?
- [ ] Analyze company detection for relevance
  - Are companies correctly identified?
  - Any false positives?

---

## Phase 9: Full Scale Testing (300+ Articles)

### 9.1 Run NLP Engine on 300 Articles
- [ ] Run: `python nlp_enriched_news.py` on all 300+ articles
- [ ] Verify script completes successfully
- [ ] Monitor execution time and performance
- [ ] Check for any errors or warnings

### 9.2 Output DataFrame Validation
- [ ] Verify DataFrame has 300+ different rows
- [ ] Check all columns present and correctly named
- [ ] Validate data types:
  - Date_scrapped: datetime
  - Title: str
  - URL: str
  - Body: str
  - Org: list
  - Topics: list
  - Sentiment: float
  - Scandal_distance: float
  - Top_10: bool
- [ ] Check for missing values
- [ ] Verify data quality

### 9.3 Output Quality Analysis (300 Articles)
- [ ] **Topic Relevance Analysis**
  - Sample 20 articles and verify topic accuracy
  - Document any misclassifications
  - Assess overall quality
- [ ] **Sentiment Relevance Analysis**
  - Sample 20 articles and verify sentiment accuracy
  - Check if sentiments match article tone
  - Document any inconsistencies
- [ ] **Scandal Detection Analysis**
  - Review top 10 flagged articles
  - Verify environmental scandals are real
  - Check for false positives
  - Document accuracy
- [ ] **Company Matching Relevance**
  - Sample 20 articles and verify company detection
  - Check for missed companies
  - Check for false positives
  - Document accuracy

---

## Phase 10: Optional - Source Analysis

### 10.1 Source Analysis Implementation
- [ ] Scrape articles for 5-7 days (preferably a week)
- [ ] Create analysis visualizations
- [ ] **Daily Metrics:**
  - [ ] Proportion of topics per day (bar or pie chart)
  - [ ] Number of articles per day (line chart)
  - [ ] Average sentiment per day (line chart)
  - [ ] Companies mentioned per day (bar chart)
- [ ] **Company-Level Metrics:**
  - [ ] Companies mentioned most frequently (bar chart)
  - [ ] Average sentiment per company (scatter or bar chart)
  - [ ] Article count per company (bar chart)
- [ ] Save all visualizations to `/results` folder

### 10.2 Source Analysis Documentation
- [ ] Document findings from analysis
- [ ] Create summary report in README

---

## Phase 11: Code Quality & Documentation

### 11.1 Code Organization
- [ ] Create `nlp_engine/__init__.py`
- [ ] Organize modules logically
- [ ] Add docstrings to all functions and classes
- [ ] Follow PEP 8 style guidelines
- [ ] Add type hints where appropriate

### 11.2 Error Handling
- [ ] Implement try-except blocks for robustness
- [ ] Add logging for debugging
- [ ] Provide informative error messages
- [ ] Handle edge cases gracefully

### 11.3 Final Documentation
- [ ] Update README with final results
- [ ] Document any deviations from specifications
- [ ] Provide usage examples
- [ ] Include troubleshooting section

---

## Phase 12: Deliverables Checklist

### 12.1 Required Files
- [ ] `/README.md` - Complete project documentation
- [ ] `/environment.yml` - All dependencies with versions
- [ ] `/data/topic_classification_data.csv` - Training dataset
- [ ] `/results/topic_classifier.pkl` - Trained model
- [ ] `/results/learning_curves.png` - Learning curves plot
- [ ] `/results/enhanced_news.csv` - Final output with 300+ articles
- [ ] `/nlp_engine/scrapper_news.py` - News scraper script
- [ ] `/nlp_engine/entity_detector.py` - Entity detection module
- [ ] `/nlp_engine/topic_classifier.py` - Topic classification module
- [ ] `/nlp_engine/sentiment_analyzer.py` - Sentiment analysis module
- [ ] `/nlp_engine/scandal_detector.py` - Scandal detection module
- [ ] `/nlp_engine/nlp_enriched_news.py` - Main orchestrator script

### 12.2 Validation Criteria
- [ ] Project structure matches specifications
- [ ] README includes all required information
- [ ] Environment file contains all necessary libraries
- [ ] Scraper successfully fetches 300+ articles
- [ ] Topic classifier achieves >95% accuracy
- [ ] Learning curves show no overfitting
- [ ] All modules run without errors
- [ ] Final output DataFrame matches expected format
- [ ] Quality analysis shows acceptable performance
- [ ] Documentation is complete and clear

---

## Notes & Tips

- **Caching**: Consider implementing a cache dictionary to store intermediate results (embeddings, preprocessing outputs) to avoid recomputation
- **Progress**: Add progress bars using `tqdm` for long operations
- **Logging**: Use Python logging module for debugging
- **Testing**: Test each module independently before integration
- **Performance**: Monitor memory usage for 300+ articles
- **Data Quality**: Not all algorithms are 100% accurate; expect some variance in results
- **Validation**: Manually review samples of each module's output
- **Git**: Commit progress regularly to version control
- **Documentation**: Update as you progress through phases

---

Last Updated: February 7, 2026
Status: Ready to Start Phase 2 (News Scraper Implementation)
