"""
Topic classifier training and inference.

The audit expects a 5-topic classifier, saved as ``results/topic_classifier.pkl``,
plus learning curves proving the model was trained on a stable dataset.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_MODULE_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(_MODULE_ROOT / "results" / ".matplotlib"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.pipeline import Pipeline

try:
    from .text_processing import lemmatize_text, lemmatize_tokens, normalize_text
except ImportError:
    from text_processing import lemmatize_text, lemmatize_tokens, normalize_text


REPO_ROOT = _MODULE_ROOT
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
SOURCE_DATASET = DATA_DIR / "News_Category_Dataset_v3.json"
TRAIN_DATASET = DATA_DIR / "topic_classifier_train.csv"
TEST_DATASET = DATA_DIR / "topic_classifier_test.csv"
MODEL_PATH = RESULTS_DIR / "topic_classifier.pkl"
LEARNING_CURVES_PATH = RESULTS_DIR / "learning_curves.png"


TOPIC_MAPPING = {
    "POLITICS": "Politics",
    "SPORTS": "Sport",
    "BUSINESS": "Business",
    "ENTERTAINMENT": "Entertainment",
    "TECH": "Tech",
}

@dataclass(frozen=True)
class TopicSample:
    text: str
    topic: str


class TopicClassifier:
    """5-topic classifier used by the NLP engine."""

    TOPICS = ["Tech", "Sport", "Business", "Entertainment", "Politics"]

    def __init__(self) -> None:
        self.model: Pipeline | None = None

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=False,
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.98,
                        sublinear_tf=True,
                        tokenizer=lemmatize_tokens,
                        token_pattern=None,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        C=5.0,
                    ),
                ),
            ]
        )

    @staticmethod
    def build_curated_datasets(
        source_dataset: Path = SOURCE_DATASET,
        train_dataset: Path = TRAIN_DATASET,
        test_dataset: Path = TEST_DATASET,
        max_samples_per_topic: int = 3000,
        force: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if not force and train_dataset.exists() and test_dataset.exists():
            return pd.read_csv(train_dataset), pd.read_csv(test_dataset)

        if not source_dataset.exists():
            raise FileNotFoundError(f"Source dataset not found: {source_dataset}")

        samples_by_topic: Dict[str, List[TopicSample]] = defaultdict(list)
        seen_normalized_texts = set()

        with source_dataset.open(encoding="utf-8") as handle:
            for raw_line in handle:
                if not raw_line.strip():
                    continue
                record = json.loads(raw_line)
                raw_category = record.get("category")
                if raw_category not in TOPIC_MAPPING:
                    continue

                topic = TOPIC_MAPPING[raw_category]
                headline = (record.get("headline") or "").strip()
                description = (record.get("short_description") or "").strip()
                text = " ".join(part for part in [headline, description] if part).strip()
                if not text:
                    continue

                normalized = normalize_text(text)
                if normalized in seen_normalized_texts:
                    continue
                seen_normalized_texts.add(normalized)
                samples_by_topic[topic].append(TopicSample(text=text, topic=topic))

        missing_topics = [topic for topic in TopicClassifier.TOPICS if not samples_by_topic[topic]]
        if missing_topics:
            raise ValueError(f"Could not build curated samples for topics: {missing_topics}")

        balanced_samples: List[TopicSample] = []
        for topic in TopicClassifier.TOPICS:
            topic_frame = pd.DataFrame(
                {
                    "text": [sample.text for sample in samples_by_topic[topic]],
                    "topic": [sample.topic for sample in samples_by_topic[topic]],
                }
            )
            if len(topic_frame) > max_samples_per_topic:
                topic_frame = topic_frame.sample(n=max_samples_per_topic, random_state=42)
            topic_samples = [
                TopicSample(text=row.text, topic=row.topic)
                for row in topic_frame.itertuples(index=False)
            ]
            balanced_samples.extend(topic_samples)

        dataset = pd.DataFrame(
            {"text": [sample.text for sample in balanced_samples], "topic": [sample.topic for sample in balanced_samples]}
        )

        train_df, test_df = train_test_split(
            dataset,
            test_size=0.2,
            random_state=42,
            stratify=dataset["topic"],
        )

        train_dataset.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(train_dataset, index=False)
        test_df.to_csv(test_dataset, index=False)
        return train_df, test_df

    def train(
        self,
        train_dataset: Path = TRAIN_DATASET,
        test_dataset: Path = TEST_DATASET,
        force_rebuild_dataset: bool = False,
    ) -> Dict[str, object]:
        train_df, test_df = self.build_curated_datasets(
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            force=force_rebuild_dataset,
        )

        self.model = self._build_pipeline()
        self.model.fit(train_df["text"], train_df["topic"])

        train_predictions = self.model.predict(train_df["text"])
        predictions = self.model.predict(test_df["text"])
        train_accuracy = accuracy_score(train_df["topic"], train_predictions)
        accuracy = accuracy_score(test_df["topic"], predictions)

        return {
            "train_samples": len(train_df),
            "test_samples": len(test_df),
            "train_accuracy": train_accuracy,
            "test_accuracy": accuracy,
            "classification_report": classification_report(test_df["topic"], predictions, zero_division=0),
            "vocabulary_size": len(self.model.named_steps["tfidf"].vocabulary_),
            "train_df": train_df,
            "test_df": test_df,
        }

    def generate_learning_curves(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        output_path: Path = LEARNING_CURVES_PATH,
    ) -> None:
        dataset = pd.concat([train_df, test_df], ignore_index=True)
        train_sizes, train_scores, validation_scores = learning_curve(
            estimator=self._build_pipeline(),
            X=dataset["text"],
            y=dataset["topic"],
            cv=5,
            train_sizes=np.linspace(0.2, 1.0, 5),
            scoring="accuracy",
            n_jobs=1,
        )

        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        validation_mean = np.mean(validation_scores, axis=1)
        validation_std = np.std(validation_scores, axis=1)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, "o-", label="Training accuracy")
        plt.plot(train_sizes, validation_mean, "o-", label="Validation accuracy")
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
        plt.fill_between(
            train_sizes,
            validation_mean - validation_std,
            validation_mean + validation_std,
            alpha=0.15,
        )
        plt.title("Topic Classifier Learning Curves")
        plt.xlabel("Training samples")
        plt.ylabel("Accuracy")
        plt.ylim(0.5, 1.01)
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()

    def save_model(self, model_path: Path = MODEL_PATH) -> None:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")

        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model}, model_path)

    def predict(self, text: str) -> Tuple[str, float]:
        if self.model is None:
            raise ValueError("Model is not loaded.")

        probabilities = self.model.predict_proba([text])[0]
        classes = list(self.model.classes_)
        best_index = int(np.argmax(probabilities))
        return classes[best_index], float(probabilities[best_index])

    @classmethod
    def load_model(cls, model_path: Path = MODEL_PATH) -> "TopicClassifier":
        payload = joblib.load(model_path)
        classifier = cls()
        if isinstance(payload, dict) and "model" in payload:
            classifier.model = payload["model"]
        else:
            classifier.model = payload
        return classifier


def main() -> None:
    print("=" * 60)
    print("Topic Classification Model Training")
    print("=" * 60)

    classifier = TopicClassifier()
    results = classifier.train(force_rebuild_dataset=True)
    classifier.generate_learning_curves(results["train_df"], results["test_df"])
    classifier.save_model()

    print(f"Training samples: {results['train_samples']}")
    print(f"Test samples: {results['test_samples']}")
    print(f"Training accuracy: {results['train_accuracy']:.4f}")
    print(f"Test accuracy: {results['test_accuracy']:.4f}")
    print(f"Vocabulary size: {results['vocabulary_size']}")
    print()
    print(results["classification_report"])
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Learning curves saved to: {LEARNING_CURVES_PATH}")


if __name__ == "__main__":
    main()
