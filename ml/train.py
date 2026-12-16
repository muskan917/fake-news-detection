"""Train and compare the three classifiers (Algorithm 2).

Command line:  python -m ml.train data/news_dataset.csv
"""
import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ml.preprocess import clean_text

LABELS = {"fake": 1, "1": 1, "real": 0, "true": 0, "0": 0}


def load_dataset(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"text", "label"} <= set(df.columns):
        raise ValueError("CSV must have the columns 'text' and 'label'.")
    df = df.dropna(subset=["text", "label"]).copy()
    df["y"] = df["label"].astype(str).str.strip().str.lower().map(LABELS)
    df = df.dropna(subset=["y"])
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"] != ""].drop_duplicates(subset=["clean"])
    if len(df) < 20 or df["y"].nunique() < 2 or df["y"].value_counts().min() < 5:
        raise ValueError("Need at least 20 unique rows, with 5 or more of both FAKE and REAL.")
    return df["clean"], df["y"].astype(int)


def candidates():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }


def train(csv_path, model_path):
    X, y = load_dataset(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    results, best = [], None
    for name, classifier in candidates().items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
            ("clf", classifier),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        metrics = {
            "model_name": name,
            "rows_used": len(X),
            "accuracy": accuracy_score(y_test, pred),
            "precision_s": precision_score(y_test, pred, zero_division=0),
            "recall_s": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        }
        results.append(metrics)
        if best is None or metrics["f1"] > best[0]["f1"]:
            best = (metrics, pipe)

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    joblib.dump(best[1], model_path + ".tmp")
    os.replace(model_path + ".tmp", model_path)   # old model is kept if anything fails above
    return best[0], results


if __name__ == "__main__":
    from app import create_app
    from app.db import save_model_version

    if len(sys.argv) != 2:
        sys.exit("Usage: python -m ml.train <dataset.csv>")
    app = create_app()
    with app.app_context():
        best, results = train(sys.argv[1], app.config["MODEL_PATH"])
        save_model_version(best)
    for r in results:
        print(f"{r['model_name']:25s} acc={r['accuracy']:.4f} prec={r['precision_s']:.4f} "
              f"rec={r['recall_s']:.4f} f1={r['f1']:.4f}")
    print("Saved best model:", best["model_name"])
    print("Confusion matrix [[TN, FP], [FN, TP]] (positive = FAKE):", best["confusion"])
