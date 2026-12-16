"""Merge Kaggle's Fake.csv and True.csv into data/news_dataset.csv.

Usage:  python -m ml.prepare_kaggle
"""
import pandas as pd


def main():
    fake = pd.read_csv("data/Fake.csv").assign(label="FAKE")
    real = pd.read_csv("data/True.csv").assign(label="REAL")
    # Real articles start with "CITY (Reuters) - ". Left in, the model just learns the word
    # "Reuters" and shows a misleadingly high accuracy, so remove that prefix.
    real["text"] = real["text"].str.replace(r"^.{0,80}?\(Reuters\)\s*-\s*", "", regex=True)
    df = pd.concat([fake, real])
    df["text"] = df["title"].fillna("") + ". " + df["text"].fillna("")
    df["text"] = df["text"].str.replace(r"(?i)\breuters\b", " ", regex=True)
    df[["text", "label"]].sample(frac=1, random_state=42).to_csv("data/news_dataset.csv", index=False)
    print("Wrote data/news_dataset.csv with", len(df), "rows")


if __name__ == "__main__":
    main()
