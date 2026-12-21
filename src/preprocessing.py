"""
Preprocessing pipeline for Fake News Detection.
Handles: text cleaning, missing values, duplicates, feature engineering, train/test split.
"""

import re
import string
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    """Lowercase, remove URLs, punctuation, extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)  # emails
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def engineer_linguistic_features(df: pd.DataFrame, raw_text_col: str) -> pd.DataFrame:
    """Extract simple linguistic/stylistic features from raw (uncleaned) text."""
    raw = df[raw_text_col].fillna("")
    feats = pd.DataFrame(index=df.index)
    feats["char_count"] = raw.str.len()
    feats["word_count"] = raw.str.split().apply(len)
    feats["avg_word_len"] = feats["char_count"] / feats["word_count"].replace(0, 1)
    feats["exclaim_count"] = raw.str.count("!")
    feats["question_count"] = raw.str.count(r"\?")
    feats["upper_word_count"] = raw.apply(
        lambda t: sum(1 for w in t.split() if w.isupper() and len(w) > 1)
    )
    feats["upper_ratio"] = feats["upper_word_count"] / feats["word_count"].replace(0, 1)
    feats["digit_count"] = raw.apply(lambda t: sum(c.isdigit() for c in t))
    feats["punct_count"] = raw.apply(lambda t: sum(1 for c in t if c in string.punctuation))
    return feats


def load_and_prepare(raw_path: str):
    """Load raw CSV, clean, dedupe, engineer features, return processed dataframe."""
    df = pd.read_csv(raw_path)

    # Drop unnamed index column if present
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Basic cleaning
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate articles.")

    # Combine title + text for content
    df["title"] = df["title"].fillna("")
    df["full_text"] = (df["title"] + " " + df["text"]).str.strip()

    # Linguistic features (from raw, uncleaned text so punctuation/case signals survive)
    ling_feats = engineer_linguistic_features(df, "full_text")
    df = pd.concat([df, ling_feats], axis=1)

    # Cleaned text for TF-IDF
    df["clean_text"] = df["full_text"].apply(clean_text)

    # Encode target: FAKE -> 0, REAL -> 1
    df["target"] = df["label"].map({"FAKE": 0, "REAL": 1})

    return df


def split_data(df: pd.DataFrame, test_size=0.2, val_size=0.1, seed=42):
    """Stratified train/val/test split."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["target"], random_state=seed
    )
    val_ratio = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_ratio, stratify=train_val["target"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    df = load_and_prepare("data/raw/fake_or_real_news.csv")
    print(df.shape)
    print(df["target"].value_counts())
    train, val, test = split_data(df)
    print("Train:", train.shape, "Val:", val.shape, "Test:", test.shape)
    df.to_csv("data/processed/processed_full.csv", index=False)
    train.to_csv("data/processed/train.csv", index=False)
    val.to_csv("data/processed/val.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("Saved processed splits to data/processed/")
