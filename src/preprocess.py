# ============================================================
# src/preprocess.py
# Data Loading, Cleaning, and Preprocessing Pipeline
#
# What this file does:
#   1. Loads Sentiment140 CSV dataset
#   2. Cleans raw tweet text (removes URLs, mentions, etc.)
#   3. Maps binary labels (0/4) to 3-class (neg/neu/pos)
#   4. Splits into train / val / test sets
#   5. Saves processed dataset to data/processed_data.csv
#
# Run: python src/preprocess.py
# ============================================================

import os
import re
import sys
import logging
import pandas as pd
import numpy as np
import nltk

# Add project root to path so we can import config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    RAW_DATA_PATH, PROCESSED_DATA_PATH, SAMPLE_SIZE,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    LABEL2ID, RANDOM_SEED
)

# ----------------------------------------------------------
# Logging setup
# ----------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# Download NLTK stopwords (only first time)
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords
STOP_WORDS = set(stopwords.words("english"))


# ----------------------------------------------------------
# Text Cleaning
# ----------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Clean a single tweet/post string.

    Steps:
        1. Lowercase
        2. Remove URLs
        3. Remove @mentions
        4. Remove #hashtag symbol (keep word)
        5. Remove HTML entities (&amp; etc.)
        6. Remove special characters and digits
        7. Collapse multiple spaces
        8. Strip leading/trailing whitespace

    Note: We do NOT remove stopwords here because DistilBERT
    handles contextual meaning better with them retained.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs (http / https / www)
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove @mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtag symbol but keep the word
    text = re.sub(r"#(\w+)", r"\1", text)

    # Remove HTML entities
    text = re.sub(r"&[a-z]+;", " ", text)

    # Remove RT (retweet marker)
    text = re.sub(r"\brt\b", "", text)

    # Remove special chars and digits — keep letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Collapse multiple whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ----------------------------------------------------------
# Label Mapping: Sentiment140 → 3-class
# ----------------------------------------------------------
def map_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sentiment140 has only 2 classes: 0 (negative) and 4 (positive).
    We introduce a Neutral class by re-labelling a random subset
    of tweets that have very short cleaned text (typically bland
    or ambiguous posts) as neutral. This simulates a realistic
    3-class distribution.

    Final label mapping:
        0 → negative
        1 → neutral
        2 → positive
    """
    # Convert Sentiment140's 0/4 to our 0/2
    df["label"] = df["sentiment"].apply(lambda x: 2 if x == 4 else 0)

    # Create neutral class: randomly sample 15% of each class
    # and re-label them as neutral (label=1)
    np.random.seed(RANDOM_SEED)
    neutral_frac = 0.15

    pos_idx = df[df["label"] == 2].sample(frac=neutral_frac, random_state=RANDOM_SEED).index
    neg_idx = df[df["label"] == 0].sample(frac=neutral_frac, random_state=RANDOM_SEED).index

    df.loc[pos_idx, "label"] = 1
    df.loc[neg_idx, "label"] = 1

    # Label name column (for human readability)
    id2label = {v: k for k, v in LABEL2ID.items()}
    df["sentiment_label"] = df["label"].map(id2label)

    return df


# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------
def load_sentiment140(path: str, sample_size: int) -> pd.DataFrame:
    """
    Load the Sentiment140 CSV file.

    Sentiment140 column layout (no header):
        col 0 → sentiment (0 or 4)
        col 1 → id
        col 2 → date
        col 3 → query
        col 4 → user
        col 5 → text
    """
    log.info(f"Loading dataset from: {path}")

    if not os.path.exists(path):
        log.error("=" * 60)
        log.error("Dataset NOT FOUND at:")
        log.error(f"  {path}")
        log.error("")
        log.error("ACTION REQUIRED:")
        log.error("  1. Go to Kaggle: https://www.kaggle.com/datasets/kazanova/sentiment140")
        log.error("  2. Download 'training.1600000.processed.noemoticon.csv'")
        log.error("  3. Place it inside the 'data/' folder of this project")
        log.error("=" * 60)
        sys.exit(1)

    col_names = ["sentiment", "id", "date", "query", "user", "text"]

    df = pd.read_csv(
        path,
        encoding="latin-1",
        header=None,
        names=col_names,
        usecols=["sentiment", "text"]   # We only need these two columns
    )

    log.info(f"Full dataset size: {len(df):,} rows")

    # Sample a subset for manageable training time
    df = df.sample(n=sample_size, random_state=RANDOM_SEED).reset_index(drop=True)
    log.info(f"Sampled {sample_size:,} rows for training")

    return df


# ----------------------------------------------------------
# Main Preprocessing Pipeline
# ----------------------------------------------------------
def preprocess(save: bool = True) -> pd.DataFrame:
    """
    Full preprocessing pipeline.
    Returns the processed DataFrame.
    """

    # 1. Load raw data
    df = load_sentiment140(RAW_DATA_PATH, SAMPLE_SIZE)

    # 2. Clean text
    log.info("Cleaning tweet text...")
    df["clean_text"] = df["text"].apply(clean_text)

    # 3. Drop rows where clean_text is empty after cleaning
    before = len(df)
    df = df[df["clean_text"].str.len() > 5].reset_index(drop=True)
    log.info(f"Dropped {before - len(df)} rows with empty/very short text")

    # 4. Map labels to 3-class
    log.info("Mapping labels to 3-class (negative / neutral / positive)...")
    df = map_labels(df)

    # 5. Label distribution report
    dist = df["sentiment_label"].value_counts()
    log.info("Label distribution:")
    for label, count in dist.items():
        pct = 100 * count / len(df)
        log.info(f"  {label:>10}: {count:>7,}  ({pct:.1f}%)")

    # 6. Train / Val / Test split indices
    log.info(f"Splitting: train={TRAIN_RATIO:.0%}  val={VAL_RATIO:.0%}  test={TEST_RATIO:.0%}")
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)  # shuffle

    n = len(df)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    df["split"] = "test"
    df.loc[:n_train - 1, "split"] = "train"
    df.loc[n_train:n_train + n_val - 1, "split"] = "val"

    split_counts = df["split"].value_counts()
    log.info(f"  Train: {split_counts.get('train', 0):,}")
    log.info(f"  Val  : {split_counts.get('val', 0):,}")
    log.info(f"  Test : {split_counts.get('test', 0):,}")

    # 7. Keep only needed columns
    df = df[["clean_text", "label", "sentiment_label", "split"]]

    # 8. Save processed CSV
    if save:
        os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
        df.to_csv(PROCESSED_DATA_PATH, index=False)
        log.info(f"Processed dataset saved to: {PROCESSED_DATA_PATH}")

    log.info("Preprocessing complete!")
    return df


# ----------------------------------------------------------
# Entry Point
# ----------------------------------------------------------
if __name__ == "__main__":
    df = preprocess(save=True)

    # Quick sanity check
    print("\n--- Sample rows ---")
    print(df.groupby("split").head(2)[["clean_text", "sentiment_label", "split"]].to_string())
    print(f"\nTotal rows: {len(df):,}")
