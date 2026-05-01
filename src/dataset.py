# ============================================================
# src/dataset.py
# PyTorch Dataset Class for DistilBERT Fine-tuning
#
# What this file does:
#   - Wraps the processed CSV into a PyTorch Dataset
#   - Tokenizes text using DistilBERT tokenizer
#   - Returns input_ids, attention_mask, and labels
#     ready for the HuggingFace Trainer
#
# This file is imported by train.py — not run directly.
# ============================================================

import torch
import pandas as pd
from torch.utils.data import Dataset
from transformers import DistilBertTokenizerFast


class SentimentDataset(Dataset):
    """
    PyTorch Dataset that tokenizes social media text
    and returns tensors ready for DistilBERT training.

    Args:
        texts      : list of cleaned text strings
        labels     : list of integer labels (0, 1, 2)
        tokenizer  : HuggingFace DistilBertTokenizerFast
        max_length : maximum token sequence length (128)
    """

    def __init__(
        self,
        texts: list,
        labels: list,
        tokenizer: DistilBertTokenizerFast,
        max_length: int = 128
    ):
        self.texts      = texts
        self.labels     = labels
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        """
        Tokenizes a single text and returns a dict with:
            input_ids       : token IDs tensor
            attention_mask  : mask tensor (1=real token, 0=padding)
            labels          : integer label tensor
        """
        encoding = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,       # Add [CLS] and [SEP] tokens
            max_length=self.max_length,
            padding="max_length",          # Pad shorter sequences
            truncation=True,               # Truncate longer sequences
            return_attention_mask=True,
            return_tensors="pt"            # Return PyTorch tensors
        )

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long)
        }


def load_splits(processed_csv_path: str, tokenizer, max_length: int = 128):
    """
    Loads the processed CSV and returns train, val, test
    SentimentDataset objects.

    Args:
        processed_csv_path : path to data/processed_data.csv
        tokenizer          : loaded DistilBERT tokenizer
        max_length         : max token length

    Returns:
        train_dataset, val_dataset, test_dataset
    """
    df = pd.read_csv(processed_csv_path)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df   = df[df["split"] == "val"].reset_index(drop=True)
    test_df  = df[df["split"] == "test"].reset_index(drop=True)

    train_dataset = SentimentDataset(
        texts=train_df["clean_text"].tolist(),
        labels=train_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length
    )

    val_dataset = SentimentDataset(
        texts=val_df["clean_text"].tolist(),
        labels=val_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length
    )

    test_dataset = SentimentDataset(
        texts=test_df["clean_text"].tolist(),
        labels=test_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length
    )

    return train_dataset, val_dataset, test_dataset
