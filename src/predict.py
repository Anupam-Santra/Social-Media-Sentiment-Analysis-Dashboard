# ============================================================
# src/predict.py
# Inference Script — Predict Sentiment of New Text
#
# What this file does:
#   - Loads the fine-tuned DistilBERT model
#   - Accepts custom text input from the command line
#   - Cleans the text using the same pipeline as training
#   - Returns sentiment prediction with confidence scores
#
# Usage:
#   python src/predict.py --text "I love this product, it's amazing!"
#   python src/predict.py --file data/my_posts.txt
#
# Also importable as a module (used by the Dash dashboard).
# ============================================================

import os
import sys
import argparse
import csv
import logging
import torch
import numpy as np
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import SAVED_MODEL_DIR, ID2LABEL, MAX_SEQ_LEN
from src.preprocess import clean_text

# ----------------------------------------------------------
# Logging
# ----------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ----------------------------------------------------------
# Model Loader (singleton — load once, reuse in dashboard)
# ----------------------------------------------------------
_model     = None
_tokenizer = None
_device    = None

TEXT_COLUMN_ALIASES = (
    "text",
    "tweet",
    "tweet_text",
    "full_text",
    "content",
    "message",
    "body",
    "clean_text",
)


def load_model():
    """
    Load and cache the fine-tuned model and tokenizer.
    Safe to call multiple times — loads only once.
    """
    global _model, _tokenizer, _device

    if _model is not None:
        return _model, _tokenizer, _device

    if not os.path.exists(SAVED_MODEL_DIR):
        raise FileNotFoundError(
            f"Model not found at: {SAVED_MODEL_DIR}\n"
            f"Run 'python src/train.py' first to train and save the model."
        )

    log.info(f"Loading model from: {SAVED_MODEL_DIR}")
    _device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _tokenizer = DistilBertTokenizerFast.from_pretrained(SAVED_MODEL_DIR)
    _model     = DistilBertForSequenceClassification.from_pretrained(SAVED_MODEL_DIR)
    _model.to(_device)
    _model.eval()
    log.info(f"Model ready on: {_device}")

    return _model, _tokenizer, _device


# ----------------------------------------------------------
# Single Prediction
# ----------------------------------------------------------
def predict_single(text: str) -> dict:
    """
    Predict sentiment for a single piece of text.

    Args:
        text : raw input text (will be cleaned internally)

    Returns:
        dict with keys:
            original_text  : original input
            clean_text     : after cleaning
            sentiment      : predicted label ("negative"/"neutral"/"positive")
            confidence     : confidence % of predicted class
            scores         : {"negative": x, "neutral": y, "positive": z}
    """
    model, tokenizer, device = load_model()

    clean = clean_text(text)
    if not clean:
        return {
            "original_text": text,
            "clean_text":    "",
            "sentiment":     "neutral",
            "confidence":    0.0,
            "scores":        {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        }

    encoding = tokenizer(
        clean,
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        logits = model(**encoding).logits

    probs      = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_id    = int(np.argmax(probs))
    sentiment  = ID2LABEL[pred_id]
    confidence = float(probs[pred_id]) * 100

    scores = {
        "negative": round(float(probs[0]) * 100, 2),
        "neutral":  round(float(probs[1]) * 100, 2),
        "positive": round(float(probs[2]) * 100, 2)
    }

    return {
        "original_text": text,
        "clean_text":    clean,
        "sentiment":     sentiment,
        "confidence":    round(confidence, 2),
        "scores":        scores
    }


# ----------------------------------------------------------
# Batch Prediction
# ----------------------------------------------------------
def predict_batch(texts: list) -> list:
    """
    Predict sentiment for a list of texts.
    Returns a list of result dicts (same format as predict_single).
    """
    return [predict_single(t) for t in texts]


def resolve_text_column(fieldnames: list[str], requested_column: str | None = None) -> str:
    """
    Resolve the CSV column that contains social media text.
    """
    columns_by_lower = {column.lower(): column for column in fieldnames}

    if requested_column:
        exact_match = columns_by_lower.get(requested_column.lower())
        if exact_match:
            return exact_match
        raise ValueError(
            f"Text column '{requested_column}' not found. "
            f"Available columns: {', '.join(fieldnames)}"
        )

    for alias in TEXT_COLUMN_ALIASES:
        if alias in columns_by_lower:
            return columns_by_lower[alias]

    raise ValueError(
        "CSV input must include a text column. "
        f"Tried: {', '.join(TEXT_COLUMN_ALIASES)}"
    )


def predict_csv_file(
    input_path: str,
    output_path: str,
    text_column: str | None = None,
) -> int:
    """
    Predict sentiment for a CSV export and write all original columns plus
    prediction columns to a new CSV.
    """
    with open(input_path, "r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("CSV input must include a header row")

        resolved_column = resolve_text_column(reader.fieldnames, text_column)
        rows = list(reader)

    def row_text(row: dict) -> str:
        value = row.get(resolved_column) or ""
        return value.strip()

    predictions = predict_batch([
        row_text(row)
        for row in rows
        if row_text(row)
    ])

    prediction_iter = iter(predictions)
    output_rows = []
    for row in rows:
        text = row_text(row)
        if text:
            result = next(prediction_iter)
            row["clean_text"] = result["clean_text"]
            row["predicted_sentiment"] = result["sentiment"]
            row["confidence"] = result["confidence"]
            row["negative_score"] = result["scores"]["negative"]
            row["neutral_score"] = result["scores"]["neutral"]
            row["positive_score"] = result["scores"]["positive"]
        else:
            row["clean_text"] = ""
            row["predicted_sentiment"] = "neutral"
            row["confidence"] = 0.0
            row["negative_score"] = 0.0
            row["neutral_score"] = 100.0
            row["positive_score"] = 0.0
        output_rows.append(row)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    prediction_fields = [
        "clean_text",
        "predicted_sentiment",
        "confidence",
        "negative_score",
        "neutral_score",
        "positive_score",
    ]
    fieldnames = list(reader.fieldnames)
    for field in prediction_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    with open(output_path, "w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    return len(output_rows)


# ----------------------------------------------------------
# CLI Entry Point
# ----------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Predict sentiment using fine-tuned DistilBERT"
    )
    parser.add_argument(
        "--text", type=str, default=None,
        help="Single text string to classify"
    )
    parser.add_argument(
        "--file", type=str, default=None,
        help="Path to a .txt file — one text per line"
    )
    parser.add_argument(
        "--csv-file", type=str, default=None,
        help="Path to a CSV file with social media text"
    )
    parser.add_argument(
        "--text-column", type=str, default=None,
        help="Optional CSV text column. Defaults to common social export aliases"
    )
    parser.add_argument(
        "--output-file", type=str, default=None,
        help="Output CSV path for --csv-file predictions"
    )
    args = parser.parse_args()

    if args.text:
        result = predict_single(args.text)
        print("\n--- Prediction Result ---")
        print(f"  Input     : {result['original_text']}")
        print(f"  Cleaned   : {result['clean_text']}")
        print(f"  Sentiment : {result['sentiment'].upper()}")
        print(f"  Confidence: {result['confidence']:.2f}%")
        print(f"  Scores    : Negative={result['scores']['negative']}%  "
              f"Neutral={result['scores']['neutral']}%  "
              f"Positive={result['scores']['positive']}%")

    elif args.file:
        if not os.path.exists(args.file):
            print(f"File not found: {args.file}")
            sys.exit(1)

        with open(args.file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]

        print(f"\nProcessing {len(lines)} texts from {args.file}...")
        results = predict_batch(lines)

        print("\n--- Batch Predictions ---")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {r['sentiment'].upper():>10} ({r['confidence']:.1f}%)  | {r['original_text'][:80]}")

    elif args.csv_file:
        if not os.path.exists(args.csv_file):
            print(f"File not found: {args.csv_file}")
            sys.exit(1)
        if not args.output_file:
            print("--output-file is required with --csv-file")
            sys.exit(1)

        row_count = predict_csv_file(args.csv_file, args.output_file, args.text_column)
        print(f"\nProcessed {row_count} rows from {args.csv_file}")
        print(f"Saved predictions to {args.output_file}")

    else:
        # Demo mode — run a few sample predictions
        samples = [
            "This product is absolutely amazing! Exceeded all my expectations.",
            "Terrible experience. The app crashed 5 times and lost all my data.",
            "Received my order today. It was okay, nothing special.",
            "I can't believe how fast the delivery was! Love this service.",
            "The customer support was unhelpful and rude. Very disappointed.",
            "Neutral experience overall. Works as described.",
        ]

        print("\n" + "=" * 65)
        print("DEMO PREDICTIONS — Social Media Sentiment Analysis")
        print("=" * 65)

        results = predict_batch(samples)
        for r in results:
            sentiment_display = {
                "negative": "🔴 NEGATIVE",
                "neutral":  "🟡 NEUTRAL",
                "positive": "🟢 POSITIVE"
            }[r["sentiment"]]

            print(f"\n  Text      : {r['original_text'][:70]}")
            print(f"  Sentiment : {sentiment_display}  ({r['confidence']:.1f}% confident)")
            print(f"  Scores    → Neg: {r['scores']['negative']:5.1f}%  "
                  f"Neu: {r['scores']['neutral']:5.1f}%  "
                  f"Pos: {r['scores']['positive']:5.1f}%")


if __name__ == "__main__":
    main()
