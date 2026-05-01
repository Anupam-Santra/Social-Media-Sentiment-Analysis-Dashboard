# ============================================================
# src/evaluate.py
# Model Evaluation and Results Visualization
#
# What this file does:
#   1. Loads the fine-tuned model from models/distilbert_sentiment/
#   2. Runs predictions on the test set
#   3. Generates and saves:
#      - Confusion matrix heatmap (PNG)
#      - Sentiment distribution bar chart (PNG)
#      - Per-class F1 score chart (PNG)
#      - Full predictions CSV
#   4. Prints a full evaluation report to terminal
#
# Run: python src/evaluate.py
# ============================================================

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix
)
import torch
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    pipeline
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    PROCESSED_DATA_PATH, SAVED_MODEL_DIR,
    PLOTS_DIR, PREDICTIONS_DIR, METRICS_DIR,
    ID2LABEL, MAX_SEQ_LEN, BATCH_SIZE
)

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
# Plot style
# ----------------------------------------------------------
sns.set_theme(style="whitegrid", palette="muted")
COLORS = {"negative": "#E74C3C", "neutral": "#F39C12", "positive": "#2ECC71"}


# ----------------------------------------------------------
# Prediction Helper
# ----------------------------------------------------------
def predict_batch(texts: list, model, tokenizer, device, max_len=128) -> list:
    """
    Run batch inference and return predicted label IDs.
    """
    model.eval()
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE * 2):
            batch_texts = texts[i: i + BATCH_SIZE * 2]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt"
            ).to(device)

            logits = model(**enc).logits
            preds  = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())

    return all_preds


# ----------------------------------------------------------
# Confusion Matrix Plot
# ----------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, labels: list, save_path: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, ax=ax
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix — Test Set", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Confusion matrix saved: {save_path}")


# ----------------------------------------------------------
# Sentiment Distribution Plot
# ----------------------------------------------------------
def plot_sentiment_distribution(df: pd.DataFrame, col: str, title: str, save_path: str):
    counts = df[col].value_counts().reindex(["negative", "neutral", "positive"])
    colors = [COLORS[l] for l in counts.index]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=0.8)

    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{val:,}\n({100*val/counts.sum():.1f}%)",
            ha="center", va="bottom", fontsize=10
        )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Posts", fontsize=12)
    ax.set_xlabel("Sentiment", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Distribution chart saved: {save_path}")


# ----------------------------------------------------------
# Per-Class F1 Bar Chart
# ----------------------------------------------------------
def plot_f1_scores(report_dict: dict, save_path: str):
    classes = ["negative", "neutral", "positive"]
    f1s = [report_dict[c]["f1-score"] for c in classes]
    colors = [COLORS[c] for c in classes]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(classes, f1s, color=colors, edgecolor="white")

    for bar, val in zip(bars, f1s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold"
        )

    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class F1 Score — Test Set", fontsize=14, fontweight="bold")
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_xlabel("Sentiment Class", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"F1 score chart saved: {save_path}")


# ----------------------------------------------------------
# Main Evaluation
# ----------------------------------------------------------
def evaluate():
    """Full evaluation pipeline."""

    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    # ---- Load Model and Tokenizer -------------------------
    if not os.path.exists(SAVED_MODEL_DIR):
        log.error(f"Model not found at: {SAVED_MODEL_DIR}")
        log.error("Run 'python src/train.py' first.")
        sys.exit(1)

    log.info(f"Loading fine-tuned model from: {SAVED_MODEL_DIR}")
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = DistilBertTokenizerFast.from_pretrained(SAVED_MODEL_DIR)
    model     = DistilBertForSequenceClassification.from_pretrained(SAVED_MODEL_DIR)
    model.to(device)
    log.info(f"Model loaded on device: {device}")

    # ---- Load Test Data -----------------------------------
    log.info("Loading test split...")
    df      = pd.read_csv(PROCESSED_DATA_PATH)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    log.info(f"Test samples: {len(test_df):,}")

    # ---- Predict ------------------------------------------
    log.info("Running predictions on test set...")
    texts      = test_df["clean_text"].tolist()
    true_labels = test_df["label"].tolist()
    pred_ids   = predict_batch(texts, model, tokenizer, device, MAX_SEQ_LEN)

    # Map IDs to names
    pred_names = [ID2LABEL[p] for p in pred_ids]
    true_names = [ID2LABEL[t] for t in true_labels]

    # ---- Metrics ------------------------------------------
    acc    = accuracy_score(true_labels, pred_ids)
    macro_f1 = f1_score(true_labels, pred_ids, average="macro")
    report_dict = classification_report(
        true_labels, pred_ids,
        target_names=["negative", "neutral", "positive"],
        output_dict=True, digits=4
    )
    report_str = classification_report(
        true_labels, pred_ids,
        target_names=["negative", "neutral", "positive"],
        digits=4
    )
    cm = confusion_matrix(true_labels, pred_ids)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro F1  : {macro_f1:.4f}")
    print("\nClassification Report:")
    print(report_str)

    # Save metrics
    summary = {
        "accuracy":  round(acc, 4),
        "macro_f1":  round(macro_f1, 4),
        "per_class": {
            k: {m: round(v, 4) for m, v in vv.items()}
            for k, vv in report_dict.items()
            if k in ["negative", "neutral", "positive"]
        }
    }
    with open(os.path.join(METRICS_DIR, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(METRICS_DIR, "classification_report.txt"), "w") as f:
        f.write(report_str)

    # ---- Save Predictions CSV -----------------------------
    test_df["predicted_label"]      = pred_ids
    test_df["predicted_sentiment"]  = pred_names
    pred_path = os.path.join(PREDICTIONS_DIR, "test_predictions.csv")
    test_df.to_csv(pred_path, index=False)
    log.info(f"Predictions saved: {pred_path}")

    # ---- Plots --------------------------------------------
    # Confusion matrix
    plot_confusion_matrix(
        cm,
        labels=["negative", "neutral", "positive"],
        save_path=os.path.join(PLOTS_DIR, "confusion_matrix.png")
    )

    # True vs predicted distribution
    test_df["true_sentiment"] = true_names
    plot_sentiment_distribution(
        test_df, "true_sentiment",
        "True Sentiment Distribution (Test Set)",
        os.path.join(PLOTS_DIR, "true_distribution.png")
    )
    plot_sentiment_distribution(
        test_df, "predicted_sentiment",
        "Predicted Sentiment Distribution (Test Set)",
        os.path.join(PLOTS_DIR, "predicted_distribution.png")
    )

    # F1 per class
    plot_f1_scores(
        report_dict,
        save_path=os.path.join(PLOTS_DIR, "f1_scores.png")
    )

    log.info("\nAll plots saved to: outputs/plots/")
    log.info("Evaluation complete!")


# ----------------------------------------------------------
# Entry Point
# ----------------------------------------------------------
if __name__ == "__main__":
    evaluate()
