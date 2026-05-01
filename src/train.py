# ============================================================
# src/train.py
# DistilBERT Fine-Tuning Script (Production-Grade Setup)
#
# What this file does:
#   1. Loads the processed dataset (data/processed_data.csv)
#   2. Loads DistilBERT tokenizer and model
#   3. Configures production-grade TrainingArguments:
#      - Learning rate warmup
#      - Weight decay (L2 reg)
#      - Gradient clipping
#      - Epoch-level evaluation and checkpointing
#      - Best model auto-loading
#   4. Trains the model using HuggingFace Trainer API
#   5. Saves the fine-tuned model + tokenizer
#   6. Saves training metrics to outputs/metrics/
#
# Run: python src/train.py
# Expected time: 25-35 min on RTX 3060 12GB
# ============================================================

import os
import sys
import json
import logging
import numpy as np

import torch
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    PROCESSED_DATA_PATH, SAVED_MODEL_DIR, METRICS_DIR,
    MODEL_NAME, MAX_SEQ_LEN, BATCH_SIZE, EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY, WARMUP_RATIO,
    GRADIENT_CLIP, EVAL_STRATEGY, SAVE_STRATEGY,
    LOAD_BEST_MODEL, LOGGING_STEPS,
    LABEL2ID, ID2LABEL, NUM_LABELS, RANDOM_SEED
)
from src.dataset import load_splits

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
# Compute Metrics (called by Trainer after each eval)
# ----------------------------------------------------------
def compute_metrics(eval_pred):
    """
    Called by HuggingFace Trainer at the end of each epoch.
    Returns accuracy and macro F1 score.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    acc  = accuracy_score(labels, predictions)
    f1   = f1_score(labels, predictions, average="macro")

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4)
    }


# ----------------------------------------------------------
# Main Training Function
# ----------------------------------------------------------
def train():
    """Full training pipeline."""

    # ---- GPU Check ----------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram     = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        log.info(f"GPU detected: {gpu_name}  ({vram:.1f} GB VRAM)")
    else:
        log.warning("No GPU detected — training on CPU (this will be slow!)")
    log.info(f"Using device: {device}")

    # ---- Load Tokenizer -----------------------------------
    log.info(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    # ---- Load Datasets ------------------------------------
    log.info("Loading and tokenizing datasets...")
    train_dataset, val_dataset, test_dataset = load_splits(
        PROCESSED_DATA_PATH, tokenizer, MAX_SEQ_LEN
    )
    log.info(f"  Train: {len(train_dataset):,} samples")
    log.info(f"  Val  : {len(val_dataset):,} samples")
    log.info(f"  Test : {len(test_dataset):,} samples")

    # ---- Load Model ---------------------------------------
    log.info(f"Loading model: {MODEL_NAME}")
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )
    model.to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Total parameters    : {total_params:,}")
    log.info(f"Trainable parameters: {trainable_params:,}")

    # ---- Training Arguments (Production-Grade) ------------
    os.makedirs(SAVED_MODEL_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=SAVED_MODEL_DIR,

        # ---- Core hyperparameters ----
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,   # Larger batch OK for eval (no gradient)
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        max_grad_norm=GRADIENT_CLIP,

        # ---- Evaluation and saving ----
        eval_strategy=EVAL_STRATEGY,
        save_strategy=SAVE_STRATEGY,
        load_best_model_at_end=LOAD_BEST_MODEL,
        metric_for_best_model="macro_f1",
        greater_is_better=True,

        # ---- Logging ----
        logging_dir=os.path.join(SAVED_MODEL_DIR, "logs"),
        logging_steps=LOGGING_STEPS,
        report_to="none",         # Disable wandb / tensorboard (not needed here)

        # ---- Performance ----
        fp16=torch.cuda.is_available(),   # Mixed precision if GPU available
        dataloader_num_workers=2,
        seed=RANDOM_SEED,
    )

    # ---- Trainer ------------------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=2)
        ]
    )

    # ---- Train! -------------------------------------------
    log.info("=" * 60)
    log.info("Starting training...")
    log.info(f"  Epochs         : {EPOCHS}")
    log.info(f"  Batch size     : {BATCH_SIZE}")
    log.info(f"  Learning rate  : {LEARNING_RATE}")
    log.info(f"  Max seq length : {MAX_SEQ_LEN}")
    log.info(f"  Mixed precision: {torch.cuda.is_available()}")
    log.info("=" * 60)

    train_result = trainer.train()

    # ---- Save Final Model ---------------------------------
    log.info("Saving model and tokenizer...")
    trainer.save_model(SAVED_MODEL_DIR)
    tokenizer.save_pretrained(SAVED_MODEL_DIR)

    # Save training metrics
    train_metrics = train_result.metrics
    with open(os.path.join(METRICS_DIR, "train_metrics.json"), "w") as f:
        json.dump(train_metrics, f, indent=2)

    log.info(f"Training metrics: {train_metrics}")

    # ---- Evaluate on Test Set ----------------------------
    log.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)

    with open(os.path.join(METRICS_DIR, "test_metrics.json"), "w") as f:
        json.dump(test_results, f, indent=2)

    log.info("Test set results:")
    for k, v in test_results.items():
        log.info(f"  {k}: {v}")

    # ---- Detailed Classification Report -------------------
    log.info("Generating detailed classification report...")
    predictions_output = trainer.predict(test_dataset)
    preds  = np.argmax(predictions_output.predictions, axis=-1)
    labels = predictions_output.label_ids

    report = classification_report(
        labels, preds,
        target_names=["negative", "neutral", "positive"],
        digits=4
    )
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT (Test Set)")
    print("=" * 60)
    print(report)

    with open(os.path.join(METRICS_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    # Save confusion matrix as JSON (for dashboard use)
    cm = confusion_matrix(labels, preds).tolist()
    with open(os.path.join(METRICS_DIR, "confusion_matrix.json"), "w") as f:
        json.dump({"matrix": cm, "labels": ["negative", "neutral", "positive"]}, f, indent=2)

    log.info(f"All metrics saved to: {METRICS_DIR}")
    log.info(f"Fine-tuned model saved to: {SAVED_MODEL_DIR}")
    log.info("Training complete!")

    return trainer, model, tokenizer


# ----------------------------------------------------------
# Entry Point
# ----------------------------------------------------------
if __name__ == "__main__":
    train()
