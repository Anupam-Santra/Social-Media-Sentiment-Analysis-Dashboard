# ============================================================
# src/config.py
# Central Configuration File
# All paths, hyperparameters, and settings live here.
# Change values here — no need to touch other files.
# ============================================================

import os

# ----------------------------------------------------------
# BASE PATHS
# ----------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR        = os.path.join(BASE_DIR, "data")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
OUTPUT_DIR      = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR       = os.path.join(OUTPUT_DIR, "plots")
PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, "predictions")
METRICS_DIR     = os.path.join(OUTPUT_DIR, "metrics")
APP_DIR         = os.path.join(BASE_DIR, "app")

# ----------------------------------------------------------
# DATASET
# ----------------------------------------------------------
# After downloading Sentiment140 from Kaggle, place the CSV here:
RAW_DATA_PATH = os.path.join(
    DATA_DIR,
    "training.1600000.processed.noemoticon.csv"
)

# Processed (cleaned) dataset saved after preprocessing
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_data.csv")

# Train / val / test split ratios
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10

# How many rows to load from Sentiment140
# Sentiment140 has 1.6M rows — use a subset for manageable training
# 100000 rows → ~25-35 min training on RTX 3060
# Increase to 200000 for better accuracy (adds ~15 min)
SAMPLE_SIZE = 100_000

# Random seed for reproducibility
RANDOM_SEED = 42

# ----------------------------------------------------------
# SENTIMENT LABEL MAPPING
# Sentiment140 original: 0 = Negative, 4 = Positive
# We add Neutral by re-labelling a portion (see preprocessing)
# Final mapping: 0 = Negative, 1 = Neutral, 2 = Positive
# ----------------------------------------------------------
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
NUM_LABELS = 3

# ----------------------------------------------------------
# MODEL
# ----------------------------------------------------------
MODEL_NAME      = "distilbert-base-uncased"
SAVED_MODEL_DIR = os.path.join(MODEL_DIR, "distilbert_sentiment")

# ----------------------------------------------------------
# TRAINING HYPERPARAMETERS
# ----------------------------------------------------------
MAX_SEQ_LEN     = 128       # Max token length — tweets rarely exceed 128
BATCH_SIZE      = 32        # RTX 3060 12GB handles 32 comfortably
EPOCHS          = 3         # 3 epochs is standard for fine-tuning BERT
LEARNING_RATE   = 2e-5      # Industry-standard LR for BERT fine-tuning
WEIGHT_DECAY    = 0.01      # L2 regularisation
WARMUP_RATIO    = 0.1       # 10% warmup steps
GRADIENT_CLIP   = 1.0       # Clip gradients to prevent exploding gradients
EVAL_STRATEGY   = "epoch"   # Evaluate at end of every epoch
SAVE_STRATEGY   = "epoch"   # Save checkpoint at end of every epoch
LOAD_BEST_MODEL = True      # Load best checkpoint at end

# ----------------------------------------------------------
# LOGGING
# ----------------------------------------------------------
LOGGING_STEPS = 100         # Log training loss every 100 steps
