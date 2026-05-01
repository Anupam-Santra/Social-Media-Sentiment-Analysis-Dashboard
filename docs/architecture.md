# System Architecture

## Social Media Sentiment Analysis Dashboard

---

## Complete Data Flow

```
Raw Social Media Text (Sentiment140 CSV)
            │
            ▼
  ┌─────────────────────┐
  │   Data Loading      │  src/preprocess.py
  │  (100K rows sample) │  → load_sentiment140()
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │   Text Cleaning     │  src/preprocess.py
  │  - Lowercase        │  → clean_text()
  │  - Remove URLs      │
  │  - Remove @mentions │
  │  - Remove RT prefix │
  │  - Remove special   │
  │    characters       │
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Label Engineering  │  src/preprocess.py
  │  0/4 → 0/1/2        │  → map_labels()
  │  Neg / Neu / Pos    │
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Train/Val/Test     │  src/preprocess.py
  │  80% / 10% / 10%    │  → processed_data.csv
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  DistilBERT         │  src/dataset.py
  │  Tokenizer          │  → SentimentDataset
  │  (WordPiece, 128    │
  │   max tokens)       │
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  DistilBERT         │  src/train.py
  │  Fine-Tuning        │  → HuggingFace Trainer
  │  - 3 epochs         │
  │  - LR: 2e-5         │
  │  - Warmup 10%       │
  │  - Weight decay     │
  │  - Gradient clip    │
  │  - Mixed precision  │
  │  - Early stopping   │
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Saved Model        │  models/distilbert_sentiment/
  │  + Tokenizer        │
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Evaluation         │  src/evaluate.py
  │  - Accuracy         │
  │  - Macro F1         │
  │  - Confusion Matrix │
  │  - Classification   │
  │    Report           │
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Outputs            │  outputs/
  │  - Plots (PNG)      │  outputs/plots/
  │  - Predictions CSV  │  outputs/predictions/
  │  - Metrics JSON     │  outputs/metrics/
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Dash Dashboard     │  app/dashboard.py
  │  - KPI Cards        │
  │  - Donut Charts     │
  │  - Confusion Matrix │
  │  - F1 Bar Chart     │
  │  - Data Table       │
  │  - Live Prediction  │
  └─────────────────────┘
```

---

## Module Descriptions

| Module | File | Purpose |
|--------|------|---------|
| Config | `src/config.py` | Central settings — paths, hyperparams |
| Preprocessing | `src/preprocess.py` | Load, clean, label, split data |
| Dataset | `src/dataset.py` | PyTorch Dataset + tokenization |
| Training | `src/train.py` | Fine-tune DistilBERT with Trainer API |
| Evaluation | `src/evaluate.py` | Metrics, plots, predictions CSV |
| Prediction | `src/predict.py` | Inference on new text |
| Dashboard | `app/dashboard.py` | Dash by Plotly interactive dashboard |
| Main | `main.py` | Single entry point for full pipeline |

---

## Model Architecture

```
Input Text (raw tweet)
       │
       ▼
  Text Cleaning (clean_text)
       │
       ▼
  DistilBERT Tokenizer
  [CLS] token1 token2 ... [SEP] [PAD] [PAD]
       │
       ▼
  DistilBERT Encoder (6 layers, 768 hidden)
       │
       ▼
  [CLS] Representation (768-dim vector)
       │
       ▼
  Dropout (p=0.1)
       │
       ▼
  Linear Layer (768 → 3)
       │
       ▼
  Softmax → [P(negative), P(neutral), P(positive)]
       │
       ▼
  argmax → Predicted Sentiment Label
```

---

## Training Configuration

| Parameter | Value | Why |
|-----------|-------|-----|
| Model | distilbert-base-uncased | 40% smaller than BERT, 97% accuracy |
| Max Seq Length | 128 | Tweets rarely exceed 128 tokens |
| Batch Size | 32 | Optimal for RTX 3060 12GB VRAM |
| Epochs | 3 | Standard for BERT fine-tuning |
| Learning Rate | 2e-5 | Industry standard for transformers |
| Warmup Ratio | 0.1 | Prevents early training instability |
| Weight Decay | 0.01 | L2 regularization |
| Gradient Clip | 1.0 | Prevents exploding gradients |
| Mixed Precision | fp16 | 2x speedup on NVIDIA GPUs |
| Early Stopping | patience=2 | Stops if no improvement for 2 epochs |
