# How to Run — Complete Step-by-Step Guide (Windows)

## Prerequisites

- Windows 10/11
- Python 3.10 or higher → [Download](https://www.python.org/downloads/)
- NVIDIA GPU with CUDA → Recommended: RTX 3060 12GB
- CUDA Toolkit installed → [Download CUDA 12.1](https://developer.nvidia.com/cuda-downloads)
- Git installed → [Download](https://git-scm.com/download/win)
- VS Code (optional but recommended)

---

## Full Setup (First Time Only)

### 1. Open Command Prompt or PowerShell in the project folder

```bash
cd path\to\Social-Media-Sentiment-Analysis-Dashboard
```

### 2. Create and activate virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

You should see `(venv)` at the start of your terminal line.

### 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4. Install PyTorch with CUDA 12.1 (RTX 3060)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 5. Install all other dependencies

```bash
pip install -r requirements.txt
```

### 6. Verify GPU is detected

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

Expected output:
```
CUDA: True
GPU: NVIDIA GeForce RTX 3060
```

---

## Download Dataset

1. Go to: https://www.kaggle.com/datasets/kazanova/sentiment140
2. Download → Extract ZIP
3. Place this file inside `data/`:
   ```
   data/training.1600000.processed.noemoticon.csv
   ```

---

## Run the Pipeline

### Stage 1: Preprocess Data

```bash
python src/preprocess.py
```

**What you will see:**
```
10:15:03  [INFO]  Loading dataset from: data/training.1600000.processed.noemoticon.csv
10:15:05  [INFO]  Full dataset size: 1,600,000 rows
10:15:05  [INFO]  Sampled 100,000 rows for training
10:15:07  [INFO]  Cleaning tweet text...
10:15:12  [INFO]  Dropped 124 rows with empty/very short text
10:15:12  [INFO]  Mapping labels to 3-class (negative / neutral / positive)...
10:15:12  [INFO]  Label distribution:
10:15:12  [INFO]    positive:  42,500  (42.5%)
10:15:12  [INFO]     neutral:  15,000  (15.0%)
10:15:12  [INFO]    negative:  42,376  (42.5%)
10:15:12  [INFO]  Splitting: train=80%  val=10%  test=10%
10:15:12  [INFO]  Processed dataset saved to: data/processed_data.csv
10:15:12  [INFO]  Preprocessing complete!
```

**Output file created:** `data/processed_data.csv`

---

### Stage 2: Train the Model

```bash
python src/train.py
```

**What you will see:**
```
10:16:00  [INFO]  GPU detected: NVIDIA GeForce RTX 3060  (12.0 GB VRAM)
10:16:00  [INFO]  Using device: cuda
10:16:02  [INFO]  Loading tokenizer: distilbert-base-uncased
10:16:04  [INFO]  Loading and tokenizing datasets...
10:16:08  [INFO]    Train: 79,876 samples
10:16:08  [INFO]    Val  :  9,985 samples
10:16:08  [INFO]    Test :  9,985 samples
10:16:10  [INFO]  Loading model: distilbert-base-uncased
10:16:12  [INFO]  Starting training...
          Epoch 1/3 | Loss: 0.6821 | Accuracy: 0.8234 | F1: 0.8119
          Epoch 2/3 | Loss: 0.4312 | Accuracy: 0.8987 | F1: 0.8876
          Epoch 3/3 | Loss: 0.3156 | Accuracy: 0.9145 | F1: 0.9023
10:48:22  [INFO]  Model saved to: models/distilbert_sentiment/
10:48:23  [INFO]  Training complete!
```

**Expected time:** 25-35 minutes on RTX 3060 12GB  
**Output:** `models/distilbert_sentiment/` (model weights + tokenizer)

---

### Stage 3: Evaluate the Model

```bash
python src/evaluate.py
```

**What you will see:**
```
EVALUATION RESULTS
============================================================
  Accuracy  : 0.9145  (91.45%)
  Macro F1  : 0.9023

Classification Report:
              precision    recall  f1-score   support
    negative     0.9234    0.9187    0.9210      4238
     neutral     0.8712    0.8634    0.8673      1500
    positive     0.9198    0.9241    0.9219      4247
    accuracy                         0.9145      9985
   macro avg     0.9048    0.9021    0.9034      9985
weighted avg     0.9143    0.9145    0.9144      9985
```

**Output files created:**
- `outputs/plots/confusion_matrix.png`
- `outputs/plots/f1_scores.png`
- `outputs/plots/true_distribution.png`
- `outputs/plots/predicted_distribution.png`
- `outputs/predictions/test_predictions.csv`
- `outputs/metrics/eval_summary.json`
- `outputs/metrics/classification_report.txt`

---

### Stage 4: Test Predictions on Custom Text

```bash
python src/predict.py
```

Or with your own text:

```bash
python src/predict.py --text "I absolutely love this product!"
```

**Expected output:**
```
--- Prediction Result ---
  Input     : I absolutely love this product!
  Cleaned   : i absolutely love this product
  Sentiment : POSITIVE
  Confidence: 97.34%
  Scores    : Negative=0.71%  Neutral=1.95%  Positive=97.34%
```

---

### Stage 5: Launch the Dashboard

```bash
python app/dashboard.py
```

Then open your browser at:
```
http://127.0.0.1:8050
```

**Dashboard has 4 tabs:**
- **Overview** — Donut charts, KPI cards
- **Analytics** — Confusion matrix, F1/Precision/Recall
- **Data Explorer** — Browse all predictions with filters
- **Live Demo** — Type text → instant sentiment prediction

---

## Common Errors and Fixes

| Error | Fix |
|-------|-----|
| `FileNotFoundError: training.1600000.processed.noemoticon.csv` | Download dataset from Kaggle and place in `data/` |
| `CUDA out of memory` | Reduce `BATCH_SIZE` to 16 in `src/config.py` |
| `ModuleNotFoundError: transformers` | Run `pip install -r requirements.txt` |
| `Model not found: models/distilbert_sentiment/` | Run `python src/train.py` first |
| `torch.cuda.is_available()` returns False | Reinstall PyTorch with correct CUDA version |
| Dashboard shows "Model not loaded" | Train first, then restart dashboard |
