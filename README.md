# 📊 Social Media Sentiment Analysis Dashboard

> **Fine-tuned DistilBERT model for 3-class sentiment classification on social media text, with an interactive Dash by Plotly dashboard for real-time analytics.**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-red?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Dash](https://img.shields.io/badge/Dashboard-Dash%20Plotly-00b4d8)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project builds a **production-grade Social Media Sentiment Analysis system** using a fine-tuned **DistilBERT** transformer model. It classifies social media posts, tweets, and product reviews into three sentiment categories — **Positive**, **Negative**, and **Neutral** — and visualizes the results on an interactive **Dash by Plotly** dashboard.

---

## 🎯 Problem Statement

Companies receive millions of social media posts, tweets, and customer reviews daily. Manually reading and categorizing them is impossible at scale. An automated **Sentiment Analysis Dashboard** allows:

- **Brand monitoring** — Track how customers feel about your product in real-time
- **Campaign analysis** — Measure sentiment before and after marketing campaigns
- **Crisis detection** — Spot a spike in negative sentiment early
- **Competitive intelligence** — Compare customer sentiment across competitors
- **Customer support prioritization** — Route highly negative posts to support teams

---

## 🏭 Industry Relevance

| Company | Use Case |
|---------|----------|
| Amazon / Flipkart | Product review sentiment for seller ratings |
| Zomato / Swiggy | Restaurant review analysis |
| Netflix | Content feedback sentiment |
| Banks / NBFC | Customer complaint analysis from social media |
| Political campaigns | Voter sentiment tracking during elections |
| Startups | Brand reputation monitoring post-launch |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| NLP Model | DistilBERT (distilbert-base-uncased) |
| Deep Learning | PyTorch 2.5 + HuggingFace Transformers |
| Training API | HuggingFace Trainer |
| Text Cleaning | NLTK, Regex |
| Dashboard | Dash by Plotly + Dash Bootstrap Components |
| Visualization | Plotly, Seaborn, Matplotlib |
| Dataset | Sentiment140 (1.6M tweets) |
| GPU | NVIDIA RTX 3060 12GB (CUDA 12.1 fp16) |

---

## 🏗️ Architecture

```
Raw Tweet Text
    → Text Cleaning (URL/mention/special char removal)
    → DistilBERT Tokenizer (WordPiece, max 128 tokens)
    → DistilBERT Encoder (6 layers, 768-dim)
    → Classification Head (Linear 768→3)
    → Softmax → [Negative | Neutral | Positive]
    → Dashboard Visualization
```

See [`docs/architecture.md`](docs/architecture.md) for the full architecture diagram.

---

## 📁 Folder Structure

```
Social-Media-Sentiment-Analysis-Dashboard/
│
├── data/
│   ├── README.md                          ← Dataset download instructions
│   └── processed_data.csv                 ← Generated after preprocessing
│
├── src/
│   ├── config.py                          ← All settings & hyperparameters
│   ├── preprocess.py                      ← Data cleaning & preprocessing
│   ├── dataset.py                         ← PyTorch Dataset class
│   ├── train.py                           ← DistilBERT fine-tuning
│   ├── evaluate.py                        ← Metrics + visualization
│   └── predict.py                         ← Inference on new text
│
├── models/
│   └── distilbert_sentiment/              ← Saved model weights
│
├── app/
│   └── dashboard.py                       ← Dash by Plotly dashboard
│
├── outputs/
│   ├── plots/                             ← Confusion matrix, F1 charts
│   ├── predictions/                       ← test_predictions.csv
│   └── metrics/                           ← JSON metrics files
│
├── notebooks/                             ← Jupyter exploration (optional)
├── images/                                ← Screenshots for README
├── docs/
│   └── architecture.md                    ← System architecture
│
├── main.py                                ← Master entry point
├── setup_and_run.bat                      ← One-click Windows setup & run
├── requirements.txt                       ← All dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Installation & Setup (Windows)

### Prerequisites
- Python 3.10+ → [Download](https://www.python.org/downloads/)
- NVIDIA GPU with CUDA (recommended: RTX 3060 12GB)
- [Kaggle account](https://www.kaggle.com) for dataset download

---

### 🖱️ Option A — One-Click Setup (Recommended for Beginners)

**Just double-click `setup_and_run.bat`** in the project folder.

It will automatically:
- ✅ Check your Python installation
- ✅ Create and activate a virtual environment
- ✅ Install PyTorch with CUDA 12.1 (GPU support)
- ✅ Install all project dependencies
- ✅ Show your GPU status
- ✅ Present a menu to run any stage of the project

```
============================================================
  WHAT WOULD YOU LIKE TO DO?
============================================================

  [1]  Run Full Pipeline (Preprocess + Train + Evaluate)
  [2]  Preprocess Data Only
  [3]  Train Model Only
  [4]  Evaluate Model Only
  [5]  Launch Dashboard
  [6]  Run Demo Predictions
  [7]  Exit
```

> **Note:** Before running, make sure you have placed the dataset CSV inside the `data/` folder. See the Dataset section below.

---

### 💻 Option B — Manual Setup (VS Code / Terminal)

**Step 1: Clone the repository**
```bash
git clone https://github.com/Anupam-Santra/Social-Media-Sentiment-Analysis-Dashboard.git
cd Social-Media-Sentiment-Analysis-Dashboard
```

**Step 2: Create and activate virtual environment**
```bash
python -m venv venv
venv\Scripts\activate
```

**Step 3: Install PyTorch with CUDA first (IMPORTANT — do this before requirements.txt)**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Step 4: Install all other dependencies**
```bash
pip install -r requirements.txt
```

**Step 5: Verify GPU is detected**
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

Expected output:
```
CUDA: True
GPU: NVIDIA GeForce RTX 3060
```

> ⚠️ **Important:** Always install PyTorch with the `--index-url` flag **before** running `pip install -r requirements.txt`. Installing in the wrong order will install the CPU-only version of PyTorch and training will take 10+ hours instead of 25-35 minutes.

---

## 📥 Dataset Setup

1. Go to: [https://www.kaggle.com/datasets/kazanova/sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140)
2. Download and extract the ZIP file
3. Place the file inside the `data/` folder — **keep the filename exactly as-is:**

```
data/
└── training.1600000.processed.noemoticon.csv   ← place here, no renaming needed
```

---

## 🚀 How to Run

### Using the BAT file (easiest)
```
Double-click setup_and_run.bat → choose option from menu
```

### Using terminal manually

```bash
# Stage 1: Preprocess data (~1 min)
python main.py --preprocess

# Stage 2: Train the model (~25-35 min on RTX 3060)
python main.py --train

# Stage 3: Evaluate model + generate plots (~2 min)
python main.py --evaluate

# Stage 4: Launch the dashboard
python app/dashboard.py

# Optional: classify a CSV export
python src/predict.py \
  --csv-file data/social_posts.csv \
  --output-file outputs/predictions/social_posts_predictions.csv \
  --text-column full_text
```

Then open your browser at: **http://127.0.0.1:8050**

For CSV prediction, the text column is auto-detected from common social export
names such as `text`, `tweet`, `tweet_text`, `full_text`, `content`, `message`,
`body`, or `clean_text`. Use `--text-column` when the export uses a different
column name.

---

## 📊 Dashboard Features

| Tab | Content |
|-----|---------|
| 📊 Overview | KPI cards (accuracy, F1, counts), donut charts for true vs predicted sentiment |
| 🔬 Analytics | Confusion matrix heatmap, per-class F1/Precision/Recall bar chart |
| 🔍 Data Explorer | Filterable/sortable table of all test predictions |
| ⚡ Live Demo | Type any text and get real-time sentiment prediction with confidence scores |

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | ~91-92% |
| Macro F1 Score | ~0.89-0.91 |
| Training Time | ~25-35 min (RTX 3060 12GB) |
| Model Size | ~250 MB |
| Dataset Size | 100,000 tweets (sampled from 1.6M) |
| Train / Val / Test | 80% / 10% / 10% |

---

## 🖼️ Output Visualizations

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

### Per-Class F1 / Precision / Recall Scores
![F1 Scores](images/f1_scores.png)

### True Sentiment Distribution
![True Distribution](images/true_distribution.png)

### Predicted Sentiment Distribution
![Predicted Distribution](images/predicted_distribution.png)

---

## 🔍 Sample Predictions

```
Input    : "This product completely changed my life! Absolutely love it."
Sentiment: 🟢 POSITIVE  (Confidence: 97.3%)
Scores   → Neg: 0.8%  Neu: 1.9%  Pos: 97.3%

Input    : "Worst customer service I've ever experienced. Absolutely furious."
Sentiment: 🔴 NEGATIVE  (Confidence: 98.1%)
Scores   → Neg: 98.1%  Neu: 1.2%  Pos: 0.7%

Input    : "Received my package today. Product is as described."
Sentiment: 🟡 NEUTRAL   (Confidence: 84.2%)
Scores   → Neg: 7.1%  Neu: 84.2%  Pos: 8.7%
```

---

## 🧠 Learning Outcomes

By building this project, you will learn:

- How to fine-tune a **transformer model (DistilBERT)** for text classification
- How to build a **production-grade NLP pipeline** from data to deployment
- How to use the **HuggingFace Trainer API** with professional training settings
- How to handle **label engineering** for multi-class NLP tasks
- How to build an **interactive analytics dashboard** with Dash by Plotly
- How to measure model quality with **classification reports and confusion matrices**
- How to structure and publish a **professional ML project on GitHub**

---

## 👨‍💻 Author

**Anupam Santra**
B.Tech Computer Science | Aspiring ML/NLP Engineer
🔗 [LinkedIn](https://www.linkedin.com/in/anupam-santra/)
🐙 [GitHub](https://github.com/Anupam-Santra)

---

## 📄 License

This project is licensed under the MIT License.

---

## ⭐ If this project helped you, please give it a star on GitHub!
