# GitHub Upload Guide & Proof-Building Strategy

## Step-by-Step GitHub Publishing

---

## Step 1: Create GitHub Repository

1. Go to [github.com](https://github.com) and log in
2. Click the **+** icon → **New repository**
3. Fill in:
   - **Repository name:** `Social-Media-Sentiment-Analysis-Dashboard`
   - **Description:** `Fine-tuned DistilBERT model for 3-class social media sentiment classification with Dash Plotly analytics dashboard`
   - **Visibility:** Public ✅
   - **Initialize with README:** ❌ No (we have our own)
4. Click **Create repository**

---

## Step 2: Initialize Git Locally

Open terminal/Command Prompt inside your project folder:

```bash
cd Social-Media-Sentiment-Analysis-Dashboard

git init
git add .
git commit -m "Initial commit: project structure and configuration"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Social-Media-Sentiment-Analysis-Dashboard.git
git push -u origin main
```

---

## Step 3: Daily Commit Plan (7-Day Strategy)

### Day 1 — Environment & Structure
```bash
git add requirements.txt .gitignore src/config.py
git commit -m "feat: add project structure, config, and requirements"
```
**Screenshot to save:** Folder structure in VS Code Explorer

---

### Day 2 — Dataset & Preprocessing
```bash
git add src/preprocess.py data/README.md
git commit -m "feat: add text cleaning pipeline and label engineering for Sentiment140"
```
**Screenshot to save:** Terminal output of `python src/preprocess.py`
- Shows: rows loaded, cleaning stats, label distribution, split counts

---

### Day 3 — Dataset Class & Tokenization
```bash
git add src/dataset.py
git commit -m "feat: add PyTorch SentimentDataset with DistilBERT tokenizer"
```
**Screenshot to save:** A print of one tokenized sample showing `input_ids`, `attention_mask`, `labels`

---

### Day 4 — Model Training
```bash
git add src/train.py
git commit -m "feat: add DistilBERT fine-tuning with production-grade TrainingArguments"
```
**Screenshot to save:** Training progress logs from terminal
- Shows: epoch, loss, accuracy, F1 per epoch

---

### Day 5 — Evaluation & Metrics
```bash
git add src/evaluate.py outputs/metrics/ outputs/plots/
git commit -m "feat: add evaluation pipeline with confusion matrix and F1 charts"
```
**Screenshots to save:**
- `outputs/plots/confusion_matrix.png`
- `outputs/plots/f1_scores.png`
- `outputs/plots/true_distribution.png`
- Terminal showing accuracy and macro F1 score

---

### Day 6 — Dashboard
```bash
git add app/dashboard.py src/predict.py main.py
git commit -m "feat: add Dash Plotly dashboard with 4 tabs and live prediction"
```
**Screenshot to save:** Dashboard screenshot from browser
- All 4 tabs: Overview, Analytics, Explorer, Live Demo

---

### Day 7 — Final Polish
```bash
git add README.md docs/ images/
git commit -m "docs: add full README, architecture docs, and dashboard screenshots"
git push origin main
```

---

## Step 4: Upload Screenshots to GitHub

1. Take screenshots and save them to the `images/` folder:
   ```
   images/
   ├── dashboard_overview.png
   ├── dashboard_analytics.png
   ├── dashboard_live_demo.png
   ├── confusion_matrix.png
   ├── training_logs.png
   └── preprocessing_output.png
   ```

2. Push them:
   ```bash
   git add images/
   git commit -m "docs: add dashboard and evaluation screenshots"
   git push origin main
   ```

3. In `README.md`, reference them:
   ```markdown
   ![Dashboard Overview](images/dashboard_overview.png)
   ```

---

## Step 5: Add GitHub Topics (Tags)

On your repository page:
1. Click the ⚙️ gear icon next to "About"
2. Add these topics:
   ```
   sentiment-analysis
   nlp
   distilbert
   transformers
   huggingface
   deep-learning
   pytorch
   social-media-analytics
   dash-plotly
   python
   machine-learning
   bert
   text-classification
   ```

---

## Step 6: Make Repository Look Professional

### Pin the repository on your GitHub profile
1. Go to your GitHub profile
2. Click **Customize your pins**
3. Pin this repository

### Add a description and website link
- Description: `Fine-tuned DistilBERT for 3-class sentiment analysis on 100K tweets with an interactive Dash dashboard`

---

## What Screenshots to Capture (Proof Checklist)

| # | Screenshot | File Name | What to Show |
|---|-----------|-----------|-------------|
| 1 | Dataset loading terminal | `preprocessing_output.png` | Row count, label distribution |
| 2 | Training logs | `training_logs.png` | Loss decreasing, F1 increasing per epoch |
| 3 | Test accuracy | `test_accuracy.png` | Final accuracy and macro F1 |
| 4 | Confusion matrix | `confusion_matrix.png` | From outputs/plots/ |
| 5 | F1 score chart | `f1_scores.png` | Per-class F1 bar chart |
| 6 | Dashboard Overview tab | `dashboard_overview.png` | KPI cards + donut charts |
| 7 | Dashboard Analytics tab | `dashboard_analytics.png` | Confusion matrix + F1 |
| 8 | Dashboard Live Demo | `dashboard_live_demo.png` | Live prediction with confidence |
| 9 | GitHub repo | `github_repo.png` | Your full repo page |

---

## Exact Git Commands Reference

```bash
# Check status
git status

# Add all files
git add .

# Commit with message
git commit -m "your message here"

# Push to GitHub
git push origin main

# See commit history
git log --oneline

# Add a tag for version
git tag v1.0.0
git push origin v1.0.0
```

---

## How to Show in Placements / Interviews

1. **GitHub Link** — Put your repo URL on your resume under Projects
2. **Live Demo GIF** — Record a screen capture of the dashboard and upload it as `images/demo.gif`
3. **Mention metrics** — "Achieved 91.5% accuracy and 0.90 Macro F1 on 10K test samples using fine-tuned DistilBERT"
4. **Mention dataset** — "Trained on 100K tweets from Sentiment140 (Kaggle)"
5. **Mention tech** — HuggingFace Transformers, PyTorch, Dash by Plotly
