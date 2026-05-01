# Data Directory

## How to Download the Sentiment140 Dataset

This project uses the **Sentiment140** dataset — 1.6 million tweets labelled as Positive or Negative.

### Steps:

1. Go to Kaggle: https://www.kaggle.com/datasets/kazanova/sentiment140
2. Click **Download** (you need a free Kaggle account)
3. Extract the ZIP file
4. You will get a file named:
   ```
   training.1600000.processed.noemoticon.csv
   ```
5. Place that file **directly inside this `data/` folder**:
   ```
   data/
   └── training.1600000.processed.noemoticon.csv   ← place here
   ```

### Column Structure of Sentiment140:

| Column | Description |
|--------|-------------|
| 0      | Sentiment (0 = Negative, 4 = Positive) |
| 1      | Tweet ID |
| 2      | Date |
| 3      | Query |
| 4      | Username |
| 5      | Tweet Text |

### After Downloading:

Run the preprocessing script:

```bash
python src/preprocess.py
```

This will:
- Load `100,000` rows from the dataset (configurable in `src/config.py`)
- Clean the text
- Map labels to 3-class (Negative / Neutral / Positive)
- Save `data/processed_data.csv` (ready for training)

---

> **Note:** The raw CSV is in `.gitignore` and will not be pushed to GitHub (it's too large at ~230MB). Only the processed subset will be shared if needed.
