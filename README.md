# Twitter Sentiment Analysis

Streamlit app for comparing tweet sentiment predictions from TF-IDF plus
Logistic Regression and a fine-tuned RoBERTa model.

## Files

- `app.py` - Streamlit app for single tweet sentiment checks.
- `Twitter_Sentiment_Analysis.ipynb` - training and evaluation notebook.
- `model_comparison.png` - exported comparison chart.
- `scripts/tweetclaw_to_text.py` - optional helper for extracting tweet text
  from TweetClaw exports.

The app expects these model artifacts in the repository root:

- `tfidf_vectorizer.pkl`
- `lr_model.pkl`
- `roberta_best_model.pt`

The notebook expects the Sentiment140 CSV as
`training.1600000.processed.noemoticon.csv` when retraining from scratch.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install streamlit torch transformers nltk scikit-learn pandas numpy matplotlib seaborn tqdm wordcloud
```

## Run the App

```bash
streamlit run app.py
```

Paste a tweet into the text area and run both sentiment models from the UI.

## Extract TweetClaw Text

[TweetClaw](https://github.com/Xquik-dev/tweetclaw) exports scraped or searched
X/Twitter posts as JSON, JSONL, NDJSON, or CSV. Use the helper to extract one
tweet text value per line for quick manual checks in the app or for evaluation
files outside the notebook.

```bash
python scripts/tweetclaw_to_text.py tweetclaw-export.jsonl tweet-text.txt
```

The extractor looks for common text fields such as `text`, `full_text`,
`tweetText`, `content`, `body`, `rawContent`, and nested tweet objects. It
deduplicates exact text values while preserving order. The sentiment models,
thresholds, labels, and dashboard behavior remain owned by this repository.

## Validate

```bash
python -m py_compile app.py scripts/tweetclaw_to_text.py
```
