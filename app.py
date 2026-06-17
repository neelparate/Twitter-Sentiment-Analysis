import streamlit as st
import pickle
import torch
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import RobertaTokenizer, RobertaForSequenceClassification

# ─── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="🐦",
    layout="centered"
)

# ─── Load Models (cached so they load only once) ───────────
@st.cache_resource
def load_models():
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # TF-IDF + LR
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('lr_model.pkl', 'rb') as f:
        lr_model = pickle.load(f)

    # RoBERTa
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    roberta_model = RobertaForSequenceClassification.from_pretrained(
        'roberta-base', num_labels=2
    )
    roberta_model.load_state_dict(
        torch.load('roberta_best_model.pt', map_location=device)
    )
    roberta_model.to(device)
    roberta_model.eval()

    return tfidf, lr_model, tokenizer, roberta_model, device

# ─── Text Cleaning ──────────────────────────────────────────
@st.cache_resource
def load_nlp():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    stop_words.discard('not')
    stop_words.discard('no')
    stop_words.discard('never')
    return lemmatizer, stop_words

def clean_tweet(tweet, lemmatizer, stop_words):
    tweet = tweet.lower()
    tweet = re.sub(r'http\S+|www\S+', '', tweet)
    tweet = re.sub(r'@\w+', '', tweet)
    tweet = re.sub(r'&\w+;', '', tweet)
    tweet = re.sub(r'#', '', tweet)
    tweet = re.sub(r'\d+', '', tweet)
    tweet = re.sub(r'[^a-z\s]', '', tweet)
    words = tweet.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

# ─── Prediction Functions ───────────────────────────────────
def predict_lr(tweet, tfidf, lr_model, lemmatizer, stop_words):
    cleaned = clean_tweet(tweet, lemmatizer, stop_words)
    vectorized = tfidf.transform([cleaned])
    prediction = lr_model.predict(vectorized)[0]
    probability = lr_model.predict_proba(vectorized)[0]
    return prediction, round(max(probability) * 100, 2)

def predict_roberta(tweet, tokenizer, roberta_model, device):
    inputs = tokenizer(
        tweet,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    with torch.no_grad():
        outputs = roberta_model(input_ids=input_ids,
                                attention_mask=attention_mask)

    probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    prediction = probs.argmax()
    confidence = round(max(probs) * 100, 2)
    return prediction, confidence

# ─── UI ─────────────────────────────────────────────────────
st.title("🐦 Twitter Sentiment Analyzer")
st.markdown("Analyze the sentiment of any tweet using **TF-IDF** and **RoBERTa** models!")
st.markdown("---")

# Load everything
tfidf, lr_model, tokenizer, roberta_model, device = load_models()
lemmatizer, stop_words = load_nlp()

# Input
tweet_input = st.text_area(
    "Enter a tweet:",
    placeholder="Type your tweet here...",
    height=100
)

# Button
if st.button("🔍 Analyze Sentiment", use_container_width=True):
    if tweet_input.strip() == "":
        st.warning("Please enter a tweet first!")
    else:
        st.markdown("---")
        st.subheader("📊 Results")

        col1, col2 = st.columns(2)

        # TF-IDF Result
        lr_pred, lr_conf = predict_lr(
            tweet_input, tfidf, lr_model, lemmatizer, stop_words
        )
        lr_label = "Positive 😊" if lr_pred == 1 else "Negative 😢"
        lr_color = "🟢" if lr_pred == 1 else "🔴"

        with col1:
            st.markdown("### TF-IDF + LR")
            st.markdown(f"## {lr_color} {lr_label}")
            st.progress(lr_conf / 100)
            st.markdown(f"**Confidence: {lr_conf}%**")

        # RoBERTa Result
        rob_pred, rob_conf = predict_roberta(
            tweet_input, tokenizer, roberta_model, device
        )
        rob_label = "Positive 😊" if rob_pred == 1 else "Negative 😢"
        rob_color = "🟢" if rob_pred == 1 else "🔴"

        with col2:
            st.markdown("### Fine-tuned RoBERTa")
            st.markdown(f"## {rob_color} {rob_label}")
            st.progress(float(rob_conf) / 100)
            st.markdown(f"**Confidence: {rob_conf}%**")

        st.markdown("---")

        # Fun examples
        st.markdown("##### 💡 Try these examples:")
        examples = [
            "I love this product, it's amazing!",
            "This is the worst day of my life",
            "The weather is okay I guess",
            "Just had the best coffee ever ☕",
        ]
        for ex in examples:
            st.code(ex)