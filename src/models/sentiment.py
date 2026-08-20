"""
Sentiment analysis on customer reviews.

Baseline (runs anywhere, no GPU, no internet): TF-IDF + Logistic Regression.
Upgrade path (see BERT_UPGRADE note at bottom): swap in a Hugging Face
transformer pipeline once torch/transformers are installed -- the rest of the
pipeline (merge_sentiment_into_features) doesn't change.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle

def label_from_rating(rating):
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    return "positive"

def train_sentiment_model(reviews_path="data/raw/reviews.csv",
                           model_out="data/processed/sentiment_model.pkl"):
    df = pd.read_csv(reviews_path)
    df["label"] = df["rating"].apply(label_from_rating)

    X_train, X_test, y_train, y_test = train_test_split(
        df["review_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), stop_words="english")
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xtr, y_train)

    preds = clf.predict(Xte)
    report = classification_report(y_test, preds, output_dict=False)
    print("Sentiment model performance:\n", report)

    with open(model_out, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "model": clf}, f)
    print(f"Saved sentiment model -> {model_out}")
    return vectorizer, clf

def score_all_reviews(reviews_path="data/raw/reviews.csv",
                       model_path="data/processed/sentiment_model.pkl",
                       out_path="data/processed/review_sentiment.csv"):
    with open(model_path, "rb") as f:
        artifacts = pickle.load(f)
    vectorizer, clf = artifacts["vectorizer"], artifacts["model"]

    df = pd.read_csv(reviews_path)
    X = vectorizer.transform(df["review_text"])
    df["sentiment"] = clf.predict(X)
    probs = clf.predict_proba(X)
    classes = list(clf.classes_)
    df["sentiment_score"] = [probs[i, classes.index(df["sentiment"].iloc[i])] for i in range(len(df))]
    df.to_csv(out_path, index=False)
    print(f"Scored {len(df)} reviews -> {out_path}")
    return df

def merge_sentiment_into_features(
    features_path="data/processed/customer_features.csv",
    sentiment_path="data/processed/review_sentiment.csv",
    out_path="data/processed/customer_features.csv",
):
    features = pd.read_csv(features_path)
    sent = pd.read_csv(sentiment_path)

    agg = sent.groupby("customer_id").agg(
        negative_review_ratio=("sentiment", lambda x: (x == "negative").mean()),
        avg_sentiment_score=("sentiment_score", "mean"),
    ).reset_index()

    features = features.drop(columns=["negative_review_ratio", "avg_sentiment_score"], errors="ignore")
    features = features.merge(agg, on="customer_id", how="left")
    features["negative_review_ratio"] = features["negative_review_ratio"].fillna(0)
    features["avg_sentiment_score"] = features["avg_sentiment_score"].fillna(0.5)
    features.to_csv(out_path, index=False)
    print(f"Merged sentiment features -> {out_path}")
    return features

if __name__ == "__main__":
    train_sentiment_model()
    score_all_reviews()
    merge_sentiment_into_features()

# ============================================================================
# BERT_UPGRADE: once `pip install torch transformers` succeeds (needs internet
# / GPU box), replace train_sentiment_model + score_all_reviews with:
#
#   from transformers import pipeline
#   clf = pipeline("sentiment-analysis",
#                   model="distilbert-base-uncased-finetuned-sst-2-english")
#   results = clf(df["review_text"].tolist(), truncation=True)
#   df["sentiment"] = [r["label"].lower() for r in results]
#   df["sentiment_score"] = [r["score"] for r in results]
#
# For topic modeling (BERTopic), once installed:
#   from bertopic import BERTopic
#   topic_model = BERTopic()
#   topics, probs = topic_model.fit_transform(df["review_text"].tolist())
#   df["topic"] = topics
#   topic_model.get_topic_info()   # human-readable topic labels
# ============================================================================
