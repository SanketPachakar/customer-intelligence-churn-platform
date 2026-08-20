"""
Churn prediction: trains + compares multiple models using a TIME-BASED split
(by signup_date, as a proxy for "past vs recent" since we don't have separate
snapshot dates per row) to avoid the classic data-leakage mistake of random
splitting on churn tasks.

Tries XGBoost / LightGBM if installed; always includes RandomForest and
LogisticRegression as sklearn-only baselines so this runs with zero extra
installs. Swap in xgboost/lightgbm locally with: pip install xgboost lightgbm
"""
import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, average_precision_score

FEATURE_COLS = [
    "age", "recency_days", "frequency", "monetary", "avg_order_value",
    "total_sessions", "avg_session_duration", "avg_pages_viewed", "days_since_last_activity",
    "total_tickets", "avg_resolution_time", "avg_satisfaction", "tickets_last_30d",
    "negative_ticket_ratio", "failed_payment_count", "monthly_price", "subscription_age_days",
    "avg_review_rating", "has_reviews", "negative_review_ratio", "avg_sentiment_score",
    "tenure_days",
]
CAT_COLS = ["city", "state", "plan"]

def load_data(path="data/processed/customer_features.csv"):
    df = pd.read_csv(path, parse_dates=["signup_date"])
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df[CAT_COLS] = df[CAT_COLS].fillna("unknown")
    return df

def time_based_split(df):
    """Older signups -> train, mid -> validation, most recent -> test.
    This mimics predicting churn for customers relative to their lifecycle stage
    without leaking future information into training."""
    df_sorted = df.sort_values("signup_date").reset_index(drop=True)
    n = len(df_sorted)
    train_end, val_end = int(n * 0.7), int(n * 0.85)
    train = df_sorted.iloc[:train_end]
    val = df_sorted.iloc[train_end:val_end]
    test = df_sorted.iloc[val_end:]
    return train, val, test

def encode(train, val, test):
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(train[CAT_COLS])
    for d in (train, val, test):
        d[[c + "_enc" for c in CAT_COLS]] = encoder.transform(d[CAT_COLS])
    cols = FEATURE_COLS + [c + "_enc" for c in CAT_COLS]
    scaler = StandardScaler()
    scaler.fit(train[cols])
    return train, val, test, cols, scaler, encoder

def evaluate(model, X, y, name):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "pr_auc": round(average_precision_score(y, proba), 4),
        "f1": round(f1_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
    }

def train_and_compare(features_path="data/processed/customer_features.csv",
                       model_out="data/processed/churn_model.pkl"):
    df = load_data(features_path)
    train, val, test = time_based_split(df)
    train, val, test, cols, scaler, encoder = encode(train, val, test)

    Xtr, ytr = scaler.transform(train[cols]), train["churn"]
    Xval, yval = scaler.transform(val[cols]), val["churn"]
    Xtest, ytest = scaler.transform(test[cols]), test["churn"]

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
    }
    # Optional: use XGBoost/LightGBM if available (not installed in this sandbox)
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                           eval_metric="logloss", random_state=42)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
    except ImportError:
        pass

    results = []
    fitted = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        fitted[name] = m
        results.append(evaluate(m, Xval, yval, name))

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    print("=== Validation Set Model Comparison ===")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]
    test_metrics = evaluate(best_model, Xtest, ytest, best_name)
    print(f"\n=== Best model: {best_name} | Held-out TEST set performance ===")
    print(test_metrics)

    with open(model_out, "wb") as f:
        pickle.dump({
            "model": best_model, "model_name": best_name, "scaler": scaler,
            "encoder": encoder, "feature_cols": cols, "raw_feature_cols": FEATURE_COLS,
            "cat_cols": CAT_COLS, "val_results": results_df, "test_metrics": test_metrics,
        }, f)
    print(f"\nSaved best model ({best_name}) -> {model_out}")

    # Score full population for downstream use (dashboard/API/segmentation/CLV)
    X_all = scaler.transform(df.assign(**{
        c + "_enc": encoder.transform(df[CAT_COLS])[:, i] for i, c in enumerate(CAT_COLS)
    })[cols])
    df["churn_probability"] = best_model.predict_proba(X_all)[:, 1]
    df.to_csv("data/processed/customer_scored.csv", index=False)
    print(f"Scored all {len(df)} customers -> data/processed/customer_scored.csv")
    return df, best_model, results_df

if __name__ == "__main__":
    train_and_compare()
