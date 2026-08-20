"""
Per-customer churn explanations.

Runs a local perturbation-based attribution (drop each feature to its
population-median value, one at a time, and measure how much the predicted
probability moves) as a dependency-free stand-in for SHAP. This gives the same
kind of output SHAP would (signed, per-feature contribution to THIS
customer's prediction) without needing the `shap` package installed.

Swap in real SHAP once installed (see SHAP_UPGRADE at bottom) -- the
`explain_customer()` return shape is designed to match so nothing downstream
(API/dashboard) needs to change.
"""
import pandas as pd
import numpy as np
import pickle

FRIENDLY_NAMES = {
    "recency_days": "days since last purchase",
    "frequency": "number of purchases",
    "monetary": "total spending",
    "total_tickets": "support tickets raised",
    "tickets_last_30d": "support tickets in last 30 days",
    "negative_ticket_ratio": "share of unresolved/poor support tickets",
    "avg_resolution_time": "average support resolution time",
    "failed_payment_count": "failed payments",
    "days_since_last_activity": "days since last website activity",
    "total_sessions": "website sessions",
    "negative_review_ratio": "share of negative reviews",
    "avg_sentiment_score": "review sentiment confidence",
    "avg_review_rating": "average review rating",
    "subscription_age_days": "subscription age",
    "tenure_days": "customer tenure",
}

def load_artifacts(model_path="data/processed/churn_model.pkl"):
    with open(model_path, "rb") as f:
        return pickle.load(f)

def _prep_row(row, artifacts):
    cat_cols, cols = artifacts["cat_cols"], artifacts["feature_cols"]
    enc = artifacts["encoder"].transform(row[cat_cols].to_frame().T)[0]
    row_full = row.copy()
    for i, c in enumerate(cat_cols):
        row_full[c + "_enc"] = enc[i]
    return row_full[cols].astype(float)

def compute_feature_medians(scored_df, artifacts, sample_size=1000):
    """Compute once and cache/pass in -- avoids recomputing per API call."""
    sample = scored_df.sample(min(sample_size, len(scored_df)), random_state=42)
    prepped_rows = [_prep_row(r, artifacts) for _, r in sample.iterrows()]
    return pd.concat(prepped_rows, axis=1).T.median()

def explain_customer(customer_id, scored_df, artifacts, top_n=5, medians=None):
    row = scored_df[scored_df["customer_id"] == customer_id]
    if row.empty:
        return None
    row = row.iloc[0]
    cols = artifacts["feature_cols"]
    scaler, model = artifacts["scaler"], artifacts["model"]

    x = _prep_row(row, artifacts)
    x_scaled = scaler.transform(pd.DataFrame([x]))
    base_proba = model.predict_proba(x_scaled)[0, 1]

    if medians is None:
        medians = compute_feature_medians(scored_df, artifacts)

    contributions = {}
    for c in cols:
        x_pert = x.copy()
        x_pert[c] = medians[c]
        proba_pert = model.predict_proba(scaler.transform(pd.DataFrame([x_pert])))[0, 1]
        contributions[c] = base_proba - proba_pert  # positive = this feature RAISES churn risk

    top = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    reasons = []
    for feat, contrib in top:
        if abs(contrib) < 0.005:
            continue
        label = FRIENDLY_NAMES.get(feat.replace("_enc", ""), feat)
        direction = "+" if contrib > 0 else "-"
        reasons.append({"feature": label, "impact": round(contrib, 4), "direction": direction})

    return {
        "customer_id": int(customer_id),
        "churn_probability": round(float(base_proba), 4),
        "top_reasons": reasons,
    }

if __name__ == "__main__":
    scored = pd.read_csv("data/processed/customer_scored.csv")
    artifacts = load_artifacts()
    mid_risk = scored[(scored["churn_probability"] > 0.4) & (scored["churn_probability"] < 0.9)]
    sample_id = mid_risk.iloc[0]["customer_id"] if len(mid_risk) else scored.iloc[0]["customer_id"]
    result = explain_customer(int(sample_id), scored, artifacts)
    print(result)

# ============================================================================
# SHAP_UPGRADE: once `pip install shap` succeeds, replace explain_customer's
# internals with:
#
#   import shap
#   explainer = shap.TreeExplainer(model)   # or shap.LinearExplainer for LogReg
#   shap_values = explainer.shap_values(x_scaled)
#   contributions = dict(zip(cols, shap_values[0]))
#
# Keep everything else (top_n sorting, FRIENDLY_NAMES mapping, return shape)
# identical so the API and dashboard don't need any changes.
# ============================================================================
