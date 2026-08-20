"""
1. Segments customers with K-Means on RFM + engagement features.
2. Calculates CLV (simple: avg_order_value * frequency * expected_lifetime_years).
3. Revenue at risk = CLV * churn_probability.
4. Rule-based recommendation engine using value tier x churn risk x sentiment.
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SEG_FEATURES = ["recency_days", "frequency", "monetary", "total_sessions",
                 "negative_review_ratio", "avg_satisfaction"]

def segment_customers(df, n_clusters=4):
    X = df[SEG_FEATURES].fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(Xs)

    # Label clusters by value (monetary) and risk (churn_probability) medians
    summary = df.groupby("cluster")[["monetary", "churn_probability"]].median()
    value_thresh = summary["monetary"].median()
    risk_thresh = summary["churn_probability"].median()

    def label(row):
        cluster_stats = summary.loc[row["cluster"]]
        value = "High Value" if cluster_stats["monetary"] >= value_thresh else "Low Value"
        risk = "At Risk" if cluster_stats["churn_probability"] >= risk_thresh else "Loyal/Active"
        return f"{value} / {risk}"

    df["segment"] = df.apply(label, axis=1)
    return df, km, scaler

def calculate_clv(df, expected_lifetime_years=2.0):
    # Simple CLV: avg annual spend * expected remaining lifetime
    annual_spend = df["avg_order_value"] * df["frequency"].clip(lower=0) * \
                   (365 / (df["tenure_days"].clip(lower=30)))
    df["clv"] = (annual_spend * expected_lifetime_years).round(2)
    df["revenue_at_risk"] = (df["clv"] * df["churn_probability"]).round(2)
    return df

def recommend_action(row):
    high_value = row["segment"].startswith("High Value")
    high_risk = row["churn_probability"] >= 0.5
    negative_sentiment = row["negative_review_ratio"] >= 0.4

    if high_value and high_risk and negative_sentiment:
        return "Escalate to senior support agent + 20% retention offer"
    if high_value and high_risk:
        return "Offer 20% retention discount + priority support"
    if high_value and not high_risk:
        return "Enroll in loyalty/rewards program"
    if not high_value and high_risk:
        return "Send automated re-engagement email campaign"
    return "No action needed - monitor"

def run(features_path="data/processed/customer_scored.csv",
        out_path="data/processed/customer_intelligence_final.csv"):
    df = pd.read_csv(features_path)
    df, km, scaler = segment_customers(df)
    df = calculate_clv(df)
    df["recommended_action"] = df.apply(recommend_action, axis=1)
    df.to_csv(out_path, index=False)

    print("=== Segment distribution ===")
    print(df["segment"].value_counts())
    print(f"\nTotal customers: {len(df):,}")
    print(f"High risk (churn_probability >= 0.5): {(df['churn_probability']>=0.5).sum():,}")
    print(f"Total revenue at risk: {df['revenue_at_risk'].sum():,.0f}")
    print(f"Average churn risk: {df['churn_probability'].mean():.1%}")
    print(f"\nSaved final table -> {out_path}")
    return df

if __name__ == "__main__":
    run()
