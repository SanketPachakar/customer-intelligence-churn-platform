"""
ETL + Feature Engineering.
Reads raw CSVs -> validates -> cleans -> builds RFM, engagement, support,
payment, and sentiment-linked features -> writes data/processed/customer_features.csv

This is the SQL-equivalent logic (JOINs, GROUP BY, window-function-style aggregation)
done in pandas so it runs without a live Postgres instance. The accompanying
src/data/schema.sql + load_postgres.py show the equivalent relational version.
"""
import pandas as pd
import numpy as np
from datetime import datetime

TODAY = pd.Timestamp("2026-08-13")

def load_raw(raw_dir="data/raw"):
    customers = pd.read_csv(f"{raw_dir}/customers.csv", parse_dates=["signup_date"])
    subs = pd.read_csv(f"{raw_dir}/subscriptions.csv", parse_dates=["start_date", "cancel_date"])
    txns = pd.read_csv(f"{raw_dir}/transactions.csv", parse_dates=["transaction_date"])
    tickets = pd.read_csv(f"{raw_dir}/support_tickets.csv", parse_dates=["created_date"])
    reviews = pd.read_csv(f"{raw_dir}/reviews.csv", parse_dates=["review_date"])
    web = pd.read_csv(f"{raw_dir}/web_events.csv", parse_dates=["event_date"])
    return customers, subs, txns, tickets, reviews, web

def validate_and_clean(customers, subs, txns, tickets, reviews, web):
    # Basic validation: drop rows missing required keys, clip impossible values
    customers = customers.dropna(subset=["customer_id"]).drop_duplicates("customer_id")
    txns = txns.dropna(subset=["customer_id", "amount"])
    txns = txns[txns["amount"] > 0]
    tickets = tickets.dropna(subset=["customer_id"])
    reviews = reviews.dropna(subset=["customer_id", "review_text"])
    web = web.dropna(subset=["customer_id"])
    customers["age"] = customers["age"].clip(16, 100)
    return customers, subs, txns, tickets, reviews, web

def rfm_features(txns, customers):
    success = txns[txns["payment_status"] == "success"]
    agg = success.groupby("customer_id").agg(
        recency_days=("transaction_date", lambda x: (TODAY - x.max()).days),
        frequency=("transaction_id", "count"),
        monetary=("amount", "sum"),
        avg_order_value=("amount", "mean"),
    ).reset_index()
    out = customers[["customer_id"]].merge(agg, on="customer_id", how="left")
    out["recency_days"] = out["recency_days"].fillna(999).astype(int)
    out[["frequency", "monetary", "avg_order_value"]] = out[["frequency", "monetary", "avg_order_value"]].fillna(0)
    return out

def engagement_features(web, customers):
    agg = web.groupby("customer_id").agg(
        total_sessions=("event_id", "count"),
        avg_session_duration=("session_duration_sec", "mean"),
        avg_pages_viewed=("pages_viewed", "mean"),
        days_since_last_activity=("event_date", lambda x: (TODAY - x.max()).days),
    ).reset_index()
    out = customers[["customer_id"]].merge(agg, on="customer_id", how="left")
    out["total_sessions"] = out["total_sessions"].fillna(0)
    out["avg_session_duration"] = out["avg_session_duration"].fillna(0)
    out["avg_pages_viewed"] = out["avg_pages_viewed"].fillna(0)
    out["days_since_last_activity"] = out["days_since_last_activity"].fillna(999).astype(int)
    return out

def support_features(tickets, customers):
    tickets_30d = tickets[tickets["created_date"] >= (TODAY - pd.Timedelta(days=30))]
    agg = tickets.groupby("customer_id").agg(
        total_tickets=("ticket_id", "count"),
        avg_resolution_time=("resolution_time_hours", "mean"),
        avg_satisfaction=("satisfaction_rating", "mean"),
    ).reset_index()
    recent = tickets_30d.groupby("customer_id").size().rename("tickets_last_30d").reset_index()
    neg = tickets[tickets["satisfaction_rating"] <= 2].groupby("customer_id").size()
    total = tickets.groupby("customer_id").size()
    neg_ratio = (neg / total).rename("negative_ticket_ratio").reset_index()

    out = customers[["customer_id"]].merge(agg, on="customer_id", how="left") \
        .merge(recent, on="customer_id", how="left") \
        .merge(neg_ratio, on="customer_id", how="left")
    for c in ["total_tickets", "tickets_last_30d", "negative_ticket_ratio"]:
        out[c] = out[c].fillna(0)
    out["avg_resolution_time"] = out["avg_resolution_time"].fillna(0)
    out["avg_satisfaction"] = out["avg_satisfaction"].fillna(5)  # no tickets = assume fine
    return out

def payment_features(txns, subs, customers):
    fail_agg = txns.groupby("customer_id").apply(
        lambda x: (x["payment_status"] == "failed").sum(), include_groups=False
    ).rename("failed_payment_count").reset_index()
    out = customers[["customer_id"]].merge(fail_agg, on="customer_id", how="left")
    out["failed_payment_count"] = out["failed_payment_count"].fillna(0)

    sub = subs.copy()
    sub["subscription_age_days"] = (
        sub["cancel_date"].fillna(TODAY) - sub["start_date"]
    ).dt.days
    out = out.merge(sub[["customer_id", "plan", "monthly_price", "status", "subscription_age_days"]],
                     on="customer_id", how="left")
    return out

def sentiment_placeholder(reviews, customers):
    """Simple rating-based sentiment proxy; replaced by the real NLP model in
    src/models/sentiment.py, then merged back in via merge_sentiment()."""
    agg = reviews.groupby("customer_id")["rating"].mean().rename("avg_review_rating").reset_index()
    out = customers[["customer_id"]].merge(agg, on="customer_id", how="left")
    out["avg_review_rating"] = out["avg_review_rating"].fillna(3.5)
    out["has_reviews"] = out["customer_id"].isin(reviews["customer_id"]).astype(int)
    return out

def label_churn(subs, customers):
    """Target: churn = 1 if subscription status is 'cancelled'."""
    out = customers[["customer_id"]].merge(
        subs[["customer_id", "status"]], on="customer_id", how="left"
    )
    out["churn"] = (out["status"] == "cancelled").astype(int)
    return out[["customer_id", "churn"]]

def build_master_table(raw_dir="data/raw", out_path="data/processed/customer_features.csv"):
    customers, subs, txns, tickets, reviews, web = load_raw(raw_dir)
    customers, subs, txns, tickets, reviews, web = validate_and_clean(
        customers, subs, txns, tickets, reviews, web
    )

    rfm = rfm_features(txns, customers)
    eng = engagement_features(web, customers)
    sup = support_features(tickets, customers)
    pay = payment_features(txns, subs, customers)
    sent = sentiment_placeholder(reviews, customers)
    churn = label_churn(subs, customers)

    df = customers[["customer_id", "age", "city", "state", "signup_date"]]
    for part in [rfm, eng, sup, pay, sent, churn]:
        df = df.merge(part, on="customer_id", how="left")

    df["tenure_days"] = (TODAY - df["signup_date"]).dt.days
    df.to_csv(out_path, index=False)
    print(f"Master feature table: {df.shape[0]} rows x {df.shape[1]} cols -> {out_path}")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    return df

if __name__ == "__main__":
    build_master_table()
