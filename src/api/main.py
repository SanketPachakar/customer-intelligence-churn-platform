"""
FastAPI service for the Customer Intelligence Platform.

Run:  uvicorn src.api.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
from fastapi import FastAPI, HTTPException
import pandas as pd
import pickle
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.explainability.explain import load_artifacts, explain_customer, compute_feature_medians

app = FastAPI(title="Customer Intelligence & Churn Prediction API", version="1.0")

DATA_PATH = "data/processed/customer_intelligence_final.csv"
MODEL_PATH = "data/processed/churn_model.pkl"

_state = {}

@app.on_event("startup")
def load_state():
    _state["df"] = pd.read_csv(DATA_PATH)
    _state["artifacts"] = load_artifacts(MODEL_PATH)
    _state["medians"] = compute_feature_medians(_state["df"], _state["artifacts"])

@app.get("/")
def root():
    return {"status": "ok", "service": "customer-intelligence-api"}

@app.get("/segments")
def segments():
    df = _state["df"]
    return df["segment"].value_counts().to_dict()

@app.get("/revenue-at-risk")
def revenue_at_risk():
    df = _state["df"]
    return {
        "total_customers": len(df),
        "high_risk_customers": int((df["churn_probability"] >= 0.5).sum()),
        "total_revenue_at_risk": round(df["revenue_at_risk"].sum(), 2),
        "average_churn_risk": round(df["churn_probability"].mean(), 4),
    }

@app.get("/customer/{customer_id}")
def get_customer(customer_id: int):
    df = _state["df"]
    row = df[df["customer_id"] == customer_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Customer not found")
    r = row.iloc[0]
    return {
        "customer_id": int(r["customer_id"]),
        "clv": float(r["clv"]),
        "churn_probability": float(r["churn_probability"]),
        "segment": r["segment"],
        "avg_review_rating": float(r["avg_review_rating"]),
        "revenue_at_risk": float(r["revenue_at_risk"]),
    }

@app.get("/customer/{customer_id}/explanation")
def get_explanation(customer_id: int):
    df = _state["df"]
    if customer_id not in df["customer_id"].values:
        raise HTTPException(status_code=404, detail="Customer not found")
    result = explain_customer(customer_id, df, _state["artifacts"], medians=_state["medians"])
    return result

@app.get("/customer/{customer_id}/recommendation")
def get_recommendation(customer_id: int):
    df = _state["df"]
    row = df[df["customer_id"] == customer_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Customer not found")
    return {"customer_id": customer_id, "recommended_action": row.iloc[0]["recommended_action"]}

@app.post("/predict-churn")
def predict_churn(customer_id: int):
    return get_customer(customer_id)
