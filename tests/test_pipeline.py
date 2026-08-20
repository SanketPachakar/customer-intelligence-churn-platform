"""
Basic tests validating the pipeline's output integrity.
Run: pytest tests/ -v
(Requires the pipeline to have been run at least once so data/processed/ exists.)
"""
import pandas as pd
import os
import pytest

PROCESSED_DIR = "data/processed"

@pytest.fixture(scope="module")
def final_df():
    path = f"{PROCESSED_DIR}/customer_intelligence_final.csv"
    if not os.path.exists(path):
        pytest.skip("Run `python run_pipeline.py` first to generate output.")
    return pd.read_csv(path)

def test_no_duplicate_customers(final_df):
    assert final_df["customer_id"].is_unique

def test_churn_probability_range(final_df):
    assert final_df["churn_probability"].between(0, 1).all()

def test_clv_non_negative(final_df):
    assert (final_df["clv"] >= 0).all()

def test_revenue_at_risk_consistent(final_df):
    expected = (final_df["clv"] * final_df["churn_probability"]).round(2)
    assert (final_df["revenue_at_risk"].round(2) - expected).abs().max() < 1.0

def test_segments_assigned(final_df):
    assert final_df["segment"].notna().all()
    assert final_df["segment"].nunique() <= 4

def test_no_missing_required_columns(final_df):
    required = ["customer_id", "churn_probability", "clv", "revenue_at_risk",
                "segment", "recommended_action"]
    for col in required:
        assert col in final_df.columns
