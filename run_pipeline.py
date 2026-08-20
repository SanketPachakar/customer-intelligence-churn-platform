"""
Runs the full pipeline end-to-end: data generation -> ETL/features ->
sentiment -> churn model -> segmentation/CLV/recommendations.

Usage: python run_pipeline.py [--n_customers 5000]
"""
import argparse
import subprocess
import sys

STEPS = [
    ("src/data/generate_data.py", "Generating synthetic multi-source data"),
    ("src/features/build_features.py", "Building ETL + feature table"),
    ("src/models/sentiment.py", "Training sentiment model + scoring reviews"),
    ("src/models/churn_model.py", "Training + comparing churn models"),
    ("src/models/segment_clv_recommend.py", "Segmentation, CLV, recommendations"),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_customers", type=int, default=5000)
    args = parser.parse_args()

    for i, (script, desc) in enumerate(STEPS, 1):
        print(f"\n{'='*70}\nSTEP {i}/{len(STEPS)}: {desc}\n{'='*70}")
        cmd = [sys.executable, script]
        if "generate_data" in script:
            cmd += ["--n_customers", str(args.n_customers)]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"FAILED at step {i}: {script}")
            sys.exit(1)

    print(f"\n{'='*70}\nPIPELINE COMPLETE")
    print("Final output: data/processed/customer_intelligence_final.csv")
    print("Next steps:")
    print("  API:       uvicorn src.api.main:app --reload")
    print("  Dashboard: streamlit run dashboard/app.py")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
