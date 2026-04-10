"""
Master Pipeline Runner
========================
Runs the entire credit risk scorecard pipeline end-to-end.

Usage:
    python run_pipeline.py           # Run everything
    python run_pipeline.py --step 1  # Run specific step
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, ".")


def check_data():
    """Verify raw data exists."""
    raw_dir = Path("data/raw")
    required = ["application_train.csv"]
    optional = ["bureau.csv", "bureau_balance.csv", "previous_application.csv",
                "POS_CASH_balance.csv", "credit_card_balance.csv", "installments_payments.csv"]

    print("=" * 60)
    print("CHECKING DATA FILES")
    print("=" * 60)

    all_found = True
    for f in required:
        path = raw_dir / f
        if path.exists():
            size = path.stat().st_size / (1024 * 1024)
            print(f"  ✅ {f} ({size:.1f} MB)")
        else:
            print(f"  ❌ {f} — REQUIRED! Download from Kaggle.")
            all_found = False

    for f in optional:
        path = raw_dir / f
        if path.exists():
            size = path.stat().st_size / (1024 * 1024)
            print(f"  ✅ {f} ({size:.1f} MB)")
        else:
            print(f"  ⚠️  {f} — optional, will skip")

    return all_found


def step1_eda():
    """Run EDA."""
    print("\n" + "#" * 60)
    print("# STEP 1: EXPLORATORY DATA ANALYSIS")
    print("#" * 60)
    import importlib.util
    spec = importlib.util.spec_from_file_location("eda", "notebooks/01_eda.py")
    eda = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eda)
    eda.run_eda()


def step2_features():
    """Run feature engineering."""
    print("\n" + "#" * 60)
    print("# STEP 2: FEATURE ENGINEERING")
    print("#" * 60)
    from src.feature_pipeline import build_feature_matrix
    build_feature_matrix()


def step3_training():
    """Run model training."""
    print("\n" + "#" * 60)
    print("# STEP 3: MODEL TRAINING")
    print("#" * 60)
    from src.train import run_training_pipeline
    run_training_pipeline(n_optuna_trials=5)


def step4_scorecard():
    """Build WoE scorecard."""
    print("\n" + "#" * 60)
    print("# STEP 4: WoE SCORECARD")
    print("#" * 60)
    from src.scorecard import build_scorecard
    build_scorecard()


def step5_shap():
    """Run SHAP analysis."""
    print("\n" + "#" * 60)
    print("# STEP 5: SHAP ANALYSIS")
    print("#" * 60)
    from src.shap_analysis import run_shap_analysis
    run_shap_analysis()


def step6_report():
    """Generate PDF report."""
    print("\n" + "#" * 60)
    print("# STEP 6: PDF REPORT")
    print("#" * 60)
    from src.report import generate_report
    generate_report()


def main():
    parser = argparse.ArgumentParser(description="Credit Risk Scorecard Pipeline")
    parser.add_argument("--step", type=int, default=0,
                        help="Run specific step (1-6). 0 = all steps.")
    args = parser.parse_args()

    print("🏦 CREDIT RISK SCORECARD PIPELINE")
    print("=" * 60)

    if not check_data():
        print("\n❌ Required data files missing!")
        print("Download from: https://www.kaggle.com/c/home-credit-default-risk/data")
        print("Place CSV files in: data/raw/")
        return

    steps = {
        1: ("EDA", step1_eda),
        2: ("Feature Engineering", step2_features),
        3: ("Model Training", step3_training),
        4: ("WoE Scorecard", step4_scorecard),
        5: ("SHAP Analysis", step5_shap),
        6: ("PDF Report", step6_report),
    }

    if args.step == 0:
        # Run all steps
        for num, (name, func) in steps.items():
            try:
                func()
            except Exception as e:
                print(f"\n❌ Step {num} ({name}) failed: {e}")
                print("Continuing to next step...")
    elif args.step in steps:
        name, func = steps[args.step]
        func()
    else:
        print(f"Invalid step: {args.step}. Valid steps: 1-6")

    print("\n" + "=" * 60)
    print("🎉 PIPELINE COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Start MLflow UI:    mlflow ui --port 5000")
    print("  2. Start Streamlit:    streamlit run app/app.py")
    print("  3. View reports:       reports/")


if __name__ == "__main__":
    main()
