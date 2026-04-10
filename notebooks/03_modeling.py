"""
03 — Modeling
==============
Runs the full model training pipeline.

Usage:
    python notebooks/03_modeling.py
"""

import sys
sys.path.insert(0, ".")

from src.train import run_training_pipeline


def run_modeling():
    """Execute model training pipeline."""
    print("=" * 60)
    print("MODEL TRAINING PIPELINE")
    print("=" * 60)
    print("Models: Logistic Regression → LightGBM → Optuna-tuned LightGBM")
    print("Tracking: MLflow (start UI with `mlflow ui --port 5000`)")
    print("=" * 60)

    results = run_training_pipeline(n_optuna_trials=50)
    return results


if __name__ == "__main__":
    run_modeling()
