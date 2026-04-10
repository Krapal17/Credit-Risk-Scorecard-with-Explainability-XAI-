"""
02 — Feature Engineering Orchestration
========================================
Runs the feature pipeline and documents all engineered features.

Usage:
    python notebooks/02_feature_engineering.py
"""

import sys
sys.path.insert(0, ".")

from src.feature_pipeline import build_feature_matrix
import pandas as pd
from pathlib import Path


def run_feature_engineering():
    """Execute feature engineering and generate documentation."""
    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    # Build feature matrix
    df = build_feature_matrix()

    # Print summary
    print(f"\nFeature Matrix Summary:")
    print(f"  Rows: {df.shape[0]:,}")
    print(f"  Columns: {df.shape[1]}")
    print(f"  Memory: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

    # Feature categories
    doc = pd.read_csv("data/processed/feature_documentation.csv")
    print(f"\n  Feature types:")
    print(doc["dtype"].value_counts().to_string())

    print(f"\n  Missing value summary:")
    print(f"    Features with no missing: {(doc['missing_pct'] == 0).sum()}")
    print(f"    Features with <10% missing: {(doc['missing_pct'] < 10).sum()}")
    print(f"    Features with 10-50% missing: {((doc['missing_pct'] >= 10) & (doc['missing_pct'] < 50)).sum()}")
    print(f"    Features with >50% missing: {(doc['missing_pct'] >= 50).sum()}")

    # Engineered feature categories
    prefixes = {
        "BUREAU_": "Bureau aggregation features",
        "PREV_": "Previous application features",
        "POS_": "POS Cash balance features",
        "CC_": "Credit card balance features",
        "INS_": "Installments payment features",
        "CREDIT_TO_": "Ratio features",
        "ANNUITY_TO_": "Ratio features",
        "EXT_SOURCE_": "External source features",
        "_MISSING": "Missing value flags",
    }

    print(f"\n  Engineered feature categories:")
    for prefix, desc in prefixes.items():
        count = sum(1 for c in df.columns if prefix in c)
        if count > 0:
            print(f"    {desc} ({prefix}*): {count}")

    return df


if __name__ == "__main__":
    run_feature_engineering()
