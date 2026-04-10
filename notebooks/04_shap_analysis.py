"""
04 — SHAP Analysis
====================
Runs SHAP explanation pipeline and generates case study plots.

Usage:
    python notebooks/04_shap_analysis.py
"""

import sys
sys.path.insert(0, ".")

from src.shap_analysis import run_shap_analysis
from src.scorecard import build_scorecard


def run_analysis():
    """Execute SHAP analysis and scorecard pipeline."""
    print("=" * 60)
    print("SHAP ANALYSIS & SCORECARD PIPELINE")
    print("=" * 60)

    # 1. Build WoE scorecard
    print("\n>>> Building WoE Scorecard...")
    scorecard_model, binning_process, mapper, iv_table = build_scorecard()

    # 2. Run SHAP analysis
    print("\n>>> Running SHAP Analysis...")
    explainer, shap_vals, case_explanations = run_shap_analysis()

    print("\n" + "=" * 60)
    print("ALL ANALYSIS COMPLETE")
    print("=" * 60)
    print("Output files in reports/:")
    print("  - shap_summary.png")
    print("  - shap_bar.png")
    print("  - shap_waterfall_*.png (3 case studies)")
    print("  - iv_chart.png")
    print("  - score_distribution.png")


if __name__ == "__main__":
    run_analysis()
