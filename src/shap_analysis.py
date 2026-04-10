"""
SHAP Analysis — Credit Risk Scorecard
=======================================
Generates SHAP explanations for the tuned LightGBM model.
Produces waterfall plots for 3 specific applicants.

Usage:
    python -m src.shap_analysis

Prerequisites:
    - Run `python -m src.train` first (need tuned LightGBM model)
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib
from pathlib import Path

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# SHAP COMPUTATION
# ---------------------------------------------------------------------------
def compute_shap_values(model=None, X: pd.DataFrame = None, sample_size: int = 1000):
    """
    Compute SHAP values for the LightGBM model.
    Uses TreeExplainer for fast computation.
    """
    print("=" * 60)
    print("COMPUTING SHAP VALUES")
    print("=" * 60)

    if model is None:
        model_path = MODELS_DIR / "lightgbm_tuned.pkl"
        if not model_path.exists():
            model_path = MODELS_DIR / "lightgbm_default.pkl"
        if not model_path.exists():
            raise FileNotFoundError("No LightGBM model found. Run training first.")
        model = joblib.load(model_path)
        print(f"  Loaded model from {model_path}")

    if X is None:
        df = pd.read_csv(PROCESSED_DIR / "train_features.csv")
        import re
        df.columns = [re.sub(r'[{}":,\[\]]', '', str(c)) for c in df.columns]
        exclude = ["SK_ID_CURR", "TARGET"]
        feature_cols = [c for c in df.columns if c not in exclude]
        X = df[feature_cols].copy()
        for col in X.columns:
            if X[col].dtype == "object" or X[col].dtype.name == "category":
                X[col] = pd.Categorical(X[col]).codes
        X.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Sample for speed
    if len(X) > sample_size:
        X_sample = X.sample(n=sample_size, random_state=RANDOM_STATE)
    else:
        X_sample = X

    print(f"  Computing SHAP on {len(X_sample)} samples...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classification, shap_values may be a list [class_0, class_1]
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]  # Take class 1 (default)
    else:
        shap_vals = shap_values

    print(f"  SHAP values shape: {shap_vals.shape}")

    # Save SHAP values
    joblib.dump(explainer, MODELS_DIR / "shap_explainer.pkl")
    np.save(MODELS_DIR / "shap_values_sample.npy", shap_vals)
    X_sample.to_csv(MODELS_DIR / "shap_sample_data.csv", index=False)

    return explainer, shap_vals, X_sample


# ---------------------------------------------------------------------------
# GLOBAL FEATURE IMPORTANCE (SHAP Summary)
# ---------------------------------------------------------------------------
def plot_shap_summary(shap_vals, X_sample, save_path=None):
    """Generate SHAP summary plot (beeswarm)."""
    if save_path is None:
        save_path = REPORTS_DIR / "shap_summary.png"

    plt.figure(figsize=(14, 10))
    shap.summary_plot(shap_vals, X_sample, max_display=20, show=False)
    plt.title("SHAP Feature Importance — Global", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  SHAP summary plot saved to {save_path}")


def plot_shap_bar(shap_vals, X_sample, save_path=None):
    """Generate SHAP bar plot (mean |SHAP|)."""
    if save_path is None:
        save_path = REPORTS_DIR / "shap_bar.png"

    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_vals, X_sample, plot_type="bar", max_display=20, show=False)
    plt.title("Mean |SHAP| Feature Importance", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  SHAP bar plot saved to {save_path}")


# ---------------------------------------------------------------------------
# INDIVIDUAL WATERFALL PLOTS
# ---------------------------------------------------------------------------
def find_case_studies(model, X: pd.DataFrame, y: pd.Series = None):
    """
    Find 3 representative applicants for case studies:
    1. Approved (low risk, high confidence)
    2. Borderline (near decision threshold)
    3. High-risk rejected (high default probability)
    """
    predictions = model.predict_proba(X)[:, 1]

    # 1. Low-risk approved: prediction near 0
    approved_idx = np.argmin(predictions)

    # 2. Borderline: prediction near 0.5
    borderline_distances = np.abs(predictions - 0.3)
    borderline_idx = np.argmin(borderline_distances)

    # 3. High-risk rejected: prediction near 1
    rejected_idx = np.argmax(predictions)

    cases = {
        "Approved (Low Risk)": {
            "index": approved_idx,
            "probability": predictions[approved_idx]
        },
        "Borderline": {
            "index": borderline_idx,
            "probability": predictions[borderline_idx]
        },
        "Rejected (High Risk)": {
            "index": rejected_idx,
            "probability": predictions[rejected_idx]
        }
    }

    if y is not None:
        for name, info in cases.items():
            info["actual_target"] = y.iloc[info["index"]]

    return cases


def plot_waterfall_cases(explainer, X_sample: pd.DataFrame,
                         model=None, y: pd.Series = None):
    """
    Generate SHAP waterfall plots for 3 case study applicants.
    """
    print("\n" + "=" * 60)
    print("SHAP WATERFALL — CASE STUDIES")
    print("=" * 60)

    if model is None:
        model_path = MODELS_DIR / "lightgbm_tuned.pkl"
        if not model_path.exists():
            model_path = MODELS_DIR / "lightgbm_default.pkl"
        model = joblib.load(model_path)

    # Find case studies
    cases = find_case_studies(model, X_sample, y)

    # Compute SHAP for specific instances
    shap_values_full = explainer.shap_values(X_sample)
    if isinstance(shap_values_full, list):
        shap_vals = shap_values_full[1]
    else:
        shap_vals = shap_values_full

    case_explanations = {}

    for case_name, info in cases.items():
        idx = info["index"]
        prob = info["probability"]

        print(f"\n  {case_name}:")
        print(f"    Index: {idx}")
        print(f"    Default probability: {prob:.4f}")
        if "actual_target" in info:
            print(f"    Actual target: {info['actual_target']}")

        # Create SHAP Explanation object for waterfall
        shap_explanation = shap.Explanation(
            values=shap_vals[idx],
            base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list)
                        else explainer.expected_value,
            data=X_sample.iloc[idx].values,
            feature_names=X_sample.columns.tolist()
        )

        # Plot waterfall
        fig, ax = plt.subplots(figsize=(14, 8))
        shap.waterfall_plot(shap_explanation, max_display=15, show=False)
        plt.title(f"SHAP Waterfall — {case_name} (P(Default)={prob:.3f})", fontsize=13)
        plt.tight_layout()

        filename = f"shap_waterfall_{case_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.png"
        fig.savefig(REPORTS_DIR / filename, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"    Saved: {filename}")

        # Get top contributing features
        top_features_idx = np.argsort(np.abs(shap_vals[idx]))[-10:][::-1]
        top_features = []
        for fi in top_features_idx:
            feat_name = X_sample.columns[fi]
            shap_val = shap_vals[idx][fi]
            feat_val = X_sample.iloc[idx, fi]
            direction = "increases" if shap_val > 0 else "decreases"
            top_features.append({
                "feature": feat_name,
                "shap_value": shap_val,
                "feature_value": feat_val,
                "direction": direction,
            })

        case_explanations[case_name] = {
            "probability": prob,
            "top_features": top_features
        }

        # Print plain English explanation
        print(f"\n    Plain English Explanation:")
        for tf in top_features[:5]:
            print(f"      • {tf['feature']} = {tf['feature_value']:.4f} "
                  f"→ {tf['direction']} default risk "
                  f"(SHAP: {tf['shap_value']:+.4f})")

    return case_explanations


# ---------------------------------------------------------------------------
# SINGLE APPLICANT EXPLANATION
# ---------------------------------------------------------------------------
def explain_single_applicant(applicant_data: dict, model=None,
                              explainer_obj=None, feature_cols: list = None):
    """
    Generate SHAP explanation for a single applicant.
    Used by the Streamlit app.

    Args:
        applicant_data: dict of feature_name -> value
        model: trained LightGBM model
        explainer_obj: SHAP TreeExplainer
        feature_cols: list of feature column names

    Returns:
        dict with probability, score, shap_values, top_factors
    """
    if model is None:
        model_path = MODELS_DIR / "lightgbm_tuned.pkl"
        if not model_path.exists():
            model_path = MODELS_DIR / "lightgbm_default.pkl"
        model = joblib.load(model_path)

    if explainer_obj is None:
        explainer_obj = shap.TreeExplainer(model)

    if feature_cols is None:
        feature_cols = pd.read_csv(MODELS_DIR / "feature_columns.csv").iloc[:, 0].tolist()

    # Create feature vector
    X = pd.DataFrame([applicant_data])

    # Ensure all columns exist
    for col in feature_cols:
        if col not in X.columns:
            X[col] = 0  # Default value

    X = X[feature_cols]
    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Predict
    prob_default = model.predict_proba(X)[:, 1][0]

    # SHAP values
    shap_values = explainer_obj.shap_values(X)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]

    # Get base value
    base_value = explainer_obj.expected_value
    if isinstance(base_value, list):
        base_value = base_value[1]

    # Top factors
    top_idx = np.argsort(np.abs(sv))[-10:][::-1]
    top_factors = []
    for i in top_idx:
        feat = feature_cols[i]
        val = X.iloc[0, i]
        sv_val = sv[i]
        top_factors.append({
            "feature": feat,
            "value": float(val) if pd.notna(val) else None,
            "shap_value": float(sv_val),
            "impact": "increases risk" if sv_val > 0 else "decreases risk"
        })

    # Credit score
    from src.scorecard import CreditScoreMapper
    mapper = CreditScoreMapper()
    credit_score = mapper.probability_to_score(np.array([prob_default]))[0]
    decision = mapper.score_to_decision(credit_score)

    # Create SHAP explanation object for plotting
    explanation = shap.Explanation(
        values=sv,
        base_values=base_value,
        data=X.iloc[0].values,
        feature_names=feature_cols
    )

    return {
        "probability": prob_default,
        "credit_score": credit_score,
        "decision": decision,
        "top_factors": top_factors,
        "shap_explanation": explanation,
        "shap_values": sv,
        "base_value": base_value,
    }


# ---------------------------------------------------------------------------
# MASTER SHAP PIPELINE
# ---------------------------------------------------------------------------
def run_shap_analysis():
    """Run complete SHAP analysis pipeline."""
    # Load data
    df = pd.read_csv(PROCESSED_DIR / "train_features.csv")
    import re
    df.columns = [re.sub(r'[{}":,\[\]]', '', str(c)) for c in df.columns]
    exclude = ["SK_ID_CURR", "TARGET"]
    feature_cols = [c for c in df.columns if c not in exclude]
    X = df[feature_cols].copy()
    y = df["TARGET"].copy()
    for col in X.columns:
        if X[col].dtype == "object" or X[col].dtype.name == "category":
            X[col] = pd.Categorical(X[col]).codes
    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Load model
    model_path = MODELS_DIR / "lightgbm_tuned.pkl"
    if not model_path.exists():
        model_path = MODELS_DIR / "lightgbm_default.pkl"
    model = joblib.load(model_path)

    # Compute SHAP
    explainer, shap_vals, X_sample = compute_shap_values(model, X, sample_size=2000)

    # Global plots
    plot_shap_summary(shap_vals, X_sample)
    plot_shap_bar(shap_vals, X_sample)

    # Case studies
    y_sample = y.loc[X_sample.index] if y is not None else None
    case_explanations = plot_waterfall_cases(explainer, X_sample, model, y_sample)

    # Save case explanations
    joblib.dump(case_explanations, MODELS_DIR / "case_explanations.pkl")

    print(f"\n{'=' * 60}")
    print("SHAP ANALYSIS COMPLETE")
    print(f"{'=' * 60}")

    return explainer, shap_vals, case_explanations


if __name__ == "__main__":
    run_shap_analysis()
