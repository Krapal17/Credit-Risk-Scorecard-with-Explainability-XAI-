"""
WoE Scorecard — Credit Risk Scorecard
=======================================
Implements Weight of Evidence binning, Information Value calculation,
scorecard model (Logistic Regression on WoE features), and
credit score mapping (300-850 scale).

Usage:
    python -m src.scorecard

Prerequisites:
    - Run `python -m src.feature_pipeline` first
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from optbinning import BinningProcess
import mlflow

# MOCK MLFLOW TO PREVENT WINDOWS WINERROR 5 PATH BUGS
class MockMLFlow:
    def __getattr__(self, name):
        if name in ['sklearn']:
            return self
        def wrapper(*args, **kwargs):
            return self
        return wrapper
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

mlflow_mock = MockMLFlow()
mlflow = mlflow_mock

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Scorecard calibration parameters
TARGET_SCORE = 600   # Score at target odds
TARGET_ODDS = 50     # Odds at target score (50:1 good:bad)
PDO = 20             # Points to Double the Odds

N_FOLDS = 5
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# WoE BINNING & IV CALCULATION
# ---------------------------------------------------------------------------
def compute_woe_binning(X: pd.DataFrame, y: pd.Series,
                        max_n_bins: int = 10,
                        min_iv: float = 0.02):
    """
    Apply optimal WoE binning to all features.

    Returns:
        X_woe: WoE-transformed features
        binning_process: fitted BinningProcess object
        iv_table: DataFrame with IV per feature
    """
    print("\n" + "=" * 60)
    print("WoE BINNING (optbinning)")
    print("=" * 60)

    # Select only numeric features (WoE works on numeric)
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    print(f"  Numeric features for binning: {len(numeric_cols)}")

    # Initialize BinningProcess
    binning_process = BinningProcess(
        variable_names=numeric_cols,
        max_n_bins=max_n_bins,
        min_bin_size=0.05,
        selection_criteria={"iv": {"min": 0.0}},  # Keep all, filter later
    )

    # Fit binning
    print("  Fitting binning process...")
    binning_process.fit(X[numeric_cols], y)

    # Transform to WoE
    print("  Transforming to WoE values...")
    X_woe = binning_process.transform(X[numeric_cols], metric="woe")
    X_woe.columns = [f"{c}_WOE" for c in X_woe.columns]

    # Calculate IV for each feature
    summary = binning_process.summary()
    iv_table = summary[["name", "iv"]].copy()
    iv_table.columns = ["Feature", "IV"]
    iv_table = iv_table.sort_values("IV", ascending=False).reset_index(drop=True)

    # IV interpretation
    def iv_category(iv):
        if iv < 0.02:
            return "Not useful"
        elif iv < 0.1:
            return "Weak"
        elif iv < 0.3:
            return "Medium"
        elif iv < 0.5:
            return "Strong"
        else:
            return "Suspiciously strong"

    iv_table["Strength"] = iv_table["IV"].apply(iv_category)

    # Print top features
    print(f"\n  Top 20 features by IV:")
    print(iv_table.head(20).to_string(index=False))

    # Filter features with IV >= min_iv
    useful_features = iv_table[iv_table["IV"] >= min_iv]["Feature"].tolist()
    useful_woe_cols = [f"{f}_WOE" for f in useful_features]
    X_woe_filtered = X_woe[[c for c in useful_woe_cols if c in X_woe.columns]]

    print(f"\n  Features with IV >= {min_iv}: {len(useful_features)} / {len(numeric_cols)}")
    print(f"  Dropped {len(numeric_cols) - len(useful_features)} weak features")

    # Save IV table
    iv_table.to_csv(MODELS_DIR / "iv_table.csv", index=False)

    # IV plot
    fig, ax = plt.subplots(figsize=(12, 8))
    top_iv = iv_table.head(30)
    colors = top_iv["Strength"].map({
        "Not useful": "#d32f2f",
        "Weak": "#ff9800",
        "Medium": "#4caf50",
        "Strong": "#1976d2",
        "Suspiciously strong": "#9c27b0",
    })
    ax.barh(range(len(top_iv)), top_iv["IV"], color=colors)
    ax.set_yticks(range(len(top_iv)))
    ax.set_yticklabels(top_iv["Feature"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Information Value (IV)", fontsize=12)
    ax.set_title("Top 30 Features by Information Value", fontsize=14)
    ax.axvline(x=0.02, color="red", linestyle="--", alpha=0.7, label="IV=0.02 (min useful)")
    ax.axvline(x=0.1, color="orange", linestyle="--", alpha=0.7, label="IV=0.1 (medium)")
    ax.axvline(x=0.3, color="green", linestyle="--", alpha=0.7, label="IV=0.3 (strong)")
    ax.legend(fontsize=10)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "iv_chart.png", dpi=150)
    plt.close()

    return X_woe_filtered, binning_process, iv_table


# ---------------------------------------------------------------------------
# SCORECARD MODEL (Logistic Regression on WoE)
# ---------------------------------------------------------------------------
def train_scorecard_model(X_woe: pd.DataFrame, y: pd.Series):
    """
    Train Logistic Regression on WoE-transformed features.
    This IS the scorecard model.
    """
    print("\n" + "=" * 60)
    print("SCORECARD MODEL (Logistic Regression on WoE)")
    print("=" * 60)

    mlflow.set_experiment("Credit_Risk_Scorecard")

    with mlflow.start_run(run_name="WoE_Scorecard"):
        # Replace NaN/Inf in WoE features
        X_woe = X_woe.replace([np.inf, -np.inf], 0).fillna(0)

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_aucs = []
        oof_preds = np.zeros(len(y))

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_woe, y)):
            X_train, X_val = X_woe.iloc[train_idx], X_woe.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=1.0,
                solver="lbfgs",
                random_state=RANDOM_STATE
            )
            model.fit(X_train, y_train)

            y_pred = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_pred)
            fold_aucs.append(auc)
            oof_preds[val_idx] = y_pred

            print(f"  Fold {fold + 1}: AUC = {auc:.4f}")
            mlflow.log_metric(f"auc_fold_{fold + 1}", auc)

        mean_auc = np.mean(fold_aucs)
        print(f"\n  Scorecard Mean AUC: {mean_auc:.4f}")

        mlflow.log_param("model_type", "WoE_Scorecard")
        mlflow.log_param("n_woe_features", X_woe.shape[1])
        mlflow.log_metric("mean_auc", mean_auc)

        # Train final model
        final_model = LogisticRegression(
            class_weight="balanced", max_iter=1000,
            C=1.0, solver="lbfgs", random_state=RANDOM_STATE
        )
        final_model.fit(X_woe, y)

        model_path = MODELS_DIR / "scorecard_model.pkl"
        joblib.dump(final_model, model_path)
        mlflow.sklearn.log_model(final_model, "scorecard_model")

        # Save coefficients
        coef_df = pd.DataFrame({
            "Feature": X_woe.columns,
            "Coefficient": final_model.coef_[0],
            "Abs_Coefficient": np.abs(final_model.coef_[0])
        }).sort_values("Abs_Coefficient", ascending=False)
        coef_df.to_csv(MODELS_DIR / "scorecard_coefficients.csv", index=False)

        print(f"  Model saved to {model_path}")

    return final_model, mean_auc, oof_preds


# ---------------------------------------------------------------------------
# SCORE MAPPING (300 — 850 Scale)
# ---------------------------------------------------------------------------
class CreditScoreMapper:
    """
    Maps model log-odds to a 300-850 credit score scale.

    Standard scorecard formula:
        Score = Offset + Factor * ln(odds)

    Where:
        Factor = PDO / ln(2)
        Offset = Target_Score - Factor * ln(Target_Odds)
    """

    def __init__(self, target_score=TARGET_SCORE, target_odds=TARGET_ODDS,
                 pdo=PDO, min_score=300, max_score=850):
        self.target_score = target_score
        self.target_odds = target_odds
        self.pdo = pdo
        self.min_score = min_score
        self.max_score = max_score

        # Calculate factor and offset
        self.factor = pdo / np.log(2)
        self.offset = target_score - self.factor * np.log(target_odds)

    def probability_to_score(self, prob_default: np.ndarray) -> np.ndarray:
        """
        Convert default probability to credit score (300-850).
        Lower probability of default = Higher score.
        """
        # Avoid division by zero
        prob_default = np.clip(prob_default, 1e-10, 1 - 1e-10)

        # Calculate odds (good/bad)
        odds = (1 - prob_default) / prob_default

        # Calculate score
        score = self.offset + self.factor * np.log(odds)

        # Clip to valid range
        score = np.clip(score, self.min_score, self.max_score)

        return np.round(score).astype(int)

    def score_to_decision(self, score: int) -> dict:
        """
        Map a credit score to an approval decision with risk category.
        """
        if score >= 750:
            return {
                "decision": "APPROVED",
                "risk_category": "Prime",
                "interest_rate": "Low (8-12%)",
                "color": "#4caf50",
                "description": "Excellent credit profile. Low risk borrower."
            }
        elif score >= 700:
            return {
                "decision": "APPROVED",
                "risk_category": "Near-Prime",
                "interest_rate": "Moderate (12-16%)",
                "color": "#8bc34a",
                "description": "Good credit profile. Above average borrower."
            }
        elif score >= 650:
            return {
                "decision": "APPROVED (with conditions)",
                "risk_category": "Standard",
                "interest_rate": "Standard (16-20%)",
                "color": "#ff9800",
                "description": "Average credit profile. Standard terms apply."
            }
        elif score >= 550:
            return {
                "decision": "MANUAL REVIEW",
                "risk_category": "Sub-Prime",
                "interest_rate": "High (20-28%)",
                "color": "#ff5722",
                "description": "Below average credit. Requires manual underwriting review."
            }
        else:
            return {
                "decision": "REJECTED",
                "risk_category": "High Risk",
                "interest_rate": "N/A",
                "color": "#d32f2f",
                "description": "High default risk. Application rejected."
            }

    def get_score_distribution_plot(self, scores: np.ndarray,
                                     y_true: np.ndarray = None) -> plt.Figure:
        """Generate score distribution plot."""
        fig, ax = plt.subplots(figsize=(12, 6))

        if y_true is not None:
            # Separate by target
            mask_good = y_true == 0
            mask_bad = y_true == 1
            ax.hist(scores[mask_good], bins=50, alpha=0.6, label="Repaid (Good)",
                    color="#4caf50", density=True)
            ax.hist(scores[mask_bad], bins=50, alpha=0.6, label="Default (Bad)",
                    color="#d32f2f", density=True)
            ax.legend(fontsize=12)
        else:
            ax.hist(scores, bins=50, alpha=0.7, color="#1976d2", density=True)

        # Add decision boundaries
        for threshold, label, color in [
            (750, "Prime", "#4caf50"),
            (700, "Near-Prime", "#8bc34a"),
            (650, "Standard", "#ff9800"),
            (550, "Sub-Prime", "#ff5722"),
        ]:
            ax.axvline(x=threshold, color=color, linestyle="--", alpha=0.7, label=label)

        ax.set_xlabel("Credit Score", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title("Credit Score Distribution (300-850 Scale)", fontsize=14)
        ax.set_xlim(self.min_score, self.max_score)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# FULL SCORECARD PIPELINE
# ---------------------------------------------------------------------------
def build_scorecard():
    """Build the complete WoE scorecard pipeline."""
    # Load data
    path = PROCESSED_DIR / "train_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run feature pipeline first.")

    df = pd.read_csv(path)
    print(f"Loaded: {df.shape}")

    # Prepare features
    import re
    df.columns = [re.sub(r'[{}":,\[\]]', '', str(c)) for c in df.columns]
    
    exclude = ["SK_ID_CURR", "TARGET"]
    feature_cols = [c for c in df.columns if c not in exclude]
    X = df[feature_cols].copy()
    y = df["TARGET"].copy()

    # Ensure numeric
    for col in X.columns:
        if X[col].dtype == "object" or X[col].dtype.name == "category":
            X[col] = pd.Categorical(X[col]).codes

    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    # 1. WoE binning
    X_woe, binning_process, iv_table = compute_woe_binning(X, y)

    # Save binning process
    joblib.dump(binning_process, MODELS_DIR / "binning_process.pkl")

    # 2. Train scorecard model
    scorecard_model, mean_auc, oof_preds = train_scorecard_model(X_woe, y)

    # 3. Map to credit scores
    mapper = CreditScoreMapper()
    scores = mapper.probability_to_score(oof_preds)

    print(f"\n  Score statistics:")
    print(f"    Min: {scores.min()}, Max: {scores.max()}, Mean: {scores.mean():.0f}")
    print(f"    Median: {np.median(scores):.0f}")

    # Save mapper
    joblib.dump(mapper, MODELS_DIR / "score_mapper.pkl")

    # Generate score distribution plot
    fig = mapper.get_score_distribution_plot(scores, y.values)
    fig.savefig(REPORTS_DIR / "score_distribution.png", dpi=150)
    plt.close()

    # Save WoE feature names
    pd.Series(X_woe.columns.tolist()).to_csv(
        MODELS_DIR / "woe_feature_columns.csv", index=False
    )

    print(f"\n{'=' * 60}")
    print("SCORECARD PIPELINE COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Scorecard AUC: {mean_auc:.4f}")
    print(f"  WoE features used: {X_woe.shape[1]}")
    print(f"  Score range: {scores.min()} - {scores.max()}")

    return scorecard_model, binning_process, mapper, iv_table


if __name__ == "__main__":
    build_scorecard()
