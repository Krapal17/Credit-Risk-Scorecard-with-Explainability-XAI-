"""
01 — Exploratory Data Analysis
================================
Full EDA on application_train.csv:
- Target distribution (imbalance ratio)
- Missing value map
- Feature correlations
- Outlier scan
- Key feature distributions

Usage:
    python notebooks/01_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
RAW_DIR = Path("data/raw")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Styling
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})
PALETTE = ["#2196f3", "#f44336", "#4caf50", "#ff9800", "#9c27b0"]


def run_eda():
    """Run full EDA on application_train.csv."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS — application_train.csv")
    print("=" * 60)

    # Load data
    df = pd.read_csv(RAW_DIR / "application_train.csv")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.shape[1]}")
    print(f"Memory: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB\n")

    # =========================================================================
    # 1. TARGET DISTRIBUTION
    # =========================================================================
    print("-" * 40)
    print("1. TARGET DISTRIBUTION")
    print("-" * 40)

    target_counts = df["TARGET"].value_counts()
    imbalance_ratio = target_counts[0] / target_counts[1]
    print(f"  Repaid (0): {target_counts[0]:,} ({target_counts[0]/len(df)*100:.1f}%)")
    print(f"  Default (1): {target_counts[1]:,} ({target_counts[1]/len(df)*100:.1f}%)")
    print(f"  Imbalance ratio: {imbalance_ratio:.1f}:1")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    axes[0].bar(["Repaid (0)", "Default (1)"],
                [target_counts[0], target_counts[1]],
                color=[PALETTE[0], PALETTE[1]], edgecolor="white", linewidth=2)
    axes[0].set_title("Target Distribution")
    axes[0].set_ylabel("Count")
    for i, v in enumerate([target_counts[0], target_counts[1]]):
        axes[0].text(i, v + 1000, f"{v:,}", ha="center", fontweight="bold")

    # Pie chart
    axes[1].pie([target_counts[0], target_counts[1]],
                labels=["Repaid", "Default"],
                colors=[PALETTE[0], PALETTE[1]],
                autopct="%1.1f%%", startangle=90,
                explode=(0, 0.05), shadow=True)
    axes[1].set_title(f"Imbalance Ratio: {imbalance_ratio:.1f}:1")

    plt.suptitle("Target Variable Distribution", fontsize=16, fontweight="bold")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_target_distribution.png", dpi=150)
    plt.close()

    # =========================================================================
    # 2. MISSING VALUE MAP
    # =========================================================================
    print("\n" + "-" * 40)
    print("2. MISSING VALUE MAP")
    print("-" * 40)

    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing_Count": missing.values,
        "Missing_Pct": missing_pct.values
    }).sort_values("Missing_Pct", ascending=False)

    cols_with_missing = missing_df[missing_df["Missing_Count"] > 0]
    print(f"  Columns with missing values: {len(cols_with_missing)} / {df.shape[1]}")
    print(f"  Columns with >50% missing: {(missing_pct > 50).sum()}")
    print(f"  Columns with >30% missing: {(missing_pct > 30).sum()}")

    # Top missing columns
    top_missing = cols_with_missing.head(30)
    if len(top_missing) > 0:
        fig, ax = plt.subplots(figsize=(12, 10))
        bars = ax.barh(range(len(top_missing)), top_missing["Missing_Pct"],
                       color=plt.cm.RdYlGn_r(top_missing["Missing_Pct"] / 100))
        ax.set_yticks(range(len(top_missing)))
        ax.set_yticklabels(top_missing["Column"], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Missing %")
        ax.set_title("Top 30 Columns by Missing Value Percentage", fontsize=14)
        ax.axvline(x=50, color="red", linestyle="--", alpha=0.7, label="50% threshold")
        ax.legend()
        plt.tight_layout()
        fig.savefig(REPORTS_DIR / "eda_missing_values.png", dpi=150)
        plt.close()

    # =========================================================================
    # 3. FEATURE CORRELATIONS
    # =========================================================================
    print("\n" + "-" * 40)
    print("3. FEATURE CORRELATIONS WITH TARGET")
    print("-" * 40)

    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()["TARGET"].drop("TARGET").sort_values()

    print("  Top 10 positive correlations (increase default risk):")
    for feat, corr in correlations.tail(10).items():
        print(f"    {feat}: {corr:+.4f}")

    print("\n  Top 10 negative correlations (decrease default risk):")
    for feat, corr in correlations.head(10).items():
        print(f"    {feat}: {corr:+.4f}")

    # Correlation bar chart
    top_corr = pd.concat([correlations.head(15), correlations.tail(15)])
    fig, ax = plt.subplots(figsize=(12, 10))
    colors = ["#f44336" if v > 0 else "#2196f3" for v in top_corr]
    ax.barh(range(len(top_corr)), top_corr.values, color=colors)
    ax.set_yticks(range(len(top_corr)))
    ax.set_yticklabels(top_corr.index, fontsize=9)
    ax.set_xlabel("Correlation with TARGET")
    ax.set_title("Top Features Correlated with Default", fontsize=14)
    ax.axvline(x=0, color="black", linewidth=0.5)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_correlations.png", dpi=150)
    plt.close()

    # Heatmap of top features
    top_features = list(correlations.head(10).index) + list(correlations.tail(10).index) + ["TARGET"]
    top_features = [f for f in top_features if f in numeric_df.columns]
    fig, ax = plt.subplots(figsize=(14, 12))
    corr_matrix = numeric_df[top_features].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, ax=ax, square=True,
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap — Key Features", fontsize=14)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close()

    # =========================================================================
    # 4. OUTLIER SCAN
    # =========================================================================
    print("\n" + "-" * 40)
    print("4. OUTLIER SCAN")
    print("-" * 40)

    outlier_features = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
                        "AMT_GOODS_PRICE", "DAYS_EMPLOYED", "DAYS_BIRTH",
                        "CNT_CHILDREN", "CNT_FAM_MEMBERS"]
    outlier_features = [f for f in outlier_features if f in df.columns]

    for feat in outlier_features:
        q1, q3 = df[feat].quantile(0.25), df[feat].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = ((df[feat] < lower) | (df[feat] > upper)).sum()
        print(f"  {feat}: {n_outliers:,} outliers "
              f"({n_outliers/len(df)*100:.1f}%) "
              f"[range: {df[feat].min():.0f} to {df[feat].max():.0f}]")

    # DAYS_EMPLOYED anomaly
    anomaly_count = (df["DAYS_EMPLOYED"] == 365243).sum()
    print(f"\n  DAYS_EMPLOYED anomaly (365243): {anomaly_count:,} records "
          f"({anomaly_count/len(df)*100:.1f}%)")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for i, feat in enumerate(outlier_features[:6]):
        ax = axes[i // 3, i % 3]
        data = df[feat].dropna()
        if feat == "DAYS_EMPLOYED":
            data = data[data != 365243]  # Remove anomaly for plotting
        ax.hist(data, bins=50, color=PALETTE[i % len(PALETTE)], alpha=0.7, edgecolor="white")
        ax.set_title(feat, fontsize=12)
        ax.set_ylabel("Count")
        ax.ticklabel_format(style="scientific", axis="x", scilimits=(0, 0))
    plt.suptitle("Feature Distributions — Outlier Scan", fontsize=16, fontweight="bold")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_outlier_distributions.png", dpi=150)
    plt.close()

    # =========================================================================
    # 5. KEY FEATURE ANALYSIS
    # =========================================================================
    print("\n" + "-" * 40)
    print("5. KEY FEATURE ANALYSIS")
    print("-" * 40)

    # EXT_SOURCE features — the strongest predictors
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, col in enumerate(["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]):
        if col in df.columns:
            for target_val, color, label in [(0, PALETTE[0], "Repaid"), (1, PALETTE[1], "Default")]:
                data = df[df["TARGET"] == target_val][col].dropna()
                axes[i].hist(data, bins=50, alpha=0.6, color=color, label=label, density=True)
            axes[i].set_title(f"{col}", fontsize=13)
            axes[i].set_xlabel("Score")
            axes[i].legend()
            axes[i].grid(alpha=0.3)
    plt.suptitle("External Source Scores — Distribution by Target", fontsize=16, fontweight="bold")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_ext_source.png", dpi=150)
    plt.close()

    # Age distribution
    if "DAYS_BIRTH" in df.columns:
        df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365.25).astype(int)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for target_val, color, label in [(0, PALETTE[0], "Repaid"), (1, PALETTE[1], "Default")]:
            data = df[df["TARGET"] == target_val]["AGE_YEARS"]
            axes[0].hist(data, bins=40, alpha=0.6, color=color, label=label, density=True)
        axes[0].set_title("Age Distribution by Target")
        axes[0].set_xlabel("Age (years)")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Default rate by age group
        df["AGE_GROUP"] = pd.cut(df["AGE_YEARS"], bins=range(20, 75, 5))
        age_default = df.groupby("AGE_GROUP")["TARGET"].mean()
        axes[1].bar(range(len(age_default)), age_default.values, color=PALETTE[3])
        axes[1].set_xticks(range(len(age_default)))
        axes[1].set_xticklabels([str(x) for x in age_default.index], rotation=45)
        axes[1].set_title("Default Rate by Age Group")
        axes[1].set_ylabel("Default Rate")
        axes[1].grid(alpha=0.3)

        plt.suptitle("Age Analysis", fontsize=16, fontweight="bold")
        plt.tight_layout()
        fig.savefig(REPORTS_DIR / "eda_age_analysis.png", dpi=150)
        plt.close()
        df.drop(columns=["AGE_YEARS", "AGE_GROUP"], inplace=True)

    # Credit amount vs income
    fig, ax = plt.subplots(figsize=(10, 8))
    sample = df.sample(min(5000, len(df)), random_state=42)
    scatter = ax.scatter(
        sample["AMT_INCOME_TOTAL"].clip(upper=1e6),
        sample["AMT_CREDIT"],
        c=sample["TARGET"],
        cmap="RdYlGn_r",
        alpha=0.3,
        s=10
    )
    ax.set_xlabel("Income (clipped at 1M)")
    ax.set_ylabel("Credit Amount")
    ax.set_title("Credit Amount vs Income — Colored by Default", fontsize=14)
    plt.colorbar(scatter, label="TARGET")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_credit_vs_income.png", dpi=150)
    plt.close()

    # =========================================================================
    # 6. CATEGORICAL FEATURES
    # =========================================================================
    print("\n" + "-" * 40)
    print("6. CATEGORICAL FEATURE ANALYSIS")
    print("-" * 40)

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    print(f"  Categorical columns: {len(cat_cols)}")

    key_cats = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR",
                "FLAG_OWN_REALTY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE"]
    key_cats = [c for c in key_cats if c in df.columns]

    if key_cats:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        for i, col in enumerate(key_cats[:6]):
            ax = axes[i // 3, i % 3]
            default_rate = df.groupby(col)["TARGET"].mean().sort_values(ascending=False)
            colors = plt.cm.RdYlGn_r(default_rate / default_rate.max())
            ax.barh(range(len(default_rate)), default_rate.values, color=colors)
            ax.set_yticks(range(len(default_rate)))
            ax.set_yticklabels(default_rate.index, fontsize=9)
            ax.set_xlabel("Default Rate")
            ax.set_title(col, fontsize=12)
            ax.grid(alpha=0.3)
        plt.suptitle("Default Rate by Categorical Features", fontsize=16, fontweight="bold")
        plt.tight_layout()
        fig.savefig(REPORTS_DIR / "eda_categorical_analysis.png", dpi=150)
        plt.close()

    # =========================================================================
    # DATA DICTIONARY
    # =========================================================================
    print("\n" + "-" * 40)
    print("7. DATA DICTIONARY (Key Features)")
    print("-" * 40)

    data_dict = pd.DataFrame([
        ("TARGET", "Binary", "1=default, 0=repaid", "Payment difficulty indicator — this is what we predict"),
        ("SK_ID_CURR", "Integer", "Unique applicant ID", "Primary key linking all tables"),
        ("AMT_CREDIT", "Float", "Loan amount", "Total credit extended to the applicant"),
        ("AMT_INCOME_TOTAL", "Float", "Annual income", "Self-reported annual income — used for DTI ratio"),
        ("AMT_ANNUITY", "Float", "Monthly payment", "Fixed periodic repayment amount"),
        ("AMT_GOODS_PRICE", "Float", "Price of goods", "For consumer loans — the cost of the item being financed"),
        ("EXT_SOURCE_1", "Float (0-1)", "External score 1", "Normalized risk score from external agency — strongest predictor"),
        ("EXT_SOURCE_2", "Float (0-1)", "External score 2", "Normalized risk score from 2nd agency — very strong predictor"),
        ("EXT_SOURCE_3", "Float (0-1)", "External score 3", "Normalized risk score from 3rd agency — strong predictor"),
        ("DAYS_BIRTH", "Negative int", "Days before application → birth", "Age = -DAYS_BIRTH/365; younger = higher risk"),
        ("DAYS_EMPLOYED", "Negative int", "Days before application → employment start", "Employment stability; 365243 = anomaly (unemployed/retired)"),
        ("DAYS_REGISTRATION", "Negative int", "Days before application → registration change", "Stability signal — frequent changes = higher risk"),
        ("CODE_GENDER", "Categorical", "M/F", "Gender — females have lower default rate historically"),
        ("FLAG_OWN_CAR", "Binary", "Y/N", "Car ownership — asset indicator"),
        ("FLAG_OWN_REALTY", "Binary", "Y/N", "Real estate ownership — strong asset indicator"),
        ("NAME_INCOME_TYPE", "Categorical", "Income source type", "Working, Commercial, Pensioner, etc."),
        ("NAME_EDUCATION_TYPE", "Categorical", "Education level", "Higher education = lower default rate"),
        ("NAME_FAMILY_STATUS", "Categorical", "Marital status", "Married tends to have lower default rate"),
        ("CNT_CHILDREN", "Integer", "Number of children", "More children correlates with slightly higher risk"),
        ("CNT_FAM_MEMBERS", "Integer", "Family size", "Total household members"),
    ], columns=["Feature", "Type", "Description", "Banking Context"])

    data_dict.to_csv(REPORTS_DIR / "data_dictionary.csv", index=False)
    print(data_dict.to_string(index=False))

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 60)
    print("EDA COMPLETE")
    print("=" * 60)
    print(f"  Total records: {len(df):,}")
    print(f"  Total features: {df.shape[1]}")
    print(f"  Target imbalance: {imbalance_ratio:.1f}:1 (highly imbalanced)")
    print(f"  Columns with missing: {len(cols_with_missing)}")
    print(f"  Strongest predictors: EXT_SOURCE_1/2/3")
    print(f"\n  Why is the target imbalanced?")
    print(f"    In real banking, most loans are repaid — default is the exception.")
    print(f"    Banks are designed to approve good applicants, so defaults are rare (~8%).")
    print(f"    This means accuracy is misleading — use ROC-AUC instead.")
    print(f"\n  All plots saved to {REPORTS_DIR}/")

    return df


if __name__ == "__main__":
    run_eda()
