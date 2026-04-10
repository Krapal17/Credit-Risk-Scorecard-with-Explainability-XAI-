"""
Feature Pipeline — Credit Risk Scorecard
=========================================
Loads 7 relational tables from Home Credit dataset, engineers features,
and produces a single merged DataFrame with 200-300 features.

Usage:
    python -m src.feature_pipeline

Output:
    data/processed/train_features.csv
    data/processed/feature_documentation.csv
"""

import os
import gc
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# UTILITY HELPERS
# ---------------------------------------------------------------------------
def reduce_memory(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Downcast numeric columns to reduce memory usage."""
    start_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object and str(col_type) != "category":
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type).startswith("int"):
                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                if c_min >= np.finfo(np.float32).min and c_max <= np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
    end_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    if verbose:
        print(f"  Memory: {start_mem:.1f} MB -> {end_mem:.1f} MB "
              f"({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)")
    return df


def one_hot_encode(df: pd.DataFrame, nan_as_category: bool = True) -> tuple:
    """One-hot encode categorical columns."""
    original_columns = list(df.columns)
    categorical_cols = [c for c in df.columns if df[c].dtype == "object"]
    df = pd.get_dummies(df, columns=categorical_cols, dummy_na=nan_as_category)
    new_columns = [c for c in df.columns if c not in original_columns]
    return df, new_columns


# ---------------------------------------------------------------------------
# 1. APPLICATION DATA
# ---------------------------------------------------------------------------
def process_application(path: Path = None) -> pd.DataFrame:
    """
    Load and clean application_train.csv.
    - Fix DAYS_EMPLOYED anomaly (365243 -> NaN)
    - Create binary flags
    - One-hot encode categoricals
    """
    if path is None:
        path = RAW_DIR / "application_train.csv"

    print("=" * 60)
    print("Processing: application_train.csv")
    print("=" * 60)
    df = pd.read_csv(path)
    print(f"  Shape: {df.shape}")

    # Fix DAYS_EMPLOYED anomaly: 365243 is a sentinel value
    df["DAYS_EMPLOYED_ANOMALY"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"].replace(365243, np.nan, inplace=True)

    # ---- Ratio Features ----
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_TO_INCOME"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_TO_ANNUITY"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]
    df["DAYS_EMPLOYED_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    df["INCOME_PER_FAMILY_MEMBER"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
    df["CREDIT_TO_GOODS"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    df["ANNUITY_TO_CREDIT"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["GOODS_TO_INCOME"] = df["AMT_GOODS_PRICE"] / df["AMT_INCOME_TOTAL"]
    df["CHILDREN_RATIO"] = df["CNT_CHILDREN"] / df["CNT_FAM_MEMBERS"]

    # ---- Age in years ----
    df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365.25).astype(int)

    # ---- Employment years ----
    df["EMPLOYMENT_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25

    # ---- Missing value flags for EXT_SOURCE ----
    for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        df[f"{col}_MISSING"] = df[col].isnull().astype(int)

    # ---- EXT_SOURCE aggregations ----
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
    df["EXT_SOURCE_STD"] = df[ext_cols].std(axis=1)
    df["EXT_SOURCE_PROD"] = df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]
    df["EXT_SOURCE_MIN"] = df[ext_cols].min(axis=1)
    df["EXT_SOURCE_MAX"] = df[ext_cols].max(axis=1)

    # ---- Document flags aggregation ----
    doc_cols = [c for c in df.columns if "FLAG_DOCUMENT" in c]
    df["DOCUMENT_COUNT"] = df[doc_cols].sum(axis=1)

    # ---- Social surroundings flags aggregation ----
    social_cols = [c for c in df.columns if "DEF_" in c or "OBS_" in c]
    if social_cols:
        df["SOCIAL_SURROUNDINGS_SUM"] = df[social_cols].sum(axis=1)
        df["SOCIAL_SURROUNDINGS_MEAN"] = df[social_cols].mean(axis=1)

    # ---- One-hot encode ----
    df, _ = one_hot_encode(df)

    df = reduce_memory(df)
    print(f"  Final shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 2. BUREAU DATA
# ---------------------------------------------------------------------------
def process_bureau(path_bureau: Path = None, path_balance: Path = None) -> pd.DataFrame:
    """
    Process bureau.csv and bureau_balance.csv.
    Aggregate per SK_ID_CURR:
      - Count active/closed loans
      - Avg/max overdue
      - Credit length statistics
      - Bureau balance monthly status counts
    """
    if path_bureau is None:
        path_bureau = RAW_DIR / "bureau.csv"
    if path_balance is None:
        path_balance = RAW_DIR / "bureau_balance.csv"

    print("=" * 60)
    print("Processing: bureau.csv + bureau_balance.csv")
    print("=" * 60)

    bureau = pd.read_csv(path_bureau)
    print(f"  Bureau shape: {bureau.shape}")

    # ---- Bureau Balance aggregation per SK_ID_BUREAU ----
    if path_balance.exists():
        bb = pd.read_csv(path_balance)
        print(f"  Bureau Balance shape: {bb.shape}")

        bb, bb_cat = one_hot_encode(bb)

        # Aggregate per bureau loan
        bb_agg = bb.groupby("SK_ID_BUREAU").agg(
            BUREAU_BAL_MONTHS_COUNT=("MONTHS_BALANCE", "count"),
            BUREAU_BAL_MONTHS_MIN=("MONTHS_BALANCE", "min"),
            BUREAU_BAL_MONTHS_MAX=("MONTHS_BALANCE", "max"),
            BUREAU_BAL_MONTHS_MEAN=("MONTHS_BALANCE", "mean"),
        )
        # Status distribution
        for col in bb_cat:
            bb_agg[f"{col}_MEAN"] = bb.groupby("SK_ID_BUREAU")[col].mean()

        bureau = bureau.merge(bb_agg, on="SK_ID_BUREAU", how="left")
        del bb, bb_agg
        gc.collect()

    # ---- One-hot encode bureau ----
    bureau, bureau_cat = one_hot_encode(bureau)

    # ---- Aggregate per applicant ----
    num_cols = [c for c in bureau.columns
                if c not in ["SK_ID_CURR", "SK_ID_BUREAU"] and bureau[c].dtype != "object"]

    agg_dict = {}
    for col in num_cols:
        agg_dict[col] = ["mean", "max", "min", "sum"]

    bureau_agg = bureau.groupby("SK_ID_CURR").agg(agg_dict)
    bureau_agg.columns = ["BUREAU_" + "_".join(c).upper() for c in bureau_agg.columns]

    # ---- Specific handcrafted features ----
    # Count of active and closed loans
    active = bureau[bureau["CREDIT_ACTIVE_Active"] == 1] if "CREDIT_ACTIVE_Active" in bureau.columns else pd.DataFrame()
    closed = bureau[bureau["CREDIT_ACTIVE_Closed"] == 1] if "CREDIT_ACTIVE_Closed" in bureau.columns else pd.DataFrame()

    if not active.empty:
        active_agg = active.groupby("SK_ID_CURR").size().reset_index(name="BUREAU_ACTIVE_LOANS_COUNT")
        bureau_agg = bureau_agg.merge(active_agg.set_index("SK_ID_CURR"),
                                       left_index=True, right_index=True, how="left")
    else:
        bureau_agg["BUREAU_ACTIVE_LOANS_COUNT"] = 0

    if not closed.empty:
        closed_agg = closed.groupby("SK_ID_CURR").size().reset_index(name="BUREAU_CLOSED_LOANS_COUNT")
        bureau_agg = bureau_agg.merge(closed_agg.set_index("SK_ID_CURR"),
                                       left_index=True, right_index=True, how="left")
    else:
        bureau_agg["BUREAU_CLOSED_LOANS_COUNT"] = 0

    # Total number of bureau records
    bureau_agg["BUREAU_LOAN_COUNT"] = bureau.groupby("SK_ID_CURR").size()

    bureau_agg = reduce_memory(bureau_agg)
    print(f"  Bureau aggregated shape: {bureau_agg.shape}")

    del bureau, active, closed
    gc.collect()
    return bureau_agg


# ---------------------------------------------------------------------------
# 3. PREVIOUS APPLICATION DATA
# ---------------------------------------------------------------------------
def process_previous_application(path: Path = None) -> pd.DataFrame:
    """
    Process previous_application.csv.
    Aggregate per SK_ID_CURR:
      - Number of previous applications
      - Approval rate
      - Avg amounts
      - Refusal count
    """
    if path is None:
        path = RAW_DIR / "previous_application.csv"

    print("=" * 60)
    print("Processing: previous_application.csv")
    print("=" * 60)

    prev = pd.read_csv(path)
    print(f"  Shape: {prev.shape}")

    # Fix 365243 sentinel values
    for col in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
                "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
        if col in prev.columns:
            prev[col].replace(365243, np.nan, inplace=True)

    # Ratio features within previous applications
    prev["PREV_APP_CREDIT_RATIO"] = prev["AMT_APPLICATION"] / prev["AMT_CREDIT"]
    prev["PREV_CREDIT_TO_ANNUITY"] = prev["AMT_CREDIT"] / prev["AMT_ANNUITY"]

    prev, prev_cat = one_hot_encode(prev)

    # Aggregate per applicant
    num_cols = [c for c in prev.columns
                if c not in ["SK_ID_CURR", "SK_ID_PREV"] and prev[c].dtype != "object"]

    agg_dict = {}
    for col in num_cols:
        agg_dict[col] = ["mean", "max", "min", "sum"]

    prev_agg = prev.groupby("SK_ID_CURR").agg(agg_dict)
    prev_agg.columns = ["PREV_" + "_".join(c).upper() for c in prev_agg.columns]

    # Handcrafted features
    prev_agg["PREV_APP_COUNT"] = prev.groupby("SK_ID_CURR").size()

    # Approval rate
    if "NAME_CONTRACT_STATUS_Approved" in prev.columns:
        approved = prev.groupby("SK_ID_CURR")["NAME_CONTRACT_STATUS_Approved"].mean()
        prev_agg["PREV_APPROVAL_RATE"] = approved

    if "NAME_CONTRACT_STATUS_Refused" in prev.columns:
        refused = prev.groupby("SK_ID_CURR")["NAME_CONTRACT_STATUS_Refused"].sum()
        prev_agg["PREV_REFUSED_COUNT"] = refused

    prev_agg = reduce_memory(prev_agg)
    print(f"  Previous application aggregated shape: {prev_agg.shape}")

    del prev
    gc.collect()
    return prev_agg


# ---------------------------------------------------------------------------
# 4. POS CASH BALANCE
# ---------------------------------------------------------------------------
def process_pos_cash(path: Path = None) -> pd.DataFrame:
    """Process POS_CASH_balance.csv — aggregate per SK_ID_CURR."""
    if path is None:
        path = RAW_DIR / "POS_CASH_balance.csv"

    if not path.exists():
        print(f"  [SKIP] {path} not found")
        return pd.DataFrame()

    print("=" * 60)
    print("Processing: POS_CASH_balance.csv")
    print("=" * 60)

    pos = pd.read_csv(path)
    print(f"  Shape: {pos.shape}")

    pos, pos_cat = one_hot_encode(pos)

    num_cols = [c for c in pos.columns
                if c not in ["SK_ID_CURR", "SK_ID_PREV"] and pos[c].dtype != "object"]

    agg_dict = {}
    for col in num_cols:
        agg_dict[col] = ["mean", "max", "min", "sum", "count"]

    pos_agg = pos.groupby("SK_ID_CURR").agg(agg_dict)
    pos_agg.columns = ["POS_" + "_".join(c).upper() for c in pos_agg.columns]

    # Count of POS records
    pos_agg["POS_COUNT"] = pos.groupby("SK_ID_CURR").size()

    pos_agg = reduce_memory(pos_agg)
    print(f"  POS Cash aggregated shape: {pos_agg.shape}")

    del pos
    gc.collect()
    return pos_agg


# ---------------------------------------------------------------------------
# 5. CREDIT CARD BALANCE
# ---------------------------------------------------------------------------
def process_credit_card(path: Path = None) -> pd.DataFrame:
    """Process credit_card_balance.csv — aggregate per SK_ID_CURR."""
    if path is None:
        path = RAW_DIR / "credit_card_balance.csv"

    if not path.exists():
        print(f"  [SKIP] {path} not found")
        return pd.DataFrame()

    print("=" * 60)
    print("Processing: credit_card_balance.csv")
    print("=" * 60)

    cc = pd.read_csv(path)
    print(f"  Shape: {cc.shape}")

    cc, cc_cat = one_hot_encode(cc)

    num_cols = [c for c in cc.columns
                if c not in ["SK_ID_CURR", "SK_ID_PREV"] and cc[c].dtype != "object"]

    agg_dict = {}
    for col in num_cols:
        agg_dict[col] = ["mean", "max", "min", "sum"]

    cc_agg = cc.groupby("SK_ID_CURR").agg(agg_dict)
    cc_agg.columns = ["CC_" + "_".join(c).upper() for c in cc_agg.columns]

    cc_agg["CC_COUNT"] = cc.groupby("SK_ID_CURR").size()

    cc_agg = reduce_memory(cc_agg)
    print(f"  Credit Card aggregated shape: {cc_agg.shape}")

    del cc
    gc.collect()
    return cc_agg


# ---------------------------------------------------------------------------
# 6. INSTALLMENTS PAYMENTS
# ---------------------------------------------------------------------------
def process_installments(path: Path = None) -> pd.DataFrame:
    """Process installments_payments.csv — aggregate per SK_ID_CURR."""
    if path is None:
        path = RAW_DIR / "installments_payments.csv"

    if not path.exists():
        print(f"  [SKIP] {path} not found")
        return pd.DataFrame()

    print("=" * 60)
    print("Processing: installments_payments.csv")
    print("=" * 60)

    ins = pd.read_csv(path)
    print(f"  Shape: {ins.shape}")

    # Payment difference features
    ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
    ins["PAYMENT_RATIO"] = ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"]
    ins["DAYS_PAST_DUE"] = ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]
    ins["DPD_FLAG"] = (ins["DAYS_PAST_DUE"] > 0).astype(int)

    num_cols = [c for c in ins.columns
                if c not in ["SK_ID_CURR", "SK_ID_PREV"] and ins[c].dtype != "object"]

    agg_dict = {}
    for col in num_cols:
        agg_dict[col] = ["mean", "max", "min", "sum"]

    ins_agg = ins.groupby("SK_ID_CURR").agg(agg_dict)
    ins_agg.columns = ["INS_" + "_".join(c).upper() for c in ins_agg.columns]

    ins_agg["INS_COUNT"] = ins.groupby("SK_ID_CURR").size()

    ins_agg = reduce_memory(ins_agg)
    print(f"  Installments aggregated shape: {ins_agg.shape}")

    del ins
    gc.collect()
    return ins_agg


# ---------------------------------------------------------------------------
# MERGE ALL FEATURES
# ---------------------------------------------------------------------------
def build_feature_matrix() -> pd.DataFrame:
    """
    Master function: process all 7 tables and merge into a single DataFrame.
    Returns a DataFrame with 200-300 features per applicant.
    """
    print("\n" + "=" * 60)
    print("BUILDING FEATURE MATRIX")
    print("=" * 60 + "\n")

    # 1. Application data (base)
    df = process_application()

    # 2. Bureau features
    bureau_path = RAW_DIR / "bureau.csv"
    if bureau_path.exists():
        bureau_agg = process_bureau()
        df = df.merge(bureau_agg, on="SK_ID_CURR", how="left")
        del bureau_agg
        gc.collect()
        print(f"  After bureau merge: {df.shape}")

    # 3. Previous application features
    prev_path = RAW_DIR / "previous_application.csv"
    if prev_path.exists():
        prev_agg = process_previous_application()
        df = df.merge(prev_agg, on="SK_ID_CURR", how="left")
        del prev_agg
        gc.collect()
        print(f"  After previous application merge: {df.shape}")

    # 4. POS Cash balance
    pos_agg = process_pos_cash()
    if not pos_agg.empty:
        df = df.merge(pos_agg, on="SK_ID_CURR", how="left")
        del pos_agg
        gc.collect()
        print(f"  After POS Cash merge: {df.shape}")

    # 5. Credit card balance
    cc_agg = process_credit_card()
    if not cc_agg.empty:
        df = df.merge(cc_agg, on="SK_ID_CURR", how="left")
        del cc_agg
        gc.collect()
        print(f"  After Credit Card merge: {df.shape}")

    # 6. Installments payments
    ins_agg = process_installments()
    if not ins_agg.empty:
        df = df.merge(ins_agg, on="SK_ID_CURR", how="left")
        del ins_agg
        gc.collect()
        print(f"  After Installments merge: {df.shape}")

    # ---- Final cleanup ----
    # Drop columns with >80% missing
    threshold = 0.80
    missing_pct = df.isnull().mean()
    cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
    if cols_to_drop:
        print(f"\n  Dropping {len(cols_to_drop)} columns with >{threshold*100:.0f}% missing")
        df.drop(columns=cols_to_drop, inplace=True)

    # Remove infinite values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    df = reduce_memory(df, verbose=True)

    print(f"\n{'=' * 60}")
    print(f"FINAL FEATURE MATRIX: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"{'=' * 60}\n")

    # ---- Save ----
    output_path = PROCESSED_DIR / "train_features.csv"
    df.to_csv(output_path, index=False)
    print(f"  Saved to {output_path}")

    # ---- Document features ----
    doc = pd.DataFrame({
        "feature": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "missing_pct": (df.isnull().mean() * 100).round(2).values,
        "nunique": df.nunique().values,
    })
    doc_path = PROCESSED_DIR / "feature_documentation.csv"
    doc.to_csv(doc_path, index=False)
    print(f"  Feature documentation saved to {doc_path}")

    return df


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = build_feature_matrix()
    print(f"\nDone! Shape: {df.shape}")
    print(f"Target distribution:\n{df['TARGET'].value_counts(normalize=True)}")
