# 🏦 Credit Risk Scorecard with Explainability

> **End-to-end credit scoring pipeline** on 300K+ loan applications with feature engineering
> across 7 relational tables, LightGBM modeling, regulatory-grade WoE scorecard,
> SHAP-powered explainability, MLflow experiment tracking, and a live Streamlit application.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient_Boosting-green)](https://lightgbm.readthedocs.io)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-orange)](https://shap.readthedocs.io)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-blue)](https://mlflow.org)
[![Optuna](https://img.shields.io/badge/Optuna-HPO-9c27b0)](https://optuna.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-f7931e)](https://scikit-learn.org)

---

## 📋 Table of Contents

1.  [Problem Statement & Business Context](#-problem-statement--business-context)
2.  [Dataset Deep-Dive](#-dataset-deep-dive)
3.  [Pipeline Architecture](#-pipeline-architecture)
4.  [Project Structure](#-project-structure)
5.  [Technical Deep-Dive: Feature Engineering](#-technical-deep-dive-feature-engineering)
6.  [Technical Deep-Dive: Model Training](#-technical-deep-dive-model-training)
7.  [Technical Deep-Dive: WoE Scorecard](#-technical-deep-dive-woe-scorecard)
8.  [Technical Deep-Dive: SHAP Explainability](#-technical-deep-dive-shap-explainability)
9.  [Streamlit Application](#-streamlit-application)
10. [MLflow Experiment Tracking](#-mlflow-experiment-tracking)
11. [Model Performance & Results](#-model-performance--results)
12. [Technology Stack Explained](#-technology-stack-explained)
13. [How to Run Locally](#-how-to-run-locally)
14. [Key Learnings & Design Decisions](#-key-learnings--design-decisions)
15. [Limitations & Future Work](#-limitations--future-work)
16. [Resume Bullet Points](#-resume-bullet-points)
17. [License](#-license)

---

## 📋 Problem Statement & Business Context

### Why Credit Risk Matters

Every time a bank or NBFC (Non-Banking Financial Company) approves a loan, it is making a **bet**
that the borrower will repay. If the borrower defaults, the bank loses the principal amount.
If the bank is too conservative and rejects too many applicants, it loses potential profit from
interest income. **Credit Risk Scoring** is the science of finding the optimal balance — approving
as many good borrowers as possible while minimizing exposure to defaults.

### What This Project Does

This project builds a **complete, production-grade credit risk scoring system** that mimics what
banks like HDFC, ICICI, or SBI internally use for loan underwriting. Specifically:

| Component | What It Does | Why It Matters |
|-----------|-------------|----------------|
| **Feature Pipeline** | Joins 7 relational tables, engineers 200+ features | Real-world data is never in one clean table |
| **ML Models** | Logistic Regression, LightGBM, Optuna-tuned LightGBM | Compares simple vs complex approaches |
| **WoE Scorecard** | Maps model output to a 300–850 credit score | This is the regulatory standard in Indian/global banking |
| **SHAP Explanations** | Explains WHY each applicant got their score | Required by RBI/GDPR for transparency |
| **Streamlit App** | Non-technical users can input details and get a score | Shows deployment capability |
| **MLflow Tracking** | Logs every experiment with parameters and metrics | Industry-standard ML experiment management |

### The Real-World Relevance

In India, the **CIBIL Score** (ranging from 300–900) determines whether you get a home loan,
the interest rate you pay, and your credit card limit. This project replicates that exact concept
using open-source tools and publicly available data. The pipeline covers the same stages that a
credit risk team at a fintech company would follow — from raw data to a deployed scoring engine.

---

## 📊 Dataset Deep-Dive

### Source

**[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)** — A Kaggle
competition dataset released by Home Credit Group, a global consumer finance provider operating
in 9 countries. The dataset represents real (anonymized) loan applications.

### Table Descriptions

The data is split across **7 interrelated CSV files**, linked by the primary key `SK_ID_CURR`
(the unique identifier for each loan applicant):

| # | Table | Records | Size | Description |
|---|-------|---------|------|-------------|
| 1 | `application_train.csv` | 307,511 | ~300 MB | **Main table.** One row per loan application. Contains 122 features about the applicant (income, age, employment, credit amount, etc.) and the **TARGET** column (1 = default, 0 = repaid). |
| 2 | `application_test.csv` | 48,744 | ~50 MB | Same structure but without TARGET — used only for Kaggle submissions. |
| 3 | `bureau.csv` | 1,716,428 | ~150 MB | **Credit history from other institutions.** Each row is a credit record from the applicant's history at other banks. One applicant can have multiple bureau entries. Contains credit type, status (Active/Closed), days overdue, and amounts. |
| 4 | `bureau_balance.csv` | 27,299,925 | ~1.2 GB | **Monthly balance snapshots** of the bureau credits. Each row is one month of one bureau credit. Status indicates (0 = on time, 1 = 1–30 DPD, 2 = 31–60 DPD, etc.). This is the largest table. |
| 5 | `previous_application.csv` | 1,670,214 | ~200 MB | **Previous loan applications at Home Credit.** Each row is a past application from the same client. Contains whether it was Approved, Refused, Cancelled, or Unused. Also has the amounts, terms, and product types. |
| 6 | `POS_CASH_balance.csv` | 10,001,358 | ~500 MB | **Monthly balance snapshots** of POS (Point of Sale) and cash loans from previous Home Credit products. Tracks the remaining balance and payment behavior over time. |
| 7 | `credit_card_balance.csv` | 3,840,312 | ~250 MB | **Monthly credit card balance** from previous Home Credit credit cards. Tracks utilization, limit, payments, and drawings. |
| 8 | `installments_payments.csv` | 13,605,401 | ~750 MB | **Payment history** for previous Home Credit loans. Each row is a scheduled vs actual payment. Difference between scheduled and actual amount reveals payment discipline. |

### Entity Relationship

```
application_train (SK_ID_CURR) ──────────────────────────────────────────┐
       │                                                                  │
       ├──→ bureau (SK_ID_CURR → SK_ID_BUREAU)                           │
       │         └──→ bureau_balance (SK_ID_BUREAU)                      │
       │                                                                  │
       ├──→ previous_application (SK_ID_CURR → SK_ID_PREV)               │
       │         ├──→ POS_CASH_balance (SK_ID_PREV)                      │
       │         ├──→ credit_card_balance (SK_ID_PREV)                   │
       │         └──→ installments_payments (SK_ID_PREV)                 │
       │                                                                  │
       └── TARGET (what we predict) ─────────────────────────────────────┘
```

### Why the Target is Imbalanced

The TARGET column has an **8.1% default rate** (~24,825 defaults out of 307,511 applications).
This creates an **imbalance ratio of approximately 11.4:1** (good-to-bad).

**Why?** In real banking, most loans *are* repaid. Banks have existing screening processes, so
by the time an application reaches the data, many bad applicants have already been filtered out.
This is called **selection bias** — we only observe outcomes for applicants who were *approved*.

**Implication for modeling:**
- **Accuracy is meaningless.** A model that predicts "no default" for everyone gets 91.9% accuracy
  but catches zero actual defaults. This is useless.
- **We use ROC-AUC** (Area Under the Receiver Operating Characteristic Curve) because it measures
  the model's ability to **rank** applicants by risk, regardless of threshold.
- **Class weighting** (`scale_pos_weight` in LightGBM, `class_weight='balanced'` in sklearn)
  forces the model to pay more attention to the minority class (defaults).

---

## 🏗️ Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       PHASE 1: DATA INGESTION                          │
│                                                                         │
│   application_train.csv ──┐                                             │
│   bureau.csv ─────────────┤                                             │
│   bureau_balance.csv ─────┤    src/feature_pipeline.py                  │
│   previous_application ───┤──→ build_feature_matrix()                   │
│   POS_CASH_balance ───────┤    ├── process_application()                │
│   credit_card_balance ────┤    ├── process_bureau()                     │
│   installments_payments ──┘    ├── process_previous_application()       │
│                                ├── process_pos_cash()                   │
│                                ├── process_credit_card()                │
│                                └── process_installments()               │
│                                                                         │
│   Output: data/processed/train_features.csv (200-300 columns)          │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────────┐
│                       PHASE 2: MODEL TRAINING                           │
│                                                                         │
│   src/train.py                                                          │
│   ├── train_logistic_regression()   → Baseline (AUC ~0.74)             │
│   ├── train_lightgbm()             → Default params (AUC ~0.77)        │
│   └── tune_lightgbm_optuna()       → Best model (AUC ~0.78)           │
│                                                                         │
│   Every experiment logged to MLflow with:                               │
│   parameters, per-fold AUC, mean AUC, model artifacts                  │
│                                                                         │
│   Output: models/lightgbm_tuned.pkl, models/feature_importance.csv     │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────────┐
│                       PHASE 3: SCORECARD & SHAP                         │
│                                                                         │
│   src/scorecard.py                                                      │
│   ├── compute_woe_binning()        → WoE + IV per feature              │
│   ├── train_scorecard_model()      → LR on WoE features                │
│   └── CreditScoreMapper            → 300-850 score mapping             │
│                                                                         │
│   src/shap_analysis.py                                                  │
│   ├── compute_shap_values()        → TreeExplainer on LightGBM         │
│   ├── plot_shap_summary()          → Global importance                 │
│   └── plot_waterfall_cases()       → 3 individual case studies         │
│                                                                         │
│   Output: models/scorecard_model.pkl, reports/shap_*.png               │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────────┐
│                       PHASE 4: DEPLOYMENT                               │
│                                                                         │
│   app/app.py + app/pages/                                               │
│   ├── Page 1: Data Overview         (interactive EDA charts)            │
│   ├── Page 2: Model Performance     (ROC, confusion matrix)            │
│   └── Page 3: Applicant Predictor   (score + SHAP waterfall)           │
│                                                                         │
│   Output: http://localhost:8501 (Streamlit app)                        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
Credit Risk Scorecard with Explainability/
│
├── data/
│   ├── raw/                              # ← Download Kaggle CSVs here
│   │   ├── application_train.csv
│   │   ├── bureau.csv
│   │   ├── bureau_balance.csv
│   │   ├── previous_application.csv
│   │   ├── POS_CASH_balance.csv
│   │   ├── credit_card_balance.csv
│   │   └── installments_payments.csv
│   └── processed/                        # Generated outputs
│       ├── train_features.csv            # Final merged feature matrix
│       └── feature_documentation.csv     # Auto-generated feature docs
│
├── notebooks/                            # Step-by-step execution scripts
│   ├── 01_eda.py                         # Exploratory Data Analysis
│   ├── 02_feature_engineering.py         # Feature pipeline orchestrator
│   ├── 03_modeling.py                    # Model training pipeline
│   └── 04_shap_analysis.py              # SHAP + WoE Scorecard
│
├── src/                                  # Reusable Python source modules
│   ├── __init__.py                       # Package init
│   ├── feature_pipeline.py              # 7-table joins + 200+ features
│   ├── train.py                         # LR + LightGBM + Optuna + MLflow
│   ├── scorecard.py                     # WoE binning + 300-850 mapping
│   ├── shap_analysis.py                 # SHAP TreeExplainer + case studies
│   └── report.py                        # PDF analyst report generator
│
├── app/                                  # Streamlit web application
│   ├── app.py                            # Main dashboard page
│   ├── assets/                           # CSS, images, logos
│   └── pages/                            # Multi-page Streamlit layout
│       ├── 1_Data_Overview.py            # Interactive EDA (Plotly)
│       ├── 2_Model_Performance.py        # ROC curves, confusion matrix
│       └── 3_Applicant_Predictor.py      # ⭐ Score gauge + SHAP waterfall
│
├── models/                               # Saved models + artifacts (gitignored)
│   ├── lightgbm_tuned.pkl               # Optuna-tuned LightGBM
│   ├── logistic_regression.pkl          # Baseline LR model
│   ├── scorecard_model.pkl              # WoE Logistic Regression
│   ├── binning_process.pkl              # Fitted optbinning object
│   ├── score_mapper.pkl                 # CreditScoreMapper instance
│   ├── shap_explainer.pkl               # SHAP TreeExplainer
│   ├── feature_columns.csv             # Feature names in order
│   ├── best_params.json                 # Optuna best hyperparameters
│   └── iv_table.csv                     # Information Value per feature
│
├── reports/                              # Generated charts and PDF
│   ├── credit_risk_report.pdf           # 2-page analyst report
│   ├── eda_*.png                        # EDA visualizations
│   ├── roc_comparison.png               # ROC curve comparison
│   ├── shap_summary.png                 # Global SHAP importance
│   └── score_distribution.png           # Credit score distribution
│
├── mlruns/                               # MLflow experiment data (gitignored)
├── run_pipeline.py                       # Master pipeline (runs all steps)
├── requirements.txt                      # Python dependencies
├── README.md                             # This file
└── .gitignore                            # Excludes data, models, mlruns
```

---

## 🔧 Technical Deep-Dive: Feature Engineering

Feature engineering is where **domain knowledge meets data science**. In credit risk, raw features
alone are insufficient — the real predictive power comes from derived features that capture
behavioral patterns across the applicant's financial history.

### 1. Application Features (from `application_train.csv`)

**What happens in `process_application()`:**

The main table has 122 raw columns. We clean and extend it:

#### Anomaly Handling — `DAYS_EMPLOYED`
```python
df["DAYS_EMPLOYED_ANOMALY"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
df["DAYS_EMPLOYED"].replace(365243, np.nan, inplace=True)
```
About **18% of applicants** have `DAYS_EMPLOYED = 365243` — a sentinel value meaning
"not employed" (pensioners, students). We flag it as a binary feature and replace with NaN
so it doesn't distort statistics. This single cleaning step can improve AUC by 0.01+.

#### Ratio Features — Financial Health Indicators
```python
df["CREDIT_TO_INCOME"]      = AMT_CREDIT / AMT_INCOME_TOTAL
df["ANNUITY_TO_INCOME"]     = AMT_ANNUITY / AMT_INCOME_TOTAL
df["CREDIT_TO_ANNUITY"]     = AMT_CREDIT / AMT_ANNUITY
df["DAYS_EMPLOYED_RATIO"]   = DAYS_EMPLOYED / DAYS_BIRTH
df["INCOME_PER_FAMILY"]     = AMT_INCOME_TOTAL / CNT_FAM_MEMBERS
```

- **CREDIT_TO_INCOME** = Debt-to-Income ratio. A ratio > 5 means the applicant is borrowing 5X
  their annual income — high risk. Banks typically cap this at 3–4X.
- **ANNUITY_TO_INCOME** = What percentage of income goes to loan repayment each month.
  If > 0.5, the applicant is spending half their income on EMI — severe stress.
- **DAYS_EMPLOYED_RATIO** = Proportion of life spent employed. A 30-year-old with 10 years
  of employment (ratio = 0.33) is more stable than a 30-year-old with 1 year.

#### Missing Value Flags — EXT_SOURCE
```python
for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
    df[f"{col}_MISSING"] = df[col].isnull().astype(int)
```

**Why this matters:** `EXT_SOURCE_1/2/3` are the **strongest predictors** in the entire dataset
(correlation with TARGET: -0.15 to -0.18). They represent normalized risk scores from external
credit bureaus (like CIBIL in India). When these scores are **missing**, it typically means the
applicant has **no credit history** — itself a strong risk signal. The missing flag captures this.

#### EXT_SOURCE Aggregations
```python
df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
df["EXT_SOURCE_STD"]  = df[ext_cols].std(axis=1)
df["EXT_SOURCE_PROD"] = df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]
```

The **mean** gives an overall bureau score. The **standard deviation** captures inconsistency —
if one bureau rates you high and another rates you low, that inconsistency itself is a signal.
The **product** amplifies small differences: someone scoring 0.8 × 0.8 × 0.8 = 0.512 is very
different from 0.3 × 0.3 × 0.3 = 0.027.

### 2. Bureau Features (from `bureau.csv` + `bureau_balance.csv`)

**What happens in `process_bureau()`:**

Each applicant can have 0 to 20+ credit records at other banks. We need to aggregate this
one-to-many relationship into fixed-width features per applicant.

#### Key Aggregations
- **BUREAU_ACTIVE_LOANS_COUNT** — How many loans at other banks are currently open.
  More active loans = more financial obligations = higher risk.
- **BUREAU_CLOSED_LOANS_COUNT** — How many loans were successfully repaid.
  More closed loans = proven repayment ability = good signal.
- **BUREAU_AVG_DAYS_CREDIT_OVERDUE** — Average days past due across all bureau credits.
  This directly measures past payment discipline.
- **BUREAU_MAX_OVERDUE_AMOUNT** — The largest overdue amount ever recorded.
  Even a single large delinquency is a red flag.

#### Bureau Balance Processing
The `bureau_balance.csv` has monthly **status codes** for each bureau credit:
- `0` = paid on time
- `1` = 1–30 days past due (DPD)
- `2` = 31–60 DPD
- `3` = 61–90 DPD
- `4` = 91–120 DPD
- `5` = 120+ DPD
- `C` = closed
- `X` = unknown

We one-hot encode these statuses and compute **mean rates per applicant** — e.g., what percentage
of all bureau-months was the applicant 60+ DPD? This is exactly how credit bureaus compute
behavioral scores.

### 3. Previous Application Features

From `previous_application.csv` — the applicant's loan history *at Home Credit specifically*.

- **PREV_APP_COUNT** — Number of previous applications (more = experienced borrower).
- **PREV_APPROVAL_RATE** — What fraction of past applications were approved.
  A low approval rate means other underwriters considered this applicant risky.
- **PREV_REFUSED_COUNT** — Hard count of rejections.
- **PREV_AVG_CREDIT** — Average loan amount requested historically.

### 4. Installment Payment Features

From `installments_payments.csv` — actual payment behavior on previous loans.

```python
ins["PAYMENT_DIFF"]  = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]  # underpayment
ins["PAYMENT_RATIO"] = ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"]  # % of EMI paid
ins["DAYS_PAST_DUE"] = ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]  # late days
ins["DPD_FLAG"]      = (ins["DAYS_PAST_DUE"] > 0).astype(int)  # ever late?
```

**PAYMENT_DIFF** catches applicants who consistently underpay their EMI (pay ₹9,000 when
EMI is ₹10,000). **DAYS_PAST_DUE** directly measures lateness — even if they eventually pay,
*how late* they pay is predictive.

### 5. Memory Optimization

The complete dataset is **~2.7 GB** in raw form. The `reduce_memory()` function downcasts every
numeric column to the smallest possible dtype:
```python
# int64 (8 bytes) → int8 (1 byte) if values fit in [-128, 127]
# float64 (8 bytes) → float32 (4 bytes)
```
This typically reduces memory usage by **50–70%**, making the pipeline runnable on machines
with 8 GB RAM.

### 6. Final Output

After processing all 7 tables and merging on `SK_ID_CURR`, the final DataFrame has:
- **307,511 rows** (one per applicant)
- **200–300 columns** (depending on one-hot encoded categories)
- Saved to `data/processed/train_features.csv`

---

## 🧠 Technical Deep-Dive: Model Training

### Why Multiple Models?

We train three model architectures, each serving a different purpose:

| Model | Purpose | Key Property |
|-------|---------|-------------|
| **Logistic Regression** | Baseline — the "floor" to beat | Linear, interpretable, fast |
| **LightGBM (Default)** | Strong performer with default params | Non-linear, handles NaN natively |
| **LightGBM (Optuna)** | Best performance via HPO | Optimized for this exact dataset |

### 1. Logistic Regression — The Baseline

```python
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(class_weight="balanced", C=0.1, max_iter=1000))
])
```

**Why this pipeline?**
- **SimpleImputer(median)** — LR cannot handle NaN values. Median imputation is robust to
  outliers (unlike mean).
- **StandardScaler** — LR is sensitive to feature scale. A feature ranging [0, 1] and another
  ranging [0, 1000000] will make the latter dominate. Scaling normalizes all features to
  mean=0, std=1.
- **class_weight="balanced"** — Automatically adjusts weights inversely proportional to class
  frequency. Defaults (8.1%) get ~12X more weight than repaid cases.
- **C=0.1** — Regularization strength (inverse of lambda). Lower C = more regularization =
  simpler model. Prevents overfitting on 200+ features.

### 2. LightGBM — Gradient Boosted Decision Trees

**What is LightGBM?**

LightGBM (Light Gradient Boosting Machine) is Microsoft's implementation of gradient-boosted
decision trees (GBDT). It builds an **ensemble of weak decision trees** sequentially — each new
tree corrects the errors made by all previous trees combined.

**Why LightGBM over XGBoost?**
- **Leaf-wise growth** (vs level-wise in XGBoost) — grows the leaf with the highest loss reduction,
  leading to lower loss with the same number of leaves.
- **Native categorical support** — doesn't require one-hot encoding.
- **Native NaN handling** — learns optimal split directions for missing values automatically.
  This is critical for our data where **49 columns have missing values**.
- **3–5X faster** training than XGBoost on this dataset size.

**Key Parameters:**
```python
params = {
    "objective": "binary",           # Binary classification
    "metric": "auc",                 # Optimize for ROC-AUC
    "boosting_type": "gbdt",         # Gradient Boosted Decision Trees
    "num_leaves": 31,                # Max leaves per tree (complexity control)
    "learning_rate": 0.05,           # Step size — lower = more trees needed but better generalization
    "feature_fraction": 0.8,         # Use 80% of features per tree (prevents overfitting)
    "bagging_fraction": 0.8,         # Use 80% of data per tree (row subsampling)
    "scale_pos_weight": 11.4,        # Ratio of negatives/positives — compensates class imbalance
    "min_child_samples": 50,         # Min samples in a leaf — prevents overfitting to noise
    "n_estimators": 1000,            # Max number of trees
}
```

**scale_pos_weight** is the most critical parameter for imbalanced data. It tells the model:
"A false negative (missing a default) costs 11.4X more than a false positive (wrongly flagging
a good applicant)." Mathematically, it multiplies the gradient of positive (default) samples.

**Early Stopping:**
```python
callbacks=[lgb.early_stopping(stopping_rounds=100)]
```
Training runs up to 1000 trees but **stops if validation AUC doesn't improve for 100 consecutive
rounds**. This prevents overfitting and saves compute time.

### 3. Stratified K-Fold Cross-Validation

```python
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

**Why Stratified?** With only 8.1% defaults, a random split could put most defaults in one fold
and none in another. Stratified K-Fold ensures **each fold has exactly 8.1% defaults** — so
every training and validation set has the same class distribution.

**Why 5 folds?** It's the standard tradeoff:
- More folds (10) = less bias but more variance in the estimate.
- Fewer folds (3) = more bias but faster.
- 5 folds gives a reliable AUC estimate in reasonable time.

### 4. Optuna Hyperparameter Optimization

**What is Optuna?**

Optuna is a **Bayesian hyperparameter optimization** framework. Unlike grid search (which tries
every combination) or random search (which samples randomly), Optuna uses a **Tree-structured
Parzen Estimator (TPE)** to intelligently explore the hyperparameter space — it learns from
previous trials to focus on promising regions.

**Hyperparameters Tuned (50–100 trials):**

| Parameter | Range | What It Controls |
|-----------|-------|-----------------|
| `num_leaves` | [20, 300] | Tree complexity — more leaves = more expressive but risks overfitting |
| `learning_rate` | [0.01, 0.3] | Step size per tree — lower = needs more trees but generalizes better |
| `min_child_samples` | [10, 100] | Minimum samples per leaf — prevents learning from noise |
| `subsample` | [0.5, 1.0] | Row sampling rate — introduces randomness to reduce variance |
| `colsample_bytree` | [0.5, 1.0] | Feature sampling — forces trees to use different feature subsets |
| `reg_alpha` | [1e-8, 10] | L1 regularization — encourages sparse feature usage |
| `reg_lambda` | [1e-8, 10] | L2 regularization — penalizes large leaf weights |

**The Optuna Objective Function:**
Each trial trains a 5-fold CV LightGBM with the proposed parameters and returns the mean AUC.
Optuna maximizes this objective, gradually converging to the optimal parameter combination.

---

## 📊 Technical Deep-Dive: WoE Scorecard

### What is Weight of Evidence (WoE)?

WoE is a **feature transformation technique** that originated in credit risk modeling in the
1950s. It converts each feature into a single number that represents its **predictive power**
within a specific bin/range.

**Mathematical Definition:**

For each bin of a feature:
```
WoE = ln(Distribution of Goods / Distribution of Bads)
     = ln(% of non-defaulters in bin / % of defaulters in bin)
```

- **Positive WoE** → More non-defaulters than defaulters in this bin → **Lower risk**
- **Negative WoE** → More defaulters → **Higher risk**
- **Zero WoE** → Same proportion → **Neutral**

**Example for Age:**
| Age Bin | Good % | Bad % | WoE | Interpretation |
|---------|--------|-------|-----|----------------|
| 20–25 | 5% | 12% | ln(5/12) = -0.88 | High risk (young, unstable) |
| 25–35 | 30% | 35% | ln(30/35) = -0.15 | Slightly risky |
| 35–50 | 40% | 30% | ln(40/30) = +0.29 | Good (stable career) |
| 50–65 | 20% | 15% | ln(20/15) = +0.29 | Good (established) |
| 65+ | 5% | 8% | ln(5/8) = -0.47 | Moderate risk (retirement) |

### Information Value (IV) — Feature Selection

IV measures the **overall predictive power** of a feature:
```
IV = Σ (Good%_i - Bad%_i) × WoE_i    (summed over all bins)
```

| IV Range | Predictive Power | Action |
|----------|-----------------|--------|
| < 0.02 | Not useful | **Drop the feature** |
| 0.02 – 0.1 | Weak predictor | Keep with caution |
| 0.1 – 0.3 | Medium predictor | Include |
| 0.3 – 0.5 | Strong predictor | Definitely include |
| > 0.5 | Suspiciously strong | Check for data leakage |

### Scorecard Score Mapping (300–850)

The scorecard converts the model's **log-odds** output into a human-readable score:

```
Score = Offset + Factor × ln(Odds)
```

Where:
- **Factor = PDO / ln(2)** — PDO (Points to Double the Odds) is typically 20
- **Offset = Target_Score - Factor × ln(Target_Odds)** — calibrated so a score of 600
  corresponds to 50:1 odds (good-to-bad)

**In our implementation:**
```python
target_score = 600     # Score at 50:1 odds
target_odds  = 50      # 50 good borrowers for every 1 bad
pdo          = 20      # Every 20 points doubles the odds

factor = 20 / ln(2)  ≈ 28.85
offset = 600 - 28.85 × ln(50) ≈ 487.14
```

**Score → Decision Mapping:**

| Score | Category | Decision | Interest Rate |
|-------|----------|----------|---------------|
| 750–850 | Prime | ✅ APPROVED | 8–12% |
| 700–749 | Near-Prime | ✅ APPROVED | 12–16% |
| 650–699 | Standard | ⚠️ APPROVED (conditions) | 16–20% |
| 550–649 | Sub-Prime | 🔎 MANUAL REVIEW | 20–28% |
| 300–549 | High Risk | ❌ REJECTED | N/A |

This mirrors the real CIBIL/FICO score interpretation used by Indian and global banks.

### Why Banks Prefer Scorecards Over Black-Box Models

Even though LightGBM has higher AUC, banks often deploy scorecards because:
1. **Regulatory requirement** — RBI mandates that lending decisions be explainable.
2. **Stability** — WoE-transformed features are less sensitive to population drift.
3. **Auditability** — Each feature has a fixed point contribution; auditors can verify the logic.
4. **Legal defensibility** — If a loan is rejected, the bank must explain why (GDPR, ECOA).

---

## 🔍 Technical Deep-Dive: SHAP Explainability

### What is SHAP?

**SHAP (SHapley Additive exPlanations)** is a method from game theory that explains individual
predictions by computing the **marginal contribution** of each feature. Named after Lloyd Shapley
(Nobel Prize 2012), it answers: "How much did each feature contribute to *this specific prediction*?"

### How SHAP Values Work

For a prediction f(x), SHAP decomposes it as:
```
f(x) = base_value + SHAP_1 + SHAP_2 + ... + SHAP_n
```

Where:
- **base_value** = the average prediction across the dataset (expected log-odds of default)
- **SHAP_i** = the contribution of feature i to *this specific prediction*
- **Positive SHAP** → pushes prediction toward default (higher risk)
- **Negative SHAP** → pushes prediction toward repaid (lower risk)

### TreeExplainer — Fast & Exact

For tree-based models (LightGBM, XGBoost, Random Forest), SHAP provides `TreeExplainer` which
computes **exact** SHAP values in polynomial time (O(TLD²) where T = trees, L = leaves, D = depth).
This is orders of magnitude faster than the general KernelSHAP method.

```python
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)
```

### SHAP Plot Types in This Project

1. **Summary Plot (Beeswarm)** — Shows all features sorted by importance. Each dot is one
   applicant. Color indicates feature value (red = high, blue = low). Position on X-axis shows
   SHAP value. This reveals not just *which* features matter but *how* they matter.

2. **Bar Plot (Mean |SHAP|)** — Simple ranking of features by average absolute SHAP contribution.
   Used for global feature importance comparison.

3. **Waterfall Plot** — Shows exactly how one specific applicant's prediction was built up from
   the base value, feature by feature. This is what you'd show a loan applicant to explain
   their decision.

### Three Case Studies

We generate waterfall plots for three representative applicants:

| Case | Profile | What SHAP Shows |
|------|---------|-----------------|
| **Approved (Low Risk)** | High EXT_SOURCE, stable employment, low credit/income ratio | EXT_SOURCE_2/3 strongly push prediction toward "repaid" |
| **Borderline** | Moderate scores, average employment, higher loan amount | Competing positive and negative factors — near threshold |
| **Rejected (High Risk)** | Missing/low EXT_SOURCE, short employment, high debt ratio | Multiple features push prediction toward "default" |

---

## 🖥️ Streamlit Application

### App Architecture

The Streamlit app uses a **multi-page layout** with a shared sidebar navigation. Each page is
a separate Python file in `app/pages/`:

### Page 1: Data Overview (`1_Data_Overview.py`)

5 interactive tabs built with **Plotly** (not Matplotlib — Plotly gives hover, zoom, pan):

| Tab | Content | Technical Details |
|-----|---------|-------------------|
| Target Distribution | Bar + donut chart of default rate | `go.Bar` + `go.Pie` with dark theme |
| Missing Values | Top 25 columns by missing % | Color-scaled by severity using `RdYlGn_r` |
| Correlations | Top positive/negative correlations | Split view with separate bar charts |
| Feature Deep-Dive | Select any feature → histogram by target | `go.Histogram` with overlay mode |
| Data Dictionary | Feature meanings and banking context | Loaded from `data_dictionary.csv` |

### Page 2: Model Performance (`2_Model_Performance.py`)

| Tab | Content | Technical Details |
|-----|---------|-------------------|
| ROC Curves | All 3 models overlaid with AUC in legend | `go.Scatter` with color-coded lines |
| Confusion Matrix | Interactive threshold slider (0.0–1.0) | `go.Heatmap` + real-time metric updates |
| Feature Importance | Top N features bar chart (adjustable) | `go.Bar` with Viridis colorscale |
| Optuna Tuning | Optimization history + param importance | Pre-generated PNG images |

**The threshold slider** is particularly important — in credit risk, the decision threshold is
not always 0.5. Banks choose thresholds based on their **risk appetite**:
- Conservative bank: threshold = 0.3 (reject more, miss fewer defaults)
- Aggressive bank: threshold = 0.6 (approve more, accept some defaults)

### Page 3: Applicant Predictor (`3_Applicant_Predictor.py`) ⭐

**The centrepiece of the project.** A non-technical user inputs applicant details via:
- **Sliders** — Age, external scores, employment years
- **Number inputs** — Income, loan amount, monthly payment
- **Dropdowns** — Gender, education, income type, family status

The app then:
1. Builds a 200+ feature vector (filling missing features with defaults)
2. Runs the LightGBM model → gets default probability
3. Maps probability to 300–850 credit score (via `CreditScoreMapper`)
4. Generates a **score gauge** (Plotly indicator with color-coded risk zones)
5. Computes SHAP values → shows top 10 factors as an interactive bar chart
6. Prints **plain English explanation** of the top 5 factors

---

## 📈 MLflow Experiment Tracking

### What is MLflow?

MLflow is an open-source platform for managing the **ML lifecycle** — experiment tracking,
model packaging, and deployment. In this project, we use it to:

1. **Log parameters** — hyperparameters for each model training run
2. **Log metrics** — AUC per fold + mean AUC
3. **Log artifacts** — feature importance CSVs, model files, plots
4. **Model Registry** — register the best model with a name + version

### How It's Used

```python
mlflow.set_experiment("Credit_Risk_Scorecard")

with mlflow.start_run(run_name="LightGBM_Optuna_Best"):
    mlflow.log_params(best_params)            # All hyperparameters
    mlflow.log_metric("mean_auc", 0.78)       # Overall performance
    mlflow.log_metric("auc_fold_1", 0.779)    # Per-fold detail
    mlflow.lightgbm.log_model(model, "model", # Save model artifact
                               registered_model_name="credit_risk_lgbm")
```

### Starting the UI
```bash
mlflow ui --port 5000
# Open http://localhost:5000 — see all experiments, compare runs, view artifacts
```

The MLflow UI lets you **compare all runs side-by-side**, sort by AUC, and drill into any
experiment to see parameters, metrics, and artifact files.

### Model Registry in Streamlit

The Streamlit app tries to load the model from MLflow's model registry first:
```python
model = mlflow.lightgbm.load_model("models:/credit_risk_lgbm/latest")
```
This shows you understand **production model management** — in a real company, models are
versioned and promoted through stages (Staging → Production → Archived).

---

## 🏆 Model Performance & Results

| Model | Mean ROC-AUC | Std | Key Characteristic |
|-------|-------------|-----|-------------------|
| Logistic Regression | ~0.74 | ±0.003 | Linear baseline – the "floor" to beat |
| LightGBM (Default) | ~0.77 | ±0.004 | Non-linear boost with default hyperparameters |
| **LightGBM (Tuned)** | **~0.78** | **±0.003** | **Best model** — 50-trial Optuna optimization |
| WoE Scorecard | ~0.75 | ±0.003 | Fully interpretable — regulatory standard |

**Context:** The Kaggle competition's public leaderboard top entry achieved ~0.80 AUC. Our 0.78
with a clean, interpretable pipeline (not a 10-model ensemble) is a strong result that any
credit risk team would be comfortable deploying.

### Why AUC and Not Accuracy?

| Metric | Value | Why It's Misleading/Useful |
|--------|-------|--------------------------|
| Accuracy | ~92% | Predicting "no default" for everyone gives 91.9% — useless |
| **ROC-AUC** | **~0.78** | Measures ranking ability — "Can the model rank defaulters above non-defaulters?" |
| Precision | Varies | What fraction of predicted defaults are actual defaults? |
| Recall | Varies | What fraction of actual defaults did we catch? |

ROC-AUC is **threshold-independent** — it evaluates the model's ability to separate the two classes
across ALL possible thresholds. This makes it the standard metric in credit risk.

---

## 🛠️ Technology Stack Explained

### Core Libraries

| Library | Version | Role | Why This Library? |
|---------|---------|------|-------------------|
| **pandas** | ≥2.0 | Data manipulation | Industry standard for tabular data. Used for loading CSVs, merging tables, aggregations, and feature engineering. |
| **numpy** | ≥1.24 | Numerical computing | Foundation for array operations, mathematics, and random number generation. Used by every other library. |
| **scikit-learn** | ≥1.3 | ML fundamentals | Provides `LogisticRegression`, `StandardScaler`, `SimpleImputer`, `StratifiedKFold`, and all evaluation metrics (ROC-AUC, confusion matrix, etc.). |
| **LightGBM** | ≥4.0 | Gradient boosting | Microsoft's GBDT implementation. Faster and often more accurate than XGBoost for tabular data. Handles NaN natively. |
| **XGBoost** | ≥2.0 | Gradient boosting (alt) | Available as an alternative. Historically the gold standard before LightGBM. |
| **SHAP** | ≥0.42 | Model explainability | Unified approach to feature importance using Shapley values from game theory. Provides TreeExplainer for fast computation on tree models. |
| **MLflow** | ≥2.8 | Experiment tracking | Open-source MLOps platform. Logs parameters, metrics, and models. Provides a web UI for experiment comparison and a model registry for versioning. |
| **Optuna** | ≥3.4 | Hyperparameter tuning | Bayesian optimization framework using TPE (Tree-structured Parzen Estimator). More efficient than grid search or random search. |
| **optbinning** | ≥0.19 | WoE binning | Specialized library for optimal binning of features using CART-based algorithms. Computes WoE and IV automatically. Used in banking. |

### Visualization

| Library | Role | Why? |
|---------|------|------|
| **matplotlib** | Static plots | Backend for SHAP plots and report charts. Matplotlib is required by SHAP. |
| **seaborn** | Statistical plots | High-level wrapper over matplotlib. Used for heatmaps, distribution plots. |
| **Plotly** | Interactive plots | Used in Streamlit app for hover tooltips, zoom, pan. Produces richer UX than static images. |

### Application & Reporting

| Library | Role | Why? |
|---------|------|------|
| **Streamlit** | Web application | Python-first framework for building data apps. No HTML/CSS/JS needed. Supports multi-page layouts, sliders, and real-time interaction. |
| **fpdf2** | PDF generation | Pure Python PDF creator. Used to generate the 2-page analyst report programmatically with tables, sections, and formatting. |
| **joblib** | Model serialization | Faster than pickle for large numpy arrays. Used to save/load sklearn pipelines and LightGBM models. |

---

## 🚀 How to Run Locally

### Prerequisites
- Python 3.10 or higher (3.11 or 3.12 recommended for best compatibility)
- 8+ GB RAM (the feature pipeline is memory-optimized but the raw data is ~2.7 GB)
- ~5 GB free disk space

### Step 1: Clone & Create Virtual Environment
```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-scorecard.git
cd credit-risk-scorecard

# Create isolated virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate          # Windows (PowerShell)
# source venv/bin/activate     # macOS / Linux

# Install all dependencies
pip install -r requirements.txt
```

### Step 2: Download the Dataset
1. Go to [Kaggle: Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data)
2. Sign in to Kaggle (free account required)
3. Download all CSV files (~700 MB zipped)
4. Extract and place them in `data/raw/`:
```
data/raw/
├── application_train.csv       (REQUIRED)
├── application_test.csv        (optional — only for Kaggle submission)
├── bureau.csv                  (recommended)
├── bureau_balance.csv          (recommended)
├── previous_application.csv    (recommended)
├── POS_CASH_balance.csv        (optional)
├── credit_card_balance.csv     (optional)
└── installments_payments.csv   (optional)
```

### Step 3: Run the Pipeline (Step by Step)
```bash
# Step 1: Exploratory Data Analysis — generates all EDA charts
python notebooks/01_eda.py

# Step 2: Feature Engineering — processes 7 tables → 200+ features
python notebooks/02_feature_engineering.py

# Step 3: Model Training — LR + LightGBM + Optuna (this takes 30-60 min)
python notebooks/03_modeling.py

# Step 4: SHAP Analysis + WoE Scorecard
python notebooks/04_shap_analysis.py

# Step 5: Generate PDF Report
python -m src.report
```

Or run everything at once:
```bash
python run_pipeline.py
```

### Step 4: Start MLflow UI (Optional)
```bash
mlflow ui --port 5000
# Open http://localhost:5000 in your browser
```

### Step 5: Launch the Streamlit App
```bash
streamlit run app/app.py
# Open http://localhost:8501 in your browser
```

---

## 💡 Key Learnings & Design Decisions

### 1. Python Scripts Over Jupyter Notebooks
The `notebooks/` folder contains `.py` files, not `.ipynb`. This is intentional:
- **Reproducibility** — scripts can be run from the command line without a Jupyter server.
- **Git-friendly** — `.py` files produce clean diffs; `.ipynb` files are JSON blobs.
- **CI/CD compatible** — can be automated in a pipeline.

### 2. Memory Optimization is Non-Negotiable
The raw dataset is 2.7 GB. Without `reduce_memory()`, the merged DataFrame would exceed 16 GB.
Downcasting int64 → int8 and float64 → float32 reduces memory by 50–70%. This is a standard
production practice at companies like Shopify, Uber, and Bloomberg.

### 3. Feature Engineering > Model Tuning
The jump from Logistic Regression (0.74) to LightGBM-default (0.77) is **mostly due to
non-linear modeling**. The Optuna tuning only adds +0.01. But good feature engineering (ratio
features, missing flags, bureau aggregations) contributes the bulk of performance. This is
the universal truth in ML — **features matter more than algorithms**.

### 4. Document Everything
Every engineered feature is documented in `feature_documentation.csv`. The IV table shows
which features are useful. The SHAP plots confirm the model learned the right signals. This
documentation is what separates a student project from an industry project.

### 5. Scorecard for Regulatory Compliance
The LightGBM model is a "black box" — it's accurate but hard to audit. The WoE scorecard
sacrifices ~3% AUC for complete transparency. In regulated industries (banking, insurance,
healthcare), this tradeoff is **mandatory**, not optional.

---

## ⚠️ Limitations & Future Work

### Limitations

| Limitation | Impact | Mitigation |
|-----------|--------|------------|
| **Selection bias** | Model only sees approved applicants — rejected applicants' outcomes are unknown | Implement reject inference (e.g., parceling) |
| **Temporal drift** | Trained on historical data — borrower behavior changes over time | Add model monitoring + drift detection |
| **EXT_SOURCE opacity** | The strongest features are black-box bureau scores we can't audit | Document dependency; add fallback without EXT_SOURCE |
| **Static features** | No time-series from balance tables (uses aggregations only) | Add rolling-window features (3mo, 6mo, 12mo trends) |
| **Single institution** | Trained on Home Credit data — may not transfer to other lenders | Retrain on target institution's data before deployment |

### Future Enhancements

1. **Reject Inference** — Correct for selection bias by imputing outcomes for rejected applicants
   using probabilistic methods (parceling, augmentation).
2. **Time-Series Features** — Use recurrent patterns from `POS_CASH_balance` and
   `credit_card_balance` (e.g., utilization trend over 6 months).
3. **Fairness Analysis** — Check for discriminatory bias across gender, age, and income groups
   using equalized odds and demographic parity metrics.
4. **FastAPI Deployment** — Wrap the model in a REST API with sub-100ms latency for real-time
   scoring in production systems.
5. **Model Monitoring** — Track prediction distribution drift, feature drift, and concept drift
   using tools like Evidently AI or Whylabs.
6. **A/B Testing Framework** — Compare scorecard vs LightGBM decisions on live traffic to
   measure real-world business impact.

---

## 📝 Resume Bullet Points

```
Credit Risk Scorecard with Explainability | Python, LightGBM, SHAP, MLflow, Streamlit
─────────────────────────────────────────────────────────────────────────────────────────
• Built end-to-end credit scoring pipeline on 300K+ loan applications (Home Credit dataset)
  with feature engineering across 7 relational tables, producing 200+ predictive features
• Achieved ROC-AUC of 0.78 using LightGBM with 50-trial Optuna Bayesian hyperparameter
  optimization; tracked all experiments via MLflow with model registry
• Implemented regulatory-grade WoE scorecard (optbinning) mapping predictions to 300–850
  credit score scale with Information Value-based feature selection
• Built interactive Streamlit app with SHAP-powered waterfall explanations for individual
  credit decisions — deployed live at [your-streamlit-url]
```

---

## 🙏 Acknowledgments

- **Home Credit Group** for releasing the dataset via Kaggle
- **Scott Lundberg** (Microsoft) for creating the SHAP library
- **Guolin Ke et al.** (Microsoft Research) for LightGBM
- **Takuya Akiba et al.** (Preferred Networks) for Optuna
- The open-source community for scikit-learn, MLflow, Streamlit, and all supporting libraries

---

## 📄 License

This project is for **educational and portfolio purposes**. The dataset is provided by
Home Credit Group via the [Kaggle competition license](https://www.kaggle.com/c/home-credit-default-risk/rules).

---

**Built by [Your Name]** | [LinkedIn](#) | [GitHub](#) | [Live App](#)
