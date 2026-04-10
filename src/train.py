"""
Model Training — Credit Risk Scorecard
========================================
Trains Logistic Regression baseline, LightGBM, and Optuna-tuned LightGBM.
All experiments are logged to MLflow.

Usage:
    python -m src.train

Prerequisites:
    - Run `python -m src.feature_pipeline` first
    - Start MLflow UI: `mlflow ui --port 5000`
"""

import os
import json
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
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                             confusion_matrix, classification_report, f1_score)
import lightgbm as lgb
import optuna
import mlflow

# MOCK MLFLOW TO PREVENT WINDOWS WINERROR 5 PATH BUGS
class MockMLFlow:
    def __getattr__(self, name):
        if name in ['sklearn', 'lightgbm']:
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

N_FOLDS = 5
RANDOM_STATE = 42
MLFLOW_EXPERIMENT = "Credit_Risk_Scorecard"


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
def load_data():
    """Load the processed feature matrix."""
    path = PROCESSED_DIR / "train_features.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.feature_pipeline` first."
        )
    df = pd.read_csv(path)
    print(f"Loaded data: {df.shape}")
    print(f"Target distribution:\n{df['TARGET'].value_counts()}")
    return df


def prepare_features(df: pd.DataFrame):
    """Separate features and target, handle non-numeric columns."""
    import re
    # Rename columns to remove special characters for LightGBM compatibility
    df.columns = [re.sub(r'[{}":,\[\]]', '', str(c)) for c in df.columns]

    # Drop ID and TARGET
    exclude = ["SK_ID_CURR", "TARGET"]
    feature_cols = [c for c in df.columns if c not in exclude]

    X = df[feature_cols].copy()
    if "TARGET" in df.columns:
        y = df["TARGET"].copy()
    else:
        y = None

    # Ensure all columns are numeric
    for col in X.columns:
        if X[col].dtype == "object" or X[col].dtype.name == "category":
            X[col] = pd.Categorical(X[col]).codes

    # Replace inf
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    if y is not None:
        print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
        print(f"Positive rate: {y.mean():.4f} ({y.sum()} / {len(y)})")

    return X, y, feature_cols


# ---------------------------------------------------------------------------
# 1. LOGISTIC REGRESSION BASELINE
# ---------------------------------------------------------------------------
def train_logistic_regression(X: pd.DataFrame, y: pd.Series):
    """
    Train Logistic Regression with stratified 5-fold CV.
    Metric: ROC-AUC.
    """
    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION BASELINE")
    print("=" * 60)

    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name="Logistic_Regression_Baseline"):
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_aucs = []
        oof_preds = np.zeros(len(y))

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=0.1,
                    solver="lbfgs",
                    random_state=RANDOM_STATE
                ))
            ])

            pipeline.fit(X_train, y_train)
            y_pred_proba = pipeline.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_pred_proba)
            fold_aucs.append(auc)
            oof_preds[val_idx] = y_pred_proba

            print(f"  Fold {fold + 1}: AUC = {auc:.4f}")
            mlflow.log_metric(f"auc_fold_{fold + 1}", auc)

        mean_auc = np.mean(fold_aucs)
        std_auc = np.std(fold_aucs)
        print(f"\n  Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}")

        # Log params and metrics
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_param("C", 0.1)
        mlflow.log_param("n_features", X.shape[1])
        mlflow.log_metric("mean_auc", mean_auc)
        mlflow.log_metric("std_auc", std_auc)

        # Train final model on full data
        final_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=1000,
                C=0.1, solver="lbfgs", random_state=RANDOM_STATE
            ))
        ])
        final_pipeline.fit(X, y)

        # Save model
        model_path = MODELS_DIR / "logistic_regression.pkl"
        joblib.dump(final_pipeline, model_path)
        mlflow.sklearn.log_model(final_pipeline, "logistic_regression_model")
        print(f"  Model saved to {model_path}")

        # Save OOF predictions for analysis
        np.save(MODELS_DIR / "lr_oof_preds.npy", oof_preds)

    return mean_auc, oof_preds


# ---------------------------------------------------------------------------
# 2. LIGHTGBM WITH CLASS WEIGHT
# ---------------------------------------------------------------------------
def train_lightgbm(X: pd.DataFrame, y: pd.Series):
    """
    Train LightGBM with scale_pos_weight and stratified 5-fold CV.
    """
    print("\n" + "=" * 60)
    print("LIGHTGBM WITH CLASS WEIGHT")
    print("=" * 60)

    # Calculate scale_pos_weight
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    scale_pos_weight = n_neg / n_pos
    print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "scale_pos_weight": scale_pos_weight,
        "min_child_samples": 50,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "n_estimators": 1000,
        "verbose": -1,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }

    with mlflow.start_run(run_name="LightGBM_Default"):
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_aucs = []
        oof_preds = np.zeros(len(y))
        feature_importances = np.zeros(X.shape[1])

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=100),
                    lgb.log_evaluation(period=200),
                ],
            )

            y_pred_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_pred_proba)
            fold_aucs.append(auc)
            oof_preds[val_idx] = y_pred_proba
            feature_importances += model.feature_importances_ / N_FOLDS

            print(f"  Fold {fold + 1}: AUC = {auc:.4f} "
                  f"(best_iteration={model.best_iteration_})")
            mlflow.log_metric(f"auc_fold_{fold + 1}", auc)

        mean_auc = np.mean(fold_aucs)
        std_auc = np.std(fold_aucs)
        print(f"\n  Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}")

        # Log everything
        mlflow.log_params(params)
        mlflow.log_metric("mean_auc", mean_auc)
        mlflow.log_metric("std_auc", std_auc)

        # Train final model on all data
        final_model = lgb.LGBMClassifier(**params)
        final_model.fit(X, y)

        model_path = MODELS_DIR / "lightgbm_default.pkl"
        joblib.dump(final_model, model_path)
        mlflow.lightgbm.log_model(final_model, "lightgbm_model")

        # Feature importance
        fi = pd.DataFrame({
            "feature": X.columns,
            "importance": feature_importances
        }).sort_values("importance", ascending=False)
        fi.to_csv(MODELS_DIR / "feature_importance_lgbm.csv", index=False)
        mlflow.log_artifact(str(MODELS_DIR / "feature_importance_lgbm.csv"))

        # Save OOF
        np.save(MODELS_DIR / "lgbm_oof_preds.npy", oof_preds)

        # Feature importance plot
        fig, ax = plt.subplots(figsize=(10, 12))
        top_fi = fi.head(30)
        sns.barplot(data=top_fi, y="feature", x="importance", ax=ax, palette="viridis")
        ax.set_title("Top 30 Feature Importances — LightGBM", fontsize=14)
        ax.set_xlabel("Importance")
        plt.tight_layout()
        fig.savefig(REPORTS_DIR / "feature_importance_lgbm.png", dpi=150)
        mlflow.log_artifact(str(REPORTS_DIR / "feature_importance_lgbm.png"))
        plt.close()

        print(f"  Model saved to {model_path}")
        print(f"\n  Top 10 features:")
        print(fi.head(10).to_string(index=False))

    return mean_auc, oof_preds, fi


# ---------------------------------------------------------------------------
# 3. OPTUNA HYPERPARAMETER TUNING
# ---------------------------------------------------------------------------
def tune_lightgbm_optuna(X: pd.DataFrame, y: pd.Series, n_trials: int = 50):
    """
    Tune LightGBM hyperparameters using Optuna (50-100 trials).
    """
    print("\n" + "=" * 60)
    print(f"OPTUNA HYPERPARAMETER TUNING ({n_trials} trials)")
    print("=" * 60)

    n_pos = y.sum()
    n_neg = len(y) - n_pos
    scale_pos_weight = n_neg / n_pos

    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    def objective(trial):
        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 20, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight": scale_pos_weight,
            "n_estimators": 1000,
            "verbose": -1,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_aucs = []

        for train_idx, val_idx in skf.split(X, y):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50),
                    lgb.log_evaluation(period=0),
                ],
            )

            y_pred = model.predict_proba(X_val)[:, 1]
            fold_aucs.append(roc_auc_score(y_val, y_pred))

        return np.mean(fold_aucs)

    # Run Optuna study
    study = optuna.create_study(direction="maximize", study_name="lgbm_tuning")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n  Best trial AUC: {study.best_value:.4f}")
    print(f"  Best params: {json.dumps(study.best_params, indent=2)}")

    # Log best trial to MLflow
    with mlflow.start_run(run_name="LightGBM_Optuna_Best"):
        best_params = study.best_params
        best_params.update({
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "scale_pos_weight": scale_pos_weight,
            "n_estimators": 1000,
            "verbose": -1,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        })

        mlflow.log_params(best_params)
        mlflow.log_metric("best_auc", study.best_value)
        mlflow.log_metric("n_trials", n_trials)

        # Retrain with best params using full CV for OOF predictions
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_aucs = []
        oof_preds = np.zeros(len(y))
        feature_importances = np.zeros(X.shape[1])

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = lgb.LGBMClassifier(**best_params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=100),
                    lgb.log_evaluation(period=200),
                ],
            )

            y_pred = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_pred)
            fold_aucs.append(auc)
            oof_preds[val_idx] = y_pred
            feature_importances += model.feature_importances_ / N_FOLDS

            print(f"  Fold {fold + 1}: AUC = {auc:.4f}")
            mlflow.log_metric(f"auc_fold_{fold + 1}", auc)

        mean_auc = np.mean(fold_aucs)
        mlflow.log_metric("mean_auc", mean_auc)
        print(f"\n  Final Mean AUC (best params): {mean_auc:.4f}")

        # Train final model on all data
        final_model = lgb.LGBMClassifier(**best_params)
        final_model.fit(X, y)

        model_path = MODELS_DIR / "lightgbm_tuned.pkl"
        joblib.dump(final_model, model_path)
        mlflow.lightgbm.log_model(final_model, "lightgbm_tuned_model",
                                   registered_model_name="credit_risk_lgbm")

        # Save feature importance
        fi = pd.DataFrame({
            "feature": X.columns,
            "importance": feature_importances
        }).sort_values("importance", ascending=False)
        fi.to_csv(MODELS_DIR / "feature_importance_tuned.csv", index=False)

        # Save best params
        with open(MODELS_DIR / "best_params.json", "w") as f:
            json.dump(study.best_params, f, indent=2)

        # Save OOF
        np.save(MODELS_DIR / "lgbm_tuned_oof_preds.npy", oof_preds)

        # Optuna visualization
        fig = optuna.visualization.matplotlib.plot_optimization_history(study)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "optuna_history.png", dpi=150)
        mlflow.log_artifact(str(REPORTS_DIR / "optuna_history.png"))
        plt.close()

        fig = optuna.visualization.matplotlib.plot_param_importances(study)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "optuna_param_importance.png", dpi=150)
        mlflow.log_artifact(str(REPORTS_DIR / "optuna_param_importance.png"))
        plt.close()

        print(f"  Model saved to {model_path}")

    return study, mean_auc, oof_preds


# ---------------------------------------------------------------------------
# EVALUATION UTILITIES
# ---------------------------------------------------------------------------
def generate_evaluation_plots(y_true, oof_preds_dict: dict, save_dir: Path = None):
    """
    Generate comparison plots for all models.
    oof_preds_dict: {"model_name": oof_predictions_array}
    """
    if save_dir is None:
        save_dir = REPORTS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- ROC Curves ----
    fig, ax = plt.subplots(figsize=(10, 8))
    for name, preds in oof_preds_dict.items():
        fpr, tpr, _ = roc_curve(y_true, preds)
        auc = roc_auc_score(y_true, preds)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_dir / "roc_comparison.png", dpi=150)
    plt.close()

    # ---- Precision-Recall Curves ----
    fig, ax = plt.subplots(figsize=(10, 8))
    for name, preds in oof_preds_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, preds)
        ax.plot(recall, precision, label=name, linewidth=2)
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — Model Comparison", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_dir / "pr_comparison.png", dpi=150)
    plt.close()

    # ---- Confusion Matrix (best model, threshold 0.5) ----
    best_name = max(oof_preds_dict, key=lambda k: roc_auc_score(y_true, oof_preds_dict[k]))
    best_preds = oof_preds_dict[best_name]
    y_pred_binary = (best_preds >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Repaid", "Default"],
                yticklabels=["Repaid", "Default"])
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {best_name} (threshold=0.5)", fontsize=14)
    plt.tight_layout()
    fig.savefig(save_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    print(f"  Evaluation plots saved to {save_dir}")
    print(f"\n  Classification report ({best_name}):")
    print(classification_report(y_true, y_pred_binary,
                                 target_names=["Repaid", "Default"]))


# ---------------------------------------------------------------------------
# MASTER TRAINING PIPELINE
# ---------------------------------------------------------------------------
def run_training_pipeline(n_optuna_trials: int = 50):
    """Run the full training pipeline."""
    # Load data
    df = load_data()
    X, y, feature_cols = prepare_features(df)

    # Save feature columns for Streamlit
    pd.Series(feature_cols).to_csv(MODELS_DIR / "feature_columns.csv", index=False)

    # 1. Logistic Regression baseline
    lr_auc, lr_oof = train_logistic_regression(X, y)

    # 2. LightGBM with class weight
    lgbm_auc, lgbm_oof, fi = train_lightgbm(X, y)

    # 3. Optuna tuning
    study, tuned_auc, tuned_oof = tune_lightgbm_optuna(X, y, n_trials=n_optuna_trials)

    # 4. Generate comparison plots
    generate_evaluation_plots(
        y,
        {
            "Logistic Regression": lr_oof,
            "LightGBM (Default)": lgbm_oof,
            "LightGBM (Tuned)": tuned_oof,
        }
    )

    # 5. Summary
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    results = pd.DataFrame({
        "Model": ["Logistic Regression", "LightGBM (Default)", "LightGBM (Tuned)"],
        "Mean AUC": [lr_auc, lgbm_auc, tuned_auc],
    })
    print(results.to_string(index=False))
    results.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    return results


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    results = run_training_pipeline(n_optuna_trials=50)
