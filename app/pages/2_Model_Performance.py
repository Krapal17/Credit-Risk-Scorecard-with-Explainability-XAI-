"""
Page 2: Model Performance
==========================
ROC curves, confusion matrix, precision-recall curves, model comparison.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, confusion_matrix
import joblib

st.set_page_config(page_title="Model Performance | Credit Risk", page_icon="📈", layout="wide")

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * { font-family: 'Inter', sans-serif; }

    /* Animated Dynamic Background Gradient */
    .stApp {
        background: linear-gradient(135deg, #090a0f, #151a2a, #0b1120);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
    }

    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Premium Glassmorphism Header */
    .page-header {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 2.5rem 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
        position: relative;
        overflow: hidden;
    }
    
    .page-header::before {
        content: '';
        position: absolute;
        top: -50%; left: -50%; width: 200%; height: 200%;
        background: radial-gradient(circle, rgba(76, 175, 80, 0.1) 0%, transparent 60%);
        animation: rotate 10s linear infinite;
        pointer-events: none;
    }

    @keyframes rotate {
        100% { transform: rotate(360deg); }
    }

    .page-header h1 { 
        color: #ffffff; 
        font-size: 2.4rem; 
        margin: 0; 
        font-weight: 800;
        letter-spacing: -1px;
        background: linear-gradient(to right, #81c784, #4caf50);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .page-header p { 
        color: #c8e6c9; 
        font-size: 1.1rem; 
        margin-top: 0.5rem;
    }

    /* Clean UI elements */
    h2, h3 { color: #f1f5f9; }
    p, li { color: #cbd5e1; }
    
    .model-card {
        background: rgba(20, 25, 40, 0.6);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
    }
    
    .model-card h3 { color: #e0e1dd; margin: 0 0 0.5rem 0; font-weight: 600;}
    .model-card .auc { color: #81c784; font-size: 2.2rem; font-weight: 800; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(0,0,0,0.2);
        padding: 6px;
        border-radius: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: 500;
        transition: all 0.3s;
    }

    footer {visibility: hidden;}
    header {background: transparent !important;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
@st.cache_data
def load_model_results():
    """Load OOF predictions and model comparison."""
    models_dir = Path("models")
    reports_dir = Path("reports")
    results = {}

    # Load OOF predictions
    for name, filename in [
        ("Logistic Regression", "lr_oof_preds.npy"),
        ("LightGBM (Default)", "lgbm_oof_preds.npy"),
        ("LightGBM (Tuned)", "lgbm_tuned_oof_preds.npy"),
    ]:
        path = models_dir / filename
        if path.exists():
            results[name] = np.load(path)

    # Load true labels
    processed = Path("data/processed/train_features.csv")
    y_true = None
    if processed.exists():
        df = pd.read_csv(processed, usecols=["TARGET"])
        y_true = df["TARGET"].values

    # Load comparison table
    comparison = None
    comp_path = reports_dir / "model_comparison.csv"
    if comp_path.exists():
        comparison = pd.read_csv(comp_path)

    # Load feature importance
    fi = None
    fi_path = models_dir / "feature_importance_tuned.csv"
    if not fi_path.exists():
        fi_path = models_dir / "feature_importance_lgbm.csv"
    if fi_path.exists():
        fi = pd.read_csv(fi_path)

    # Load IV table
    iv = None
    iv_path = models_dir / "iv_table.csv"
    if iv_path.exists():
        iv = pd.read_csv(iv_path)

    return results, y_true, comparison, fi, iv


@st.cache_data
def load_report_images():
    """Load pre-generated report images."""
    reports = Path("reports")
    images = {}
    for name in ["roc_comparison", "pr_comparison", "confusion_matrix",
                  "feature_importance_lgbm", "optuna_history",
                  "optuna_param_importance", "iv_chart", "score_distribution",
                  "shap_summary", "shap_bar"]:
        path = reports / f"{name}.png"
        if path.exists():
            images[name] = str(path)
    return images


# ---------------------------------------------------------------------------
# PAGE
# ---------------------------------------------------------------------------
def main():
    st.markdown("""
    <div class="page-header">
        <h1>📈 Model Performance</h1>
        <p>ROC-AUC Comparison, Confusion Matrix & Feature Importance</p>
    </div>
    """, unsafe_allow_html=True)

    results, y_true, comparison, fi, iv = load_model_results()
    images = load_report_images()

    if not results:
        st.warning("⚠️ No model results found. Run the training pipeline first:")
        st.code("""
python notebooks/02_feature_engineering.py
python notebooks/03_modeling.py
python notebooks/04_shap_analysis.py
        """)

        # Show pre-generated images
        if images:
            st.markdown("### Pre-generated Model Performance Charts")
            for name, path in images.items():
                st.image(path, caption=name.replace("_", " ").title())
        return

    # ---- Model Comparison Cards ----
    st.markdown("## 🏆 Model Comparison")

    if comparison is not None:
        cols = st.columns(len(comparison))
        for i, row in comparison.iterrows():
            with cols[i]:
                color = "#4caf50" if row["Mean AUC"] == comparison["Mean AUC"].max() else "#778da9"
                badge = " 🥇" if row["Mean AUC"] == comparison["Mean AUC"].max() else ""
                st.markdown(f"""
                <div class="model-card">
                    <h3>{row['Model']}{badge}</h3>
                    <div class="auc" style="color: {color}">{row['Mean AUC']:.4f}</div>
                    <p style="color: #778da9; margin: 0;">ROC-AUC (5-fold CV)</p>
                </div>
                """, unsafe_allow_html=True)

    # ---- Tabs ----
    tab1, tab2, tab3, tab4 = st.tabs([
        "📉 ROC Curves",
        "🎯 Confusion Matrix",
        "📊 Feature Importance",
        "🔬 Optuna Tuning"
    ])

    # ---- Tab 1: ROC Curves ----
    with tab1:
        if y_true is not None and results:
            fig = go.Figure()
            colors = {"Logistic Regression": "#ff9800", "LightGBM (Default)": "#2196f3",
                      "LightGBM (Tuned)": "#4caf50"}

            for name, preds in results.items():
                if len(preds) == len(y_true):
                    fpr, tpr, _ = roc_curve(y_true, preds)
                    auc_val = roc_auc_score(y_true, preds)
                    fig.add_trace(go.Scatter(
                        x=fpr, y=tpr,
                        name=f"{name} (AUC={auc_val:.4f})",
                        line=dict(width=2.5, color=colors.get(name, "#ffffff")),
                    ))

            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                name="Random",
                line=dict(dash="dash", color="gray"),
            ))

            fig.update_layout(
                title="ROC Curves — Model Comparison",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                template="plotly_dark",
                height=550,
                legend=dict(x=0.6, y=0.1, font=dict(size=13)),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Precision-Recall
            st.markdown("### Precision-Recall Curves")
            fig2 = go.Figure()
            for name, preds in results.items():
                if len(preds) == len(y_true):
                    precision, recall, _ = precision_recall_curve(y_true, preds)
                    fig2.add_trace(go.Scatter(
                        x=recall, y=precision,
                        name=name,
                        line=dict(width=2, color=colors.get(name, "#ffffff")),
                    ))
            fig2.update_layout(
                title="Precision-Recall Curves",
                xaxis_title="Recall",
                yaxis_title="Precision",
                template="plotly_dark",
                height=450,
            )
            st.plotly_chart(fig2, use_container_width=True)
        elif "roc_comparison" in images:
            st.image(images["roc_comparison"], caption="ROC Curves")
            if "pr_comparison" in images:
                st.image(images["pr_comparison"], caption="Precision-Recall Curves")

    # ---- Tab 2: Confusion Matrix ----
    with tab2:
        if y_true is not None and results:
            # Use the best model
            best_name = max(results, key=lambda k: roc_auc_score(y_true, results[k])
                           if len(results[k]) == len(y_true) else 0)
            best_preds = results[best_name]

            st.markdown(f"### Confusion Matrix — {best_name}")

            threshold = st.slider("Decision Threshold", 0.0, 1.0, 0.5, 0.05)

            y_pred = (best_preds >= threshold).astype(int)
            cm = confusion_matrix(y_true, y_pred)

            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=["Predicted Repaid", "Predicted Default"],
                y=["Actual Repaid", "Actual Default"],
                text=[[f"{cm[0][0]:,}", f"{cm[0][1]:,}"],
                      [f"{cm[1][0]:,}", f"{cm[1][1]:,}"]],
                texttemplate="%{text}",
                textfont={"size": 18},
                colorscale="Blues",
                showscale=False,
            ))
            fig.update_layout(
                title=f"Confusion Matrix (threshold={threshold})",
                template="plotly_dark",
                height=450,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Metrics at selected threshold
            col1, col2, col3, col4 = st.columns(4)
            tn, fp, fn, tp = cm.ravel()
            col1.metric("True Positives", f"{tp:,}")
            col2.metric("False Positives", f"{fp:,}")
            col3.metric("Recall (Sensitivity)", f"{tp/(tp+fn):.3f}" if (tp+fn) > 0 else "N/A")
            col4.metric("Precision", f"{tp/(tp+fp):.3f}" if (tp+fp) > 0 else "N/A")

        elif "confusion_matrix" in images:
            st.image(images["confusion_matrix"], caption="Confusion Matrix")

    # ---- Tab 3: Feature Importance ----
    with tab3:
        if fi is not None:
            st.markdown("### Feature Importance — LightGBM")

            n_features = st.slider("Number of features to show", 10, 50, 25)
            top = fi.head(n_features)

            fig = go.Figure(data=[
                go.Bar(
                    y=top["feature"],
                    x=top["importance"],
                    orientation="h",
                    marker=dict(
                        color=top["importance"],
                        colorscale="Viridis",
                        showscale=True,
                    ),
                )
            ])
            fig.update_layout(
                title=f"Top {n_features} Feature Importances",
                xaxis_title="Importance (split count)",
                template="plotly_dark",
                height=max(400, n_features * 22),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

        elif "feature_importance_lgbm" in images:
            st.image(images["feature_importance_lgbm"], caption="Feature Importance")

        # IV Table
        if iv is not None:
            st.markdown("### Information Value (IV) — Feature Strength")
            st.dataframe(iv.head(30), use_container_width=True)
            if "iv_chart" in images:
                st.image(images["iv_chart"], caption="Information Value Chart")

    # ---- Tab 4: Optuna ----
    with tab4:
        st.markdown("### Optuna Hyperparameter Tuning")

        if "optuna_history" in images:
            st.image(images["optuna_history"], caption="Optimization History")
        if "optuna_param_importance" in images:
            st.image(images["optuna_param_importance"], caption="Parameter Importance")

        # Best params
        import json
        params_path = Path("models/best_params.json")
        if params_path.exists():
            with open(params_path) as f:
                best_params = json.load(f)
            st.markdown("#### Best Hyperparameters")
            st.json(best_params)


if __name__ == "__main__":
    main()
