"""
Credit Risk Scorecard — Streamlit Application
================================================
Main entry point for the 3-page Streamlit app.

Run:
    streamlit run app/app.py
"""

import streamlit as st
from pathlib import Path

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Scorecard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    * {
        font-family: 'Inter', sans-serif;
    }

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
    .main-header {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 3rem 2rem;
        border-radius: 20px;
        margin-bottom: 3rem;
        text-align: center;
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
        position: relative;
        overflow: hidden;
    }

    .main-header::before {
        content: '';
        position: absolute;
        top: -50%; left: -50%; width: 200%; height: 200%;
        background: radial-gradient(circle, rgba(100,181,246,0.1) 0%, transparent 60%);
        animation: rotate 10s linear infinite;
        pointer-events: none;
    }

    @keyframes rotate {
        100% { transform: rotate(360deg); }
    }

    .main-header h1 {
        color: #ffffff;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -1px;
        background: linear-gradient(to right, #64b5f6, #ba68c8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 4px 20px rgba(100, 181, 246, 0.3);
    }

    .main-header p {
        color: #a0aec0;
        font-size: 1.2rem;
        margin-top: 0.8rem;
        font-weight: 400;
    }

    /* Animated Metric Cards with Glassmorphism */
    .metric-card {
        background: rgba(20, 25, 40, 0.7);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 2rem 1.5rem;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        position: relative;
        overflow: hidden;
    }

    .metric-card::after {
        content: '';
        position: absolute;
        top: 0; left: -100%;
        width: 50%; height: 100%;
        background: linear-gradient(to right, transparent, rgba(255,255,255,0.05), transparent);
        transform: skewX(-20deg);
        transition: 0.5s;
    }

    .metric-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 20px 40px rgba(100, 181, 246, 0.2);
        border-color: rgba(100, 181, 246, 0.3);
    }

    .metric-card:hover::after {
        left: 200%;
    }

    .metric-card h3 {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0.8rem;
    }

    .metric-card .value {
        color: #f8fafc;
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ffffff 0%, #a0aec0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: rgba(11, 16, 30, 0.8) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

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

    /* Clean UI elements */
    h2, h3 { color: #f1f5f9; }
    p, li { color: #cbd5e1; }
    
    footer {visibility: hidden;}
    header {background: transparent !important;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------------------------
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏦 Credit Risk Scorecard</h1>
        <p>End-to-End Credit Scoring Pipeline with Explainability</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("## 🔧 Navigation")
        st.markdown("Use the pages in the sidebar to navigate:")
        st.markdown("""
        - **📊 Data Overview** — EDA charts and data dictionary
        - **📈 Model Performance** — AUC curves, confusion matrix
        - **🎯 Applicant Predictor** — Get a credit score with explanation
        """)

        st.markdown("---")
        st.markdown("### 📋 Project Info")
        st.markdown("""
        - **Dataset**: Home Credit Default Risk
        - **Records**: 307,511 loan applications
        - **Models**: LR · LightGBM · WoE Scorecard
        - **Score Range**: 300–850 (CIBIL-like)
        - **Tracking**: MLflow
        """)

        st.markdown("---")
        st.markdown(
            "Built with ❤️ using Python, LightGBM, SHAP, MLflow & Streamlit"
        )

    # Dashboard overview
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>Total Applications</h3>
            <div class="value">307,511</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>Default Rate</h3>
            <div class="value">~8.1%</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>Features Engineered</h3>
            <div class="value">200+</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3>Score Range</h3>
            <div class="value">300–850</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Architecture overview
    st.markdown("## 🏗️ Pipeline Architecture")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### Data Pipeline
        1. **7 Relational Tables** → Joined on `SK_ID_CURR`
        2. **Feature Engineering** → 200+ features engineered
        3. **WoE Binning** → Regulatory-grade feature transformation
        4. **Missing Value Flags** → `EXT_SOURCE_*_MISSING` binary flags

        ### Models Trained
        | Model | Description |
        |-------|-------------|
        | **Logistic Regression** | Baseline with balanced class weights |
        | **LightGBM** | Gradient boosting with `scale_pos_weight` |
        | **LightGBM (Tuned)** | 50-trial Optuna hyperparameter search |
        | **WoE Scorecard** | Logistic Regression on WoE-transformed features |
        """)

    with col2:
        st.markdown("""
        ### Explainability
        - **SHAP TreeExplainer** → Global & local feature importance
        - **Waterfall plots** → Per-applicant decision explanation
        - **Information Value (IV)** → Feature selection with banking standard

        ### Key Features
        | Feature Type | Examples |
        |-------------|----------|
        | **External Scores** | EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3 |
        | **Financial Ratios** | Credit/Income, Annuity/Income |
        | **Bureau History** | Active loans, overdue amounts |
        | **Previous Apps** | Approval rate, refusal count |
        | **Payment Behavior** | Days past due, payment ratio |
        """)

    # How to use
    st.markdown("---")
    st.markdown("## 🚀 How to Use")
    st.info("""
    **Navigate using the sidebar pages:**

    1. **📊 Data Overview** — Explore EDA visualizations, target distribution, and missing value analysis
    2. **📈 Model Performance** — Compare ROC-AUC curves, view confusion matrices, and see model comparison tables
    3. **🎯 Applicant Predictor** — Enter loan applicant details and get an instant credit score (300-850) with SHAP-based explanation

    The Applicant Predictor is the star of this project — it demonstrates how credit decisions are made and explained.
    """)


if __name__ == "__main__":
    main()
