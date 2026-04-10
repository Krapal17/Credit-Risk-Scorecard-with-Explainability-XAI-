"""
Page 1: Data Overview
======================
EDA visualizations, target distribution, missing values, and data dictionary.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

st.set_page_config(page_title="Data Overview | Credit Risk", page_icon="📊", layout="wide")

# ---------------------------------------------------------------------------
# CUSTOM CSS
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
        background: radial-gradient(circle, rgba(138, 43, 226, 0.1) 0%, transparent 60%);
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
        background: linear-gradient(to right, #ba68c8, #64b5f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .page-header p { 
        color: #a0aec0; 
        font-size: 1.1rem; 
        margin-top: 0.5rem;
    }

    /* Insight Box Glassmorphism */
    .insight-box {
        background: rgba(20, 25, 40, 0.6);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-left: 4px solid #ba68c8;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1.5rem 0;
        color: #f1f5f9;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
        transition: transform 0.3s ease;
    }
    
    .insight-box:hover {
        transform: translateX(5px);
        border-left: 4px solid #64b5f6;
    }

    /* Clean UI elements */
    h2, h3 { color: #f1f5f9; }
    p, li { color: #cbd5e1; }
    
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
def load_raw_data():
    """Load application_train.csv."""
    path = Path("data/raw/application_train.csv")
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_eda_images():
    """Load pre-generated EDA images."""
    reports = Path("reports")
    images = {}
    for name in [
        "eda_target_distribution", "eda_missing_values",
        "eda_correlations", "eda_correlation_heatmap",
        "eda_outlier_distributions", "eda_ext_source",
        "eda_age_analysis", "eda_credit_vs_income",
        "eda_categorical_analysis"
    ]:
        path = reports / f"{name}.png"
        if path.exists():
            images[name] = str(path)
    return images


# ---------------------------------------------------------------------------
# PAGE CONTENT
# ---------------------------------------------------------------------------
def main():
    st.markdown("""
    <div class="page-header">
        <h1>📊 Data Overview</h1>
        <p>Exploratory Data Analysis — Home Credit Default Risk</p>
    </div>
    """, unsafe_allow_html=True)

    df = load_raw_data()
    images = load_eda_images()

    if df is None:
        st.warning("⚠️ `data/raw/application_train.csv` not found. Please download the dataset first.")
        st.markdown("""
        **How to get the data:**
        1. Go to [Kaggle: Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data)
        2. Download all CSV files
        3. Place them in the `data/raw/` folder
        4. Run `python notebooks/01_eda.py` to generate charts
        """)

        # Show pre-generated images if available
        if images:
            st.markdown("### Pre-generated EDA Charts")
            for name, path in images.items():
                st.image(path, caption=name.replace("eda_", "").replace("_", " ").title())
        return

    # ---- Dataset Overview ----
    st.markdown("## 📋 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Features", f"{df.shape[1]}")
    col3.metric("Numeric Features", f"{df.select_dtypes(include=[np.number]).shape[1]}")
    col4.metric("Categorical Features", f"{df.select_dtypes(include=['object']).shape[1]}")

    # ---- Tabs ----
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Target Distribution",
        "❓ Missing Values",
        "📈 Correlations",
        "🔍 Feature Deep-Dive",
        "📖 Data Dictionary"
    ])

    # ---- Tab 1: Target Distribution ----
    with tab1:
        st.markdown("### Target Variable Distribution")

        target_counts = df["TARGET"].value_counts()
        imbalance = target_counts[0] / target_counts[1]

        col1, col2 = st.columns([1, 1])

        with col1:
            fig = go.Figure(data=[
                go.Bar(
                    x=["Repaid (0)", "Default (1)"],
                    y=[target_counts[0], target_counts[1]],
                    marker_color=["#4caf50", "#f44336"],
                    text=[f"{target_counts[0]:,}", f"{target_counts[1]:,}"],
                    textposition="auto",
                    textfont=dict(size=16, color="white"),
                )
            ])
            fig.update_layout(
                title="Loan Repayment Status",
                yaxis_title="Count",
                template="plotly_dark",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure(data=[
                go.Pie(
                    labels=["Repaid", "Default"],
                    values=[target_counts[0], target_counts[1]],
                    marker=dict(colors=["#4caf50", "#f44336"]),
                    hole=0.4,
                    textinfo="percent+label",
                    textfont=dict(size=14),
                )
            ])
            fig.update_layout(
                title=f"Imbalance Ratio: {imbalance:.1f}:1",
                template="plotly_dark",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div class="insight-box">
            <strong>💡 Key Insight:</strong> The target is heavily imbalanced — only
            <strong>{target_counts[1]/len(df)*100:.1f}%</strong> of applications resulted in default.
            This is typical in banking — most loans are repaid. This means we must use
            <strong>ROC-AUC</strong> (not accuracy) as our evaluation metric, and use
            <strong>class weighting</strong> in our models.
        </div>
        """, unsafe_allow_html=True)

    # ---- Tab 2: Missing Values ----
    with tab2:
        st.markdown("### Missing Value Analysis")

        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        missing_df = pd.DataFrame({
            "Feature": missing.index,
            "Missing %": missing_pct.values,
            "Missing Count": missing.values
        }).sort_values("Missing %", ascending=False)
        missing_df = missing_df[missing_df["Missing Count"] > 0]

        col1, col2, col3 = st.columns(3)
        col1.metric("Columns with Missing", len(missing_df))
        col2.metric(">50% Missing", (missing_pct > 50).sum())
        col3.metric(">30% Missing", (missing_pct > 30).sum())

        # Bar chart
        top_miss = missing_df.head(25)
        fig = go.Figure(data=[
            go.Bar(
                y=top_miss["Feature"],
                x=top_miss["Missing %"],
                orientation="h",
                marker=dict(
                    color=top_miss["Missing %"],
                    colorscale="RdYlGn_r",
                    showscale=True,
                    colorbar=dict(title="Missing %"),
                ),
                text=top_miss["Missing %"].apply(lambda x: f"{x:.1f}%"),
                textposition="auto",
            )
        ])
        fig.update_layout(
            title="Top 25 Columns by Missing Value Percentage",
            xaxis_title="Missing %",
            template="plotly_dark",
            height=600,
            yaxis=dict(autorange="reversed"),
        )
        fig.add_vline(x=50, line_dash="dash", line_color="red", annotation_text="50%")
        st.plotly_chart(fig, use_container_width=True)

        # Table
        with st.expander("📄 Full Missing Value Table"):
            st.dataframe(missing_df, use_container_width=True, height=400)

    # ---- Tab 3: Correlations ----
    with tab3:
        st.markdown("### Feature Correlations with Target")

        numeric_df = df.select_dtypes(include=[np.number])
        if "TARGET" in numeric_df.columns:
            corr = numeric_df.corr()["TARGET"].drop("TARGET").sort_values()

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Top Negative Correlations (Lower Risk)")
                top_neg = corr.head(10)
                fig = go.Figure(data=[
                    go.Bar(
                        y=top_neg.index,
                        x=top_neg.values,
                        orientation="h",
                        marker_color="#2196f3",
                    )
                ])
                fig.update_layout(template="plotly_dark", height=400,
                                  xaxis_title="Correlation")
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("#### Top Positive Correlations (Higher Risk)")
                top_pos = corr.tail(10)
                fig = go.Figure(data=[
                    go.Bar(
                        y=top_pos.index,
                        x=top_pos.values,
                        orientation="h",
                        marker_color="#f44336",
                    )
                ])
                fig.update_layout(template="plotly_dark", height=400,
                                  xaxis_title="Correlation")
                st.plotly_chart(fig, use_container_width=True)

            # Show heatmap image if available
            if "eda_correlation_heatmap" in images:
                st.image(images["eda_correlation_heatmap"],
                         caption="Correlation Heatmap — Key Features")

    # ---- Tab 4: Feature Deep Dive ----
    with tab4:
        st.markdown("### Feature Deep-Dive")

        feature_choice = st.selectbox(
            "Select a feature to explore:",
            ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
             "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY",
             "DAYS_BIRTH", "DAYS_EMPLOYED", "CNT_CHILDREN"]
        )

        if feature_choice in df.columns:
            col1, col2 = st.columns(2)

            with col1:
                fig = go.Figure()
                for target, color, name in [(0, "#4caf50", "Repaid"), (1, "#f44336", "Default")]:
                    data = df[df["TARGET"] == target][feature_choice].dropna()
                    if feature_choice == "DAYS_EMPLOYED":
                        data = data[data != 365243]
                    fig.add_trace(go.Histogram(
                        x=data, name=name, marker_color=color,
                        opacity=0.6, nbinsx=50,
                    ))
                fig.update_layout(
                    title=f"{feature_choice} Distribution by Target",
                    barmode="overlay",
                    template="plotly_dark",
                    height=400,
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                stats = df[feature_choice].describe()
                st.markdown(f"#### Statistics for `{feature_choice}`")
                st.dataframe(stats.to_frame("Value").round(2))

                if feature_choice == "DAYS_EMPLOYED":
                    anomaly = (df["DAYS_EMPLOYED"] == 365243).sum()
                    st.warning(f"⚠️ {anomaly:,} records have anomalous value 365243 "
                              f"({anomaly/len(df)*100:.1f}%)")

    # ---- Tab 5: Data Dictionary ----
    with tab5:
        st.markdown("### Data Dictionary — Key Features")

        dict_path = Path("reports/data_dictionary.csv")
        if dict_path.exists():
            data_dict = pd.read_csv(dict_path)
            st.dataframe(data_dict, use_container_width=True, height=500)
        else:
            st.markdown("""
            | Feature | Type | Description | Banking Context |
            |---------|------|-------------|-----------------|
            | `TARGET` | Binary | 1=default, 0=repaid | Payment difficulty indicator |
            | `AMT_CREDIT` | Float | Loan amount | Total credit extended |
            | `AMT_INCOME_TOTAL` | Float | Annual income | Used for DTI ratio |
            | `AMT_ANNUITY` | Float | Monthly payment | Fixed repayment |
            | `EXT_SOURCE_1/2/3` | Float (0-1) | External scores | Bureau risk scores — strongest predictors |
            | `DAYS_BIRTH` | Neg int | Days to birth | Age = -DAYS_BIRTH/365 |
            | `DAYS_EMPLOYED` | Neg int | Days to employment start | Stability; 365243 = anomaly |
            | `CODE_GENDER` | Cat | M/F | Females have lower default rate |
            | `FLAG_OWN_CAR` | Binary | Y/N | Asset ownership |
            | `FLAG_OWN_REALTY` | Binary | Y/N | Real estate ownership |
            """)

        st.markdown("""
        <div class="insight-box">
            <strong>💡 About EXT_SOURCE:</strong> These three external data source scores
            are the <strong>strongest predictors</strong> of default. They represent normalized
            risk scores from credit bureaus or scoring agencies. A missing EXT_SOURCE value
            likely means the bureau had <strong>no record</strong> for the applicant — which
            is itself a risk signal. That's why we create <code>EXT_SOURCE_*_MISSING</code> flags.
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
