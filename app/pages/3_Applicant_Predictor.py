"""
Page 3: Individual Applicant Predictor
========================================
The star of the project: User enters applicant details via sliders/dropdowns →
Model returns credit score (300–850) + approval decision + SHAP waterfall.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib
from pathlib import Path
import sys

sys.path.insert(0, ".")

st.set_page_config(page_title="Applicant Predictor | Credit Risk", page_icon="🎯", layout="wide")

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
        background: radial-gradient(circle, rgba(229, 57, 53, 0.1) 0%, transparent 60%);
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
        background: linear-gradient(to right, #ff8a65, #e53935);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .page-header p { 
        color: #ffccbc; 
        font-size: 1.1rem; 
        margin-top: 0.5rem;
    }

    .score-display {
        text-align: center;
        padding: 2rem;
        border-radius: 16px;
        margin: 1rem 0;
        background: rgba(20, 25, 40, 0.6);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
    }
    .score-display .score {
        font-size: 4rem;
        font-weight: 800;
        letter-spacing: -2px;
    }
    .score-display .label {
        font-size: 1rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-top: 0.5rem;
    }

    .decision-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: 700;
        font-size: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }

    .factor-card {
        background: rgba(27, 38, 59, 0.7);
        backdrop-filter: blur(10px);
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.3rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-left: 4px solid;
    }

    /* Clean UI elements */
    h2, h3 { color: #f1f5f9; }
    p, li, label { color: #cbd5e1 !important; }
    
    footer {visibility: hidden;}
    header {background: transparent !important;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load the trained LightGBM model."""
    models_dir = Path("models")

    # Try to load from MLflow registry first
    model = None
    try:
        import mlflow
        model = mlflow.lightgbm.load_model("models:/credit_risk_lgbm/latest")
        st.sidebar.success("✅ Model loaded from MLflow Registry")
    except Exception:
        pass

    # Fallback to pickle
    if model is None:
        for fname in ["lightgbm_tuned.pkl", "lightgbm_default.pkl"]:
            path = models_dir / fname
            if path.exists():
                model = joblib.load(path)
                break

    return model


@st.cache_resource
def load_explainer(model):
    """Load or create SHAP explainer."""
    explainer_path = Path("models/shap_explainer.pkl")
    if explainer_path.exists():
        return joblib.load(explainer_path)
    if model is not None:
        return shap.TreeExplainer(model)
    return None


@st.cache_data
def load_feature_info():
    """Load feature columns and data statistics."""
    models_dir = Path("models")
    processed_dir = Path("data/processed")

    feature_cols = None
    fc_path = models_dir / "feature_columns.csv"
    if fc_path.exists():
        feature_cols = pd.read_csv(fc_path).iloc[:, 0].tolist()

    # Load data for reference ranges
    data_stats = None
    data_path = processed_dir / "train_features.csv"
    if data_path.exists():
        df = pd.read_csv(data_path, nrows=1000)
        data_stats = df.describe()

    return feature_cols, data_stats


def load_score_mapper():
    """Load the credit score mapper."""
    mapper_path = Path("models/score_mapper.pkl")
    if mapper_path.exists():
        return joblib.load(mapper_path)

    # Create default mapper
    from src.scorecard import CreditScoreMapper
    return CreditScoreMapper()


# ---------------------------------------------------------------------------
# SCORE GAUGE CHART
# ---------------------------------------------------------------------------
def create_score_gauge(score, decision_info):
    """Create a premium gauge chart for the credit score."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain=dict(x=[0, 1], y=[0, 1]),
        title=dict(
            text=f"<b>Credit Score</b><br><span style='font-size:0.9em;color:{decision_info['color']}'>"
                 f"{decision_info['decision']}</span>",
            font=dict(size=18)
        ),
        gauge=dict(
            axis=dict(range=[300, 850], tickwidth=2, tickcolor="white"),
            bar=dict(color=decision_info["color"], thickness=0.3),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=2,
            bordercolor="gray",
            steps=[
                dict(range=[300, 550], color="rgba(211, 47, 47, 0.3)"),   # High Risk
                dict(range=[550, 650], color="rgba(255, 87, 34, 0.3)"),   # Sub-Prime
                dict(range=[650, 700], color="rgba(255, 152, 0, 0.3)"),   # Standard
                dict(range=[700, 750], color="rgba(139, 195, 74, 0.3)"),  # Near-Prime
                dict(range=[750, 850], color="rgba(76, 175, 80, 0.3)"),   # Prime
            ],
            threshold=dict(
                line=dict(color="white", width=4),
                thickness=0.8,
                value=score,
            ),
        ),
    ))

    fig.update_layout(
        height=350,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    return fig


# ---------------------------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------------------------
def main():
    st.markdown("""
    <div class="page-header">
        <h1>🎯 Individual Applicant Predictor</h1>
        <p>Enter applicant details → Get credit score + SHAP explanation</p>
    </div>
    """, unsafe_allow_html=True)

    # Load model
    model = load_model()
    if model is None:
        st.error("❌ No trained model found. Run the training pipeline first:")
        st.code("""
python notebooks/02_feature_engineering.py
python notebooks/03_modeling.py
        """)
        return

    explainer = load_explainer(model)
    feature_cols, data_stats = load_feature_info()
    mapper = load_score_mapper()

    if feature_cols is None:
        st.error("❌ Feature columns file not found. Run training pipeline first.")
        return

    # ---- Applicant Input Form ----
    st.markdown("## 📝 Applicant Details")
    st.markdown("Fill in the loan applicant's information below:")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 👤 Personal Information")
        age = st.slider("Age (years)", 18, 75, 35, key="age")
        gender = st.selectbox("Gender", ["Female", "Male"], key="gender")
        education = st.selectbox("Education", [
            "Higher education", "Secondary / secondary special",
            "Incomplete higher", "Lower secondary", "Academic degree"
        ], key="education")
        family_status = st.selectbox("Family Status", [
            "Married", "Single / not married", "Civil marriage",
            "Separated", "Widow"
        ], key="family")
        children = st.number_input("Number of Children", 0, 10, 0, key="children")
        family_members = st.number_input("Family Members", 1, 15, 2, key="family_members")
        own_car = st.selectbox("Owns a Car?", ["No", "Yes"], key="car")
        own_realty = st.selectbox("Owns Real Estate?", ["No", "Yes"], key="realty")

    with col2:
        st.markdown("### 💰 Financial Information")
        income = st.number_input("Annual Income (₹)", 50000, 50000000, 300000, 50000, key="income")
        credit_amount = st.number_input("Loan Amount Requested (₹)", 50000, 50000000, 500000, 50000, key="credit")
        annuity = st.number_input("Monthly Payment (₹)", 1000, 500000, 25000, 1000, key="annuity")
        goods_price = st.number_input("Goods Price (₹)", 0, 50000000, 450000, 50000, key="goods")
        income_type = st.selectbox("Income Type", [
            "Working", "Commercial associate", "Pensioner",
            "State servant", "Student"
        ], key="income_type")

    with col3:
        st.markdown("### 📊 Credit Bureau Scores")
        ext_source_1 = st.slider("External Score 1 (0-1)", 0.0, 1.0, 0.5, 0.01,
                                  help="Normalized risk score from credit bureau 1", key="ext1")
        ext_source_2 = st.slider("External Score 2 (0-1)", 0.0, 1.0, 0.5, 0.01,
                                  help="Normalized risk score from credit bureau 2", key="ext2")
        ext_source_3 = st.slider("External Score 3 (0-1)", 0.0, 1.0, 0.5, 0.01,
                                  help="Normalized risk score from credit bureau 3", key="ext3")
        employment_years = st.slider("Years Employed", 0, 45, 5, key="emp_years")
        st.markdown("### 🏦 Bureau History")
        active_loans = st.number_input("Active Bureau Loans", 0, 20, 1, key="active")
        closed_loans = st.number_input("Closed Bureau Loans", 0, 50, 2, key="closed")
        prev_applications = st.number_input("Previous Applications", 0, 50, 3, key="prev_apps")

    # ---- Build Feature Vector ----
    if st.button("🔮 Calculate Credit Score", type="primary", use_container_width=True):
        with st.spinner("Analyzing applicant profile..."):
            # Create feature dictionary
            features = {}

            # Core application features
            features["AMT_INCOME_TOTAL"] = income
            features["AMT_CREDIT"] = credit_amount
            features["AMT_ANNUITY"] = annuity
            features["AMT_GOODS_PRICE"] = goods_price
            features["DAYS_BIRTH"] = -age * 365
            features["DAYS_EMPLOYED"] = -employment_years * 365
            features["CNT_CHILDREN"] = children
            features["CNT_FAM_MEMBERS"] = family_members

            # External sources
            features["EXT_SOURCE_1"] = ext_source_1
            features["EXT_SOURCE_2"] = ext_source_2
            features["EXT_SOURCE_3"] = ext_source_3
            features["EXT_SOURCE_1_MISSING"] = 0
            features["EXT_SOURCE_2_MISSING"] = 0
            features["EXT_SOURCE_3_MISSING"] = 0

            # Ratio features
            features["CREDIT_TO_INCOME"] = credit_amount / max(income, 1)
            features["ANNUITY_TO_INCOME"] = annuity / max(income, 1)
            features["CREDIT_TO_ANNUITY"] = credit_amount / max(annuity, 1)
            features["DAYS_EMPLOYED_RATIO"] = features["DAYS_EMPLOYED"] / min(features["DAYS_BIRTH"], -1)
            features["INCOME_PER_FAMILY_MEMBER"] = income / max(family_members, 1)
            features["CREDIT_TO_GOODS"] = credit_amount / max(goods_price, 1)
            features["ANNUITY_TO_CREDIT"] = annuity / max(credit_amount, 1)
            features["GOODS_TO_INCOME"] = goods_price / max(income, 1)
            features["CHILDREN_RATIO"] = children / max(family_members, 1)

            # Age and employment
            features["AGE_YEARS"] = age
            features["EMPLOYMENT_YEARS"] = employment_years

            # EXT_SOURCE aggregations
            ext_vals = [ext_source_1, ext_source_2, ext_source_3]
            features["EXT_SOURCE_MEAN"] = np.mean(ext_vals)
            features["EXT_SOURCE_STD"] = np.std(ext_vals)
            features["EXT_SOURCE_PROD"] = np.prod(ext_vals)
            features["EXT_SOURCE_MIN"] = np.min(ext_vals)
            features["EXT_SOURCE_MAX"] = np.max(ext_vals)

            # Flags
            features["DAYS_EMPLOYED_ANOMALY"] = 0
            features["DOCUMENT_COUNT"] = 1

            # Bureau features
            features["BUREAU_ACTIVE_LOANS_COUNT"] = active_loans
            features["BUREAU_CLOSED_LOANS_COUNT"] = closed_loans
            features["BUREAU_LOAN_COUNT"] = active_loans + closed_loans

            # Previous application features
            features["PREV_APP_COUNT"] = prev_applications
            features["PREV_APPROVAL_RATE"] = 0.7

            # Binary encodings
            features["CODE_GENDER_F"] = 1 if gender == "Female" else 0
            features["CODE_GENDER_M"] = 1 if gender == "Male" else 0
            features["FLAG_OWN_CAR_Y"] = 1 if own_car == "Yes" else 0
            features["FLAG_OWN_CAR_N"] = 1 if own_car == "No" else 0
            features["FLAG_OWN_REALTY_Y"] = 1 if own_realty == "Yes" else 0
            features["FLAG_OWN_REALTY_N"] = 1 if own_realty == "No" else 0

            # Create DataFrame with all feature columns
            X = pd.DataFrame([{col: features.get(col, 0) for col in feature_cols}])
            X = X[feature_cols]
            X.replace([np.inf, -np.inf], np.nan, inplace=True)

            # Predict
            prob_default = model.predict_proba(X)[:, 1][0]
            credit_score = mapper.probability_to_score(np.array([prob_default]))[0]
            decision = mapper.score_to_decision(credit_score)

            # SHAP values
            shap_vals = None
            if explainer is not None:
                try:
                    sv = explainer.shap_values(X)
                    if isinstance(sv, list):
                        shap_vals = sv[1][0]
                    else:
                        shap_vals = sv[0]
                except Exception as e:
                    st.warning(f"SHAP computation failed: {e}")

        # ---- Display Results ----
        st.markdown("---")
        st.markdown("## 📊 Credit Assessment Result")

        col1, col2 = st.columns([1, 1])

        with col1:
            # Score gauge
            fig = create_score_gauge(credit_score, decision)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Decision details
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem;">
                <div class="decision-badge" style="background: {decision['color']}; color: white;">
                    {decision['decision']}
                </div>
                <br><br>
                <table style="width: 100%; text-align: left;">
                    <tr><td style="color: #778da9;">Risk Category</td>
                        <td style="color: white; font-weight: 600;">{decision['risk_category']}</td></tr>
                    <tr><td style="color: #778da9;">Default Probability</td>
                        <td style="color: white; font-weight: 600;">{prob_default*100:.2f}%</td></tr>
                    <tr><td style="color: #778da9;">Suggested Interest Rate</td>
                        <td style="color: white; font-weight: 600;">{decision['interest_rate']}</td></tr>
                    <tr><td style="color: #778da9;">Credit Score</td>
                        <td style="color: {decision['color']}; font-weight: 700; font-size: 1.5rem;">{credit_score}</td></tr>
                </table>
                <br>
                <p style="color: #778da9; font-style: italic;">{decision['description']}</p>
            </div>
            """, unsafe_allow_html=True)

        # ---- SHAP Waterfall ----
        if shap_vals is not None:
            st.markdown("---")
            st.markdown("## 🔍 SHAP Explanation — Why This Score?")
            st.markdown("The chart below shows the **top factors** that influenced this credit decision:")

            # Get top factors
            top_n = 10
            top_idx = np.argsort(np.abs(shap_vals))[-top_n:][::-1]

            # Display as interactive bar chart
            factor_names = [feature_cols[i] for i in top_idx]
            factor_values = [shap_vals[i] for i in top_idx]
            factor_feat_vals = [X.iloc[0, i] for i in top_idx]

            colors = ["#f44336" if v > 0 else "#4caf50" for v in factor_values]

            fig = go.Figure(data=[
                go.Bar(
                    y=[f"{n}<br><span style='font-size:0.8em;color:gray'>value={v:.2f}</span>"
                       for n, v in zip(factor_names, factor_feat_vals)],
                    x=factor_values,
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:+.4f}" for v in factor_values],
                    textposition="auto",
                )
            ])
            fig.update_layout(
                title="Top 10 Factors Influencing the Credit Decision",
                xaxis_title="SHAP Value (positive = increases default risk)",
                template="plotly_dark",
                height=500,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Plain English explanation
            st.markdown("### 📝 Plain English Explanation")

            explanations = []
            for i, idx in enumerate(top_idx[:5]):
                feat = feature_cols[idx]
                val = X.iloc[0, idx]
                sv = shap_vals[idx]

                if sv > 0:
                    icon = "🔴"
                    impact = "**increases**"
                else:
                    icon = "🟢"
                    impact = "**decreases**"

                # Human-readable feature names
                readable = feat.replace("_", " ").title()
                explanations.append(
                    f"{icon} **{readable}** = {val:.2f} → {impact} default risk "
                    f"(SHAP: {sv:+.4f})"
                )

            for exp in explanations:
                st.markdown(exp)

            # Matplotlib SHAP waterfall
            with st.expander("📊 Detailed SHAP Waterfall Plot"):
                try:
                    base_val = explainer.expected_value
                    if isinstance(base_val, list):
                        base_val = base_val[1]

                    explanation_obj = shap.Explanation(
                        values=shap_vals,
                        base_values=base_val,
                        data=X.iloc[0].values,
                        feature_names=feature_cols
                    )

                    fig_shap, ax = plt.subplots(figsize=(12, 8))
                    shap.waterfall_plot(explanation_obj, max_display=15, show=False)
                    plt.tight_layout()
                    st.pyplot(fig_shap)
                    plt.close()
                except Exception as e:
                    st.info(f"Waterfall plot unavailable: {e}")

        # Score scale explanation
        st.markdown("---")
        st.markdown("## 📏 Score Scale Reference")
        scale_data = pd.DataFrame({
            "Score Range": ["750-850", "700-749", "650-699", "550-649", "300-549"],
            "Category": ["Prime", "Near-Prime", "Standard", "Sub-Prime", "High Risk"],
            "Decision": ["APPROVED", "APPROVED", "APPROVED (conditions)", "MANUAL REVIEW", "REJECTED"],
            "Interest Rate": ["8-12%", "12-16%", "16-20%", "20-28%", "N/A"],
        })
        st.table(scale_data)


if __name__ == "__main__":
    main()
