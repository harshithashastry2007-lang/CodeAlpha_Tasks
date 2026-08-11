import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="CreditAI - Credit Risk Intelligence",
    page_icon="💳",
    layout="wide"
)

# -----------------------------
# Custom Styling
# -----------------------------
st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #f8fbff 0%,
        #eaf2ff 50%,
        #f5f7ff 100%
    );
    background-attachment: fixed;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 0.5rem;
    max-width: 1250px;
}

.hero {
    padding: 28px;
    border-radius: 20px;
    background: linear-gradient(135deg, #0f172a, #1e3a8a);
    color: white;
    text-align: center;
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 46px;
    margin-bottom: 5px;
}

.hero p {
    font-size: 17px;
    opacity: 0.9;
}

.section-box {
    padding: 20px;
    border-radius: 18px;
    background: rgba(255,255,255,0.75);
    border: 1px solid rgba(120,120,120,0.15);
    margin-bottom: 20px;
}

.result-card {
    padding: 20px;
    border-radius: 18px;
    border: 1px solid rgba(120,120,120,0.15);
    text-align: center;
    min-height: 120px;
}

.big-number {
    font-size: 38px;
    font-weight: 800;
}

.small-label {
    font-size: 14px;
    opacity: 0.7;
}

.risk-box {
    padding: 20px;
    border-radius: 18px;
    text-align: center;
    font-size: 20px;
    font-weight: 700;
    border: 1px solid rgba(120,120,120,0.15);
}

.insight {
    padding: 11px 14px;
    border-radius: 12px;
    border: 1px solid rgba(120,120,120,0.15);
    margin-bottom: 8px;
}

.footer {
    text-align: center;
    opacity: 0.65;
    font-size: 13px;
    margin-top: 25px;
}

.stButton > button {
    border-radius: 12px;
    height: 50px;
    font-size: 16px;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_resources():
    model = joblib.load("credit_model.pkl")
    metrics = joblib.load("model_metrics.pkl")
    return model, metrics

model, metrics = load_resources()

# -----------------------------
# Hero Header
# -----------------------------
st.markdown("""
<div class="hero">
    <h1>💳 CreditAI</h1>
    <p>AI-Powered Creditworthiness & Financial Risk Intelligence</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# Input Section
# -----------------------------
st.markdown("## 📋 Applicant Financial Profile")

col1, col2, col3 = st.columns(3)

with col1:
    income = st.number_input(
        "Annual Income (₹)",
        min_value=10000,
        max_value=5000000,
        value=75000,
        step=5000
    )

    debt = st.number_input(
        "Outstanding Debt (₹)",
        min_value=0,
        max_value=2000000,
        value=25000,
        step=5000
    )

with col2:
    credit_history = st.slider(
        "Credit History (Years)",
        1,
        30,
        7
    )

    late_payments = st.slider(
        "Late Payments",
        0,
        20,
        1
    )

with col3:
    credit_utilization = st.slider(
        "Credit Utilization (%)",
        5,
        100,
        30
    )

    existing_loans = st.slider(
        "Existing Loans",
        0,
        10,
        1
    )

st.write("")

analyze = st.button(
    "🔍 Analyze Credit Risk",
    use_container_width=True
)

# -----------------------------
# Prediction
# -----------------------------
if analyze:

    input_data = pd.DataFrame({
        "income": [income],
        "debt": [debt],
        "credit_history_years": [credit_history],
        "late_payments": [late_payments],
        "credit_utilization": [credit_utilization / 100],
        "existing_loans": [existing_loans]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    credit_score = int(300 + probability * 550)

    if probability >= 0.75:
        risk_level = "LOW RISK ✅"
        recommendation = "Strong financial profile with high predicted creditworthiness."

    elif probability >= 0.50:
        risk_level = "MODERATE RISK ⚠️"
        recommendation = "Acceptable profile, but additional financial review is recommended."

    else:
        risk_level = "HIGH RISK ❌"
        recommendation = "Elevated credit risk detected. Detailed financial assessment is recommended."

    st.divider()
    st.markdown("## 📊 Credit Risk Intelligence")

    # Result cards
    r1, r2, r3 = st.columns(3)

    with r1:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="small-label">CREDIT SCORE</div>
                <div class="big-number">{credit_score}</div>
                <div>Range: 300 - 850</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r2:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="small-label">APPROVAL PROBABILITY</div>
                <div class="big-number">{probability * 100:.1f}%</div>
                <div>ML Confidence Estimate</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r3:
        prediction_text = "Creditworthy" if prediction == 1 else "Not Creditworthy"

        st.markdown(
            f"""
            <div class="result-card">
                <div class="small-label">MODEL PREDICTION</div>
                <div class="big-number" style="font-size:30px;">
                    {prediction_text}
                </div>
                <div>Random Forest Classification</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    st.markdown(
        f"""
        <div class="risk-box">
            {risk_level}<br>
            <span style="font-size:15px;font-weight:400;">
                {recommendation}
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    st.progress(float(probability))

    # -----------------------------
    # Financial Insights
    # -----------------------------
    st.markdown("## 🧠 Financial Profile Insights")

    insights = []

    if income >= 60000:
        insights.append("✅ Strong annual income level")
    else:
        insights.append("⚠️ Lower annual income may increase repayment risk")

    if debt < 40000:
        insights.append("✅ Outstanding debt is within a healthy range")
    else:
        insights.append("⚠️ High outstanding debt detected")

    if credit_history > 5:
        insights.append("✅ Established credit history")
    else:
        insights.append("⚠️ Limited credit history")

    if late_payments < 3:
        insights.append("✅ Good payment behaviour")
    else:
        insights.append("⚠️ Multiple late payments detected")

    if credit_utilization < 40:
        insights.append("✅ Healthy credit utilization ratio")
    else:
        insights.append("⚠️ High credit utilization ratio")

    if existing_loans < 3:
        insights.append("✅ Manageable number of active loans")
    else:
        insights.append("⚠️ Multiple active loans may increase financial burden")

    i1, i2 = st.columns(2)

    for index, insight in enumerate(insights):
        target = i1 if index % 2 == 0 else i2

        with target:
            st.markdown(
                f'<div class="insight">{insight}</div>',
                unsafe_allow_html=True
            )

    # -----------------------------
    # Creditworthiness Gauge
    # -----------------------------
    st.markdown("## 📈 Creditworthiness Analysis")

    chart_df = pd.DataFrame({
        "Status": ["Creditworthy", "Risk"],
        "Probability": [
            probability * 100,
            (1 - probability) * 100
        ]
    })

    st.bar_chart(
        chart_df,
        x="Status",
        y="Probability",
        height=300
    )

    # -----------------------------
    # Feature Importance
    # -----------------------------
    st.markdown("## 🔎 Key Factors Influencing the Model")

    features = [
        "Income",
        "Debt",
        "Credit History",
        "Late Payments",
        "Credit Utilization",
        "Existing Loans"
    ]

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    st.bar_chart(
        importance_df,
        x="Feature",
        y="Importance",
        height=320
    )

# -----------------------------
# Model Performance
# -----------------------------

st.markdown("## 🤖 Model Performance")

m1, m2, m3, m4, m5 = st.columns(5)

m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
m2.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
m3.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
m4.metric("F1 Score", f"{metrics['f1'] * 100:.1f}%")
m5.metric("ROC-AUC", f"{metrics['roc_auc'] * 100:.1f}%")

st.caption(
    "Algorithm: Random Forest Classifier • Financial Risk Classification"
)

# -----------------------------
# Technical Overview
# -----------------------------
with st.expander("🧩 Technical Overview"):

    st.write("""
    **CreditAI** is a machine learning-based credit scoring system
    that evaluates an applicant's financial profile using six key
    financial indicators.

    **Model inputs:**
    Annual income, outstanding debt, credit history length,
    late payments, credit utilization and number of existing loans.

    **Machine Learning Algorithm:**
    Random Forest Classifier

    **Evaluation Metrics:**
    Accuracy, Precision, Recall, F1-Score and ROC-AUC.
    """)

# -----------------------------
# Disclaimer
# -----------------------------
st.info(
    "⚠️ This project is developed for educational and internship purposes. "
    "Predictions should not be used for real lending or financial decisions."
)

st.markdown(
    """
    <div class="footer">
        CreditAI • Machine Learning Credit Risk Intelligence
    </div>
    """,
    unsafe_allow_html=True
)