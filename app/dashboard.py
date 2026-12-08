import sys
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure src/ is importable so joblib can load DomainFeatureEngineer
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))

DATA_PATH = ROOT_DIR / "data" / "processed" / "churn_bi_mart.csv"
MODEL_PATH = ROOT_DIR / "models" / "churn_pipeline.joblib"

st.set_page_config(
    page_title="Customer Churn Risk & BI Analytics",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
pipeline = load_model()

st.title("📊 Customer Churn Prediction & Revenue Risk Analytics")
st.markdown(
    "End-to-end Machine Learning & BI pipeline powered by **DuckDB**, **Scikit-Learn**, and **XGBoost**."
)

tab_bi, tab_sim = st.tabs(["📈 Executive BI Overview", "🤖 Live Churn Simulator"])

# --- TAB 1: EXECUTIVE BI ANALYTICS ---
with tab_bi:
    col_f1, col_f2 = st.columns(2)
    selected_risk = col_f1.multiselect(
        "Filter by Risk Tier",
        options=["High Risk", "Medium Risk", "Low Risk"],
        default=["High Risk", "Medium Risk", "Low Risk"],
    )
    selected_contract = col_f2.multiselect(
        "Filter by Contract Type",
        options=df["Contract"].unique().tolist(),
        default=df["Contract"].unique().tolist(),
    )

    filtered = df[
        df["RiskTier"].isin(selected_risk) & df["Contract"].isin(selected_contract)
    ]

    # Top KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers Analyzed", f"{len(filtered):,}")
    k2.metric("Avg Churn Probability", f"{filtered['ChurnProbability'].mean():.1%}")
    k3.metric("Annual Revenue at Risk", f"${filtered['AnnualRevenueAtRisk'].sum():,.0f}")
    high_risk_count = (filtered["RiskTier"] == "High Risk").sum()
    k4.metric("High-Risk Accounts", f"{high_risk_count:,}")

    st.divider()

    # Charts Row
    c1, c2 = st.columns(2)
    with c1:
        fig_donut = px.pie(
            filtered,
            names="RiskTier",
            title="Customer Distribution by Risk Tier",
            hole=0.45,
            color="RiskTier",
            color_discrete_map={
                "High Risk": "#EF553B",
                "Medium Risk": "#FFA15A",
                "Low Risk": "#00CC96",
            },
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with c2:
        contract_summary = (
            filtered.groupby(["Contract", "InternetService"], as_index=False)[
                "ChurnProbability"
            ]
            .mean()
        )
        fig_bar = px.bar(
            contract_summary,
            x="Contract",
            y="ChurnProbability",
            color="InternetService",
            barmode="group",
            title="Average Churn Probability by Contract & Internet Service",
            labels={"ChurnProbability": "Avg Churn Probability"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Actionable Retention Table
    st.subheader("🎯 Top Priority Retention Accounts")
    top_accounts = filtered.sort_values(
        by="AnnualRevenueAtRisk", ascending=False
    )[
        [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "ChurnProbability",
            "RiskTier",
            "AnnualRevenueAtRisk",
            "RecommendedAction",
        ]
    ].head(25)
    st.dataframe(top_accounts, use_container_width=True, hide_index=True)

# --- TAB 2: LIVE ML PREDICTION SIMULATOR ---
with tab_sim:
    st.subheader("Simulate Customer Churn Risk in Real Time")
    with st.form("prediction_form"):
        s1, s2, s3 = st.columns(3)
        tenure = s1.slider("Tenure (Months)", 0, 72, 6)
        monthly_charges = s2.number_input("Monthly Charges ($)", 18.0, 120.0, 85.0)
        total_charges = s3.number_input(
            "Total Charges ($)", 0.0, 9000.0, float(tenure * monthly_charges)
        )

        contract = s1.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        internet = s2.selectbox(
            "Internet Service", ["Fiber optic", "DSL", "No"]
        )
        payment = s3.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

        security = s1.selectbox("Online Security", ["No", "Yes", "No internet service"])
        tech_support = s2.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        paperless = s3.selectbox("Paperless Billing", ["Yes", "No"])

        submitted = st.form_submit_button("Predict Churn Risk")

    if submitted:
        sample = df.iloc[[0]].drop(
            columns=[
                "customerID",
                "Churn",
                "ChurnProbability",
                "PredictedChurn",
                "RiskTier",
                "AnnualRevenueAtRisk",
                "TotalServices",
                "RecommendedAction",
                "ActualStatus",
                "SeniorCitizenLabel",
            ]
        ).copy()

        sample["tenure"] = tenure
        sample["MonthlyCharges"] = monthly_charges
        sample["TotalCharges"] = total_charges
        sample["Contract"] = contract
        sample["InternetService"] = internet
        sample["PaymentMethod"] = payment
        sample["OnlineSecurity"] = security
        sample["TechSupport"] = tech_support
        sample["PaperlessBilling"] = paperless

        prob = float(pipeline.predict_proba(sample)[0, 1])
        rev_risk = monthly_charges * 12 * prob

        r1, r2 = st.columns(2)
        r1.metric("Predicted Churn Probability", f"{prob:.1%}")
        r2.metric("Estimated Annual Revenue at Risk", f"${rev_risk:,.2f}")