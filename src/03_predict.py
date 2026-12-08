from pathlib import Path
import duckdb
import joblib
import numpy as np
import pandas as pd

# Required so joblib can deserialize the custom transformer defined in 02_train.py
from train_utils import DomainFeatureEngineer  # noqa: F401

DB_PATH = Path("data/processed/churn_warehouse.duckdb")
MODEL_PATH = Path("models/churn_pipeline.joblib")
BI_EXPORT_PATH = Path("data/processed/churn_bi_mart.csv")


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "High Risk"
    if prob >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def assign_action(row: pd.Series) -> str:
    if row["RiskTier"] == "High Risk" and row["MonthlyCharges"] >= 70:
        return "Immediate VIP Retention Call"
    if row["RiskTier"] == "High Risk" and row["Contract"] == "Month-to-month":
        return "Offer 1-Year Discounted Contract"
    if row["RiskTier"] == "Medium Risk":
        return "Automated Bundle / Loyalty Check-in"
    return "Standard Engagement"


def generate_bi_mart() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run 02_train.py first.")

    # 1. Load data & trained pipeline
    con = duckdb.connect(str(DB_PATH))
    df = con.execute("SELECT * FROM raw_customers").df()

    pipeline = joblib.load(MODEL_PATH)
    feature_cols = [c for c in df.columns if c not in ("customerID", "Churn")]

    # 2. Generate batch predictions & probabilities
    df["ChurnProbability"] = np.round(pipeline.predict_proba(df[feature_cols])[:, 1], 4)
    df["PredictedChurn"] = (df["ChurnProbability"] >= 0.50).astype(int)

    # 3. Enrich with BI business metrics
    df["RiskTier"] = df["ChurnProbability"].apply(assign_risk_tier)
    df["AnnualRevenueAtRisk"] = np.round(df["MonthlyCharges"] * 12 * df["ChurnProbability"], 2)
    df["TotalServices"] = (
        df[
            [
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
            ]
        ]
        == "Yes"
    ).sum(axis=1)
    df["RecommendedAction"] = df.apply(assign_action, axis=1)

    # Readable labels for BI slicers & charts
    df["ActualStatus"] = df["Churn"].map({1: "Churned", 0: "Retained"})
    df["SeniorCitizenLabel"] = df["SeniorCitizen"].map({1: "Senior", 0: "Non-Senior"})

    # 4. Persist to DuckDB warehouse & export BI-ready CSV
    con.execute("CREATE OR REPLACE TABLE churn_analytics_mart AS SELECT * FROM df")
    con.close()

    BI_EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(BI_EXPORT_PATH, index=False)

    # Print executive summary
    high_risk = df[df["RiskTier"] == "High Risk"]
    total_risk_rev = df["AnnualRevenueAtRisk"].sum()
    print(f"BI Mart generated: {len(df)} scored customers saved to {BI_EXPORT_PATH}")
    print(f"High-Risk Customers: {len(high_risk)} ({len(high_risk)/len(df):.1%})")
    print(f"Total Annual Revenue at Risk: ${total_risk_rev:,.2f}")


if __name__ == "__main__":
    generate_bi_mart()