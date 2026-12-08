import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates domain-specific telecom churn features inside the pipeline."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)
        df["ChargeRatio"] = df["MonthlyCharges"] / (df["AvgMonthlySpend"] + 1e-5)
        df["TotalServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
        df["IsMonthToMonth"] = (df["Contract"] == "Month-to-month").astype(int)
        return df