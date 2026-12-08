import json
from pathlib import Path
import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DB_PATH = Path("data/processed/churn_warehouse.duckdb")
MODEL_PATH = Path("models/churn_pipeline.joblib")
METRICS_PATH = Path("models/metrics.json")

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


def build_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    engineered_sample = DomainFeatureEngineer().transform(X_sample)

    numeric_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "AvgMonthlySpend",
        "ChargeRatio",
        "TotalServices",
        "IsMonthToMonth",
    ]
    categorical_features = [
        col for col in engineered_sample.columns if col not in numeric_features
    ]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )


def train_and_evaluate() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load validated data from DuckDB
    con = duckdb.connect(str(DB_PATH))
    df = con.execute("SELECT * FROM raw_customers").df()
    con.close()

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"]

    # 2. Stratified split to preserve churn class ratio (~26.5%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    preprocessor = build_preprocessor(X_train)

    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    results = {}
    best_model_name = ""
    best_roc_auc = -1.0
    best_pipeline = None

    print("Benchmarking candidate models...\n")
    for name, classifier in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("features", DomainFeatureEngineer()),
                ("preprocess", preprocessor),
                ("model", classifier),
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
        }
        results[name] = metrics
        print(f"[{name}] -> {metrics}")

        if metrics["roc_auc"] > best_roc_auc:
            best_roc_auc = metrics["roc_auc"]
            best_model_name = name
            best_pipeline = pipeline

    print(f"\nBest model selected: {best_model_name} (ROC-AUC: {best_roc_auc})")
    print("\nDetailed Classification Report (Best Model):")
    print(classification_report(y_test, best_pipeline.predict(X_test)))

    # 3. Save winning pipeline artifact & benchmark metrics
    joblib.dump(best_pipeline, MODEL_PATH)
    summary = {
        "best_model": best_model_name,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "models": results,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"Saved model artifact to {MODEL_PATH}")
    print(f"Saved metrics summary to {METRICS_PATH}")


if __name__ == "__main__":
    train_and_evaluate()