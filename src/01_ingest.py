from pathlib import Path
import duckdb
import pandas as pd

RAW_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DB_PATH = Path("data/processed/churn_warehouse.duckdb")


def ingest_data() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_PATH.resolve()}")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_PATH)

    # Fix known data quality issue: whitespace strings in TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])

    # Standardize target column to binary integer
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Schema & integrity assertions
    assert df["customerID"].is_unique, "Duplicate customer IDs detected!"
    assert df["Churn"].isin([0, 1]).all(), "Invalid values in target column!"

    # Load into DuckDB analytical table
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE OR REPLACE TABLE raw_customers AS SELECT * FROM df")
    result = con.execute("SELECT COUNT(*) FROM raw_customers").fetchone()
    row_count = result[0] if result is not None else 0
    con.close()

    print(f"Ingestion complete: {row_count} validated records loaded into {DB_PATH}")


if __name__ == "__main__":
    ingest_data()