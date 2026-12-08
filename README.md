# 📊 End-to-End Customer Churn Prediction & BI Analytics Pipeline

[![Live BI Dashboard](https://img.shields.io/badge/Live_Dashboard-Google_Looker_Studio-4285F4?style=for-the-badge&logo=google-analytics&logoColor=white)](YOUR_LOOKER_STUDIO_LINK)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)]()
[![DuckDB](https://img.shields.io/badge/Warehouse-DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)]()
[![XGBoost](https://img.shields.io/badge/ML-Scikit--Learn_%7C_XGBoost-FF6600?style=for-the-badge)]()

An end-to-end Data Engineering, Machine Learning, and Business Intelligence pipeline that ingests raw telecom customer data, validates schemas in **DuckDB**, benchmarks supervised classification models, and outputs revenue-at-risk insights to **Google Looker Studio** and **Streamlit**.

🔗 **Explore the Interactive Google Looker Studio Dashboard →https://datastudio.google.com/s/pUPUDJzKHnk**

🔗 **Explore the Interactive Live Streamlit App https://img.shields.io/badge/Live_ML_App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white**

---
## 🏗️ System Architecture

```text
Raw CSV Data ──▶ [01_ingest.py] Schema Validation & Cleaning ──▶ DuckDB Warehouse (raw_customers)
                                                                       │
                                                                       ▼
BI Analytics Mart ◀── [03_predict.py] Batch Scoring & ROI ◀── [02_train.py] Feature Eng. & XGBoost
       │
       ├──▶ Google Looker Studio (Executive Cloud BI Dashboard)
       └──▶ Streamlit App (app/dashboard.py — Interactive BI & Live ML Simulator)