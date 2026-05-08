# 📈 Enterprise Time Series Forecasting System

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-orange.svg)
![Prophet](https://img.shields.io/badge/Prophet-1.1+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-FF6F00.svg)

## 📌 Project Overview

This project is a production-ready, end-to-end Time Series Forecasting System built to predict state-wise sales for the next 8 weeks. It features a robust automated pipeline that handles everything from data preprocessing and advanced feature engineering to training four distinct machine learning models (XGBoost, SARIMA, Prophet, and LSTM). The system automatically evaluates all models, selects the best performer (XGBoost), and serves the predictions via a highly scalable FastAPI REST backend.

## 🎯 Problem Statement

Businesses often struggle to accurately forecast regional sales due to missing data, volatile seasonal trends, and regional disparities. The objective of this project is to build an automated, state-wise forecasting engine that ingests historical sales data, eliminates data leakage, automatically determines the best predictive algorithm, and exposes those predictions seamlessly for frontend consumption.

## 🏗️ Architecture & Folder Structure

```text
📦 DataScience-Forecasting
 ┣ 📂 api/                # FastAPI backend architecture
 ┃ ┣ 📜 app.py            # API Entrypoint and CORS setup
 ┃ ┣ 📜 routes.py         # /forecast and /health endpoints
 ┃ ┗ 📜 schemas.py        # Pydantic JSON validation schemas
 ┣ 📂 data/               # Raw and processed datasets
 ┣ 📂 models/             # Model training and tuning modules
 ┃ ┣ 📜 arima_model.py    # SARIMA/ARIMA automated tuning
 ┃ ┣ 📜 lstm_model.py     # Deep Learning Keras pipeline
 ┃ ┣ 📜 prophet_model.py  # Facebook Prophet pipeline
 ┃ ┗ 📜 xgboost_model.py  # XGBoost autoregressive pipeline
 ┣ 📂 outputs/            # Generated artifacts (models, metrics, plots)
 ┣ 📂 src/                # Core data processing logic
 ┃ ┣ 📜 data_processing.py      # Missing value & date handling
 ┃ ┣ 📜 feature_engineering.py  # Lags, rolling stats, date parts
 ┃ ┣ 📜 split_data.py           # Chronological train/test split
 ┃ ┗ 📜 model_comparison.py     # Automatic best model selection
 ┣ 📜 main.py             # Pipeline execution entrypoint
 ┗ 📜 requirements.txt    # Project dependencies
```

## 🛠️ Feature Engineering

To capture complex patterns without introducing data leakage, the following features were engineered chronologically per state:

- **Lag Features**: `lag_1`, `lag_7`, `lag_30`
- **Rolling Statistics**: `rolling_mean_7`, `rolling_std_7` (calculated strictly on lagged data)
- **Temporal Features**: `Month`, `Quarter`, `Year`, `Weekday/Day of Week`
- **Splitting**: 80/20 chronological split strictly avoiding random shuffling.

## 🚀 Installation & Setup

1. **Clone the repository and navigate to the directory:**
   ```bash
   git clone <repo_url>
   cd DataScience-Forecasting
   ```
2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```

## 🏃 Running the Pipeline

To execute the data processing, feature engineering, and model training:

```bash
python main.py --train
```

To generate the final model comparison and leaderboard:

```bash
python src/model_comparison.py
```

## 🌐 API Usage & Swagger Documentation

Start the production-ready FastAPI server:

```bash
uvicorn api.app:app --reload
```

- **Swagger UI**: Navigate to `http://127.0.0.1:8000/docs` to test endpoints interactively.
- **Fetch Forecast**: `GET http://127.0.0.1:8000/forecast?state=Texas`

## 📊 Results & Model Comparison

The models were evaluated using **RMSE**, **MAE**, and **MAPE**.
While LSTM and SARIMA performed admirably, **XGBoost** was selected as the overall best model due to its superior handling of complex, non-linear lag features and rapid inference time. All generated artifacts (Excel/CSV metrics, serialized `.pkl` models, and comparison charts) are safely stored in the `outputs/` directory.

## 🚧 Challenges & Future Improvements

- **Challenges**: Handling volatile missing dates and preventing data leakage during dynamic lag calculation required strict chronological sorting and autoregressive iterative loops during prediction.
- **Future Improvements**: Implementing a Dockerized container for the API, integrating external macroeconomic features, and utilizing a hyperparameter optimization framework like Optuna.
