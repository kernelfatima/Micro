# 📑 PROJECT DOCUMENTATION REPORT

## 1. Introduction & Business Problem

In the modern retail landscape, accurate sales forecasting is the backbone of inventory management and financial planning. The primary business problem addressed by this project is the inability to accurately forecast state-wise sales due to missing data points, regional variations, and complex seasonality. The objective was to build a robust, end-to-end forecasting system capable of predicting the next 8 weeks of sales for each state using advanced machine learning architectures, ultimately serving these predictions via a REST API.

## 2. Dataset Understanding & Cleaning

The dataset comprised 8,084 records containing historical weekly sales totals across multiple US states.
**Data Cleaning**:

- Validated chronological order by explicitly sorting by `State` and `Date`.
- Handled missing values using a state-wise forward-fill and backward-fill methodology to strictly prevent data leakage across different geographic regions.
- Handled missing chronological dates by resampling the time series to a strict weekly ('W') frequency and applying linear interpolation to smooth out artificially induced gaps.

## 3. Feature Engineering & Exploratory Analysis

Exploratory Data Analysis (EDA) confirmed 0 duplicates and highlighted distinct sales volumes across states.
To enable predictive modeling without data leakage, the following features were engineered:

- **Time/Date Features**: `Month`, `Quarter`, `Year`, `Weekday`.
- **Lag Features**: `lag_1`, `lag_7`, `lag_30` to capture immediate, weekly, and monthly autoregressive behaviors.
- **Rolling Statistics**: `rolling_mean_7` and `rolling_std_7`. Critically, these were calculated on `lag_1` rather than the current time step to prevent the model from "seeing the future".
- **Chronological Split**: An 80/20 train-test split was executed strictly by chronological index per state, entirely avoiding random shuffling.

## 4. Model Building & Explanation

1. **XGBoost**: A powerful gradient-boosting decision tree architecture. It excelled at capturing complex, non-linear relationships between our engineered lag features and the target sales. Due to its nature, an autoregressive loop was coded to iteratively generate future lags during the 8-week prediction phase.
2. **SARIMA**: A statistical model relying on differencing to achieve stationarity. `pmdarima` was utilized for automated hyperparameter tuning (p, d, q) via a stepwise search.
3. **Prophet**: Developed by Facebook, this additive regression model decomposed our time series into trend and seasonality components, naturally handling missing data and outliers.
4. **LSTM**: A deep learning Recurrent Neural Network built with TensorFlow/Keras. Data was scaled via `MinMaxScaler` and transformed into 3D sequences to capture long-term sequential dependencies.

## 5. Model Evaluation & Best Model Selection

Models were rigorously evaluated on the held-out 20% test set using **RMSE** (Root Mean Squared Error), **MAE** (Mean Absolute Error), and **MAPE** (Mean Absolute Percentage Error).
An automated comparison module dynamically ranked the outputs. **XGBoost** was selected as the overall best model due to its rapid inference time, low RMSE, and exceptional ability to leverage the custom lag features.

## 6. API Development & Conclusion

The final XGBoost model predictions were deployed using a **FastAPI** backend.

- A `/forecast?state=Texas` endpoint dynamically reads the automated leaderboard, loads the best pre-computed forecast, and returns a cleanly typed JSON response.
- **Swagger UI** was implemented at `/docs` for interactive frontend integration.
  **Conclusion**: The project successfully transformed raw, messy data into a production-ready forecasting engine, demonstrating full-stack data science capabilities.

---

# 🎥 VIDEO PRESENTATION SCRIPT (5-7 Minutes)

**[Slide 1: Title Screen]**
"Hello everyone, my name is [Your Name], and today I am excited to present my end-to-end Time Series Forecasting System, an enterprise-grade solution built to predict state-wise sales."

**[Slide 2: Problem Statement & Dataset]**
"Businesses lose millions due to poor inventory planning. My goal was to forecast the next 8 weeks of sales for over 40 states. I started with a raw dataset of over 8,000 records. My first step was rigorous data cleaning—I resampled the data to strict weekly intervals and used state-wise forward-filling to handle missing values without leaking data across regions."

**[Slide 3: Feature Engineering]**
"To give the models predictive power, I engineered custom temporal features like Month, Quarter, and Year. More importantly, I engineered lag features (t-1, t-7, t-30) and rolling averages. I was extremely careful to calculate these rolling stats on the lagged data, entirely avoiding data leakage."

**[Slide 4: The Models]**
"I didn't rely on just one algorithm. I built four separate pipelines:

1. A Deep Learning LSTM using TensorFlow.
2. A statistical SARIMA model with automated parameter tuning.
3. Facebook Prophet.
4. And XGBoost."

**[Slide 5: Comparison & Results]**
"I built a dynamic comparison module that evaluated all models using RMSE, MAE, and MAPE on a strict chronological 20% test split. XGBoost emerged as the clear winner, leveraging the complex lag features to achieve the lowest error rates. The system automatically generated feature importance plots and a final leaderboard."

**[Slide 6: API Demonstration]**
"But a model isn't useful if it isn't deployed. *[Show Screen]* Here, I have built a REST API using FastAPI. If we navigate to the Swagger UI at `/docs` and hit the `/forecast` endpoint for 'Texas', the API dynamically reads the leaderboard, finds the winning model, and instantly returns the 8-week JSON forecast."

**[Slide 7: Conclusion]**
"This project demonstrates a complete, production-ready machine learning lifecycle—from raw data to a deployed API. Thank you for your time."

---

# ✅ FINAL SUBMISSION CHECKLIST

- [ ] **Dataset**: Placed in `data/` directory.
- [ ] **Cleaning**: Missing values and dates handled via `src/data_processing.py`.
- [ ] **Feature Engineering**: Lags, temporal features, and rolling stats created via `src/feature_engineering.py`.
- [ ] **Splitting**: Chronological 80/20 train-test split confirmed.
- [ ] **Model Training**: XGBoost, SARIMA, Prophet, and LSTM successfully executed.
- [ ] **Metrics**: RMSE, MAE, MAPE generated and saved to Excel/CSV.
- [ ] **Comparison**: `src/model_comparison.py` run to generate the leaderboard.
- [ ] **Best Model**: Artifacts (.pkl/.keras) saved to `outputs/models/`.
- [ ] **API**: FastAPI `app.py` and `routes.py` fully functioning.
- [ ] **Swagger**: Verified accessible at `localhost:8000/docs`.
- [ ] **Documentation**: `README.md` and this report finalized.
- [ ] **Video**: 5-minute presentation recorded and uploaded.
- [ ] **ZIP Packaging**: Unnecessary virtual environment folders (`venv`, `.git`) removed before zipping.
- [ ] **Submission**: Uploaded to evaluation portal.

---

# 🧠 INTERVIEW QUESTIONS & ANSWERS

**Q: Why did XGBoost perform the best?**
**A:** Time series data often contains complex, non-linear interactions. Because I heavily engineered specific lag features (t-1, t-7, t-30), XGBoost's tree-based architecture was able to isolate and split on these features highly effectively, outperforming linear statistical models like SARIMA.

**Q: Why use lag features?**
**A:** Lag features transform a time series problem into a standard supervised learning problem. By feeding the model what happened 1 week or 4 weeks ago, it gives the algorithm historical context to predict the future target.

**Q: What is the difference between SARIMA and LSTM?**
**A:** SARIMA is a traditional statistical model that relies on differencing the data to make it stationary and uses linear combinations of past errors. LSTM is a deep learning Recurrent Neural Network that uses memory cells and gates to remember long-term sequential dependencies, making it better for highly complex, non-linear data but harder to interpret.

**Q: Why did you use FastAPI?**
**A:** FastAPI is modern, incredibly fast, and built on standard Python type hints (Pydantic). It natively generates Swagger UI documentation, making it the industry standard for deploying machine learning APIs over older frameworks like Flask.

**Q: How did you avoid data leakage?**
**A:** I avoided leakage in two ways: First, I used a strict chronological split (no random shuffling) so the model never saw future dates during training. Second, when calculating rolling means, I applied the rolling window to the *lagged* variable (`lag_1`), ensuring the current target value didn't leak into the feature set.

**Q: Why use RMSE, MAE, and MAPE?**
**A:** RMSE penalizes large errors heavily, which is crucial for inventory (where being very wrong causes major losses). MAE provides a highly interpretable average error in absolute sales units. MAPE provides the error as a percentage, which is easier for business stakeholders to understand.

---

# 🔗 SHORT LINKEDIN PROJECT POST

🚀 **Just deployed my End-to-End Time Series Forecasting System!**

Over the past few weeks, I’ve been building a production-ready machine learning pipeline to forecast state-wise sales. I didn't just want to train a model in a Jupyter Notebook—I wanted to build a true backend service.

🛠️ **What I built:**

- Engineered complex temporal & lag features without data leakage.
- Trained **XGBoost, SARIMA, Prophet, and LSTM** models.
- Built an automated leaderboard to dynamically select the best algorithm based on RMSE/MAE.
- Deployed the winning model via a highly scalable **FastAPI** REST backend.

Super proud of how the XGBoost autoregressive loop turned out! Check out the code and architecture below. 👇

#MachineLearning #DataScience #FastAPI #XGBoost #TimeSeries #Python #ArtificialIntelligence

---

# 📝 FINAL PROFESSIONAL PROJECT SUMMARY

*(Ideal for Resume or Portfolio)*

**End-to-End Time Series Forecasting Engine** | *Python, FastAPI, XGBoost, LSTM, Pandas*

- Architected a production-ready forecasting system to predict 8-week state-wise sales, achieving high accuracy by resolving missing temporal data via linear interpolation.
- Engineered robust temporal features, rolling statistics, and autoregressive lags, strictly applying chronological train/test splits to eliminate data leakage.
- Developed automated training pipelines for XGBoost, SARIMA, Prophet, and LSTM architectures, implementing a dynamic comparison module that selected XGBoost as the optimal model based on RMSE.
- Deployed a highly scalable REST API using FastAPI and Pydantic, enabling seamless frontend integration via automated Swagger UI endpoints.
