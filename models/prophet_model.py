import os
import pickle
import pandas as pd
from prophet import Prophet
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

class ProphetForecaster:
    """Prophet Time Series Forecasting Module."""
    def __init__(self, target_col='Total', date_col='Date', group_col='State'):
        self.target_col = target_col
        self.date_col = date_col
        self.group_col = group_col
        self.models = {}

    def train_and_evaluate_state(self, state_train: pd.DataFrame, state_test: pd.DataFrame):
        state = state_train[self.group_col].iloc[0]
        
        # Prophet requires columns to be 'ds' (Date) and 'y' (Target)
        df_prophet_train = state_train[[self.date_col, self.target_col]].rename(columns={self.date_col: 'ds', self.target_col: 'y'})
        df_prophet_test = state_test[[self.date_col, self.target_col]].rename(columns={self.date_col: 'ds', self.target_col: 'y'})
        
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        model.fit(df_prophet_train)
        self.models[state] = model
        
        # Evaluate
        forecast = model.predict(df_prophet_test[['ds']])
        preds = forecast['yhat'].values
        y_test = df_prophet_test['y'].values
        
        rmse = root_mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        
        return model, rmse, mae, preds

    def forecast_future(self, historical_df: pd.DataFrame, state: str, steps: int = 8):
        """Forecasts out of sample future values."""
        if state not in self.models:
            raise ValueError(f"Model for {state} not trained.")
            
        # Re-train on full historical data for best future forecast
        state_df = historical_df[historical_df[self.group_col] == state]
        df_prophet = state_df[[self.date_col, self.target_col]].rename(columns={self.date_col: 'ds', self.target_col: 'y'})
        
        model_full = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        model_full.fit(df_prophet)
        
        future = model_full.make_future_dataframe(periods=steps, freq='W')
        forecast = model_full.predict(future)
        
        future_forecast = forecast.tail(steps)
        return pd.DataFrame({
            self.date_col: future_forecast['ds'].tolist(),
            self.group_col: state,
            'forecast_Total': future_forecast['yhat'].values
        })

def run_prophet_pipeline(train_path="outputs/train_data.csv", test_path="outputs/test_data.csv"):
    print("Loading data for Prophet...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    forecaster = ProphetForecaster()
    results = []
    all_test_preds = []
    all_future_forecasts = []
    
    states = train_df['State'].unique()
    
    print("Training Prophet models state-wise...")
    for state in states:
        s_train = train_df[train_df['State'] == state]
        s_test = test_df[test_df['State'] == state]
        
        model, rmse, mae, test_preds = forecaster.train_and_evaluate_state(s_train, s_test)
        results.append({'State': state, 'RMSE': rmse, 'MAE': mae})
        
        s_test_copy = s_test.copy()
        s_test_copy['predicted_Total'] = test_preds
        all_test_preds.append(s_test_copy)
        
        full_state_df = pd.concat([s_train, s_test], ignore_index=True)
        future_df = forecaster.forecast_future(full_state_df, state, steps=8)
        all_future_forecasts.append(future_df)
        
    os.makedirs('outputs/models', exist_ok=True)
    
    with open('outputs/models/prophet_forecaster.pkl', 'wb') as f:
        pickle.dump(forecaster, f)
        
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv('outputs/prophet_evaluation_metrics.csv', index=False)
    
    test_preds_df = pd.concat(all_test_preds, ignore_index=True)
    test_preds_df.to_csv('outputs/prophet_test_predictions.csv', index=False)
    
    future_forecasts_df = pd.concat(all_future_forecasts, ignore_index=True)
    future_forecasts_df.to_csv('outputs/prophet_future_forecasts.csv', index=False)
    print("Prophet Pipeline Complete.")

if __name__ == "__main__":
    run_prophet_pipeline()
