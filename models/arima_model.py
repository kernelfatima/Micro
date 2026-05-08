import os
import pickle
import pandas as pd
import numpy as np
import pmdarima as pm
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
import warnings

# Suppress warnings from statsmodels/pmdarima
warnings.filterwarnings("ignore")

class SARIMAForecaster:
    """
    Reusable ARIMA/SARIMA Forecaster module.
    Automatically tunes parameters using stepwise search.
    """
    def __init__(self, target_col='Total', date_col='Date', group_col='State'):
        self.target_col = target_col
        self.date_col = date_col
        self.group_col = group_col
        self.models = {}  # Dictionary to store trained models per state

    def train_and_evaluate_state(self, state_train: pd.DataFrame, state_test: pd.DataFrame, seasonal_m: int = 4):
        """
        Trains model for a single state, evaluates it on the test set.
        seasonal_m: The period for seasonal differencing. 4 is used for monthly seasonality proxy on weekly data.
        """
        state = state_train[self.group_col].iloc[0]
        y_train = state_train[self.target_col].values
        y_test = state_test[self.target_col].values
        
        # Auto parameter tuning using pmdarima
        print(f"[{state}] Tuning SARIMA parameters...")
        model = pm.auto_arima(
            y_train, 
            seasonal=True, 
            m=seasonal_m, 
            stepwise=True, 
            trace=False,
            suppress_warnings=True, 
            error_action="ignore",
            n_jobs=1
        )
        
        self.models[state] = model
        
        # Evaluate on test set
        preds = model.predict(n_periods=len(y_test))
        rmse = root_mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        
        print(f"[{state}] Best Model: {model.order} {model.seasonal_order} | RMSE: {rmse:.2f} | MAE: {mae:.2f}")
        
        return model, rmse, mae, preds

    def forecast_future(self, historical_df: pd.DataFrame, state: str, steps: int = 8):
        """
        Forecasts next `steps` weeks for a specific state.
        Assumes the model is already trained. For best results, we update the model 
        with the test data before forecasting into the unknown future.
        """
        if state not in self.models:
            raise ValueError(f"Model for state {state} has not been trained yet.")
            
        model = self.models[state]
        state_df = historical_df[historical_df[self.group_col] == state]
        last_date = pd.to_datetime(state_df[self.date_col].iloc[-1])
        
        # We can update the model with the test data if we want, but pmdarima update is stateful.
        # If the model was trained on train data, and we want to forecast from the end of test data,
        # we update the model with the test observations.
        # Since we use this in the pipeline after concatting train+test, we just assume the model 
        # needs to be refit or updated. 
        # For simplicity, if we pass full historical_df, we just refit the model with known best params.
        
        # Refit with known best parameters on full data
        y_full = state_df[self.target_col].values
        model_full = pm.ARIMA(order=model.order, seasonal_order=model.seasonal_order, suppress_warnings=True)
        model_full.fit(y_full)
            
        future_preds = model_full.predict(n_periods=steps)
        future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, steps + 1)]
        
        return pd.DataFrame({
            self.date_col: future_dates,
            self.group_col: state,
            'forecast_Total': future_preds
        })

def run_sarima_pipeline(train_path="outputs/train_data.csv", test_path="outputs/test_data.csv"):
    """Main pipeline execution for SARIMA."""
    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    forecaster = SARIMAForecaster()
    
    results = []
    all_test_preds = []
    all_future_forecasts = []
    
    states = train_df['State'].unique()
    
    for state in states:
        s_train = train_df[train_df['State'] == state]
        s_test = test_df[test_df['State'] == state]
        
        # Train and Evaluate
        model, rmse, mae, test_preds = forecaster.train_and_evaluate_state(s_train, s_test)
        results.append({
            'State': state, 
            'RMSE': rmse, 
            'MAE': mae, 
            'Order': str(model.order), 
            'Seasonal_Order': str(model.seasonal_order)
        })
        
        # Save Test Predictions
        s_test_copy = s_test.copy()
        s_test_copy['predicted_Total'] = test_preds
        all_test_preds.append(s_test_copy)
        
        # Forecast 8 weeks into the future
        full_state_df = pd.concat([s_train, s_test], ignore_index=True)
        future_df = forecaster.forecast_future(full_state_df, state, steps=8)
        all_future_forecasts.append(future_df)
        
    # --- Save Artifacts ---
    os.makedirs('outputs/models', exist_ok=True)
    
    # 1. Save Model
    model_path = 'outputs/models/sarima_forecaster.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(forecaster, f)
        
    # 2. Save Metrics
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv('outputs/sarima_evaluation_metrics.csv', index=False)
    
    # 3. Save Predictions
    test_preds_df = pd.concat(all_test_preds, ignore_index=True)
    test_preds_df.to_csv('outputs/sarima_test_predictions.csv', index=False)
    
    future_forecasts_df = pd.concat(all_future_forecasts, ignore_index=True)
    future_forecasts_df.to_csv('outputs/sarima_future_forecasts.csv', index=False)
    
    print("\n--- SARIMA Pipeline Complete ---")
    print(f"Overall Average RMSE: {metrics_df['RMSE'].mean():.2f}")
    print(f"Overall Average MAE: {metrics_df['MAE'].mean():.2f}")
    print("\nArtifacts saved:")
    print(f"- Models: {model_path}")
    print("- Metrics: outputs/sarima_evaluation_metrics.csv")
    print("- Test Preds: outputs/sarima_test_predictions.csv")
    print("- Future Forecasts: outputs/sarima_future_forecasts.csv")

if __name__ == "__main__":
    run_sarima_pipeline()
