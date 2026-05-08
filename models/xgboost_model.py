import os
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

class XGBoostForecaster:
    """
    XGBoost Forecasting Module that leverages lag features.
    Iteratively predicts future steps to dynamically update lagged values.
    """
    def __init__(self, target_col='Total', date_col='Date', group_col='State'):
        self.target_col = target_col
        self.date_col = date_col
        self.group_col = group_col
        
        # Features generated in feature_engineering.py
        self.features = [
            'year', 'month', 'day_of_week', 'week_of_year', 'holiday_flag',
            'lag_1', 'lag_7', 'lag_30', 'rolling_mean_7', 'rolling_std_7'
        ]
        
        self.models = {}

    def train_and_evaluate_state(self, state_train: pd.DataFrame, state_test: pd.DataFrame):
        state = state_train[self.group_col].iloc[0]
        
        X_train = state_train[self.features]
        y_train = state_train[self.target_col]
        X_test = state_test[self.features]
        y_test = state_test[self.target_col]
        
        # Initialize and train
        model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        
        self.models[state] = model
        
        # Evaluate
        preds = model.predict(X_test)
        rmse = root_mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        
        return model, rmse, mae, preds

    def plot_feature_importance(self, save_dir='outputs/plots'):
        """Plots average feature importance across all state models."""
        os.makedirs(save_dir, exist_ok=True)
        
        importance_dict = {feature: [] for feature in self.features}
        
        for state, model in self.models.items():
            importances = model.feature_importances_
            for feat, imp in zip(self.features, importances):
                importance_dict[feat].append(imp)
                
        # Calculate mean importance
        mean_importance = {feat: np.mean(vals) for feat, vals in importance_dict.items()}
        
        # Plot
        plt.figure(figsize=(10, 6))
        df_imp = pd.DataFrame(list(mean_importance.items()), columns=['Feature', 'Importance']).sort_values('Importance', ascending=False)
        sns.barplot(x='Importance', y='Feature', data=df_imp, palette='viridis', hue='Feature', legend=False)
        plt.title('Average XGBoost Feature Importance Across All States')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'xgboost_feature_importance.png'))
        plt.close()

    def forecast_future(self, historical_df: pd.DataFrame, state: str, steps: int = 8):
        """
        Iterative autoregressive forecasting for the next `steps` weeks.
        Requires iterative recalculation of lag features.
        """
        if state not in self.models:
            raise ValueError(f"Model for state {state} has not been trained.")
            
        model = self.models[state]
        state_df = historical_df[historical_df[self.group_col] == state].copy()
        
        # Ensure chronological order
        state_df = state_df.sort_values(self.date_col).reset_index(drop=True)
        last_date = pd.to_datetime(state_df[self.date_col].iloc[-1])
        
        future_dates = []
        future_preds = []
        
        # Iteratively predict one step ahead and update lags
        for i in range(1, steps + 1):
            next_date = last_date + pd.Timedelta(weeks=i)
            
            # Create a new dummy row
            new_row = {
                self.date_col: next_date,
                self.group_col: state,
                self.target_col: 0, # Placeholder
                'year': next_date.year,
                'month': next_date.month,
                'day_of_week': next_date.dayofweek,
                'week_of_year': next_date.isocalendar().week,
                'holiday_flag': 1 if next_date.month in [11, 12] else 0
            }
            
            state_df = pd.concat([state_df, pd.DataFrame([new_row])], ignore_index=True)
            
            # Recalculate dynamic lag features
            state_df['lag_1'] = state_df[self.target_col].shift(1)
            state_df['lag_7'] = state_df[self.target_col].shift(7)
            state_df['lag_30'] = state_df[self.target_col].shift(30)
            
            state_df['rolling_mean_7'] = state_df['lag_1'].rolling(window=7).mean()
            state_df['rolling_std_7'] = state_df['lag_1'].rolling(window=7).std()
            
            # Fill NAs
            state_df = state_df.fillna(0)
            
            # Get features for prediction
            X_next = state_df.iloc[-1:][self.features]
            
            # Predict
            pred = model.predict(X_next)[0]
            
            # Update the dataframe with the prediction so next iteration's lag_1 is correct
            state_df.loc[state_df.index[-1], self.target_col] = pred
            
            future_dates.append(next_date)
            future_preds.append(pred)
            
        return pd.DataFrame({
            self.date_col: future_dates,
            self.group_col: state,
            'forecast_Total': future_preds
        })

def run_xgboost_pipeline(train_path="outputs/train_data.csv", test_path="outputs/test_data.csv"):
    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Ensure datetimes are parsed
    train_df['Date'] = pd.to_datetime(train_df['Date'])
    test_df['Date'] = pd.to_datetime(test_df['Date'])
    
    forecaster = XGBoostForecaster()
    
    results = []
    all_test_preds = []
    all_future_forecasts = []
    
    states = train_df['State'].unique()
    
    print("Training XGBoost models state-wise...")
    for state in states:
        s_train = train_df[train_df['State'] == state]
        s_test = test_df[test_df['State'] == state]
        
        # Train and Evaluate
        model, rmse, mae, test_preds = forecaster.train_and_evaluate_state(s_train, s_test)
        results.append({
            'State': state, 
            'RMSE': rmse, 
            'MAE': mae
        })
        
        # Save Test Predictions
        s_test_copy = s_test.copy()
        s_test_copy['predicted_Total'] = test_preds
        all_test_preds.append(s_test_copy)
        
        # Forecast 8 weeks into the future
        full_state_df = pd.concat([s_train, s_test], ignore_index=True)
        future_df = forecaster.forecast_future(full_state_df, state, steps=8)
        all_future_forecasts.append(future_df)
        
    # --- Generate Plots ---
    print("Plotting feature importances...")
    forecaster.plot_feature_importance()
    
    # --- Save Artifacts ---
    os.makedirs('outputs/models', exist_ok=True)
    
    # 1. Save Model
    model_path = 'outputs/models/xgboost_forecaster.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(forecaster, f)
        
    # 2. Save Metrics
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv('outputs/xgboost_evaluation_metrics.csv', index=False)
    
    # 3. Save Predictions
    test_preds_df = pd.concat(all_test_preds, ignore_index=True)
    test_preds_df.to_csv('outputs/xgboost_test_predictions.csv', index=False)
    
    future_forecasts_df = pd.concat(all_future_forecasts, ignore_index=True)
    future_forecasts_df.to_csv('outputs/xgboost_future_forecasts.csv', index=False)
    
    print("\n--- XGBoost Pipeline Complete ---")
    print(f"Overall Average RMSE: {metrics_df['RMSE'].mean():.2f}")
    print(f"Overall Average MAE: {metrics_df['MAE'].mean():.2f}")
    print("\nArtifacts saved:")
    print(f"- Models: {model_path}")
    print("- Feature Importance Plot: outputs/plots/xgboost_feature_importance.png")
    print("- Metrics: outputs/xgboost_evaluation_metrics.csv")
    print("- Test Preds: outputs/xgboost_test_predictions.csv")
    print("- Future Forecasts: outputs/xgboost_future_forecasts.csv")

if __name__ == "__main__":
    run_xgboost_pipeline()
