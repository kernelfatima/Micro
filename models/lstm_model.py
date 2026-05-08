import os
import pickle
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

# Suppress TensorFlow logging for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')

class LSTMForecaster:
    """
    LSTM Deep Learning Forecasting Module using TensorFlow/Keras.
    Handles sequential data generation, state-wise scaling, and autoregressive forecasting.
    """
    def __init__(self, target_col='Total', date_col='Date', group_col='State', sequence_length=8):
        self.target_col = target_col
        self.date_col = date_col
        self.group_col = group_col
        self.sequence_length = sequence_length
        
        self.models = {}
        self.scalers = {}

    def _create_sequences(self, data):
        """Generates sequences of shape (samples, sequence_length, features)"""
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length)])
            y.append(data[i + self.sequence_length])
        return np.array(X), np.array(y)

    def train_and_evaluate_state(self, state_train: pd.DataFrame, state_test: pd.DataFrame):
        state = state_train[self.group_col].iloc[0]
        
        # Independent Scaling per state
        scaler = MinMaxScaler(feature_range=(0, 1))
        
        train_data = state_train[[self.target_col]].values
        test_data = state_test[[self.target_col]].values
        
        if len(train_data) <= self.sequence_length:
            print(f"[{state}] Insufficient training data.")
            return None, None, None, None
            
        scaled_train = scaler.fit_transform(train_data)
        self.scalers[state] = scaler
        
        X_train, y_train = self._create_sequences(scaled_train)
        
        # Build LSTM Architecture
        model = Sequential([
            Input(shape=(self.sequence_length, 1)),
            LSTM(50, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        
        # Train Model
        print(f"[{state}] Training LSTM...")
        model.fit(X_train, y_train, epochs=40, batch_size=8, verbose=0)
        self.models[state] = model
        
        # Evaluate on test set
        # Prepend last `sequence_length` items from train to test to predict first test item
        combined_data = np.vstack((train_data[-self.sequence_length:], test_data))
        scaled_combined = scaler.transform(combined_data)
        
        X_test, _ = self._create_sequences(scaled_combined)
        
        scaled_preds = model.predict(X_test, verbose=0)
        preds = scaler.inverse_transform(scaled_preds).flatten()
        
        y_test_flat = test_data.flatten()
        rmse = root_mean_squared_error(y_test_flat, preds)
        mae = mean_absolute_error(y_test_flat, preds)
        
        return model, rmse, mae, preds

    def forecast_future(self, historical_df: pd.DataFrame, state: str, steps: int = 8):
        """Autoregressive forecasting for future unseen steps."""
        if state not in self.models:
            raise ValueError(f"Model for {state} not trained.")
            
        model = self.models[state]
        scaler = self.scalers[state]
        
        state_df = historical_df[historical_df[self.group_col] == state].copy()
        state_df = state_df.sort_values(self.date_col)
        last_date = pd.to_datetime(state_df[self.date_col].iloc[-1])
        
        data = state_df[[self.target_col]].values
        scaled_data = scaler.transform(data)
        
        # Get the last sequence
        current_seq = scaled_data[-self.sequence_length:]
        future_preds_scaled = []
        
        # Autoregressive loop
        for _ in range(steps):
            pred = model.predict(current_seq.reshape(1, self.sequence_length, 1), verbose=0)[0]
            future_preds_scaled.append(pred)
            current_seq = np.append(current_seq[1:], [pred], axis=0)
            
        future_preds = scaler.inverse_transform(future_preds_scaled).flatten()
        future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, steps + 1)]
        
        return pd.DataFrame({
            self.date_col: future_dates,
            self.group_col: state,
            'forecast_Total': future_preds
        })

def run_lstm_pipeline(train_path="outputs/train_data.csv", test_path="outputs/test_data.csv"):
    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    train_df['Date'] = pd.to_datetime(train_df['Date'])
    test_df['Date'] = pd.to_datetime(test_df['Date'])
    
    forecaster = LSTMForecaster()
    
    results = []
    all_test_preds = []
    all_future_forecasts = []
    
    states = train_df['State'].unique()
    
    print("Training LSTM models state-wise (this may take a few minutes)...")
    for state in states:
        model, rmse, mae, test_preds = forecaster.train_and_evaluate_state(
            train_df[train_df['State'] == state], 
            test_df[test_df['State'] == state]
        )
        if model is None:
            continue
            
        results.append({'State': state, 'RMSE': rmse, 'MAE': mae})
        
        s_test_copy = test_df[test_df['State'] == state].copy()
        s_test_copy['predicted_Total'] = test_preds
        all_test_preds.append(s_test_copy)
        
        full_state_df = pd.concat([train_df[train_df['State'] == state], test_df[test_df['State'] == state]], ignore_index=True)
        future_df = forecaster.forecast_future(full_state_df, state, steps=8)
        all_future_forecasts.append(future_df)
        
    # --- Save Artifacts ---
    os.makedirs('outputs/models', exist_ok=True)
    os.makedirs('outputs/models/lstm_state_models', exist_ok=True)
    
    # 1. Save Models and Scalers
    for state, model in forecaster.models.items():
        # Save TF Keras model directly to disk
        model.save(f'outputs/models/lstm_state_models/lstm_{state}.keras')
        # Remove object reference so we can safely pickle the forecaster scalers
        forecaster.models[state] = f'outputs/models/lstm_state_models/lstm_{state}.keras'
        
    with open('outputs/models/lstm_forecaster_scalers.pkl', 'wb') as f:
        pickle.dump(forecaster, f)
        
    # 2. Save Metrics
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv('outputs/lstm_evaluation_metrics.csv', index=False)
    
    # 3. Save Predictions
    test_preds_df = pd.concat(all_test_preds, ignore_index=True)
    test_preds_df.to_csv('outputs/lstm_test_predictions.csv', index=False)
    
    future_forecasts_df = pd.concat(all_future_forecasts, ignore_index=True)
    future_forecasts_df.to_csv('outputs/lstm_future_forecasts.csv', index=False)
    
    print("\n--- LSTM Pipeline Complete ---")
    print(f"Overall Average RMSE: {metrics_df['RMSE'].mean():.2f}")
    print(f"Overall Average MAE: {metrics_df['MAE'].mean():.2f}")
    print("\nArtifacts saved to outputs/")

if __name__ == "__main__":
    run_lstm_pipeline()
