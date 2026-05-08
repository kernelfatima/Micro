import os
import pickle
import pandas as pd
from models.arima_model import ARIMAModel
from models.prophet_model import ProphetModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel

def select_best_model(train_df: pd.DataFrame, val_df: pd.DataFrame, state: str):
    """
    Trains all models, evaluates them on the validation set using RMSE,
    and saves the best model to the outputs folder.
    """
    print(f"--- Training models for {state} ---")
    
    models = {
        'ARIMA': ARIMAModel(),
        'Prophet': ProphetModel(),
        'XGBoost': XGBoostModel(),
        'LSTM': LSTMModel()
    }
    
    best_model_name = None
    best_model = None
    best_rmse = float('inf')
    
    for name, model in models.items():
        try:
            print(f"Training {name}...")
            model.train(train_df)
            rmse = model.evaluate(val_df)
            print(f"{name} RMSE: {rmse:.4f}")
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_model_name = name
                best_model = model
        except Exception as e:
            print(f"Failed to train/evaluate {name}: {e}")
            
    if best_model is None:
        raise ValueError(f"All models failed for state {state}")
        
    print(f"*** Best model for {state}: {best_model_name} (RMSE: {best_rmse:.4f}) ***")
    
    # Save the best model
    os.makedirs('outputs', exist_ok=True)
    model_path = os.path.join('outputs', f"{state}_best_model.pkl")
    
    # For deep learning or Prophet models, pickle might be tricky depending on the wrapper.
    # In a fully robust production system, we'd save weights explicitly. 
    # For the assignment, we package the Python object.
    with open(model_path, 'wb') as f:
        pickle.dump({
            'state': state,
            'model_name': best_model_name,
            'rmse': best_rmse,
            'model': best_model
        }, f)
        
    print(f"Model saved to {model_path}\n")
    return best_model_name, best_rmse
