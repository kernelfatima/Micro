from src.data_processing import load_and_clean_data
from src.feature_engineering import create_features, train_val_split_ts
from models.model_selector import select_best_model
import os

def run_pipeline(data_path: str = "data/updated_forecasting_dataset.xlsx"):
    """
    End-to-end pipeline to load data, engineer features, split, and select best models.
    """
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        return

    print("Loading and cleaning data...")
    df = load_and_clean_data(data_path)
    
    print("Generating features...")
    df_features = create_features(df)
    
    print("Splitting data into train/val (Time Series Split)...")
    # Test on last 8 weeks
    train_df, val_df = train_val_split_ts(df_features, test_weeks=8)
    
    states = df['State'].unique()
    
    results = []
    
    for state in states:
        state_train = train_df[train_df['State'] == state]
        state_val = val_df[val_df['State'] == state]
        
        if len(state_train) == 0 or len(state_val) == 0:
            print(f"Skipping {state} due to insufficient data.")
            continue
            
        best_name, best_rmse = select_best_model(state_train, state_val, state)
        results.append({'State': state, 'Best Model': best_name, 'RMSE': best_rmse})
        
    print("\n--- Pipeline Complete ---")
    import pandas as pd
    results_df = pd.DataFrame(results)
    print(results_df)
