import os
import pandas as pd

def train_test_split_timeseries(df: pd.DataFrame, train_ratio: float = 0.8, group_col: str = 'State', date_col: str = 'Date') -> tuple:
    """
    Splits time-series data into train and test sets without random shuffling.
    Maintains chronological order. Splits per group (State) to avoid leakage
    and ensure representation across all regions.
    """
    train_dfs = []
    test_dfs = []
    
    # Ensure chronological order
    df = df.sort_values([group_col, date_col]).reset_index(drop=True)
    
    for state, group in df.groupby(group_col):
        # Calculate the split index based on the ratio
        n_samples = len(group)
        split_idx = int(n_samples * train_ratio)
        
        train_dfs.append(group.iloc[:split_idx])
        test_dfs.append(group.iloc[split_idx:])
        
    train_df = pd.concat(train_dfs, ignore_index=True)
    test_df = pd.concat(test_dfs, ignore_index=True)
    
    return train_df, test_df

def run_split_pipeline(input_path: str = "outputs/engineered_features.csv", train_output: str = "outputs/train_data.csv", test_output: str = "outputs/test_data.csv"):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
        
    print(f"Loading engineered data from {input_path}...")
    df = pd.read_csv(input_path)
    
    print("Performing 80/20 Time Series Split (No random shuffling)...")
    train_df, test_df = train_test_split_timeseries(df, train_ratio=0.8)
    
    print(f"\n--- Split Results ---")
    print(f"Original Shape: {df.shape}")
    print(f"Train Shape:    {train_df.shape} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Test Shape:     {test_df.shape} ({len(test_df)/len(df)*100:.1f}%)")
    
    # Save datasets
    os.makedirs(os.path.dirname(train_output), exist_ok=True)
    train_df.to_csv(train_output, index=False)
    test_df.to_csv(test_output, index=False)
    
    print(f"\nTrain data saved to {train_output}")
    print(f"Test data saved to {test_output}")
    
    return train_df, test_df

if __name__ == "__main__":
    run_split_pipeline()
