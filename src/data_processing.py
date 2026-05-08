import os
import pandas as pd
import numpy as np

def load_data(filepath: str) -> pd.DataFrame:
    """Loads dataset from Excel."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    return pd.read_excel(filepath)

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handles missing values safely using forward and backward filling."""
    # Ensure chronological order first
    df = df.sort_values(['State', 'Date']).reset_index(drop=True)
    # Forward fill then backward fill within each state to avoid leakage across states
    df['Total'] = df.groupby('State')['Total'].ffill().bfill()
    return df

def aggregate_and_handle_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures dates are continuous by resampling to weekly frequency
    and aggregates sales by state to maintain uniform time steps.
    """
    processed_dfs = []
    
    for state, state_df in df.groupby('State'):
        # Set Date as index for resampling
        state_df = state_df.set_index('Date')
        
        # Resample to weekly ('W') to fill in any missing dates in the sequence
        state_df_resampled = state_df.resample('W').agg({
            'Total': 'sum',  # Aggregate weekly sales
            'State': 'first'
        }).reset_index()
        
        # If new weeks were introduced, they will have 0 total sales initially or NaNs depending on agg
        # We replace 0/NaN with linear interpolation to handle these missing dates smoothly
        state_df_resampled['Total'] = state_df_resampled['Total'].replace(0, np.nan).interpolate(method='linear').fillna(0)
        state_df_resampled['State'] = state
        
        processed_dfs.append(state_df_resampled)
        
    return pd.concat(processed_dfs, ignore_index=True)

def run_preprocessing_pipeline(input_path: str, output_path: str):
    """Executes the full preprocessing pipeline and saves the result."""
    print(f"Loading data from {input_path}...")
    df = load_data(input_path)
    
    print("Formatting dates and maintaining chronological order...")
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['State', 'Date']).reset_index(drop=True)
    
    print("Handling missing values safely...")
    df = handle_missing_values(df)
    
    print("Aggregating weekly sales and handling missing dates...")
    processed_df = aggregate_and_handle_missing_dates(df)
    
    # Save the processed data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    processed_df.to_csv(output_path, index=False)
    print(f"Preprocessing complete. Data saved to {output_path}")
    
    return processed_df

if __name__ == "__main__":
    input_file = "data/updated_forecasting_dataset.xlsx"
    output_file = "outputs/processed_data.csv"
    run_preprocessing_pipeline(input_file, output_file)













# import os
# import pandas as pd
# import numpy as np


# def load_data(filepath: str) -> pd.DataFrame:
#     """Loads dataset from Excel."""
    
#     if not os.path.exists(filepath):
#         raise FileNotFoundError(f"Data file not found: {filepath}")
    
#     return pd.read_excel(filepath)


# def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
#     """Handles missing values safely using forward and backward filling."""

#     # Ensure chronological order
#     df = df.sort_values(['State', 'Date']).reset_index(drop=True)

#     # Fill missing values state-wise
#     df['Total'] = (
#         df.groupby('State')['Total']
#         .ffill()
#         .bfill()
#     )

#     return df


# def aggregate_and_handle_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Resamples weekly data and handles missing dates safely.
#     """

#     processed_dfs = []

#     for state, state_df in df.groupby('State'):

#         # Set datetime index
#         state_df = state_df.set_index('Date')

#         # Weekly aggregation
#         state_df_resampled = (
#             state_df
#             .resample('W')
#             .agg({
#                 'Total': 'sum',
#                 'State': 'first'
#             })
#             .reset_index()
#         )

#         # Handle missing totals
#         state_df_resampled['Total'] = (
#             state_df_resampled['Total']
#             .replace(0, np.nan)
#             .interpolate(method='linear')
#             .fillna(0)
#         )

#         state_df_resampled['State'] = state

#         processed_dfs.append(state_df_resampled)

#     return pd.concat(processed_dfs, ignore_index=True)


# def run_preprocessing_pipeline(input_path: str, output_path: str):
#     """
#     Executes full preprocessing pipeline.
#     """

#     print(f"Loading data from {input_path}...")

#     df = load_data(input_path)

#     print("Formatting dates...")

#     df['Date'] = pd.to_datetime(df['Date'])

#     df = (
#         df
#         .sort_values(['State', 'Date'])
#         .reset_index(drop=True)
#     )

#     print("Handling missing values...")

#     df = handle_missing_values(df)

#     print("Handling missing dates and weekly aggregation...")

#     processed_df = aggregate_and_handle_missing_dates(df)

#     # Create output folder
#     os.makedirs(os.path.dirname(output_path), exist_ok=True)

#     # Save processed dataset
#     processed_df.to_csv(output_path, index=False)

#     print(f"Processed data saved to: {output_path}")

#     return processed_df


# def load_and_clean_data(file_path):
#     """
#     Wrapper function used by pipeline.py
#     """

#     output_path = "outputs/processed_data.csv"

#     return run_preprocessing_pipeline(file_path, output_path)


# if __name__ == "__main__":

#     input_file = "data/updated_forecasting_dataset.xlsx"

#     output_file = "outputs/processed_data.csv"

#     run_preprocessing_pipeline(input_file, output_file)