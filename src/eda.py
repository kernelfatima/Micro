import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(filepath: str) -> pd.DataFrame:
    """Loads the dataset from an Excel file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    return pd.read_excel(filepath)

def perform_basic_eda(df: pd.DataFrame) -> dict:
    """Performs basic exploratory data analysis."""
    eda_results = {}
    
    eda_results['shape'] = df.shape
    eda_results['missing_values'] = df.isnull().sum().to_dict()
    eda_results['duplicates'] = df.duplicated().sum()
    eda_results['dtypes'] = df.dtypes.astype(str).to_dict()
    
    # Ensure Date column is standard datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        eda_results['date_range'] = {
            'min_date': df['Date'].min().strftime('%Y-%m-%d'),
            'max_date': df['Date'].max().strftime('%Y-%m-%d')
        }
        
    if 'State' in df.columns and 'Total' in df.columns:
        eda_results['state_wise_sales'] = df.groupby('State')['Total'].sum().to_dict()
        
    return eda_results

def plot_sales_trend(df: pd.DataFrame, save_dir: str):
    """Plots and saves overall sales trend over time."""
    plt.figure(figsize=(12, 6))
    df_trend = df.groupby('Date')['Total'].sum().reset_index()
    sns.lineplot(data=df_trend, x='Date', y='Total')
    plt.title('Overall Sales Trend Over Time')
    plt.xlabel('Date')
    plt.ylabel('Total Sales')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'sales_trend_over_time.png'))
    plt.close()

def plot_state_wise_comparison(df: pd.DataFrame, save_dir: str):
    """Plots and saves state-wise sales comparison."""
    plt.figure(figsize=(14, 8))
    # Aggregate sales by state and sort
    df_state = df.groupby('State')['Total'].sum().sort_values(ascending=False).reset_index()
    sns.barplot(data=df_state, x='Total', y='State', hue='State', palette='viridis', legend=False)
    plt.title('State-wise Total Sales Comparison')
    plt.xlabel('Total Sales')
    plt.ylabel('State')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'state_wise_sales_comparison.png'))
    plt.close()

def plot_moving_averages(df: pd.DataFrame, save_dir: str, window: int = 4):
    """Plots and saves moving averages of sales over time."""
    plt.figure(figsize=(12, 6))
    df_trend = df.groupby('Date')['Total'].sum().reset_index()
    df_trend = df_trend.sort_values('Date')
    df_trend[f'MA_{window}'] = df_trend['Total'].rolling(window=window).mean()
    
    sns.lineplot(data=df_trend, x='Date', y='Total', label='Actual Sales', alpha=0.5)
    sns.lineplot(data=df_trend, x='Date', y=f'MA_{window}', label=f'{window}-Period Moving Average', color='red')
    
    plt.title(f'Sales Trend with {window}-Period Moving Average')
    plt.xlabel('Date')
    plt.ylabel('Total Sales')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'sales_moving_average.png'))
    plt.close()

def run_eda_pipeline(data_path: str = "data/updated_forecasting_dataset.xlsx", output_dir: str = "outputs/plots"):
    """Runs the full EDA pipeline and saves artifacts."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading data from {data_path}...")
    df = load_data(data_path)
    
    print("Performing Basic EDA...")
    results = perform_basic_eda(df)
    
    print("\n--- EDA Summary ---")
    print(f"Shape: {results.get('shape')}")
    print(f"Duplicates: {results.get('duplicates')}")
    print(f"Date Range: {results.get('date_range')}")
    
    print("\nMissing Values:")
    missing = results.get('missing_values', {})
    if any(count > 0 for count in missing.values()):
        for col, count in missing.items():
            if count > 0:
                print(f"  {col}: {count}")
    else:
        print("  No missing values found.")
            
    print("\nGenerating Plots...")
    plot_sales_trend(df, output_dir)
    plot_state_wise_comparison(df, output_dir)
    plot_moving_averages(df, output_dir)
    
    print(f"EDA complete. Plots saved to {output_dir}/")

if __name__ == "__main__":
    run_eda_pipeline()
