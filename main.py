import argparse
from src.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time Series Forecasting System")
    parser.add_argument("--train", action="store_true", help="Run the training pipeline")
    
    args = parser.parse_args()
    
    if args.train:
        run_pipeline()
    else:
        print("Please specify an action. e.g., python main.py --train")
        print("To run the API, use: uvicorn api.app:app --reload")
