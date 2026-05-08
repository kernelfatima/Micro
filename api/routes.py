import os
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from api.schemas import ForecastResponse, ForecastItem, HealthResponse
import logging

# Configure logger
logger = logging.getLogger("api")

router = APIRouter()

@router.get("/forecast", response_model=ForecastResponse)
def get_forecast(state: str = Query(..., description="The US State to get the forecast for (e.g., Texas)")):
    """
    Returns the 8-week sales forecast for the requested state using the automatically selected best model.
    """
    leaderboard_path = "outputs/leaderboard.csv"
    if not os.path.exists(leaderboard_path):
        logger.error("Leaderboard file missing.")
        raise HTTPException(status_code=503, detail="Model comparison leaderboard not found. Please run the model comparison module first.")
        
    try:
        # 1. Automatically determine the best model for the state
        leaderboard = pd.read_csv(leaderboard_path)
        state_ranks = leaderboard[(leaderboard['State'] == state) & (leaderboard['Is_Best'] == True)]
        
        if state_ranks.empty:
            raise HTTPException(status_code=404, detail=f"No trained models found for state: {state}")
            
        best_model_name = state_ranks.iloc[0]['Model']
        logger.info(f"Best model for {state} resolved to {best_model_name}")
        
        # 2. Load the best model's predictions
        # For a production batch-forecasting system, serving pre-computed out-of-sample forecasts 
        # is significantly faster and more stable than instantiating heavy TF/XGB objects in the web worker.
        forecast_path = f"outputs/{best_model_name.lower()}_future_forecasts.csv"
        
        if not os.path.exists(forecast_path):
             logger.error(f"Missing forecast file for model {best_model_name}")
             raise HTTPException(status_code=500, detail=f"Forecast file missing for best model: {best_model_name}")
             
        forecast_df = pd.read_csv(forecast_path)
        state_forecast = forecast_df[forecast_df['State'] == state]
        
        if state_forecast.empty:
             raise HTTPException(status_code=404, detail=f"Forecast data missing for state: {state}")
             
        # Format chronological JSON response
        # Sort by Date to ensure chronological order
        state_forecast['Date'] = pd.to_datetime(state_forecast['Date'])
        state_forecast = state_forecast.sort_values('Date')
        
        forecast_items = [
            ForecastItem(
                date=str(row['Date']).split(' ')[0], 
                predicted_sales=round(float(row['forecast_Total']), 2)
            )
            for _, row in state_forecast.iterrows()
        ]
        
        return ForecastResponse(
            state=state,
            best_model=best_model_name,
            next_8_weeks_forecast=forecast_items
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Internal error: {str(e)}")
        raise HTTPException(status_code=500, detail="An internal server error occurred while retrieving the forecast.")

@router.get("/health", response_model=HealthResponse)
def health_check():
    """System health check endpoint."""
    return HealthResponse(status="healthy", message="FastAPI Forecasting Backend is operational.")
