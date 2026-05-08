from pydantic import BaseModel, Field
from typing import List

class ForecastItem(BaseModel):
    date: str = Field(..., description="The date of the forecast in YYYY-MM-DD format")
    predicted_sales: float = Field(..., description="The forecasted sales total")

class ForecastResponse(BaseModel):
    state: str = Field(..., description="The requested state")
    best_model: str = Field(..., description="The model automatically selected via RMSE leaderboard")
    next_8_weeks_forecast: List[ForecastItem] = Field(..., description="Chronological 8-week forecast")
    
class HealthResponse(BaseModel):
    status: str
    message: str
