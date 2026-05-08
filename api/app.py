from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router

app = FastAPI(
    title="Production Time Series Forecasting API",
    description="Production-ready API for retrieving state-wise 8-week sales forecasts.",
    version="1.1.0"
)

# Add CORS middleware for production frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include endpoints
app.include_router(router)
