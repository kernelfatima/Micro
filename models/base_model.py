from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_error

class BaseTimeSeriesModel(ABC):
    def __init__(self, target_col='Total', date_col='Date'):
        self.target_col = target_col
        self.date_col = date_col
        self.model = None

    @abstractmethod
    def train(self, train_df: pd.DataFrame):
        """Trains the model on the provided training dataframe."""
        pass

    @abstractmethod
    def predict(self, val_df: pd.DataFrame) -> np.ndarray:
        """Predicts on the validation dataframe."""
        pass
        
    @abstractmethod
    def predict_future(self, historical_df: pd.DataFrame, steps: int = 8):
        """Predicts `steps` into the future given historical data."""
        pass

    def evaluate(self, val_df: pd.DataFrame) -> float:
        """Evaluates model using RMSE."""
        predictions = self.predict(val_df)
        actuals = val_df[self.target_col].values
        # Using scikit-learn's root_mean_squared_error
        rmse = root_mean_squared_error(actuals, predictions)
        return rmse
