import os
import joblib
import pandas as pd
import numpy as np
from src.preprocessing import ChurnPreprocessor
from src.train_model import ModelTrainer

class ChurnPredictor:
    """
    Handles production predictions for new customer data.
    Loads saved preprocessors and models to perform end-to-end inference.
    """
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.preprocessor = None
        self.model_data = None
        self.model = None
        self.model_name = None
        self._load_pipeline()
        
    def _load_pipeline(self):
        """
        Loads preprocessor and model artifacts from models directory.
        """
        # Load preprocessor
        self.preprocessor = ChurnPreprocessor.load(self.models_dir)
        
        # Load best model
        self.model_data = ModelTrainer.load_model(self.models_dir)
        self.model = self.model_data["model_instance"]
        self.model_name = self.model_data["model_name"]
        
    def predict_single(self, customer_data: dict) -> dict:
        """
        Runs prediction for a single customer.
        Input is a dictionary matching original feature names.
        """
        # Convert dictionary to DataFrame
        df_input = pd.DataFrame([customer_data])
        
        # Ensure correct data types (numeric conversion)
        numeric_cols = [
            "SeniorCitizen", "Tenure", "MonthlyCharges", "TotalCharges", 
            "MonthlyUsage", "NumberOfComplaints", "SatisfactionScore", 
            "SupportTickets", "TotalTransactions", "AvgRevenuePerMonth"
        ]
        for col in numeric_cols:
            if col in df_input.columns:
                df_input[col] = pd.to_numeric(df_input[col])
                
        # Transform inputs
        X_processed = self.preprocessor.transform(df_input)
        
        # Prediction and probabilities
        if hasattr(self.model, "predict_proba"):
            prob = float(self.model.predict_proba(X_processed)[0, 1])
        else:
            decision = float(self.model.decision_function(X_processed)[0])
            # Sigmoid fallback if probability isn't directly available (which shouldn't happen for our classifiers)
            prob = 1.0 / (1.0 + np.exp(-decision))
            
        pred_label = "Yes" if prob >= 0.5 else "No"
        
        # Risk Categories
        if prob <= 0.30:
            risk_level = "Low Risk"
        elif prob <= 0.70:
            risk_level = "Medium Risk"
        else:
            risk_level = "High Risk"
            
        return {
            "prediction": pred_label,
            "probability": prob,
            "risk_level": risk_level,
            "model_used": self.model_name
        }

    def predict_batch(self, batch_df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs prediction for a batch of customers.
        Input is a pandas DataFrame.
        """
        # Copy input df
        df_out = batch_df.copy()
        
        # Transform
        X_processed = self.preprocessor.transform(df_out)
        
        # Probabilities
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_processed)[:, 1]
        else:
            decision = self.model.decision_function(X_processed)
            probs = 1.0 / (1.0 + np.exp(-decision))
            
        df_out["Churn_Probability"] = probs
        df_out["Churn_Prediction"] = np.where(probs >= 0.5, "Yes", "No")
        
        # Map risk levels
        conditions = [
            (df_out["Churn_Probability"] <= 0.30),
            (df_out["Churn_Probability"] > 0.30) & (df_out["Churn_Probability"] <= 0.70),
            (df_out["Churn_Probability"] > 0.70)
        ]
        choices = ["Low Risk", "Medium Risk", "High Risk"]
        df_out["Risk_Level"] = np.select(conditions, choices, default="Low Risk")
        
        return df_out
