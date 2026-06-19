import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.over_sampling import SMOTE
import joblib
import os

class ChurnPreprocessor:
    """
    Handles preprocessing pipeline for Customer Churn:
    - Missing values imputation
    - Binary variable mapping (Label Encoding style)
    - Multi-class categorical variable encoding (One-Hot Encoding)
    - Numerical feature scaling (StandardScaler)
    - Class imbalance handling (SMOTE)
    """
    def __init__(self):
        # Definitions of columns
        self.binary_cols = ["Gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
        self.multiclass_cols = [
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaymentMethod"
        ]
        self.numerical_cols = [
            "Tenure", "MonthlyCharges", "TotalCharges", "MonthlyUsage",
            "NumberOfComplaints", "SatisfactionScore", "SupportTickets",
            "TotalTransactions", "AvgRevenuePerMonth"
        ]
        
        # Binary mappings
        self.binary_mappings = {
            "Gender": {"Male": 1, "Female": 0},
            "Partner": {"Yes": 1, "No": 0},
            "Dependents": {"Yes": 1, "No": 0},
            "PhoneService": {"Yes": 1, "No": 0},
            "PaperlessBilling": {"Yes": 1, "No": 0}
        }
        
        # Scikit-learn transformers
        self.one_hot_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.scaler = StandardScaler()
        
        # Column order after processing
        self.feature_names = []
        self.is_fitted = False

    def _impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Imputes missing values in dataframe.
        """
        df_copy = df.copy()
        for col in self.numerical_cols:
            if col in df_copy.columns:
                median_val = df_copy[col].median()
                df_copy[col] = df_copy[col].fillna(median_val)
        
        all_cat = self.binary_cols + self.multiclass_cols
        for col in all_cat:
            if col in df_copy.columns:
                mode_val = df_copy[col].mode()[0] if not df_copy[col].mode().empty else "Unknown"
                df_copy[col] = df_copy[col].fillna(mode_val)
                
        return df_copy

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        """
        Fits encoder and scaler on training data.
        """
        X_clean = self._impute_missing(X)
        
        # 1. Fit Multi-class OneHotEncoder
        X_cat = X_clean[self.multiclass_cols]
        self.one_hot_encoder.fit(X_cat)
        
        # Get one-hot column names
        try:
            oh_feature_names = list(self.one_hot_encoder.get_feature_names_out(self.multiclass_cols))
        except AttributeError:
            # Fallback for older scikit-learn versions
            oh_feature_names = list(self.one_hot_encoder.get_feature_names(self.multiclass_cols))
            
        # 2. Fit Scaler
        X_num = X_clean[self.numerical_cols]
        self.scaler.fit(X_num)
        
        # Save feature name ordering
        # Feature order: Binary Columns, SeniorCitizen (already numeric 0/1), One-Hot Columns, Scaled Numerical Columns
        self.feature_names = (
            self.binary_cols + 
            ["SeniorCitizen"] + 
            oh_feature_names + 
            self.numerical_cols
        )
        
        self.is_fitted = True
        print("Preprocessor fitted successfully.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms input data using fitted transformers.
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor is not fitted yet. Call fit() first.")
            
        X_clean = self._impute_missing(X)
        
        # Process Binary Columns
        X_processed = pd.DataFrame(index=X_clean.index)
        for col in self.binary_cols:
            mapping = self.binary_mappings[col]
            X_processed[col] = X_clean[col].map(mapping).fillna(0).astype(int)
            
        # Add SeniorCitizen as is
        X_processed["SeniorCitizen"] = X_clean["SeniorCitizen"].fillna(0).astype(int)
        
        # Process Multi-class columns (One-Hot)
        X_cat = X_clean[self.multiclass_cols]
        oh_array = self.one_hot_encoder.transform(X_cat)
        
        try:
            oh_feature_names = list(self.one_hot_encoder.get_feature_names_out(self.multiclass_cols))
        except AttributeError:
            oh_feature_names = list(self.one_hot_encoder.get_feature_names(self.multiclass_cols))
            
        oh_df = pd.DataFrame(oh_array, columns=oh_feature_names, index=X_clean.index)
        X_processed = pd.concat([X_processed, oh_df], axis=1)
        
        # Process Numerical columns (Scaling)
        X_num = X_clean[self.numerical_cols]
        scaled_array = self.scaler.transform(X_num)
        scaled_df = pd.DataFrame(scaled_array, columns=self.numerical_cols, index=X_clean.index)
        
        X_processed = pd.concat([X_processed, scaled_df], axis=1)
        
        # Reorder columns to ensure exact order
        X_processed = X_processed[self.feature_names]
        
        return X_processed

    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None) -> pd.DataFrame:
        """
        Fits and transforms input data.
        """
        self.fit(X, y)
        return self.transform(X)

    def apply_smote(self, X: pd.DataFrame, y: pd.Series, random_state: int = 42):
        """
        Applies SMOTE (Synthetic Minority Over-sampling Technique) to balance classes.
        Returns resampled X and y as DataFrames/Series.
        """
        print(f"Applying SMOTE... Original distribution: {dict(y.value_counts())}")
        smote = SMOTE(random_state=random_state)
        X_res, y_res = smote.fit_resample(X, y)
        
        # Convert back to pandas
        X_res_df = pd.DataFrame(X_res, columns=X.columns)
        y_res_ser = pd.Series(y_res, name=y.name)
        
        print(f"SMOTE applied. New distribution: {dict(y_res_ser.value_counts())}")
        return X_res_df, y_res_ser

    def save(self, models_dir: str):
        """
        Saves preprocessor objects (scaler, encoder, preprocessor details) to models_dir.
        """
        os.makedirs(models_dir, exist_ok=True)
        
        # Save scaler
        scaler_path = os.path.join(models_dir, "scaler.pkl")
        joblib.dump(self.scaler, scaler_path)
        print(f"Saved scaler to {scaler_path}")
        
        # Save encoder (containing multiclass encoder and binary configurations)
        encoder_data = {
            "one_hot_encoder": self.one_hot_encoder,
            "binary_mappings": self.binary_mappings,
            "binary_cols": self.binary_cols,
            "multiclass_cols": self.multiclass_cols,
            "numerical_cols": self.numerical_cols,
            "feature_names": self.feature_names
        }
        encoder_path = os.path.join(models_dir, "encoder.pkl")
        joblib.dump(encoder_data, encoder_path)
        print(f"Saved encoder to {encoder_path}")

    @classmethod
    def load(cls, models_dir: str):
        """
        Loads preprocessor state from saved files.
        """
        scaler_path = os.path.join(models_dir, "scaler.pkl")
        encoder_path = os.path.join(models_dir, "encoder.pkl")
        
        if not os.path.exists(scaler_path) or not os.path.exists(encoder_path):
            raise FileNotFoundError("Preprocessor serialized files not found in models directory.")
            
        preprocessor = cls()
        preprocessor.scaler = joblib.load(scaler_path)
        
        encoder_data = joblib.load(encoder_path)
        preprocessor.one_hot_encoder = encoder_data["one_hot_encoder"]
        preprocessor.binary_mappings = encoder_data["binary_mappings"]
        preprocessor.binary_cols = encoder_data["binary_cols"]
        preprocessor.multiclass_cols = encoder_data["multiclass_cols"]
        preprocessor.numerical_cols = encoder_data["numerical_cols"]
        preprocessor.feature_names = encoder_data["feature_names"]
        preprocessor.is_fitted = True
        
        print("Loaded preprocessor state successfully.")
        return preprocessor
