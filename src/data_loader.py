import os
import pandas as pd
import numpy as np

class DataLoader:
    """
    Handles loading, validating, and sampling the customer churn dataset.
    """
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.df = None

    def load_data(self) -> pd.DataFrame:
        """
        Loads the CSV file from disk.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at: {self.data_path}")
        
        print(f"Loading data from {self.data_path}...")
        self.df = pd.read_csv(self.data_path)
        print(f"Successfully loaded dataset with shape: {self.df.shape}")
        return self.df

    def validate_schema(self, required_columns: list) -> bool:
        """
        Validates that all required columns are present in the dataset.
        """
        if self.df is None:
            self.load_data()
        
        missing_cols = [col for col in required_columns if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in dataset: {missing_cols}")
        
        print("Schema validation passed.")
        return True

    def get_split_samples(self, sample_size: int = 100000, test_size: int = 20000, random_state: int = 42):
        """
        Returns a representative sample of training and testing data using stratified sampling
        to ensure class balance is preserved. This is crucial for training speed and efficiency.
        """
        if self.df is None:
            self.load_data()
            
        # Target column
        target = "Churn"
        
        # Verify target is in df
        if target not in self.df.columns:
            raise ValueError(f"Target column '{target}' not found in dataframe.")
            
        # Group by target for stratified sampling
        df_yes = self.df[self.df[target] == "Yes"]
        df_no = self.df[self.df[target] == "No"]
        
        churn_rate = len(df_yes) / len(self.df)
        
        # Calculate sample sizes per class for train
        train_yes_size = int(sample_size * churn_rate)
        train_no_size = sample_size - train_yes_size
        
        # Calculate sample sizes per class for test
        test_yes_size = int(test_size * churn_rate)
        test_no_size = test_size - test_yes_size
        
        # Sample indexes
        np.random.seed(random_state)
        
        yes_indices = df_yes.index.values
        no_indices = df_no.index.values
        
        np.random.shuffle(yes_indices)
        np.random.shuffle(no_indices)
        
        train_yes_idx = yes_indices[:train_yes_size]
        test_yes_idx = yes_indices[train_yes_size:train_yes_size + test_yes_size]
        
        train_no_idx = no_indices[:train_no_size]
        test_no_idx = no_indices[train_no_size:train_no_size + test_no_size]
        
        train_idx = np.concatenate([train_yes_idx, train_no_idx])
        test_idx = np.concatenate([test_yes_idx, test_no_idx])
        
        # Shuffle indices
        np.random.shuffle(train_idx)
        np.random.shuffle(test_idx)
        
        train_df = self.df.loc[train_idx].copy()
        test_df = self.df.loc[test_idx].copy()
        
        print(f"Stratified samples generated:")
        print(f"  - Train Set: {train_df.shape} (Churn rate: {(train_df[target] == 'Yes').mean():.2%})")
        print(f"  - Test Set: {test_df.shape} (Churn rate: {(test_df[target] == 'Yes').mean():.2%})")
        
        return train_df, test_df
