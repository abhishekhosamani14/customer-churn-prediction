import os
import sys
import pandas as pd

# Add the project root to path to ensure imports work correctly
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_loader import DataLoader
from src.preprocessing import ChurnPreprocessor
from src.train_model import ModelTrainer
from src.evaluate_model import ModelEvaluator

def run_ml_pipeline():
    print("==================================================")
    print("STARTING CUSTOMER CHURN ML PIPELINE RUN")
    print("==================================================")
    
    # Path configuration
    data_path = "d:/Averis solutions project/Customer-Churn-Prediction/data/customer_churn_1M.csv"
    models_dir = "d:/Averis solutions project/Customer-Churn-Prediction/models"
    screenshots_dir = "d:/Averis solutions project/Customer-Churn-Prediction/screenshots"
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(screenshots_dir, exist_ok=True)
    
    # 1. Load Data
    required_cols = [
        "Gender", "SeniorCitizen", "Partner", "Dependents", "Tenure", 
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", 
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", 
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", 
        "MonthlyCharges", "TotalCharges", "MonthlyUsage", "NumberOfComplaints", 
        "SatisfactionScore", "SupportTickets", "TotalTransactions", 
        "AvgRevenuePerMonth", "Churn"
    ]
    
    loader = DataLoader(data_path)
    loader.validate_schema(required_cols)
    
    # Sample data: 20k train, 5k test (for execution efficiency on standard CPU environments)
    train_df, test_df = loader.get_split_samples(sample_size=20000, test_size=5000, random_state=42)
    
    # Separate features and target
    X_train = train_df.drop(columns=["CustomerID", "Churn"])
    y_train = train_df["Churn"].map({"Yes": 1, "No": 0})
    
    X_test = test_df.drop(columns=["CustomerID", "Churn"])
    y_test = test_df["Churn"].map({"Yes": 1, "No": 0})
    
    # 2. Preprocess Data
    preprocessor = ChurnPreprocessor()
    print("\nFitting and transforming training features...")
    X_train_processed = preprocessor.fit_transform(X_train, y_train)
    print("Transforming testing features...")
    X_test_processed = preprocessor.transform(X_test)
    
    # Save scaler and encoder
    preprocessor.save(models_dir)
    
    # Apply SMOTE to training data to handle class imbalance
    X_train_resampled, y_train_resampled = preprocessor.apply_smote(X_train_processed, y_train, random_state=42)
    
    # 3. Model Training & Tuning
    trainer = ModelTrainer(random_state=42)
    # Using cv_folds=5, and n_iter=3 to ensure robust search while maintaining execution efficiency
    comparison_df = trainer.train_and_tune(
        X_train_resampled, y_train_resampled, cv_folds=5, n_iter=3
    )
    
    # Save the best model
    trainer.save_best_model(models_dir)
    
    # Save SHAP background data
    import joblib
    shap_bg_path = os.path.join(models_dir, "shap_background.pkl")
    joblib.dump(X_train_resampled.head(200), shap_bg_path)
    print(f"Saved SHAP background data to {shap_bg_path}")
    
    # Save comparison dataframe to models folder for reference in app
    comparison_df.to_csv(os.path.join(models_dir, "model_comparison.csv"), index=True)
    
    # 4. Model Evaluation
    best_model_name = trainer.best_model_name
    best_model = trainer.best_model
    
    evaluator = ModelEvaluator(best_model_name, best_model, X_test_processed, y_test)
    evaluator.evaluate()
    evaluator.plot_and_save_all(screenshots_dir)
    
    print("\n==================================================")
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    run_ml_pipeline()
