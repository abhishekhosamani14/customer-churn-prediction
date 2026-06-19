import os
import time
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

class ModelTrainer:
    """
    Manages the training, tuning, comparison, and serialization of ML models.
    """
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.best_model_name = None
        self.best_model = None
        self.cv_results = {}
        
    def _get_classifiers_and_grids(self):
        """
        Defines the 8 classifiers and their corresponding hyperparameter grids for RandomizedSearchCV.
        """
        classifiers = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, random_state=self.random_state, solver="liblinear"
            ),
            "Decision Tree": DecisionTreeClassifier(random_state=self.random_state),
            "Random Forest": RandomForestClassifier(random_state=self.random_state, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(random_state=self.random_state),
            "AdaBoost": AdaBoostClassifier(random_state=self.random_state),
            "XGBoost": XGBClassifier(
                use_label_encoder=False, eval_metric="logloss", 
                random_state=self.random_state, n_jobs=-1
            ),
            "LightGBM": LGBMClassifier(random_state=self.random_state, n_jobs=-1, verbosity=-1),
            "CatBoost": CatBoostClassifier(random_state=self.random_state, verbose=0)
        }
        
        # Hyperparameter search grids (simplified for speed and practicality while remaining effective)
        param_grids = {
            "Logistic Regression": {
                "C": np.logspace(-3, 3, 7),
                "penalty": ["l1", "l2"]
            },
            "Decision Tree": {
                "max_depth": [3, 5, 10, None],
                "min_samples_split": [2, 5, 10],
                "criterion": ["gini", "entropy"]
            },
            "Random Forest": {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5, 10]
            },
            "Gradient Boosting": {
                "n_estimators": [50, 100],
                "learning_rate": [0.01, 0.1, 0.2],
                "max_depth": [3, 5]
            },
            "AdaBoost": {
                "n_estimators": [50, 100, 150],
                "learning_rate": [0.01, 0.1, 1.0]
            },
            "XGBoost": {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 6, 9],
                "learning_rate": [0.01, 0.1, 0.2],
                "subsample": [0.7, 0.9, 1.0]
            },
            "LightGBM": {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 6, 9, -1],
                "learning_rate": [0.01, 0.1, 0.2],
                "num_leaves": [15, 31, 63]
            },
            "CatBoost": {
                "iterations": [50, 100, 200],
                "depth": [4, 6, 8],
                "learning_rate": [0.01, 0.1, 0.2]
            }
        }
        
        return classifiers, param_grids

    def train_and_tune(self, X_train: pd.DataFrame, y_train: pd.Series, cv_folds: int = 5, n_iter: int = 3):
        """
        Runs hyperparameter tuning using RandomizedSearchCV and 5-fold CV for all 8 models.
        Compares results and selects the best model based on mean CV ROC-AUC score.
        """
        classifiers, param_grids = self._get_classifiers_and_grids()
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        self.cv_results = {}
        
        for name, clf in classifiers.items():
            print(f"\nTuning and training {name}...")
            start_time = time.time()
            
            grid = param_grids[name]
            # Set up RandomizedSearchCV
            rs = RandomizedSearchCV(
                estimator=clf,
                param_distributions=grid,
                n_iter=n_iter,
                scoring="roc_auc",
                cv=cv,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=0
            )
            
            # Fit model
            rs.fit(X_train, y_train)
            elapsed_time = time.time() - start_time
            
            best_score = rs.best_score_
            best_params = rs.best_params_
            best_estimator = rs.best_estimator_
            
            # Store results
            self.models[name] = best_estimator
            self.cv_results[name] = {
                "mean_cv_roc_auc": best_score,
                "best_params": best_params,
                "tuning_time_sec": elapsed_time
            }
            
            print(f"{name} completed in {elapsed_time:.1f}s. Best CV ROC-AUC: {best_score:.4f}")
            
        # Select best model based on ROC-AUC
        self.best_model_name = max(self.cv_results, key=lambda k: self.cv_results[k]["mean_cv_roc_auc"])
        self.best_model = self.models[self.best_model_name]
        
        print("\n=== Model Comparison Summary ===")
        comparison_df = pd.DataFrame(self.cv_results).T.sort_values(by="mean_cv_roc_auc", ascending=False)
        print(comparison_df)
        print(f"\nBest Model Selected: {self.best_model_name} (CV ROC-AUC: {comparison_df.loc[self.best_model_name, 'mean_cv_roc_auc']:.4f})")
        
        return comparison_df

    def save_best_model(self, models_dir: str):
        """
        Saves the best trained model to models_dir as churn_model.pkl.
        """
        if self.best_model is None:
            raise ValueError("No model trained yet. Call train_and_tune() first.")
            
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, "churn_model.pkl")
        
        # Save model details alongside model instance
        save_data = {
            "model_name": self.best_model_name,
            "model_instance": self.best_model,
            "cv_results": self.cv_results
        }
        
        joblib.dump(save_data, model_path)
        print(f"Saved best model ({self.best_model_name}) to {model_path}")
        
    @classmethod
    def load_model(cls, models_dir: str):
        """
        Loads the best model state from saved file.
        """
        model_path = os.path.join(models_dir, "churn_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
            
        save_data = joblib.load(model_path)
        print(f"Loaded model '{save_data['model_name']}' successfully.")
        return save_data
