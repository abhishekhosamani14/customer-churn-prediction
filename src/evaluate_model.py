import os
import matplotlib
matplotlib.use('Agg') # Headless backend for saving figures without UI
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve, classification_report
)

class ModelEvaluator:
    """
    Evaluates trained models and generates performance metrics, reports, and plots.
    """
    def __init__(self, model_name: str, model_instance, X_test: pd.DataFrame, y_test: pd.Series):
        self.model_name = model_name
        self.model = model_instance
        self.X_test = X_test
        self.y_test = y_test
        
        # Predictions
        self.y_pred = None
        self.y_prob = None
        self.metrics = {}
        
    def evaluate(self) -> dict:
        """
        Computes predictions and all requested classification metrics.
        """
        self.y_pred = self.model.predict(self.X_test)
        
        # Check if predict_proba is available
        if hasattr(self.model, "predict_proba"):
            self.y_prob = self.model.predict_proba(self.X_test)[:, 1]
        else:
            self.y_prob = self.model.decision_function(self.X_test)
            # Map decision function to pseudo-probabilities via min-max scaling
            self.y_prob = (self.y_prob - self.y_prob.min()) / (self.y_prob.max() - self.y_prob.min())
            
        self.metrics["accuracy"] = accuracy_score(self.y_test, self.y_pred)
        self.metrics["precision"] = precision_score(self.y_test, self.y_pred, pos_label=1)
        self.metrics["recall"] = recall_score(self.y_test, self.y_pred, pos_label=1)
        self.metrics["f1_score"] = f1_score(self.y_test, self.y_pred, pos_label=1)
        self.metrics["roc_auc"] = roc_auc_score(self.y_test, self.y_prob)
        
        print(f"\nEvaluation Results for {self.model_name}:")
        print(f"  Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"  Precision: {self.metrics['precision']:.4f}")
        print(f"  Recall:    {self.metrics['recall']:.4f}")
        print(f"  F1-Score:  {self.metrics['f1_score']:.4f}")
        print(f"  ROC-AUC:   {self.metrics['roc_auc']:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(self.y_test, self.y_pred))
        
        return self.metrics

    def plot_and_save_all(self, output_dir: str):
        """
        Generates and saves the required evaluation visualizations.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Confusion Matrix Plot
        plt.figure(figsize=(6, 5))
        cm = confusion_matrix(self.y_test, self.y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(f'Confusion Matrix - {self.model_name}')
        plt.tight_layout()
        cm_path = os.path.join(output_dir, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=150)
        plt.close()
        print(f"Saved Confusion Matrix to {cm_path}")
        
        # 2. ROC Curve Plot
        plt.figure(figsize=(7, 6))
        fpr, tpr, _ = roc_curve(self.y_test, self.y_prob)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {self.metrics["roc_auc"]:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {self.model_name}')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        roc_path = os.path.join(output_dir, 'roc_curve.png')
        plt.savefig(roc_path, dpi=150)
        plt.close()
        print(f"Saved ROC Curve to {roc_path}")
        
        # 3. Precision-Recall Curve Plot
        plt.figure(figsize=(7, 6))
        precision, recall, _ = precision_recall_curve(self.y_test, self.y_prob)
        plt.plot(recall, precision, color='blue', lw=2, label=f'Precision-Recall curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {self.model_name}')
        plt.legend(loc="lower left")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        pr_path = os.path.join(output_dir, 'precision_recall_curve.png')
        plt.savefig(pr_path, dpi=150)
        plt.close()
        print(f"Saved Precision-Recall Curve to {pr_path}")
        
        # 4. Feature Importance Plot
        self._plot_feature_importance(output_dir)

    def _plot_feature_importance(self, output_dir: str):
        """
        Extracts and plots feature importances from the model (or coefficients for Logistic Regression).
        """
        features = self.X_test.columns.tolist()
        importances = None
        title = "Feature Importance"
        
        # Try to get feature importances from tree-based models
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        # Try to get coefficients from linear models
        elif hasattr(self.model, "coef_"):
            importances = np.abs(self.model.coef_[0])
            title = "Feature Importance (Absolute Coefficients)"
            
        if importances is not None:
            importance_df = pd.DataFrame({
                'Feature': features,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)
            
            # Save CSV file of feature importances
            importance_df.to_csv(os.path.join(output_dir, "feature_importance.csv"), index=False)
            
            # Plot top 15 features
            plt.figure(figsize=(10, 6))
            top_n = min(15, len(importance_df))
            sns.barplot(
                x='Importance', y='Feature', data=importance_df.head(top_n),
                palette='viridis', hue='Feature', legend=False
            )
            plt.title(f'Top {top_n} {title} - {self.model_name}')
            plt.xlabel('Importance Value')
            plt.ylabel('Features')
            plt.tight_layout()
            feat_path = os.path.join(output_dir, 'feature_importance.png')
            plt.savefig(feat_path, dpi=150)
            plt.close()
            print(f"Saved Feature Importance plot to {feat_path}")
        else:
            print(f"Model {self.model_name} does not support feature importances or coefficients directly.")
