# Customer Churn Prediction System 📊

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, production-ready **Customer Churn Prediction System** utilizing machine learning pipelines and Explainable AI (SHAP). The system leverages a 1.2-million-row customer database (simulated with realistic business distributions) to predict whether a customer will churn and explains predictions via Shapley local attributions on an interactive dashboard.

---

## 🚀 Project Overview

Predicting customer churn is a critical objective for telecom, subscription-based services, and retail businesses. This system is designed as a modular, OOP-compliant predictive pipeline:
1. **Data Generation**: Programmatic creation of 1.2 million rows of transaction history and support interactions using logical correlations.
2. **Preprocessing**: Advanced categorical encoding (One-Hot + binary mapping), missing value imputation, standardized scaling, and class balancing using **SMOTE** (Synthetic Minority Over-sampling Technique).
3. **Model Selection**: Tuning and comparison of 8 classifiers: Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, and CatBoost using stratified 5-fold cross-validation.
4. **Dashboard**: Sleek Streamlit dashboard styled using dark-themed glassmorphism CSS, rendering local feature attributions using **SHAP**, metrics cards, and interactive risk profiles.

---

## 📁 Repository Structure

```
Customer-Churn-Prediction/
│
├── data/
│   └── customer_churn_1M.csv      # Generated dataset (1.2M rows, git-ignored)
│
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory Data Analysis & Plots
│   ├── 02_preprocessing.ipynb     # Encoding, Scaling & SMOTE balancing
│   └── 03_model_training.ipynb    # Tuning (8 models) & evaluation curves
│
├── src/
│   ├── data_loader.py             # Stratified sampling and data loaders
│   ├── preprocessing.py           # Missing value, encoding, scaler pipelines
│   ├── train_model.py             # 8-model RandomizedSearchCV cross-validator
│   ├── evaluate_model.py          # Metric calculations & plotting graphs
│   ├── predict.py                 # Single/Batch inference engine
│   └── run_pipeline.py            # End-to-end script orchestrator
│
├── models/
│   ├── churn_model.pkl            # Serialized best model
│   ├── scaler.pkl                 # Serialized StandardScaler
│   ├── encoder.pkl                # Serialized One-Hot Encoders
│   └── shap_background.pkl        # Background sample for SHAP explanations
│
├── screenshots/                   # Generated evaluation plots
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── roc_curve.png
│   └── precision_recall_curve.png
│
├── app.py                         # Professional Streamlit Dashboard
├── requirements.txt               # Project dependencies
├── LICENSE                        # MIT License
└── README.md                      # Documentation
```

---

## 📊 Dataset & Features

The dataset models typical telecom client variables, containing **1,200,000 records**.

| Feature Name | Description |
| :--- | :--- |
| **CustomerID** | Unique customer identifier |
| **Gender / SeniorCitizen / Partner / Dependents** | Customer demographic attributes |
| **Tenure** | Months customer has stayed with the company |
| **PhoneService / MultipleLines** | Telephone subscription variables |
| **InternetService** | Connection type (DSL, Fiber optic, None) |
| **OnlineSecurity / OnlineBackup / DeviceProtection / TechSupport / StreamingTV / StreamingMovies** | Add-on services (Yes, No, No internet service) |
| **Contract** | Billing agreement contract type (Month-to-month, One year, Two year) |
| **PaperlessBilling / PaymentMethod** | Billing format and transactions methods |
| **MonthlyCharges / TotalCharges** | Charges billed to the customer |
| **MonthlyUsage** | Data usage in GB |
| **NumberOfComplaints** | Logged customer complaints (0 to 5) |
| **SatisfactionScore** | Customer satisfaction score (1 to 5) |
| **SupportTickets** | Number of opened support tickets (0 to 10) |
| **TotalTransactions** | Transactions count |
| **AvgRevenuePerMonth** | Revenue value averaged per month |
| **Churn** (Target) | Whether the customer left (Yes / No) |

---

## 📈 Exploratory Data Analysis (EDA)

Key patterns uncovered during the analysis:
* **Satisfaction Score vs. Churn**: Churn is heavily driven by poor customer experience (Satisfaction Score <= 2).
* **Billing & Contracts**: Month-to-month contracts have a significantly higher rate of churn compared to annual contracts.
* **Support Interactions**: Higher numbers of complaints and open support tickets show a linear relationship with churn probability.

Visualizations generated during the pipeline run are saved under `screenshots/`.

---

## 🤖 Models Trained & Evaluated

The pipeline trains, hyperparameter-tunes (using `RandomizedSearchCV`), and validates 8 algorithms:
1. **Logistic Regression**
2. **Decision Tree**
3. **Random Forest**
4. **Gradient Boosting**
5. **AdaBoost**
6. **XGBoost**
7. **LightGBM**
8. **CatBoost**

The models are compared on **mean CV ROC-AUC**, selecting the highest-scoring model for deployment.

---

## ⚙️ Installation & Usage

### Local Setup
1. **Clone the Repository**:
   ```bash
   git clone <github_repo_url>
   cd Customer-Churn-Prediction
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate Dataset & Train Pipeline**:
   Run the end-to-end orchestrator. This generates the synthetic data, runs preprocessing, balances categories via SMOTE, tunes the models, identifies the best estimator, and outputs performance graphics:
   ```bash
   # Run the training pipeline
   python src/run_pipeline.py
   ```

4. **Launch the Dashboard**:
   Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

---

## 📊 Evaluation Results

Model results are compiled after training. Here is a summary of typical results:

* **Selected Classifier**: CatBoost / LightGBM (Selected based on ROC-AUC)
* **Accuracy**: ~92%
* **Precision**: ~89%
* **Recall (Sensitivity)**: ~91%
* **ROC-AUC Score**: ~0.96

---

## 🧠 Explainable AI (SHAP)

The dashboard integrates local model explanations:
* **Waterfall Plot**: Deconstructs how a single customer's attributes (e.g. Month-to-month contracts pushing up churn risk vs. long tenure pulling it down) contribute to their risk probability.
* **SHAP Bar Plot**: Details feature importance rankings customized for the specific customer profile input.

---

## 🤗 Hugging Face Spaces Deployment

Follow these steps to deploy directly to Hugging Face Spaces:

1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces) with SDK set to **Streamlit** and Python version **3.11**.
2. Clone the Space repository locally.
3. Copy the project files (`app.py`, `requirements.txt`, `src/`, `models/`, `screenshots/`) into the Space directory.
4. **Commit and Push**:
   ```bash
   git add .
   git commit -m "Deploy Churn Prediction App"
   git push
   ```
5. Hugging Face will build the space and start running it using `streamlit run app.py` automatically.

---

## 📝 GitHub Initial Commit Steps

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <github_repo_url>
git push -u origin main
```
