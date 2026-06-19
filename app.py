import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap

# Ensure src/ is in python path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predict import ChurnPredictor

# Set page config
st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a professional dark glassmorphism look
st.markdown("""
<style>
    /* Main container styling */
    .reportview-container {
        background: #0f111a;
    }
    
    /* Background gradients */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(26, 20, 50, 1) 0%, rgba(10, 10, 18, 1) 90%) !important;
    }
    
    /* Headers styling */
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    .main-title {
        background: linear-gradient(90deg, #a5b4fc 0%, #c084fc 50%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    
    .subtitle {
        color: #cbd5e1 !important;
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Custom cards for layout */
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 24px;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        margin-bottom: 20px;
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 255, 255, 0.15);
    }
    
    /* Risk levels badges */
    .badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: 700;
        text-align: center;
        font-size: 1rem;
        width: 100%;
        margin-top: 10px;
    }
    
    .low-risk {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981 !important;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .medium-risk {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b !important;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    
    .high-risk {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444 !important;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    /* Prediction large metrics */
    .metric-value {
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 2px;
        color: #ffffff !important;
    }
    
    .churn-yes {
        color: #ef4444 !important;
    }
    
    .churn-no {
        color: #10b981 !important;
    }
    
    /* Streamlit overrides */
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        color: white !important;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
        transition: opacity 0.3s ease;
    }
    .stButton>button:hover {
        opacity: 0.9;
        color: white !important;
    }
    
    .reset-btn>button {
        background: transparent;
        color: #94a3b8 !important;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
    .reset-btn>button:hover {
        background: rgba(255, 255, 255, 0.05);
        color: white !important;
        border-color: rgba(255, 255, 255, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# App Titles
st.markdown("<div class='main-title'>Customer Churn Analytics</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>End-to-End Predictive Pipeline & Explainable AI Dashboard</div>", unsafe_allow_html=True)

# Setup path constants
MODELS_DIR = "d:/Averis solutions project/Customer-Churn-Prediction/models"
SCREENSHOTS_DIR = "d:/Averis solutions project/Customer-Churn-Prediction/screenshots"

# Fallback paths for Hugging Face Spaces deployment
if not os.path.exists(MODELS_DIR):
    MODELS_DIR = "models"
    SCREENSHOTS_DIR = "screenshots"

# Cache prediction model loading
@st.cache_resource
def load_churn_predictor():
    try:
        return ChurnPredictor(MODELS_DIR)
    except Exception as e:
        st.error(f"Error loading model: {e}. Please run the pipeline script first to train and serialize model assets.")
        return None

predictor = load_churn_predictor()

# Session state setup for resetting inputs
def init_session_state():
    defaults = {
        "gender": "Male",
        "senior_citizen": "No",
        "partner": "No",
        "dependents": "No",
        "tenure": 12,
        "contract": "Month-to-month",
        "internet_service": "Fiber optic",
        "payment_method": "Electronic check",
        "monthly_charges": 70.0,
        "satisfaction_score": 3,
        "number_of_complaints": 0,
        "support_tickets": 0
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()

def reset_callback():
    st.session_state.gender = "Male"
    st.session_state.senior_citizen = "No"
    st.session_state.partner = "No"
    st.session_state.dependents = "No"
    st.session_state.tenure = 12
    st.session_state.contract = "Month-to-month"
    st.session_state.internet_service = "Fiber optic"
    st.session_state.payment_method = "Electronic check"
    st.session_state.monthly_charges = 70.0
    st.session_state.satisfaction_score = 3
    st.session_state.number_of_complaints = 0
    st.session_state.support_tickets = 0

# Sidebar inputs
st.sidebar.markdown("### 👤 Customer Attributes")

gender_input = st.sidebar.selectbox("Gender", ["Male", "Female"], key="gender")
senior_input = st.sidebar.selectbox("Senior Citizen", ["Yes", "No"], key="senior_citizen")
partner_input = st.sidebar.selectbox("Partner", ["Yes", "No"], key="partner")
dependents_input = st.sidebar.selectbox("Dependents", ["Yes", "No"], key="dependents")

st.sidebar.markdown("### 📞 Subscription Settings")
tenure_input = st.sidebar.slider("Tenure (Months)", min_value=1, max_value=72, key="tenure")
contract_input = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"], key="contract")
internet_input = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], key="internet_service")
payment_input = st.sidebar.selectbox(
    "Payment Method", 
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    key="payment_method"
)
monthly_charges_input = st.sidebar.slider("Monthly Charges ($)", min_value=18.0, max_value=125.0, key="monthly_charges")

st.sidebar.markdown("### 🛠️ Support & Satisfaction")
satisfaction_input = st.sidebar.slider("Satisfaction Score (1-5)", min_value=1, max_value=5, key="satisfaction_score")
complaints_input = st.sidebar.slider("Number Of Complaints (0-5)", min_value=0, max_value=5, key="number_of_complaints")
tickets_input = st.sidebar.slider("Support Tickets (0-10)", min_value=0, max_value=10, key="support_tickets")

# Action Buttons
st.sidebar.markdown("---")
col_pred, col_reset = st.sidebar.columns(2)

with col_pred:
    predict_btn = st.button("Predict Churn")

with col_reset:
    st.markdown("<div class='reset-btn'>", unsafe_allow_html=True)
    reset_btn = st.button("Reset Inputs", on_click=reset_callback)
    st.markdown("</div>", unsafe_allow_html=True)

# Main Area Layout
tab_dashboard, tab_model_performance, tab_explainable_ai = st.tabs([
    "🔮 Predict & Risk Profiling",
    "📈 Model Evaluation & Metrics",
    "🧠 Explainable AI (SHAP)"
])

# Create dictionary of inputs
# Map secondary columns logically for preprocessor compatibilities
phone_service_val = "No" if internet_input == "No" else "Yes" # Logical mapping
multiple_lines_val = "No"
online_security_val = "No internet service" if internet_input == "No" else "No"
online_backup_val = "No internet service" if internet_input == "No" else "No"
device_protection_val = "No internet service" if internet_input == "No" else "No"
tech_support_val = "No internet service" if internet_input == "No" else "No"
streaming_tv_val = "No internet service" if internet_input == "No" else "No"
streaming_movies_val = "No internet service" if internet_input == "No" else "No"
paperless_billing_val = "Yes"

# Calculate charges and usage estimates consistent with synthetic rules
monthly_usage_val = 250.0 if internet_input == "Fiber optic" else (80.0 if internet_input == "DSL" else 5.0)
total_charges_val = monthly_charges_input * tenure_input
total_transactions_val = int(tenure_input * 1.2)
avg_revenue_val = (total_charges_val / tenure_input) + (total_transactions_val * 0.15)

input_data = {
    "Gender": gender_input,
    "SeniorCitizen": 1 if senior_input == "Yes" else 0,
    "Partner": partner_input,
    "Dependents": dependents_input,
    "Tenure": tenure_input,
    "PhoneService": phone_service_val,
    "MultipleLines": multiple_lines_val,
    "InternetService": internet_input,
    "OnlineSecurity": online_security_val,
    "OnlineBackup": online_backup_val,
    "DeviceProtection": device_protection_val,
    "TechSupport": tech_support_val,
    "StreamingTV": streaming_tv_val,
    "StreamingMovies": streaming_movies_val,
    "Contract": contract_input,
    "PaperlessBilling": paperless_billing_val,
    "PaymentMethod": payment_input,
    "MonthlyCharges": monthly_charges_input,
    "TotalCharges": total_charges_val,
    "MonthlyUsage": monthly_usage_val,
    "NumberOfComplaints": complaints_input,
    "SatisfactionScore": satisfaction_input,
    "SupportTickets": tickets_input,
    "TotalTransactions": total_transactions_val,
    "AvgRevenuePerMonth": avg_revenue_val
}

# Model details loaded check
if predictor is None:
    st.info("Train the model first by executing the scripts to visualize results.")
else:
    # ---------------- TAB 1: PREDICTION DASHBOARD ----------------
    with tab_dashboard:
        # Default Prediction on Load
        res = predictor.predict_single(input_data)
        
        col_res1, col_res2 = st.columns([1, 1])
        
        with col_res1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("### Churn Analysis Output")
            
            # Prediction Title Styling
            pred_class = "churn-yes" if res["prediction"] == "Yes" else "churn-no"
            pred_text = "YES (Will Churn)" if res["prediction"] == "Yes" else "NO (Will Retain)"
            
            st.markdown(f"<div class='metric-value {pred_class}'>{pred_text}</div>", unsafe_allow_html=True)
            st.markdown("<strong>Prediction probability:</strong>", unsafe_allow_html=True)
            st.progress(res["probability"])
            st.markdown(f"**Probability Score:** {res['probability'] * 100:.2f}%")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_res2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("### Customer Risk Profile")
            
            # Map risk badges
            if res["risk_level"] == "Low Risk":
                badge_class = "low-risk"
            elif res["risk_level"] == "Medium Risk":
                badge_class = "medium-risk"
            else:
                badge_class = "high-risk"
                
            st.markdown(f"<div class='metric-value'>{res['risk_level']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='badge {badge_class}'>Action Threshold: {res['risk_level']}</div>", unsafe_allow_html=True)
            
            # Context recommendation
            if res["risk_level"] == "High Risk":
                st.warning("⚠️ CRITICAL: Customer exhibits high churn signs. Recommend immediate retention offer or customer support callback.")
            elif res["risk_level"] == "Medium Risk":
                st.info("ℹ️ ATTENTION: Customer showing warning signs. Monitor usage patterns and send feedback surveys.")
            else:
                st.success("✅ HEALTHY: Customer has stable attributes. Retain standard service updates.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### 📊 Customer Profile Summary Details")
        
        # Display inputs in formatted columns
        col_det1, col_det2, col_det3 = st.columns(3)
        with col_det1:
            st.write(f"**Demographics:** {gender_input} | Senior Citizen: {senior_input} | Dependents: {dependents_input}")
            st.write(f"**Tenure:** {tenure_input} months")
        with col_det2:
            st.write(f"**Contract:** {contract_input}")
            st.write(f"**Internet service:** {internet_input}")
            st.write(f"**Payment method:** {payment_input}")
        with col_det3:
            st.write(f"**Monthly charges:** ${monthly_charges_input:.2f}")
            st.write(f"**Complaints:** {complaints_input} | Support Tickets: {tickets_input}")
            st.write(f"**Satisfaction score:** {satisfaction_input}/5")
        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- TAB 2: MODEL PERFORMANCE ----------------
    with tab_model_performance:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(f"### Model Architecture: {predictor.model_name}")
        
        # Load and render metrics if comparison file exists
        comparison_path = os.path.join(MODELS_DIR, "model_comparison.csv")
        if os.path.exists(comparison_path):
            comp_df = pd.read_csv(comparison_path, index_col=0)
            st.markdown("#### Classifier Candidate Comparisons (5-Fold CV ROC-AUC)")
            st.dataframe(comp_df.style.highlight_max(axis=0, color="rgba(168, 85, 247, 0.25)", subset=["mean_cv_roc_auc"]))
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Performance Images
        col_img1, col_img2 = st.columns(2)
        
        with col_img1:
            cm_img_path = os.path.join(SCREENSHOTS_DIR, "confusion_matrix.png")
            if os.path.exists(cm_img_path):
                st.image(cm_img_path, caption="Confusion Matrix on Test Dataset", use_container_width=True)
            else:
                st.info("Confusion matrix graph will appear once pipeline runs.")
                
        with col_img2:
            fi_img_path = os.path.join(SCREENSHOTS_DIR, "feature_importance.png")
            if os.path.exists(fi_img_path):
                st.image(fi_img_path, caption="Top Feature Importances", use_container_width=True)
            else:
                st.info("Feature importance graph will appear once pipeline runs.")
                
        # Additional Performance Curves
        col_img3, col_img4 = st.columns(2)
        with col_img3:
            roc_img_path = os.path.join(SCREENSHOTS_DIR, "roc_curve.png")
            if os.path.exists(roc_img_path):
                st.image(roc_img_path, caption="Receiver Operating Characteristic (ROC) Curve", use_container_width=True)
        with col_img4:
            pr_img_path = os.path.join(SCREENSHOTS_DIR, "precision_recall_curve.png")
            if os.path.exists(pr_img_path):
                st.image(pr_img_path, caption="Precision-Recall Curve", use_container_width=True)

    # ---------------- TAB 3: EXPLAINABLE AI (SHAP) ----------------
    with tab_explainable_ai:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### SHAP (SHapley Additive exPlanations) Local Attribution")
        st.write("SHAP values explain how individual customer attributes deviate prediction probability from the baseline (average churn rate).")
        
        # Load SHAP background data
        bg_path = os.path.join(MODELS_DIR, "shap_background.pkl")
        if not os.path.exists(bg_path):
            st.warning("SHAP background data sample not found. Please verify models/shap_background.pkl exists.")
        else:
            shap_background = joblib.load(bg_path)
            
            # Prepare input data for explanation
            df_single = pd.DataFrame([input_data])
            # Type casting
            numeric_cols = [
                "SeniorCitizen", "Tenure", "MonthlyCharges", "TotalCharges", 
                "MonthlyUsage", "NumberOfComplaints", "SatisfactionScore", 
                "SupportTickets", "TotalTransactions", "AvgRevenuePerMonth"
            ]
            for col in numeric_cols:
                df_single[col] = pd.to_numeric(df_single[col])
                
            # Process single record
            X_single_processed = predictor.preprocessor.transform(df_single)
            
            # Compute SHAP
            with st.spinner("Calculating SHAP attributions (typically 1-3 seconds)..."):
                try:
                    # Generic explainer
                    explainer = shap.Explainer(predictor.model, shap_background)
                    shap_values = explainer(X_single_processed)
                    
                    # Handle binary classifier output dimension splits
                    # Tree-based or linear models from sklearn/lightgbm/xgboost/catboost may output 3D values (n_samples, n_features, n_classes)
                    # or 2D values depending on classifier interface.
                    is_multiclass_shape = False
                    if len(shap_values.shape) == 3:
                        is_multiclass_shape = True
                        
                    # Extract class 1 (Churn = Yes) shape slice
                    if is_multiclass_shape:
                        shap_explanation = shap_values[..., 1]
                    else:
                        shap_explanation = shap_values
                    
                    # 1. Waterfall plot (Local Attribution)
                    st.markdown("#### 1. Waterfall Attribution Plot")
                    st.write("Shows positive (red/push to churn) and negative (blue/pull to retention) contributions of the features for **this customer**.")
                    
                    fig, ax = plt.subplots(figsize=(10, 5))
                    shap.plots.waterfall(shap_explanation[0], show=False, max_display=12)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                    
                    # 2. Local bar plot (Feature Importance for this record)
                    st.markdown("#### 2. Local Feature Contributions")
                    fig, ax = plt.subplots(figsize=(10, 5))
                    shap.plots.bar(shap_explanation[0], show=False, max_display=12)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                    
                except Exception as ex:
                    st.error(f"Failed to generate SHAP plots: {ex}")
                    st.write("Retrying with a simpler TreeExplainer fallback...")
                    try:
                        # Fallback
                        tree_explainer = shap.TreeExplainer(predictor.model)
                        raw_shap_vals = tree_explainer.shap_values(X_single_processed)
                        
                        # Handle lists or np.arrays
                        if isinstance(raw_shap_vals, list):
                            local_shap = raw_shap_vals[1][0] # class 1, sample 0
                        elif isinstance(raw_shap_vals, np.ndarray):
                            if len(raw_shap_vals.shape) == 3:
                                local_shap = raw_shap_vals[0, :, 1]
                            else:
                                local_shap = raw_shap_vals[0]
                        else:
                            local_shap = raw_shap_vals
                            
                        # Create artificial explanation object for plotting
                        exp_obj = shap.Explanation(
                            values=local_shap,
                            base_values=tree_explainer.expected_value[1] if isinstance(tree_explainer.expected_value, list) else tree_explainer.expected_value,
                            data=X_single_processed.iloc[0].values,
                            feature_names=X_single_processed.columns.tolist()
                        )
                        
                        fig, ax = plt.subplots(figsize=(10, 5))
                        shap.plots.waterfall(exp_obj, show=False, max_display=12)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    except Exception as ex2:
                        st.error(f"Fallback also failed: {ex2}")
                        st.info("Check if model requirements support SHAP tree explanations.")
        st.markdown("</div>", unsafe_allow_html=True)
