import os
import numpy as np
import pandas as pd

def generate_dataset(num_records=1200000, random_state=42):
    np.random.seed(random_state)
    print(f"Generating {num_records} customer churn records...")
    
    # 1. CustomerID
    customer_ids = [f"CUST{i:07d}" for i in range(1, num_records + 1)]
    
    # 2. Demographics
    gender = np.random.choice(["Male", "Female"], size=num_records, p=[0.5, 0.5])
    senior_citizen = np.random.choice([0, 1], size=num_records, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], size=num_records, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], size=num_records, p=[0.3, 0.7])
    
    # 3. Tenure (1 to 72 months)
    # We will make tenure slightly bimodal (new customers and very loyal customers)
    tenure = np.concatenate([
        np.random.randint(1, 12, size=num_records // 3),
        np.random.randint(12, 48, size=num_records // 3),
        np.random.randint(48, 73, size=num_records - 2 * (num_records // 3))
    ])
    np.random.shuffle(tenure)
    
    # 4. Services
    phone_service = np.random.choice(["Yes", "No"], size=num_records, p=[0.9, 0.1])
    
    multiple_lines = np.where(phone_service == "No", "No phone service", 
                              np.random.choice(["Yes", "No"], size=num_records, p=[0.45, 0.55]))
    
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], size=num_records, p=[0.35, 0.45, 0.2])
    
    # Internet add-ons
    def generate_internet_addon(internet_service, p_yes=0.4):
        addon = np.where(internet_service == "No", "No internet service",
                         np.random.choice(["Yes", "No"], size=num_records, p=[p_yes, 1-p_yes]))
        return addon
    
    online_security = generate_internet_addon(internet_service, 0.35)
    online_backup = generate_internet_addon(internet_service, 0.40)
    device_protection = generate_internet_addon(internet_service, 0.38)
    tech_support = generate_internet_addon(internet_service, 0.36)
    streaming_tv = generate_internet_addon(internet_service, 0.45)
    streaming_movies = generate_internet_addon(internet_service, 0.46)
    
    # 5. Billing and Contracts
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], size=num_records, p=[0.55, 0.20, 0.25])
    paperless_billing = np.random.choice(["Yes", "No"], size=num_records, p=[0.6, 0.4])
    payment_method = np.random.choice([
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ], size=num_records, p=[0.34, 0.23, 0.21, 0.22])
    
    # 6. Usage and Support metrics
    # Number of complaints (0 to 5) - higher for Month-to-month, fiber optic, and new customers
    lambda_complaints = np.zeros(num_records)
    lambda_complaints += np.where(contract == "Month-to-month", 0.8, 0.2)
    lambda_complaints += np.where(internet_service == "Fiber optic", 0.4, 0.1)
    lambda_complaints += np.where(tenure < 12, 0.5, 0.1)
    lambda_complaints = np.clip(lambda_complaints, 0.1, 2.0)
    number_of_complaints = np.random.poisson(lambda_complaints)
    number_of_complaints = np.clip(number_of_complaints, 0, 5)
    
    # Support tickets (0 to 10) - correlated with complaints and fiber optic
    lambda_tickets = number_of_complaints * 1.5 + np.where(internet_service == "Fiber optic", 1.2, 0.5)
    support_tickets = np.random.poisson(lambda_tickets)
    support_tickets = np.clip(support_tickets, 0, 10)
    
    # Satisfaction score (1 to 5) - negatively correlated with complaints and tickets
    satisfaction_base = 5 - (number_of_complaints * 0.8) - (support_tickets * 0.2)
    satisfaction_noise = np.random.normal(0, 0.5, size=num_records)
    satisfaction_score = np.round(np.clip(satisfaction_base + satisfaction_noise, 1, 5)).astype(int)
    
    # Monthly usage in GB
    monthly_usage = np.zeros(num_records)
    monthly_usage = np.where(internet_service == "Fiber optic", np.random.normal(250, 80, size=num_records), monthly_usage)
    monthly_usage = np.where(internet_service == "DSL", np.random.normal(80, 30, size=num_records), monthly_usage)
    monthly_usage = np.where(internet_service == "No", np.random.normal(5, 3, size=num_records), monthly_usage)
    monthly_usage = np.clip(monthly_usage, 0, 600).astype(float)
    
    # Total Transactions
    total_transactions = (tenure * 1.2 + np.random.normal(5, 3, size=num_records)).astype(int)
    total_transactions = np.clip(total_transactions, 1, 100)
    
    # 7. Charges
    # Calculate MonthlyCharges based on services
    monthly_charges = np.zeros(num_records)
    # Base connection charge
    monthly_charges += 20.0
    # Phone services
    monthly_charges += np.where(phone_service == "Yes", 10.0, 0.0)
    monthly_charges += np.where(multiple_lines == "Yes", 15.0, 0.0)
    # Internet services
    monthly_charges += np.where(internet_service == "DSL", 30.0, 0.0)
    monthly_charges += np.where(internet_service == "Fiber optic", 50.0, 0.0)
    # Add-ons
    monthly_charges += np.where(online_security == "Yes", 8.0, 0.0)
    monthly_charges += np.where(online_backup == "Yes", 8.0, 0.0)
    monthly_charges += np.where(device_protection == "Yes", 10.0, 0.0)
    monthly_charges += np.where(tech_support == "Yes", 9.0, 0.0)
    monthly_charges += np.where(streaming_tv == "Yes", 12.0, 0.0)
    monthly_charges += np.where(streaming_movies == "Yes", 12.0, 0.0)
    # Add small Gaussian noise
    monthly_charges += np.random.normal(0, 3.0, size=num_records)
    monthly_charges = np.clip(monthly_charges, 18.0, 125.0)
    
    # TotalCharges = MonthlyCharges * Tenure with noise
    total_charges = monthly_charges * tenure + np.random.normal(0, 15.0, size=num_records)
    total_charges = np.clip(total_charges, monthly_charges, None) # Must be at least monthly charges
    
    # AvgRevenuePerMonth
    avg_revenue = (total_charges / tenure) + (total_transactions * 0.15)
    # If tenure is 0 (though we started tenure at 1), fall back to monthly charges
    avg_revenue = np.where(tenure == 0, monthly_charges, avg_revenue)
    avg_revenue = np.clip(avg_revenue, 10.0, 150.0)
    
    # 8. Target Variable: Churn (Yes/No)
    # We will build a logit function to determine Churn probability
    # Logistic function: P(Churn = Yes) = 1 / (1 + exp(-z))
    # Let's define the logit z:
    z = -1.5 # Intercept
    
    # Factor 1: Satisfaction Score (Strongest driver, negative coeff)
    z -= 1.8 * (satisfaction_score - 3.0)
    
    # Factor 2: Contract (Month-to-month is high risk, Two year is very low risk)
    z += np.where(contract == "Month-to-month", 1.2, 0.0)
    z -= np.where(contract == "Two year", 1.5, 0.0)
    z -= np.where(contract == "One year", 0.5, 0.0)
    
    # Factor 3: Tenure (Shorter tenure means higher risk)
    z -= 0.04 * (tenure - 20)
    
    # Factor 4: Number of Complaints & Support Tickets
    z += 0.8 * number_of_complaints
    z += 0.15 * support_tickets
    
    # Factor 5: Internet Service (Fiber optic has slightly higher churn rate due to cost/expectations)
    z += np.where(internet_service == "Fiber optic", 0.4, 0.0)
    
    # Factor 6: Payment Method (Electronic check has higher churn)
    z += np.where(payment_method == "Electronic check", 0.5, 0.0)
    
    # Factor 7: Monthly Charges (High monthly charges = high churn)
    z += 0.02 * (monthly_charges - 60.0)
    
    # Add random logistic noise
    z += np.random.logistic(0, 1.0, size=num_records)
    
    # Calculate Probability
    prob = 1.0 / (1.0 + np.exp(-z))
    
    # Sample Churn
    churn = np.where(prob >= 0.5, "Yes", "No")
    
    # Double check churn rate
    churn_rate = (churn == "Yes").mean()
    print(f"Dataset generated. Churn rate: {churn_rate:.2%}")
    
    # Create DataFrame
    df = pd.DataFrame({
        "CustomerID": customer_ids,
        "Gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": np.round(monthly_charges, 2),
        "TotalCharges": np.round(total_charges, 2),
        "MonthlyUsage": np.round(monthly_usage, 1),
        "NumberOfComplaints": number_of_complaints,
        "SatisfactionScore": satisfaction_score,
        "SupportTickets": support_tickets,
        "TotalTransactions": total_transactions,
        "AvgRevenuePerMonth": np.round(avg_revenue, 2),
        "Churn": churn
    })
    
    return df

if __name__ == "__main__":
    output_dir = "d:/Averis solutions project/Customer-Churn-Prediction/data"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "customer_churn_1M.csv")
    
    df = generate_dataset()
    df.to_csv(output_file, index=False)
    print(f"Successfully saved 1.2M customer churn records to {output_file}!")
    print(f"Dataframe shape: {df.shape}")
    print(f"Missing values check:\n{df.isnull().sum()}")
