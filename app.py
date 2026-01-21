
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import numpy as np
from PIL import Image

# 1. Load the Saved Model and Feature Names
# Ensure these files are in the same folder as this script
model = pickle.load(open('loan_model.pkl', 'rb'))
feature_names = pickle.load(open('model_features.pkl', 'rb'))

# Page Configuration
st.set_page_config(page_title="Loan Approval AI", layout="wide")

# Title and Intro
st.title("Loan Approval Prediction System")
st.write("This app uses a Random Forest Machine Learning model to predict loan approvals and visualizes key data insights.")

# --- Sidebar for Navigation ---
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Prediction", "Data Analysis (EDA)"])

if page == "Prediction":
    st.header("Loan Prediction Interface")
    
    # Input Form
    with st.form("loan_form"):
        col1, col2 = st.columns(2)
        
# ... assets ...
        
        with col1:
            no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=5, value=0, step=1)
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed", ["Yes", "No"])
            income_annum = st.number_input("Annual Income", min_value=200000, max_value=9900000, value=5000000, step=10000)
            loan_amount = st.number_input("Loan Amount Requested", min_value=300000, max_value=39500000, value=15000000, step=10000)
            loan_term = st.number_input("Loan Term (Years)", min_value=2, max_value=20, value=10, step=2)
        
        with col2:
            cibil_score = st.slider("CIBIL Score", min_value=300, max_value=900, value=650)
            residential_assets = st.number_input("Residential Assets Value", min_value=0, value=1000000)
            commercial_assets = st.number_input("Commercial Assets Value", min_value=0, value=500000)
            luxury_assets = st.number_input("Luxury Assets Value", min_value=0, value=500000)
            bank_assets = st.number_input("Bank Asset Value", min_value=0, value=500000)
            
        # Submit Button
        submitted = st.form_submit_button("Predict Loan Status")
        
        if submitted:
            # 1. Preprocess Input (Convert text to numbers exactly like we did in training)
            edu_val = 1 if education == "Graduate" else 0
            emp_val = 1 if self_employed == "Yes" else 0
            
            # Note: We need to provide ALL features the model was trained on, in the exact order.
            # We use a dummy 'loan_id' (e.g., 1) since the user doesn't input it.
            input_data = [
                1,                  # loan_id (Dummy)
                no_of_dependents,
                edu_val,            # education
                emp_val,            # self_employed
                income_annum,
                loan_amount,
                loan_term,
                cibil_score,
                residential_assets,
                commercial_assets,
                luxury_assets,
                bank_assets
            ]
            
            # Convert to DataFrame with correct column names
            input_df = pd.DataFrame([input_data], columns=feature_names)
            
            # 2. Predict
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1] # Probability of approval
            
            # 3. Display Result
            if prediction == 1:
                st.success(f"**Congratulations! The loan is likely to be APPROVED.** (Confidence: {probability:.1%})")
                st.balloons()
            else:
                st.error(f"**Sorry, the loan is likely to be REJECTED.** (Confidence: {1-probability:.1%})")
                if cibil_score < 550:
                    st.warning("⚠️⚠️⚠️ Note: The low CIBIL score is a major factor in this rejection.")

elif page == "Data Analysis (EDA)":
    st.header("Exploratory Data Analysis")
    
    tab1, tab2, tab3 = st.tabs(["Correlation Matrix", "Confusion Matrix", "Key Relationships"])
    
    with tab1:
        st.subheader("Feature Correlation Heatmap")
        st.write("This map shows how strongly features are related. **CIBIL Score** (0.77) has the strongest link to Approval.")
        # Load the image we saved earlier
        try:
            image = Image.open('full_expanded_correlation.png')
            st.image(image, caption='Correlation Heatmap', width='content')
        except:
            st.error("Image 'correlation_heatmap.png' not found. Please ensure it's in the folder.")
            
    with tab2:
        st.subheader("Model Confusion Matrix")
        st.write("This shows where the model makes mistakes. Most predictions (Dark Blue squares) are correct.")
        try:
            image = Image.open('confusion_matrix.png')
            st.image(image, caption='Confusion Matrix', width='content')
        except:
            st.error("Image 'confusion_matrix.png' not found.")
            
    with tab3:
        st.subheader("Loan Status vs. All Features")
        st.write("Visualizing how different factors affect the decision.")
        try:
            image = Image.open('loan_status_relationships.png')
            st.image(image, caption='Feature Distributions', width='stretch')
        except:
            st.error("Image 'loan_status_relationships.png' not found.")
