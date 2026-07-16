
import streamlit as st
import numpy as np
import pickle

model  = pickle.load(open('retinopathy_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

st.set_page_config(page_title="Diabetic Retinopathy Prediction", page_icon="👁️")
st.title("👁️ Diabetic Retinopathy Prediction App")
st.markdown("Enter patient details below to predict diabetic retinopathy risk.")

age          = st.number_input("Age (years)",         min_value=0, max_value=120, value=50)
systolic_bp  = st.number_input("Systolic BP (mmHg)",  min_value=0, max_value=300, value=120)
diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=0, max_value=200, value=80)
cholesterol  = st.number_input("Cholesterol (mg/dl)", min_value=0, max_value=400, value=150)

if st.button("Predict"):
    input_data   = np.array([[age, systolic_bp, diastolic_bp, cholesterol]])
    input_scaled = scaler.transform(input_data)
    prediction   = model.predict(input_scaled)
    probability  = model.predict_proba(input_scaled)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠️ Patient is at RISK of Diabetic Retinopathy (Probability: {round(probability*100, 2)}%)")
    else:
        st.success(f"✅ Patient has NO Diabetic Retinopathy (Probability: {round(probability*100, 2)}%)")
