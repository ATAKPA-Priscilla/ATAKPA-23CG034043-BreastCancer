import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load model and scaler
model = joblib.load('model/breast_cancer_model.pkl')
scaler = joblib.load('model/scaler.pkl')

st.title("Breast Cancer Prediction System")
st.warning("Educational purposes only. Not a medical diagnostic tool.")

# Inputs for the 5 selected features
radius = st.number_input("Mean Radius", value=14.0)
texture = st.number_input("Mean Texture", value=19.0)
perimeter = st.number_input("Mean Perimeter", value=92.0)
area = st.number_input("Mean Area", value=650.0)
smoothness = st.number_input("Mean Smoothness", value=0.1)

if st.button("Predict"):
    # 1. Arrange features
    features = np.array([[radius, texture, perimeter, area, smoothness]])
    
    # 2. Scale features (Required for SVM)
    scaled_features = scaler.transform(features)
    
    # 3. Predict
    prediction = model.predict(scaled_features)
    
    if prediction[0] == 0:
        st.error("Prediction: Malignant")
    else:
        st.success("Prediction: Benign")