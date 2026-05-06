import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("model/model.pkl")
scaler = joblib.load("model/scaler.pkl")
columns = joblib.load("model/columns.pkl")

st.title("❤️ Heart Disease Prediction System")

# =========================
# INPUTS
# =========================
age = st.number_input("Age", 20, 100)
sex = st.selectbox("Sex (0=Female, 1=Male)", [0,1])
cp = st.selectbox("Chest Pain Type", [0,1,2,3])
trestbps = st.number_input("Blood Pressure")
chol = st.number_input("Cholesterol")
fbs = st.selectbox("Fasting Blood Sugar >120", [0,1])
restecg = st.selectbox("Rest ECG", [0,1,2])
thalach = st.number_input("Max Heart Rate")
exang = st.selectbox("Exercise Angina", [0,1])
oldpeak = st.number_input("Oldpeak")
slope = st.selectbox("Slope", [0,1,2])
ca = st.selectbox("CA", [0,1,2,3])
thal = st.selectbox("Thal", [0,1,2,3])

# =========================
# PREDICT
# =========================
if st.button("Predict"):

    input_data = {
        'age': age,
        'sex': sex,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': fbs,
        'thalach': thalach,
        'exang': exang,
        'oldpeak': oldpeak,
        'ca': ca
    }

    # Fill missing columns
    for col in columns:
        if col not in input_data:
            input_data[col] = 0

    # One-hot encoding manually
    if f'cp_{cp}' in columns:
        input_data[f'cp_{cp}'] = 1

    if f'restecg_{restecg}' in columns:
        input_data[f'restecg_{restecg}'] = 1

    if f'slope_{slope}' in columns:
        input_data[f'slope_{slope}'] = 1

    if f'thal_{thal}' in columns:
        input_data[f'thal_{thal}'] = 1

    # Convert to correct order
    final_input = [input_data[col] for col in columns]

    # Scale
    final_input = scaler.transform([final_input])

    # Predict
    result = model.predict(final_input)

    # Show raw output (for debugging)
    st.write(" Raw Prediction:", result[0])

    # Convert result to readable label
    if result[0] == 1:
        st.success("✅ Low Risk")
        st.write("Prediction: 1 (Lower Risk Profile)")
    else:
        st.error("⚠️ High Risk of Heart Disease")
        st.write("Prediction: 0 (Higher Risk Profile)")