import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Title
st.title("🎓 Student Grade Predictor")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("student_grade_dataset_1200.csv")
    df.columns = df.columns.str.strip()
    return df

df = load_data()

# Show data
st.subheader("Dataset Preview")
st.write(df.head())

# Features & Target
X = df[['Attendance_Percentage', 'Study_Hours_Per_Day', 'Assignments_Completed']]
y = df['Predicted_Final_Grade']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

st.success("✅ Model Trained Successfully!")

# User Input
st.subheader("Enter Student Details")

attendance = st.number_input("Attendance Percentage", 0, 100, 75)
study_hours = st.number_input("Study Hours Per Day", 0.0, 24.0, 5.0)
assignments = st.number_input("Assignments Completed", 0, 20, 5)

# Prediction
if st.button("Predict Grade"):
    input_data = [[attendance, study_hours, assignments]]
    prediction = model.predict(input_data)

    st.subheader("🎯 Predicted Grade")
    st.success(prediction[0])