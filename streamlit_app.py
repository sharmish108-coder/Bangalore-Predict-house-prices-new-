import streamlit as st
import pandas as pd
import pickle
import numpy as np

# 1. Load the trained Ridge Model pipeline
@st.cache_resource
def load_model():
    with open("RidgeModel.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# 2. Load the cleaned data to get unique locations for the dropdown
@st.cache_data
def load_locations():
    df = pd.read_csv("cleaned_bangalore_house_data.csv")
    return sorted(df['location'].unique())

try:
    locations = load_locations()
except:
    # Fallback if the CSV isn't in the root directory
    locations = ["Electronic City", "Whitefield", "Sarjapur Road", "Rajaji Nagar"]

# 3. Streamlit UI Layout
st.title("Bengaluru House Price Prediction 🏠")
st.write("Enter the property details below to estimate the price in Lakhs (INR).")

st.divider()

# Input widgets
location = st.selectbox("Select Location", locations)
bhk = st.number_input("Number of BHK (Bedrooms)", min_value=1, max_value=10, value=2, step=1)
bath = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2, step=1)
total_sqft = st.number_input("Total Square Feet", min_value=300.0, max_value=20000.0, value=12000.0, step=50.0)

st.divider()

# Prediction Logic
if st.button("Predict Price", type="primary"):
    # Match the exact feature names/order your Ridge Pipeline expects
    # (Typically: location, total_sqft, bath, BHK)
    input_data = pd.DataFrame([[location, total_sqft, bath, bhk]], 
                               columns=['location', 'total_sqft', 'bath', 'bhk'])
    
    try:
        prediction = model.predict(input_data)[0]
        
        # Display output nicely
        st.success(f"### Estimated Price: ₹ {prediction:.2f} Lakhs")
    except Exception as e:
        st.error(f"Prediction failed. Ensure feature names match your training pipeline. Error: {e}")