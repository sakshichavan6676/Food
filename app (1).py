import streamlit as st
import pickle
import pandas as pd

# ---------- LOAD MODEL & METADATA ----------
model = pickle.load(open("food_delivery_time.pkl", "rb"))
time_encoder = pickle.load(open("time_encoder.pkl", "rb"))
traffic_encoder = pickle.load(open("traffic_encoder.pkl", "rb"))
model_columns = pickle.load(open("model_columns.pkl", "rb"))

st.set_page_config(page_title="Food Delivery Time Prediction", layout="centered")
st.title("🍔 Food Delivery Time Prediction")

# ---------- USER INPUT ----------
distance = st.number_input("Distance (km)", min_value=0.0)
weather = st.selectbox("Weather", ["Clear", "Rainy", "Foggy", "Windy"])
traffic = st.selectbox("Traffic Level", ["High", "Medium", "Low"])
time_of_day = st.selectbox("Time of Day", ["Night", "Evening", "Afternoon", "Morning"])
vehicle = st.selectbox("Vehicle Type", ["Bike", "Scooter", "Car"])
prep_time = st.number_input("Preparation Time (minutes)", min_value=0)

# ---------- RAW INPUT ----------
input_data = pd.DataFrame({
    "Distance_km": [distance],
    "Weather": [weather],
    "Traffic_Level": [traffic],
    "Time_of_Day": [time_of_day],
    "Vehicle_Type": [vehicle],
    "Preparation_Time_min": [prep_time]
})

# ---------- APPLY ORDINAL ENCODERS ----------
input_data[['Time_of_Day']] = time_encoder.transform(input_data[['Time_of_Day']])
input_data[['Traffic_Level']] = traffic_encoder.transform(input_data[['Traffic_Level']])

# ---------- APPLY ONE-HOT (SAME AS TRAINING) ----------
input_data = pd.get_dummies(
    input_data,
    columns=['Weather', 'Vehicle_Type'],
    drop_first=True,
    dtype=int
)

# ---------- ALIGN COLUMNS ----------
input_data = input_data.reindex(columns=model_columns, fill_value=0)

# ---------- PREDICTION ----------
if st.button(" Predict Delivery Time"):
    prediction = model.predict(input_data)
    st.success(f"⏱ Estimated Delivery Time: **{int(prediction[0])} minutes**")
