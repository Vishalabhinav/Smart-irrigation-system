# streamlit_app.py

import streamlit as st
from irrigation import IrrigationSystem
import pandas as pd

# Initialize system
if 'system' not in st.session_state:
    st.session_state.system = IrrigationSystem()

system = st.session_state.system

st.set_page_config(page_title="Smart Irrigation System", page_icon="🌱")
st.title("🌱 Smart Irrigation System (Simulation)")
st.markdown("Monitor soil moisture and control irrigation automatically or manually.")

# 🌡️ Threshold Slider
threshold = st.slider("Set Moisture Threshold (lower = drier)", 200, 800, system.threshold)
system.set_threshold(threshold)

# 🧪 Simulate Button
if st.button("Simulate Moisture Reading"):
    moisture = system.simulate_moisture()
    pump_status = system.check_and_update(moisture)
    st.metric(label="🌡️ Moisture Level", value=f"{moisture}")
    st.success("💧 Pump Status: ON" if pump_status else "✅ Pump Status: OFF")

# 🛠️ Manual Override
override = st.checkbox("Manual Override")
system.set_override(override)

if override:
    manual_pump = st.radio("Set Pump Status Manually", ("ON", "OFF"))
    system.pump_status = manual_pump == "ON"
    st.warning(f"🔧 Manual Pump Status: {manual_pump}")

# 📊 Display Moisture History
history = system.get_history()
if history:
    df = pd.DataFrame(history, columns=["Timestamp", "Moisture", "Pump ON"])
    df["Pump ON"] = df["Pump ON"].apply(lambda x: "ON" if x else "OFF")
    st.line_chart(df.set_index("Timestamp")["Moisture"])
    st.dataframe(df, use_container_width=True)

st.caption("Simulated by Vishal Abhinav 🌾")

import ml_model  # Add near the top if not already

st.markdown("---")
st.subheader("🧠 ML Prediction Panel")

# Get recent moisture data as a DataFrame
df = system.get_dataframe()

# Train model
model, message = ml_model.train_predict_model(df, system.threshold)
st.info(message)

# Predict next moisture state
if model:
    latest_value = df["Moisture"].iloc[-1]
    predicted = model.predict([[latest_value]])[0]
    if predicted == 1:
        st.warning("🔮 Prediction: Soil will be **DRY** soon (Pump will turn ON)")
    else:
        st.success("🔮 Prediction: Soil will remain **MOIST**")
