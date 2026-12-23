import streamlit as st

st.set_page_config(page_title="About Prognos", page_icon="ℹ️", layout="wide")
st.title("ℹ️ About Prognos")
st.write("Prognos predicts how many flights a jet engine has left, "
         "so it can be repaired before it fails, but not too early.")

st.subheader("How it works")
steps = [
    ("1. Read", "14 sensors from the engine's last 30 flights."),
    ("2. Predict", "3 deep learning models (CNN, LSTM, Transformer) guess, and we take the average."),
    ("3. Give a range", "The guess comes with a range of 23 flights up and down."),
    ("4. Decide", "Repair when 28 or fewer flights are left."),
]
for box, (name, text) in zip(st.columns(4), steps):
    box.markdown(f"**{name}**")
    box.write(text)

st.subheader("Results")

a, b, c = st.columns(3)
a.metric("Average error (RMSE)", "13.9 flights")
b.metric("Real answer inside the range", "92%")
c.metric("Cost saved vs fixed schedule", "42%")

st.subheader("What to be careful about")
st.markdown("""
* The data comes from NASA's **simulated** engines (C-MAPSS, FD001), not real aircraft.
* The saving uses **example prices** and was tested on only 20 separate practice engines.
* The "Why this answer?" reasons come from a simpler model that copies the main one (R² 0.92).
* This is a student project. Do not use it for real aircraft decisions.
""")

st.subheader("Built with")
st.write("Python, PyTorch, LightGBM, SHAP, Streamlit, three.js")
st.caption("Made by Aryan. Data: NASA C-MAPSS turbofan engine dataset.")