import lightgbm
import streamlit as st
import pandas as pd
import torch
from nets import CNN, LSTM, Transformer, W, keep
import altair as alt
import joblib
import shap
import time

st.set_page_config(page_title="Prognos", page_icon="✈️", layout="wide")
st.title("✈️ Prognos")
st.write("Predicts how many flights a jet engine has left, and when to repair it.")

@st.cache_resource
def load_models():
    nets = []
    for cls, name in [(CNN, "cnn"), (LSTM, "lstm"), (Transformer, "tfm")]:
        net = cls()
        net.load_state_dict(torch.load(f"models/{name}_fd001.pt", map_location="cpu"))
        net.eval()
        nets.append(net)
    return nets

models = load_models()

@st.cache_data
def load_data():
    raw = pd.read_csv("Data/train_FD001_clean.csv")
    test = pd.read_csv("Data/test_FD001_clean.csv")
    scaled = test.copy()
    scaled[keep] = (test[keep] - raw[keep].mean()) / raw[keep].std()
    return test, scaled

test, scaled = load_data()

unit = st.selectbox("Choose an engine", sorted(test["unit"].unique()))
engine = scaled[scaled["unit"] == unit]

x = torch.tensor(engine[keep].values[-W:], dtype=torch.float32).unsqueeze(0)
with torch.no_grad():
    guesses = [net(x).item() for net in models]
guess = min(max(sum(guesses) / 3, 0), 125)


RANGE = 23
LIMIT = 28

low = max(guess - RANGE, 0)
high = min(guess + RANGE, 125)

c1, c2, c3 = st.columns(3)
c1.metric("Flights left", f"{guess:.0f}")
c2.metric("Likely range", f"{low:.0f} to {high:.0f}")
c3.metric("Flights done so far", len(engine))

if guess <= LIMIT:
    st.error("🔧 Repair now: this engine may fail soon.")
else:
    st.success("✅ Keep flying: check again after the next flight.")

st.subheader("Sensor history")

names = {
    "s4": "Turbine temperature", "s3": "Compressor temperature",
    "s2": "Inlet compressor temperature", "s9": "Core speed",
    "s14": "Corrected core speed", "s8": "Fan speed",
    "s13": "Corrected fan speed", "s11": "Compressor pressure",
    "s7": "Compressor total pressure", "s12": "Fuel flow ratio",
    "s15": "Bypass ratio", "s17": "Bleed heat",
    "s20": "Cooling air 1", "s21": "Cooling air 2",
}
pick = st.selectbox("Choose a sensor", list(names), format_func=lambda s: names[s])

history = test[test["unit"] == unit].copy()
history["Smooth"] = history[pick].rolling(10, min_periods=1).mean()
history = history.rename(columns={pick: "Reading", "cycle": "Flight"})

long = history.melt(id_vars="Flight", value_vars=["Reading", "Smooth"],
                    var_name="Line", value_name="Value")

chart = alt.Chart(long).mark_line().encode(
    x="Flight",
    y=alt.Y("Value", title=names[pick], scale=alt.Scale(zero=False)),
    color=alt.Color("Line", scale=alt.Scale(domain=["Reading", "Smooth"],
                                            range=["#5B6B7F", "#FF8C42"])),
)
st.altair_chart(chart, use_container_width=True)

st.subheader("Why this answer?")

@st.cache_resource
def load_student():
    sur = joblib.load("models/surrogate_fd001.pkl")
    return sur, shap.TreeExplainer(sur)

sur, explainer = load_student()

last10 = engine[keep].tail(10)
row = pd.concat([last10.iloc[-1],
                 last10.mean().add_suffix("_rm"),
                 last10.std().add_suffix("_rs")]).to_frame().T
row = row[sur.feature_name_]

push = pd.Series(explainer.shap_values(row)[0], index=row.columns)
push = push.groupby(lambda c: c.split("_")[0]).sum()
push = push.sort_values(key=abs, ascending=False).head(6)

why = pd.DataFrame({"Sensor": [names[s] for s in push.index], "Push": push.values})
why["Effect"] = ["Fewer flights" if p < 0 else "More flights" for p in why["Push"]]

bars = alt.Chart(why).mark_bar().encode(
    x=alt.X("Push", title="Push on the answer (flights)"),
    y=alt.Y("Sensor", sort=None, title=None, axis=alt.Axis(labelLimit=250)),
    color=alt.Color("Effect", scale=alt.Scale(domain=["Fewer flights", "More flights"],
                                              range=["#E5534B", "#3FB68B"])),
)
st.altair_chart(bars, use_container_width=True)
st.caption("Reasons come from a LightGBM model trained to copy the main models (R² 0.92).")

st.subheader("Live feed")
st.write("Replay this engine's life and watch the guess change.")

if st.button("▶ Play"):
    vals = engine[keep].values
    ends = list(range(W, len(vals) + 1))
    X = torch.stack([torch.tensor(vals[e-W:e], dtype=torch.float32) for e in ends])
    with torch.no_grad():
        preds = torch.stack([net(X) for net in models]).mean(0).clamp(0, 125).numpy()
    live = pd.DataFrame({"Flight": ends, "Flights left": preds})

    status = st.empty()
    screen = st.empty()
    for i in range(1, len(live) + 1):
        p = live["Flights left"].iloc[i-1]
        text = f"Flight {ends[i-1]}: about {p:.0f} flights left"
        if p <= LIMIT:
            status.error("🔧 " + text + ". Repair now!")
        else:
            status.success("✅ " + text)
        screen.line_chart(live.iloc[:i], x="Flight", y="Flights left")
        time.sleep(0.05)

st.divider()
st.subheader("How good is Prognos?")

r1, r2, r3, r4 = st.columns(4)
r1.metric("Average error", "13.9 flights")
r2.metric("Real answer inside the range", "92%")
r3.metric("Cost saved vs fixed schedule", "42%")
r4.metric("Error in the last 30 flights", "4.7 flights")

scores = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "LightGBM", "CNN",
              "LSTM", "Transformer", "Ensemble"],
    "Error": [20.75, 18.99, 18.63, 15.99, 15.81, 14.06, 13.92],
})

compare = alt.Chart(scores).mark_bar().encode(
    x=alt.X("Error", title="Test error in flights (smaller is better)"),
    y=alt.Y("Model", sort=None, title=None),
    color=alt.condition(alt.datum.Model == "Ensemble",
                        alt.value("#FF8C42"), alt.value("#5B6B7F")),
)
st.altair_chart(compare, use_container_width=True)
st.caption("Error is RMSE on NASA's 100 FD001 test engines. Savings use example "
           "costs, tested on 20 validation engines.")

st.subheader("Where is Prognos strongest?")
zones = pd.DataFrame({
    "Zone": ["Danger (0-30 left)", "Middle (31-80 left)", "Healthy (81+ left)"],
    "Error": [4.65, 20.02, 14.02],
})
zone_chart = alt.Chart(zones).mark_bar().encode(
    x=alt.X("Error", title="Test error in flights (smaller is better)"),
    y=alt.Y("Zone", sort=None, title=None),
    color=alt.condition(alt.datum.Error < 10,
                        alt.value("#FF8C42"), alt.value("#5B6B7F")),
)
st.altair_chart(zone_chart, use_container_width=True)
st.caption("Prognos is most accurate close to failure. Tested on 25, 20 and 55 engines, "
           "with flights left capped at 125.")