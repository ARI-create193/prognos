import pandas as pd
import streamlit as st
import torch
from nets import CNN, LSTM, Transformer, W, keep
import joblib
import shap
RANGE = 23
LIMIT = 28

@st.cache_resource
def load_models():
    nets = []
    for cls, name in [(CNN, "cnn"), (LSTM, "lstm"), (Transformer, "tfm")]:
        net = cls()
        net.load_state_dict(torch.load(f"models/{name}_fd001.pt", map_location="cpu"))
        net.eval()
        nets.append(net)
    return nets

@st.cache_data
def load_data():
    raw = pd.read_csv("Data/train_FD001_clean.csv")
    test = pd.read_csv("Data/test_FD001_clean.csv")
    scaled = test.copy()
    scaled[keep] = (test[keep] - raw[keep].mean()) / raw[keep].std()
    return test, scaled

@st.cache_data
def fleet_table():
    _, scaled = load_data()
    units, videos, flown = [], [], []
    for u, g in scaled.groupby("unit"):
        units.append(u)
        videos.append(torch.tensor(g[keep].values[-W:], dtype=torch.float32))
        flown.append(len(g))
    with torch.no_grad():
        X = torch.stack(videos)
        left = torch.stack([net(X) for net in load_models()]).mean(0).clamp(0, 125).numpy()
    fleet = pd.DataFrame({"Engine": units, "Flights left": left.round().astype(int),
                          "Flights done": flown})
    fleet["Status"] = ["🔴 Repair now" if p <= LIMIT else "🟡 Watch" if p <= 60
                       else "🟢 Healthy" for p in left]
    return fleet.sort_values("Flights left")

def ask_models(video):
    x = torch.tensor(video, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        return [min(max(net(x).item(), 0), 125) for net in load_models()]
names = {
    "s4": "Turbine temperature", "s3": "Compressor temperature",
    "s2": "Inlet compressor temperature", "s9": "Core speed",
    "s14": "Corrected core speed", "s8": "Fan speed",
    "s13": "Corrected fan speed", "s11": "Compressor pressure",
    "s7": "Compressor total pressure", "s12": "Fuel flow ratio",
    "s15": "Bypass ratio", "s17": "Bleed heat",
    "s20": "Cooling air 1", "s21": "Cooling air 2",
}
@st.cache_resource
def load_student():
    sur = joblib.load("models/surrogate_fd001.pkl")
    return sur, shap.TreeExplainer(sur)

def explain(engine):
    sur, explainer = load_student()
    last10 = engine[keep].tail(10)
    row = pd.concat([last10.iloc[-1], last10.mean().add_suffix("_rm"),
                     last10.std().add_suffix("_rs")]).to_frame().T
    row = row[sur.feature_name_]
    push = pd.Series(explainer.shap_values(row)[0], index=row.columns)
    push = push.groupby(lambda c: c.split("_")[0]).sum()
    return push.sort_values(key=abs, ascending=False).head(6)