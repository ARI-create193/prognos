import pandas as pd
import streamlit as st
from common import LIMIT, RANGE, W, ask_models, keep, load_data

st.set_page_config(page_title="Prognos Upload", page_icon="📤", layout="wide")
st.title("📤 Check your own engine")
st.write(f"Upload a CSV with one row per flight, at least {W} flights, and these columns:")
st.code(", ".join(["cycle"] + keep))

test, _ = load_data()
sample = test[test["unit"] == 81][["cycle"] + keep]
st.download_button("⬇ Download a sample file", sample.to_csv(index=False),
                   "sample_engine.csv", "text/csv")

file = st.file_uploader("Choose your CSV file", type="csv")
if file is None:
    st.stop()

try:
    mine = pd.read_csv(file)
except Exception:
    st.error("I could not read this file. Is it really a CSV?")
    st.stop()

missing = [c for c in ["cycle"] + keep if c not in mine.columns]
if missing:
    st.error("These columns are missing: " + ", ".join(missing))
    st.stop()

mine = mine[["cycle"] + keep].apply(pd.to_numeric, errors="coerce").dropna()
mine = mine.sort_values("cycle")
if len(mine) < W:
    st.error(f"I need at least {W} complete flights, but found {len(mine)}.")
    st.stop()

raw = pd.read_csv("Data/train_FD001_clean.csv")
ready = (mine[keep] - raw[keep].mean()) / raw[keep].std()
guess = sum(ask_models(ready.values[-W:])) / 3

a, b, c = st.columns(3)
a.metric("Flights left", f"{guess:.0f}")
b.metric("Likely range", f"{max(guess - RANGE, 0):.0f} to {min(guess + RANGE, 125):.0f}")
c.metric("Flights in your file", len(mine))
if guess <= LIMIT:
    st.error("🔧 Repair now: this engine may fail soon.")
else:
    st.success("✅ Keep flying: check again after the next flight.")

if (ready.tail(W).abs() > 6).any().any():
    st.warning("Some readings are very different from the engines I learned from, "
               "so don't trust this answer.")
st.caption("Works for engines like NASA's FD001 set: same sensors, same units.")