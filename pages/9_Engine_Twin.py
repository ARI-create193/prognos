import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from common import W, ask_models, keep, load_data, names

st.set_page_config(page_title="Prognos Twin", page_icon="👯", layout="wide")
st.title("👯 Engine twin")
st.write("Find the old engine most similar to yours, and see how its life ended.")

@st.cache_data
def old_engines():
    raw = pd.read_csv("Data/train_FD001_clean.csv")
    old = raw[["unit", "cycle"] + keep].copy()
    old[keep] = (raw[keep] - raw[keep].mean()) / raw[keep].std()
    old[keep] = old.groupby("unit")[keep].transform(lambda s: s.rolling(10, min_periods=1).mean())
    return old

_, scaled = load_data()
old = old_engines()
unit = st.selectbox("Choose an engine", sorted(scaled["unit"].unique()), index=80)
engine = scaled[scaled["unit"] == unit]
mine = engine[keep].rolling(10, min_periods=1).mean().values
today = mine[-W:]

rows = []
for u, g in old.groupby("unit"):
    videos = np.lib.stride_tricks.sliding_window_view(g[keep].values, W, axis=0)
    gaps = np.abs(videos - today.T).mean(axis=(1, 2))
    best = int(gaps.argmin())
    rows.append([u, gaps[best], best + W, len(g) - best - W])
twins = pd.DataFrame(rows, columns=["Old engine", "Difference", "Matched at flight", "Flights it had left"])
twins = twins.sort_values("Difference").head(5).reset_index(drop=True)
twin = twins.iloc[0]
twin_unit = int(twin["Old engine"])
match = int(twin["Matched at flight"])
left = int(twin["Flights it had left"])

guess = sum(ask_models(engine[keep].values[-W:])) / 3
a, b, c = st.columns(3)
a.metric("Closest twin", f"Old engine {twin_unit}")
b.metric("Flights the twin had left", left)
c.metric("AI's guess for your engine", f"{guess:.0f}")
st.info(f"Engine {unit} today looks like old engine {twin_unit} at flight {match}. "
        f"That engine failed {left} flights later.")

pick = st.selectbox("Choose a sensor", list(names), format_func=lambda s: names[s])
col = keep.index(pick)
twin_life = old[old["unit"] == twin_unit][pick].values
lines = pd.concat([
    pd.DataFrame({"Day": np.arange(len(mine)) - len(mine) + 1, "Value": mine[:, col],
                  "Engine": "Your engine"}),
    pd.DataFrame({"Day": np.arange(len(twin_life)) - match + 1, "Value": twin_life,
                  "Engine": "Twin"}),
])
chart = alt.Chart(lines).mark_line().encode(
    x=alt.X("Day", title="Flights from today (0 = today)"),
    y=alt.Y("Value", title=names[pick] + " (0 = normal)"),
    color=alt.Color("Engine", title=None, scale=alt.Scale(
        domain=["Your engine", "Twin"], range=["#FF8C42", "#4DA3FF"])),
)
now = alt.Chart(pd.DataFrame({"Day": [0]})).mark_rule(
    color="#8A94A6", strokeDash=[6, 4]).encode(x="Day")
st.altair_chart(chart + now, use_container_width=True)

st.subheader("The 5 most similar old engines")
st.dataframe(twins.round(2), use_container_width=True, hide_index=True)
st.caption("A twin is a story, not a promise: similar engines can still end differently. Healthy engines "
           "all look alike, so twins are most useful when an engine is already getting tired.")