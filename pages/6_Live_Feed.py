import time
import pandas as pd
import streamlit as st
import torch
from common import LIMIT, W, keep, load_data, load_models, names

st.set_page_config(page_title="Prognos Live", page_icon="📡", layout="wide")
st.title("📡 Live feed")

test, scaled = load_data()
c1, c2 = st.columns(2)
unit = c1.selectbox("Choose an engine", sorted(test["unit"].unique()), index=80)
speed = c2.slider("Speed (flights per step)", 1, 10, 4)
mode = st.radio("Colours", ["Good / Bad", "Up / Down"], horizontal=True)
GREEN, RED, GREY = "#3FB68B", "#E5534B", "#8A94A6"
falls_when_worn = ["s7", "s12", "s20", "s21"]

def trend_colour(line, s=None):
    change = line.iloc[-1] - line.iloc[max(len(line) - 10, 0)]
    if abs(change) < 0.15:
        return GREY
    good = change > 0
    if mode == "Good / Bad" and s is not None and s not in falls_when_worn:
        good = not good
    return GREEN if good else RED
play = st.button("▶ Play")

real = test[test["unit"] == unit].reset_index(drop=True)
engine = scaled[scaled["unit"] == unit].reset_index(drop=True)
smooth = engine[keep].rolling(10, min_periods=1).mean()
smooth.index = engine["cycle"]

vals = engine[keep].values
ends = list(range(W, len(vals) + 1))
X = torch.stack([torch.tensor(vals[e-W:e], dtype=torch.float32) for e in ends])
with torch.no_grad():
    preds = torch.stack([net(X) for net in load_models()]).mean(0).clamp(0, 125).numpy()
life = pd.DataFrame({"Flights left": preds}, index=ends)

status = st.empty()
main = st.empty()
st.subheader("All 14 sensors")
boxes = []
for i in range(0, 14, 4):
    for col, s in zip(st.columns(4), keep[i:i+4]):
        boxes.append((s, col.empty(), col.empty()))

def draw(e):
    p = preds[e - W]
    text = f"Flight {e}: about {p:.0f} flights left"
    if p <= LIMIT:
        status.error("🔧 " + text + ". Repair now!")
    else:
        status.success("✅ " + text)
    shown = life.loc[:e]
    main.line_chart(shown, height=250, color=trend_colour(shown["Flights left"]))
    for s, number, graph in boxes:
        number.metric(names[s], f"{real[s].iloc[e-1]:,.2f}")
        part = smooth[[s]].iloc[:e]
        graph.line_chart(part, height=150, color=trend_colour(part[s], s))
if play:
    for e in ends[::speed]:
        draw(e)
        time.sleep(0.05)
draw(ends[-1])
st.caption("Numbers are real readings. Graphs show each sensor's smooth line compared with "
           "normal: 0 = normal, further from 0 = more unusual.")