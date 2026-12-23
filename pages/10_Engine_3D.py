import json
import streamlit as st
import streamlit.components.v1 as components
from common import LIMIT, W, ask_models, keep, load_data

st.set_page_config(page_title="Prognos 3D", page_icon="🧊", layout="wide")
st.title("🧊 3D engine")
st.write("Drag to turn, scroll to zoom, and click a part name to see what it does.")

parts = {
    "fan": ["s8", "s13", "s15"], "lpc": ["s2"], "hpc": ["s3", "s7", "s11", "s17"],
    "comb": ["s12"], "tur": ["s4", "s20", "s21"], "shaft": ["s9", "s14"],
}
falls_when_worn = ["s7", "s12", "s20", "s21"]

_, scaled = load_data()
c1, c2 = st.columns(2)
unit = c1.selectbox("Choose an engine", sorted(scaled["unit"].unique()), index=80)
engine = scaled[scaled["unit"] == unit]
flight = c2.slider("Flight number", W, len(engine), len(engine))

now = engine[keep].rolling(10, min_periods=1).mean().iloc[flight - 1]
wear = {}
for name, codes in parts.items():
    values = [-now[s] if s in falls_when_worn else now[s] for s in codes]
    wear[name] = float(sum(values) / len(values))

page = open("engine_3d.html", encoding="utf-8").read()
page = page.replace("null /*WEAR*/", json.dumps(wear))
components.html(page, height=700)

guess = sum(ask_models(engine[keep].values[flight - W:flight])) / 3
if guess <= LIMIT:
    st.error(f"🔧 About {guess:.0f} flights left. Repair now.")
else:
    st.success(f"✅ About {guess:.0f} flights left. Keep flying.")
st.caption("Teal = normal, yellow = getting worn, red = very unusual. The colours show where the "
           "sensors look unusual, not which part is broken. In this NASA dataset, the simulated "
           "fault is in the main (high-pressure) compressor. The engine is a 3D model made for "
           "this app, not a copy of one real engine.")