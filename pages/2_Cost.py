import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prognos Costs", page_icon="💰", layout="wide")
st.title("💰 Cost calculator")
st.write("Set your own prices and see which repair plan is cheapest.")

val = pd.read_csv("Data/val_ens.csv")

c1, c2, c3 = st.columns(3)
fail = c1.slider("Cost of a failure ($)", 200_000, 5_000_000, 1_000_000, 100_000)
fix = c2.slider("Cost of a planned repair ($)", 20_000, 500_000, 100_000, 10_000)
waste = c3.slider("Cost of each wasted flight ($)", 0, 10_000, 1_000, 500)

c4, c5 = st.columns(2)
limit = c4.slider("Repair when the guess is at or below (flights)", 5, 100, 28)
day = c5.slider("Fixed plan: repair at flight number", 50, 300, 150, 10)

never, fixed, smart, failures = 0, 0, 0, 0
for u, g in val.groupby("unit"):
    life = g["cycle"].max()
    never += fail
    fixed += fail if life < day else fix + waste * (life - day)
    alarm = g[g["pred"] <= limit]
    if len(alarm) == 0:
        smart += fail
        failures += 1
    else:
        smart += fix + waste * alarm["true_rul"].iloc[0]

saved = fixed - smart
m1, m2, m3 = st.columns(3)
m1.metric("Prognos plan costs", f"${smart:,.0f}")
m2.metric("Saved vs fixed plan", f"${saved:,.0f}", f"{saved / fixed:.0%}")
m3.metric("Engines that failed", f"{failures} of {val['unit'].nunique()}")

plans = pd.DataFrame({"Plan": ["Wait until it breaks", "Fixed plan", "Prognos"],
                      "Cost": [never, fixed, smart]})
bars = alt.Chart(plans).mark_bar().encode(
    x=alt.X("Cost", title="Total cost ($)"),
    y=alt.Y("Plan", sort=None, title=None),
    color=alt.condition(alt.datum.Plan == "Prognos",
                        alt.value("#FF8C42"), alt.value("#5B6B7F")),
)
st.altair_chart(bars, use_container_width=True)
st.caption("Tested on 20 validation engines. Starting prices are examples, not real airline prices.")