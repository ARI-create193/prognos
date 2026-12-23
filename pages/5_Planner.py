import pandas as pd
import streamlit as st
from common import LIMIT, fleet_table

st.set_page_config(page_title="Prognos Planner", page_icon="📅", layout="wide")
st.title("📅 Repair planner")

c1, c2 = st.columns(2)
per_day = c1.slider("Engines the workshop can repair per day", 1, 10, 2)
flights = c2.slider("Flights each engine makes per day", 1, 8, 2)

plan = fleet_table()
plan = plan[plan["Status"] == "🔴 Repair now"].reset_index(drop=True)

plan["Day"] = plan.index // per_day + 1
plan["Repair date"] = [(pd.Timestamp.today() + pd.Timedelta(days=int(d) - 1)).strftime("%d %b %Y")
                       for d in plan["Day"]]
plan["Left on that day"] = plan["Flights left"] - (plan["Day"] - 1) * flights
plan["Advice"] = ["🛑 Stop flying until repaired" if x <= 5 else "✅ Can fly until then"
                  for x in plan["Left on that day"]]

stop = int((plan["Left on that day"] <= 5).sum())
a, b, c = st.columns(3)
a.metric("Engines to repair", len(plan))
b.metric("Days needed", int(plan["Day"].max()))
c.metric("Must stop flying now", stop)

st.dataframe(plan[["Day", "Repair date", "Engine", "Flights left",
                   "Left on that day", "Advice"]],
             use_container_width=True, hide_index=True)
st.caption("Flights left is the models' best guess and can be off by about 23 flights, "
           "so repair earlier when you can.")