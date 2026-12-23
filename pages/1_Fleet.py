import streamlit as st
from common import fleet_table

st.set_page_config(page_title="Prognos Fleet", page_icon="🛩️", layout="wide")
st.title("🛩️ Fleet overview")

fleet = fleet_table()
count = fleet["Status"].value_counts()

c1, c2, c3 = st.columns(3)
c1.metric("🔴 Repair now", int(count.get("🔴 Repair now", 0)))
c2.metric("🟡 Watch", int(count.get("🟡 Watch", 0)))
c3.metric("🟢 Healthy", int(count.get("🟢 Healthy", 0)))

first = fleet.iloc[0]
st.error(f"Start with engine {first['Engine']}: about {first['Flights left']} flights left.")

show = st.multiselect("Show", list(count.index), default=list(count.index))
st.dataframe(fleet[fleet["Status"].isin(show)], use_container_width=True, hide_index=True)