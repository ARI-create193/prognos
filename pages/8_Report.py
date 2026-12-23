from io import BytesIO
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from common import LIMIT, RANGE, W, ask_models, explain, keep, load_data, names

st.set_page_config(page_title="Prognos Report", page_icon="📄", layout="wide")
st.title("📄 Repair report")

_, scaled = load_data()
unit = st.selectbox("Choose an engine", sorted(scaled["unit"].unique()), index=80)
engine = scaled[scaled["unit"] == unit]

guess = sum(ask_models(engine[keep].values[-W:])) / 3
low, high = max(guess - RANGE, 0), min(guess + RANGE, 125)
repair = guess <= LIMIT
colour = "#C0392B" if repair else "#1E8449"
today = pd.Timestamp.today().strftime("%d %b %Y")
push = explain(engine).iloc[::-1]

fig = Figure(figsize=(8.3, 11.7))
fig.text(0.1, 0.93, f"Prognos report: Engine {unit}", fontsize=22, weight="bold")
fig.text(0.1, 0.90, f"Date: {today}", fontsize=11)
fig.text(0.1, 0.84, "REPAIR NOW" if repair else "KEEP FLYING",
         fontsize=20, weight="bold", color=colour)
fig.text(0.1, 0.79, f"Flights left (best guess): {guess:.0f}", fontsize=13)
fig.text(0.1, 0.76, f"Likely range: {low:.0f} to {high:.0f}", fontsize=13)
fig.text(0.1, 0.73, f"Flights done so far: {len(engine)}", fontsize=13)

ax = fig.add_axes([0.38, 0.38, 0.52, 0.26])
ax.barh([names[s] for s in push.index], push.values,
        color=["#C0392B" if p < 0 else "#1E8449" for p in push.values])
ax.set_title("Main reasons")
ax.set_xlabel("Push on the answer (flights)")
fig.text(0.1, 0.08, "Student project on NASA's simulated engine data. "
         "Not for real aircraft decisions.", fontsize=9, color="grey")

pdf = BytesIO()
fig.savefig(pdf, format="pdf")
st.download_button("⬇ Download PDF", pdf.getvalue(),
                   f"engine_{unit}_report.pdf", "application/pdf")
left, _ = st.columns([2, 1])
left.pyplot(fig, use_container_width=True)