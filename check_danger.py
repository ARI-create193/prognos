import pandas as pd
from common import W, ask_models, keep, load_data

_, scaled = load_data()
df = pd.read_csv("Data/test_ens.csv")[["unit", "RUL"]]
df["guess"] = [sum(ask_models(g[keep].values[-W:])) / 3
               for _, g in scaled.groupby("unit")]
df["miss"] = df["guess"] - df["RUL"]

zones = {"Danger": (0, 30), "Middle": (31, 80), "Healthy": (81, 125)}
for name, (low, high) in zones.items():
    part = df[df["RUL"].between(low, high)]
    error = (part["miss"] ** 2).mean() ** 0.5
    print(name, "engines:", len(part), "error:", round(error, 2))

danger = df[df["RUL"] <= 30]
print("Repair alarm:", (danger["guess"] <= 28).sum(), "of", len(danger))