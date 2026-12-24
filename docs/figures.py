# charts for the report and the slides (the other ones are saved by the notebooks)
# usage: python docs/figures.py   ->  data/results/figures/
# needs models/ (python src/train.py)
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
FIGURES = PROJECT / "data" / "results" / "figures"
COLORS = {"daily": "steelblue", "monthly": "darkorange"}
VERDICTS = {"suspicious": "#7b3294", "good deal": "#1a9850", "fair price": "#4575b4", "overpriced": "#d73027"}
DISTRICTS = {"Алатауский": "Alatau", "Алмалинский": "Almaly", "Ауэзовский": "Auezov", "Бостандыкский": "Bostandyk",
             "Жетысуский": "Zhetysu", "Медеуский": "Medeu", "Наурызбайский": "Nauryzbay", "Турксибский": "Turksib"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=200)
    plt.close()


data, listings = {}, {}
for g in COLORS:
    data[g] = pd.read_csv(PROJECT / "data" / "features" / f"{g}_2026-11-28.csv")
    data[g]["district"] = data[g]["district"].map(DISTRICTS)
    listings[g] = pd.read_csv(PROJECT / "models" / g / "listings.csv")
    listings[g]["district"] = listings[g]["district"].map(DISTRICTS)

# 1. price map
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, g in zip(axes, COLORS):
    d = data[g].dropna(subset=["lat"])
    low, high = d["price_per_m2"].quantile([0.05, 0.95])
    dots = ax.scatter(d["lon"], d["lat"], c=d["price_per_m2"], cmap="viridis_r", vmin=low, vmax=high, s=6)
    plt.colorbar(dots, ax=ax, label="₸ per m²")
    ax.set_title(f"{g} rent, {len(d)} listings")
    ax.set_xlim(76.78, 77.08)
    ax.set_ylim(43.15, 43.36)
    ax.set_xlabel("longitude")
axes[0].set_ylabel("latitude")
save("price_map.png")

# 2. how many listings got each verdict
share = pd.DataFrame({g: listings[g]["verdict"].value_counts(normalize=True) * 100 for g in COLORS}).loc[list(VERDICTS)]
print(share.round(1))
share.T.plot(kind="barh", stacked=True, color=list(VERDICTS.values()), figsize=(8, 2.8))
plt.xlabel("share of listings, %")
plt.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.25), frameon=False)
save("verdicts.png")

# 3. error by rooms and by district (out-of-fold predictions of the final model)
rooms, district = pd.DataFrame(), pd.DataFrame()
for g in COLORS:
    d = listings[g][listings[g]["in_training"]]
    error = (d["price"] - d["fair_price"]).abs() / d["price"] * 100
    rooms[g] = error.groupby(d["rooms"].clip(upper=4)).mean()
    district[g] = error.groupby(d["district"]).mean()
print(rooms.round(1), district.round(1), sep="\n")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
rooms.index = ["1", "2", "3", "4+"]
rooms.plot(kind="bar", ax=axes[0], color=list(COLORS.values()), rot=0)
axes[0].set_xlabel("rooms")
axes[0].set_ylabel("MAPE, %")
district.sort_values("daily").plot(kind="bar", ax=axes[1], color=list(COLORS.values()), rot=35, legend=False)
axes[1].set_xlabel("")
save("errors_by_rooms_district.png")

# 4. our data and official statistics (Bureau of National Statistics)
official = pd.read_csv(PROJECT / "data" / "external" / "bns_almaty_housing_prices.csv")
official = official[official["year"] >= 2010]
ours = data["monthly"]["price_per_m2"].median()
plt.figure(figsize=(8, 3.6))
plt.plot(official["year"], official["rent_monthly_kzt_per_m2"], marker="o", color="gray", label="official statistics")
plt.plot(2026, ours, marker="D", markersize=9, color="darkorange", linestyle="", label="our data, Nov 2026")
plt.ylabel("monthly rent, ₸ per m²")
plt.legend()
save("bns_validation.png")
print("our median:", round(ours), " official 2025:", official["rent_monthly_kzt_per_m2"].iloc[-1])

# 5. test error of all models, the last one is the final model from src/train.py
scores = pd.read_csv(PROJECT / "data" / "results" / "test_scores_ci.csv").pivot(index="model", columns="group", values="MAPE %")
scores = scores.drop("Ridge").sort_values("daily", ascending=False)
scores.loc["Final XGBoost\nwith text"] = {g: json.loads((PROJECT / "models" / g / "meta.json").read_text())["test_scores"]["MAPE %"]
                                         for g in COLORS}
print(scores.round(1))
ax = scores.plot(kind="bar", color=list(COLORS.values()), figsize=(9, 5), rot=25, width=0.75)
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.1f", fontsize=10)
ax.set_xlabel("")
ax.set_ylabel("MAPE on the test set, %")
save("model_comparison.png")
