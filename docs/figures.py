# charts for the report and the slides that are not made by the notebooks
# usage: python docs/figures.py   ->  data/results/figures/*.png
# (notebook 04 adds model_comparison_ci, tourist_ablation, tourist_rating_map, tourist_premium)
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
OUT = PROJECT / "data" / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SNAP = "2026-11-28"

# one colour per market everywhere (report, slides, app); verdicts use status colours
MARKET = {"daily": "#257de0", "monthly": "#f47230"}
VERDICT = {"suspicious": "#fbb315", "good deal": "#0aac23", "fair price": "#b5b5b5", "overpriced": "#dc3c3d"}
INK, INK2 = "#191919", "#666666"
DISTRICT_EN = {"Алатауский": "Alatau", "Алмалинский": "Almaly", "Ауэзовский": "Auezov", "Бостандыкский": "Bostandyk",
               "Жетысуский": "Zhetysu", "Медеуский": "Medeu", "Наурызбайский": "Nauryzbay", "Турксибский": "Turksib"}

plt.rcParams.update({"font.family": ["Arial Unicode MS", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / name)


feat = {g: pd.read_csv(PROJECT / "data" / "features" / f"{g}_{SNAP}.csv") for g in MARKET}
deals = {g: pd.read_csv(PROJECT / "data" / "results" / g / "deals.csv") for g in MARKET}
landmarks = json.loads((PROJECT / "data" / "external" / "landmarks.json").read_text())

# ---------------------------------------------------------------- 1. price map (price per m², both markets)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True, layout="constrained")
for ax, g in zip(axes, MARKET):
    d = feat[g].dropna(subset=["lat", "lon"])
    d = d[(d.geo_precision != "district")]
    v = d.price_per_m2
    lo, hi = v.quantile([0.05, 0.95])
    sc = ax.scatter(d.lon, d.lat, c=v.clip(lo, hi), cmap="Blues" if g == "daily" else "Oranges", s=7, alpha=0.85,
                    linewidths=0)
    cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.01)
    cb.set_label("₸ per m² " + ("per night" if g == "daily" else "per month"), color=INK2)
    cb.outline.set_visible(False)
    for key, name in [("zenkov_cathedral", "Zenkov Cathedral"), ("kok_tobe", "Kok-Tobe"), ("esentai", "Esentai")]:
        p = landmarks.get(key)
        if p and 76.8 < p["lon"] < 77.1:
            ax.plot(p["lon"], p["lat"], marker="*", ms=11, color=INK, mec="white", mew=0.8)
            ax.annotate(name, (p["lon"], p["lat"]), xytext=(5, 4), textcoords="offset points", fontsize=8,
                        color=INK)
    ax.set_title(f"{g} rent: {len(d):,} listings (exact address)")
    ax.set_xlim(76.78, 77.08); ax.set_ylim(43.15, 43.36)
    ax.set_aspect(1 / np.cos(np.radians(43.25)))
    ax.set_xlabel("longitude")
axes[0].set_ylabel("latitude")
fig.suptitle("Price per m² is highest in the south-east (Medeu, Bostandyk) and near the centre", fontsize=12,
             weight="bold", color=INK)
save(fig, "price_map.png")

# ---------------------------------------------------------------- 2. verdict counts
fig, ax = plt.subplots(figsize=(8, 3.2))
order = ["suspicious", "good deal", "fair price", "overpriced"]
for i, g in enumerate(MARKET):
    vc = deals[g].verdict.value_counts(normalize=True).reindex(order).fillna(0) * 100
    left = 0
    for v in order:
        ax.barh(i, vc[v], left=left, color=VERDICT[v], edgecolor="white", linewidth=2, height=0.6,
                label=v if i == 0 else None)
        if vc[v] > 4:
            ax.text(left + vc[v] / 2, i, f"{vc[v]:.0f}%", ha="center", va="center", fontsize=9,
                    color="#0b0b0b" if v in ("suspicious", "fair price") else "white")
        left += vc[v]
ax.set_yticks([0, 1], [f"daily\n({len(deals['daily']):,})", f"monthly\n({len(deals['monthly']):,})"])
ax.set_xlim(0, 100); ax.set_xlabel("share of listings, %"); ax.grid(axis="y", visible=False)
ax.invert_yaxis()
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.28))
ax.set_title("Verdicts for every listing (out-of-fold fair price)")
save(fig, "verdicts.png")

# ---------------------------------------------------------------- 3. out-of-fold error by rooms and by district
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
w = 0.38
for i, g in enumerate(MARKET):
    d = deals[g][deals[g].in_training].copy()
    d["ape"] = (d.price - d.fair_price).abs() / d.price * 100
    d["rooms_c"] = d.rooms.clip(upper=4).fillna(1).astype(int)
    r = d.groupby("rooms_c").ape.mean()
    axes[0].bar(r.index + (i - 0.5) * w, r.values, width=w - 0.03, color=MARKET[g], label=g)
    d["dist"] = d.district.map(DISTRICT_EN).fillna("unknown")
    q = d.groupby("dist").ape.mean()
    if i == 0:
        dorder = q.sort_values().index.tolist()
    q = q.reindex(dorder)
    axes[1].bar(np.arange(len(q)) + (i - 0.5) * w, q.values, width=w - 0.03, color=MARKET[g], label=g)
axes[0].set_xticks([1, 2, 3, 4], ["1", "2", "3", "4+"]); axes[0].set_xlabel("rooms")
axes[0].set_ylabel("mean absolute % error"); axes[0].set_title("Big flats are hard to price")
axes[1].set_xticks(range(len(dorder)), dorder, rotation=30, ha="right")
axes[1].set_title("Errors by district")
axes[0].legend()
for ax in axes:
    ax.grid(axis="x", visible=False)
save(fig, "errors_by_rooms_district.png")

# ---------------------------------------------------------------- 4. daily vs monthly: nights that cost one month
rows = []
for code, name in DISTRICT_EN.items():
    dd = feat["daily"][feat["daily"].district == code].price.median()
    mm = feat["monthly"][feat["monthly"].district == code].price.median()
    rows.append({"district": name, "nights": mm / dd, "n_d": (feat["daily"].district == code).sum(),
                 "n_m": (feat["monthly"].district == code).sum()})
t = pd.DataFrame(rows).query("n_d >= 15 and n_m >= 15").sort_values("nights")
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.hlines(t.district, 0, t.nights, color="#cce3fd", lw=3)
ax.plot(t.nights, t.district, "o", ms=9, color=MARKET["daily"], mec="white", mew=1.5)
for _, r in t.iterrows():
    ax.text(r.nights + 0.4, r.district, f"{r.nights:.1f}", va="center", fontsize=9, color=INK)
ax.set_xlim(0, t.nights.max() + 3)
ax.set_xlabel("nights of daily rent that cost as much as one month (district medians)")
ax.set_title("Renting by the night pays off after ~13–20 nights a month")
ax.grid(axis="y", visible=False)
save(fig, "nights_per_month.png")

# ---------------------------------------------------------------- 5. BNS check: official rent per m² vs our sample
bns = pd.read_csv(PROJECT / "data" / "external" / "bns_almaty_housing_prices.csv")
ours = feat["monthly"].price_per_m2.median()
fig, ax = plt.subplots(figsize=(8, 3.6))
b = bns[bns.year >= 2010]
ax.plot(b.year, b.rent_monthly_kzt_per_m2, color=INK2, lw=2, marker="o", ms=4, label="BNS official (yearly)")
ax.plot(2026, ours, marker="D", ms=10, color=MARKET["monthly"], mec="white", mew=1.5,
        label="Krisha sample, Nov 2026 (median)")
ax.annotate(f"{ours:,.0f} ₸", (2026, ours), xytext=(0, -20), textcoords="offset points", ha="center", color=INK)
last = b.iloc[-1]
ax.annotate(f"{last.rent_monthly_kzt_per_m2:,.0f} ₸", (last.year, last.rent_monthly_kzt_per_m2),
            xytext=(0, 12), textcoords="offset points", ha="center", color=INK2)
ax.set_ylabel("monthly rent, ₸ per m²"); ax.set_ylim(0, 7500)
ax.set_title("Our sample matches the official Almaty rent level (BNS)")
ax.legend(loc="upper left")
save(fig, "bns_validation.png")

# ---------------------------------------------------------------- 6. dataset funnel numbers for the report
summary = {g: {"listings": len(feat[g]), "exact_geo": int((feat[g].geo_precision != "district").sum()),
               "buildings": int(feat[g].groupby(["lat", "lon"]).ngroups),
               "median_price": float(feat[g].price.median()), "median_ppm2": float(feat[g].price_per_m2.median())}
           for g in MARKET}
(OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
