# draws the system architecture diagram for the report and slides
# usage: python docs/architecture.py   ->  docs/architecture.png
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "architecture.png"
C = {"data": "#e8f1fb", "proc": "#fdf0e2", "model": "#e7f5ea", "serve": "#f3e8f7", "edge": "#555555",
     "now": "#2b6cb0", "prod": "#9c4221"}

fig, ax = plt.subplots(figsize=(15, 8.6))
ax.set_xlim(0, 151); ax.set_ylim(0, 86); ax.axis("off")


def box(x, y, w, h, title, lines, color, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=color, ec="#333",
                                lw=1.2, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h - 6.2, "\n".join(lines), ha="center", va="top", fontsize=8.2, linespacing=1.35)
    return x, y, w, h


def arrow(a, b, text="", color=C["edge"], dashed=False, rad=0.0, dx=0, dy=1.2):
    p = FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.4,
                        ls="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(p)
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, ha="center", fontsize=7.6, color=color,
                style="italic")


def band(y, h, label):
    ax.add_patch(FancyBboxPatch((0.5, y), 149, h, boxstyle="round,pad=0,rounding_size=1", fc="#fafafa",
                                ec="#dddddd", lw=0.8, zorder=-1))
    ax.text(1.8, y + h - 1.5, label, fontsize=9, color="#777", va="top", weight="bold")


band(58, 27, "1  DATA (offline, weekly in production)")
band(30, 26, "2  FEATURES + TRAINING (offline)")
band(1, 27, "3  SERVING (online, Docker)")

# ---- data sources
krisha = box(4, 61, 27, 16, "Krisha.kz listings",
             ["saved by hand in Safari", "(bookmarklet, no bot-check bypass)", "parse_pages.py → csv",
              "8,360 cards, 2 markets"], C["data"])
geo = box(35, 61, 25, 16, "Geocoding", ["OSM Nominatim (cache)", "2GIS geocoder for", "district-only addresses",
                                         "geocode.py, twogis.py"], C["data"])
osm = box(64, 61, 25, 16, "OpenStreetMap", ["metro, malls, parks, food,", "sights, bars, hotels", "(Overpass, cached)",
                                            "+ landmarks, SRTM elevation"], C["data"])
tg = box(93, 61, 25, 16, "2GIS API", ["cafés / hotels + ratings,", "Kazakh cuisine (1 km grid)",
                                      "travel times: transit,", "car, walk (cached)"], C["data"])
aq = box(122, 61, 24, 16, "OpenAQ + BNS", ["PM2.5, 158 sensors", "(IDW of 5 nearest)", "BNS official rent",
                                           "→ sample check"], C["data"])

# ---- features + training
feat = box(4, 33, 44, 17, "src/features.py + location.py",
           ["cleaning, de-duplication", "58 features: card, location, PM2.5,", "OSM tourist, 2GIS",
            "tourist rating 0–10 (5 parts)"], C["proc"])
nb = box(54, 33, 40, 17, "notebooks 01–04",
         ["EDA, preprocessing study", "10 models, 5 tuned, building split", "ablation, bootstrap 95% CI, SHAP",
          "→ best_params.json"], C["proc"])
train = box(100, 33, 46, 17, "src/train.py",
            ["tuned XGBoost per market (daily, monthly)", "out-of-fold fair price →",
             "verdict thresholds (2.5 / 20 / 80 %)", "→ MLflow: run log + registry (champion)"], C["model"])

# ---- serving
user = box(4, 4, 20, 19, "Users", ["tourists", "residents,", "newcomers", "flat owners"], "#ffffff")
app = box(30, 4, 34, 19, "Streamlit app  (:8501)",
          ["map of deals + tourist rating", "check a listing (form / link)", "owner calculator",
           "reasons, comparables, area facts"], C["serve"])
api = box(70, 4, 46, 19, "FastAPI  (api/main.py, :8000)",
          ["/evaluate  fair price, range, verdict, reasons", "/evaluate-link   /owner   /listings",
           "/model-info", "address → 2GIS geocoder → OSM fallback", "serves the MLflow champion  (/reload)"], C["serve"])
mon = box(122, 4, 24, 19, "Monitoring", ["(production plan)", "MAPE on new listings", "share of verdicts",
                                          "data drift → retrain"], "#ffffff", dashed=True)

# ---- arrows: data sources share one line into the feature step
for x in (17.5, 47.5, 76.5, 105.5, 134):
    ax.plot([x, x], [60.6, 57], color=C["edge"], lw=1.4)
ax.plot([17.5, 134], [57, 57], color=C["edge"], lw=1.4)
arrow((40, 57), (40, 50.6), "listings + coordinates + open data", dx=20, dy=-1.6)
arrow((48.8, 41.5), (53.4, 41.5))
arrow((94.8, 41.5), (99.4, 41.5), "params", dy=1.5)
arrow((123, 32.6), (100, 23.6), "champion model (fallback: models/)", dx=-16, dy=0)
arrow((24.8, 14.5), (29.4, 14.5))
arrow((64.8, 16.5), (69.4, 16.5))
arrow((69.4, 11.5), (64.8, 11.5))
ax.text(67.1, 18.4, "JSON", fontsize=7.5, ha="center", style="italic", color=C["edge"])
arrow((116.8, 14.5), (121.4, 14.5), dashed=True, color=C["prod"])
ax.text(119.1, 16.3, "logs", fontsize=7.5, ha="center", style="italic", color=C["prod"])
arrow((134, 23.6), (134, 32.6), dashed=True, color=C["prod"])
ax.text(135, 27.4, "weekly retrain", fontsize=7.6, color=C["prod"], style="italic")
arrow((147.6, 14), (147.6, 60.6), dashed=True, color=C["prod"])
ax.text(148.6, 37, "weekly re-save of pages", fontsize=7.6, color=C["prod"], style="italic", rotation=90,
        va="center")

ax.text(75, 85.2, "RentScope Almaty — system architecture", ha="center", fontsize=14, weight="bold")
ax.text(149, 0.2, "solid: built and running · dashed: production plan", ha="right", fontsize=8, color=C["prod"])
plt.savefig(OUT, dpi=170, bbox_inches="tight")
print("saved", OUT)
