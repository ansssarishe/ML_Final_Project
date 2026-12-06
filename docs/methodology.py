# draws the methodological figure (process, analytical approach, serving) for the report and slides
# usage: python docs/methodology.py   ->  docs/methodology.png (300 dpi), docs/methodology.pdf, docs/methodology.svg
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent
C = {"data": "#e8f1fb", "proc": "#fdf0e2", "model": "#e7f5ea", "eval": "#fff7d6", "serve": "#f3e8f7",
     "edge": "#555555", "ink": "#1a1a1a", "quiet": "#555555", "prod": "#9c4221", "band": "#fafafa"}
VERDICT = {"suspicious": "#7b3294", "good deal": "#1a9850", "fair price": "#4575b4", "overpriced": "#d73027"}

W, H = 150, 96                      # canvas in tenths of an inch (15 x 9.6 in)
fig = plt.figure(figsize=(W / 10, H / 10))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"


def band(y, h, label):
    ax.add_patch(FancyBboxPatch((1, y), W - 2, h, boxstyle="round,pad=0,rounding_size=0.8", fc=C["band"],
                                ec="#dddddd", lw=0.8, zorder=-2))
    ax.text(2.2, y + h - 1.1, label, fontsize=9.5, color="#777", va="top", weight="bold")


def panel(x, y, w, h, title, color="white", dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=color, ec="#333",
                                lw=1.1, ls="--" if dashed else "-", zorder=0))
    ax.text(x + 1.4, y + h - 1.4, title, fontsize=10.5, weight="bold", va="top", color=C["ink"])


def lines(x, y, rows, size=8.6, gap=2.05, color=None, weight="normal"):
    for i, r in enumerate(rows):
        ax.text(x, y - i * gap, r, fontsize=size, va="top", color=color or C["ink"], weight=weight)


def arrow(a, b, color=C["edge"], dashed=False, rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                 ls="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}", zorder=3))


# ---------------------------------------------------------------- title
ax.text(W / 2, H - 1.6, "RentScope Almaty — methodology: from rental listings to decisions", ha="center",
        va="top", fontsize=16, weight="bold")
ax.text(W / 2, H - 4.6, "A fair-price model for daily (tourist) and monthly (resident) rentals in Almaty, turned into "
        "verdicts, reasons and a tourist rating, served by an API and a web app", ha="center", va="top",
        fontsize=9.5, color=C["quiet"])

# ---------------------------------------------------------------- 1. process
band(60.5, 29.5, "1  PROCESS")
stages = [
    ("Collect", C["data"], ["Krisha.kz search pages,", "28 Nov 2026, saved by hand", "(no bot-check bypass)",
                            "8,360 listing cards", "+ OSM, 2GIS API, OpenAQ,", "  SRTM elevation, BNS"]),
    ("Prepare", C["data"], ["parse HTML → 41 fields", "geocode: OSM Nominatim,", "  2GIS for district-only",
                            "clean: rooms in flats, odd", "  areas, repeat posts", "→ 4,488 daily + 3,691 monthly"]),
    ("Engineer", C["proc"], ["target: log(price)", "58 features, 5 groups", "distances, counts: BallTree",
                             "  (haversine)", "PM2.5: IDW, 5 stations", "2GIS: per 1 km grid cell"]),
    ("Model", C["model"], ["10 algorithms compared", "5-fold CV, grouped by", "  building", "5 tuned (RandomizedSearch)",
                           "→ XGBoost, one per market", "MLflow: runs, params, models"]),
    ("Evaluate", C["eval"], ["test: 20% of buildings,", "  never seen in training", "MAPE, MAE, ±10%, R² (log)",
                             "bootstrap 95% CI (buildings)", "ablation: + OSM, + 2GIS", "SHAP, errors by segment"]),
    ("Decide & serve", C["serve"], ["out-of-fold fair price", "→ verdict + fair range", "reasons (tree SHAP)",
                                    "tourist rating, comparables", "FastAPI + Streamlit,", "  Docker Compose"]),
]
bw, gap, x0, y0, bh = 22.2, 2.3, 2.5, 62, 24.5
for i, (title, color, rows) in enumerate(stages):
    x = x0 + i * (bw + gap)
    ax.add_patch(FancyBboxPatch((x, y0), bw, bh, boxstyle="round,pad=0,rounding_size=1.2", fc=color, ec="#333",
                                lw=1.1, zorder=0))
    ax.add_patch(plt.Circle((x + 2.6, y0 + bh - 2.6), 1.6, fc="#333", ec="none", zorder=2))
    ax.text(x + 2.6, y0 + bh - 2.65, str(i + 1), ha="center", va="center", fontsize=9.5, color="white",
            weight="bold", zorder=3)
    ax.text(x + 5.2, y0 + bh - 2.6, title, fontsize=11, weight="bold", va="center")
    lines(x + 1.4, y0 + bh - 6.0, rows, size=8.5, gap=2.85)
    if i < len(stages) - 1:
        arrow((x + bw + 0.1, y0 + bh / 2), (x + bw + gap - 0.1, y0 + bh / 2))

# ---------------------------------------------------------------- 2. analytical approach
band(25, 34, "2  ANALYTICAL APPROACH")
py, ph = 26.5, 29.5

# 2a features: horizontal bars by group
px, pw = 2.5, 35
panel(px, py, pw, ph, "58 features in 5 groups", C["proc"])
groups = [("Listing card", 28, "rooms, area, floor, keywords, seller"),
          ("Location", 8, "coordinates, centre, metro, parks"),
          ("Air quality", 1, "yearly PM2.5"),
          ("Tourist (OSM)", 7, "sights, bars, landmarks"),
          ("2GIS", 14, "cafés + rating, Kazakh cuisine,\nhotels, travel times")]
for i, (name, n, ex) in enumerate(groups):
    yy = py + ph - 6.2 - i * 4.6
    ax.text(px + 1.4, yy, name, fontsize=8.6, weight="bold", va="center")
    ax.add_patch(Rectangle((px + 13.5, yy - 0.8), n * 0.62, 1.6, fc="#e08b3a", ec="none"))
    ax.text(px + 13.8 + n * 0.62, yy, str(n), fontsize=8.6, va="center")
    ax.text(px + 13.5, yy - 1.4, ex, fontsize=7.6, va="top", color=C["quiet"], linespacing=1.15)

# 2b validation: buildings split into train / test and grouped folds
px, pw = 39.5, 35
panel(px, py, pw, ph, "Honest validation", C["model"])
rng = np.random.default_rng(3)
sizes = [3, 1, 2, 3, 1, 2, 2, 1, 2, 2, 1, 3, 2, 1, 2]
test = {2, 7, 11}
xx = px + 1.6
for b, s_ in enumerate(sizes):
    col = "#e08b3a" if b in test else "#4f8fd1"
    for k in range(s_):
        ax.add_patch(Rectangle((xx, py + ph - 8.4), 0.7, 1.4, fc=col, ec="white", lw=0.5))
        xx += 0.75
    xx += 0.45
ax.add_patch(Rectangle((px + 1.6, py + ph - 10.9), 1.2, 1.0, fc="#4f8fd1"))
ax.text(px + 3.1, py + ph - 10.4, "train buildings", fontsize=7.8, va="center")
ax.add_patch(Rectangle((px + 14.5, py + ph - 10.9), 1.2, 1.0, fc="#e08b3a"))
ax.text(px + 16.0, py + ph - 10.4, "test buildings (20%)", fontsize=7.8, va="center")
lines(px + 1.4, py + ph - 12.8, [
    "One building = one group: all its flats stay",
    "on the same side, so the model is tested on",
    "places it has never seen (no leakage).",
    "Model choice + tuning: GroupKFold (k = 5)",
    "on training buildings only.",
    "Errors: MAPE ± 95% CI from 2,000 bootstrap",
    "resamples of test buildings."], size=8.1, gap=2.0)

# 2c prediction -> decision: residual distribution with verdict zones
px, pw = 76.5, 35
panel(px, py, pw, ph, "From prediction to decision", C["eval"])
gx0, gx1, gy0, gh = px + 2.5, px + pw - 2.5, py + 10.2, 9.5
z = np.linspace(-3, 3, 300)
dens = np.exp(-z ** 2 / 2)
X = gx0 + (z + 3) / 6 * (gx1 - gx0)
Y = gy0 + dens * gh
cuts = [-1.96, -0.84, 0.84]                    # 2.5th, 20th and 80th percentiles of a normal
zones = [(-3, cuts[0], "suspicious"), (cuts[0], cuts[1], "good deal"), (cuts[1], cuts[2], "fair price"),
         (cuts[2], 3, "overpriced")]
for lo, hi, name in zones:
    m = (z >= lo) & (z <= hi)
    ax.fill_between(X[m], gy0, Y[m], color=VERDICT[name], alpha=0.75, lw=0)
ax.plot(X, Y, color="#333", lw=1)
ax.plot([gx0, gx1], [gy0, gy0], color="#333", lw=0.8)
labels = [(-2.5, "suspicious < −30%", 3.9, VERDICT["suspicious"]), (-1.4, "good deal\n< −14%", 0.6, VERDICT["good deal"]),
          (0, "fair price", 0.6, VERDICT["fair price"]), (1.9, "overpriced\n> +15%", 0.6, VERDICT["overpriced"])]
for zz, t, dy, col in labels:
    ax.text(gx0 + (zz + 3) / 6 * (gx1 - gx0) - (2.2 if zz < -2 else 0), gy0 - dy, t,
            ha="center" if zz > -2 else "left", va="top",
            fontsize=7.6, color=col, weight="bold", linespacing=1.1)
lines(px + 1.4, py + ph - 3.9, ["r = log(asking price / fair price), fair price", "out-of-fold (model never saw the flat)"],
      size=8.1, gap=2.0)
ax.text(px + pw / 2, py + 1.0, "cut-offs = 2.5 / 20 / 80th percentiles of the model's own errors",
        ha="center", fontsize=7.5, color=C["quiet"])

# 2d tourist rating
px, pw = 113.5, 34
panel(px, py, pw, ph, "Tourist rating 0–10", C["serve"])
parts = [("Sights & centre", 25), ("Getting around", 25), ("Food & local cuisine", 20),
         ("Hotels & nightlife", 15), ("Clean air & nature", 15)]
for i, (name, w) in enumerate(parts):
    yy = py + ph - 5.6 - i * 2.9
    ax.text(px + 1.4, yy, name, fontsize=8.4, va="center")
    ax.add_patch(Rectangle((px + 17.5, yy - 0.75), w * 0.5, 1.5, fc="#8e63b5", ec="none"))
    ax.text(px + 18.0 + w * 0.5, yy, f"{w}%", fontsize=8.2, va="center")
lines(px + 1.4, py + 10.3, [
    "part = percentile of the spot among all",
    "Almaty listings (10 = best in the city)",
    "rating = weighted mean of the 5 parts",
    "inputs: sights, 2GIS cafés + ratings, metro,",
    "travel times, hotels, bars, PM2.5, parks"], size=7.9, gap=1.85)

# ---------------------------------------------------------------- 3. serving, mlops, results
band(1, 23, "3  SERVING, MLOPS AND KEY RESULTS")
sy, sh = 2.5, 19.6
# serving flow
def sbox(x, w, title, rows, color, dashed=False):
    ax.add_patch(FancyBboxPatch((x, sy), w, sh - 2, boxstyle="round,pad=0,rounding_size=1.2", fc=color,
                                ec="#333", lw=1.1, ls="--" if dashed else "-"))
    ax.text(x + w / 2, sy + sh - 4.6, title, fontsize=10, weight="bold", ha="center", va="center")
    for i, r in enumerate(rows):
        ax.text(x + w / 2, sy + sh - 8.2 - i * 2.4, r, fontsize=8.1, ha="center", va="center")

sbox(2.5, 13, "Users", ["tourists", "residents", "flat owners"], "white")
sbox(18, 21, "Streamlit app", ["map of deals: click a", "listing → card", "check a listing, owner"], C["serve"])
sbox(42, 22, "FastAPI", ["/evaluate  /evaluate-link", "/owner  /listings", "address → 2GIS geocoder"], C["serve"])
sbox(67, 19, "MLflow", ["experiment tracking", "model registry:", "best model per market"], C["model"])
sbox(89, 18.5, "Weekly refresh", ["re-save pages →", "features → retrain →", "compare → promote"], "white",
     dashed=True)
arrow((15.6, sy + 7.5), (17.9, sy + 7.5))
arrow((39.1, sy + 8.5), (41.9, sy + 8.5))
arrow((41.9, sy + 6.0), (39.1, sy + 6.0))
arrow((66.9, sy + 7.5), (64.1, sy + 7.5))
arrow((89.0, sy + 7.5), (86.1, sy + 7.5), color=C["prod"], dashed=True)
ax.text(36, 22.9, "all services run with Docker Compose: api :8000 · app :8501 · MLflow", va="top",
        fontsize=8, color=C["quiet"])
ax.text(107.5, 22.9, "dashed = production plan", ha="right", va="top", fontsize=8, color=C["prod"])

# key results: test MAPE bars + findings
rx, rw = 110, 37.5
ax.add_patch(FancyBboxPatch((rx, sy), rw, sh - 2, boxstyle="round,pad=0,rounding_size=1.2", fc=C["eval"],
                            ec="#333", lw=1.1))
ax.text(rx + 1.4, sy + sh - 3.5, "Key results (test buildings, MAPE)", fontsize=9.6, weight="bold", va="center")
res = [("daily", [("median", 25.7), ("linear", 15.1), ("XGBoost", 13.8)]),
       ("monthly", [("median", 35.6), ("linear", 16.8), ("XGBoost", 15.7)])]
for j, (mk, vals) in enumerate(res):
    bx = rx + 1.4 + j * 17.5
    ax.text(bx, sy + sh - 6.0, mk, fontsize=8.2, weight="bold", va="center")
    for i, (name, v) in enumerate(vals):
        yy = sy + sh - 8.1 - i * 1.95
        ax.text(bx, yy, name, fontsize=7.6, va="center")
        ax.add_patch(Rectangle((bx + 6.8, yy - 0.7), v * 0.2, 1.4,
                               fc="#d73027" if name == "XGBoost" else "#9db9d8", ec="none"))
        ax.text(bx + 7.1 + v * 0.2, yy, f"{v:.1f}%", fontsize=7.6, va="center")
ax.text(rx + 1.4, sy + 0.9, "Tourist + 2GIS features: no significant accuracy gain:\nlocation is already priced in; "
        "they power the reasons\nand the tourist rating. Sample ≈ official rent (BNS).",
        fontsize=7.5, va="bottom", color=C["ink"], linespacing=1.2)

for ext, kw in [("png", {"dpi": 300}), ("pdf", {}), ("svg", {})]:
    fig.savefig(OUT / f"methodology.{ext}", facecolor="white", **kw)
print("saved docs/methodology.png, .pdf, .svg")
