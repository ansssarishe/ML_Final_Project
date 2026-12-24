# draws the system architecture for the report and slides
# usage: python report/architecture.py   ->  report/architecture.png
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, ax = plt.subplots(figsize=(12, 7.6))
ax.set_xlim(0, 120)
ax.set_ylim(0, 76)
ax.axis("off")


def box(x, y, w, h, title, text, color, dashed=False):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="black", linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=12, weight="bold")
    ax.text(x + w / 2, y + h - 5.6, text, ha="center", va="top", fontsize=10.5, linespacing=1.35)


def arrow(x1, y1, x2, y2, text="", dashed=False, dx=0, dy=1):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.5, color="black",
                                                        linestyle="--" if dashed else "-"))
    ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, text, ha="center", fontsize=10, style="italic")


# input
ax.text(0, 74, "1. Data", fontsize=12, color="gray")
box(0, 57, 27, 15, "Krisha.kz", "pages saved by hand\n8 360 listing cards", "#e8f1fb")
box(31, 57, 27, 15, "OpenStreetMap", "metro, parks, sights ...\nelevation", "#e8f1fb")
box(62, 57, 27, 15, "2GIS API", "addresses, cafes, hotels\ntravel times", "#e8f1fb")
box(93, 57, 27, 15, "OpenAQ", "PM2.5 from\n158 sensors", "#e8f1fb")

# processing and training
ax.text(15, 50, "2. Processing and training (offline)", fontsize=12, color="gray")
box(0, 33, 27, 15, "Processing", "parsing, cleaning\n59 features\ntourist rating", "#fdf0e2")
box(31, 33, 27, 15, "Notebooks 01-05", "EDA, 10 models\ntuning, SHAP", "#fdf0e2")
box(62, 33, 27, 15, "Training", "XGBoost for daily and\nmonthly rent, limits\nfor the verdicts", "#e7f5ea")
box(93, 33, 27, 15, "MLflow", "all runs and versions\nthe best model is\n\"champion\"", "#e7f5ea")
for x in [13.5, 44.5, 75.5, 106.5]:
    ax.plot([x, x], [57, 53.5], color="black", lw=1.5)
ax.plot([13.5, 106.5], [53.5, 53.5], color="black", lw=1.5)
arrow(13.5, 53.5, 13.5, 48)
arrow(27, 40, 31, 40)
arrow(58, 40, 62, 40)
arrow(89, 40, 93, 40)

# output
ax.text(0, 26.5, "3. Application (online)", fontsize=12, color="gray")
box(0, 7, 21, 17, "User", "tourist, resident\nor flat owner", "white")
box(36, 7, 31, 17, "Streamlit app", "map, check a listing\nfor owners, how it works", "#f3e8f7")
box(82, 7, 38, 17, "FastAPI", "address to coordinates\n59 features, model\nfair price, verdict, reasons", "#f3e8f7")
arrow(21, 18, 36, 18, "listing")
arrow(36, 12, 21, 12, "verdict")
arrow(67, 18, 82, 18, "request")
arrow(82, 12, 67, 12, "JSON")
arrow(106.5, 33, 106.5, 24, "champion", dx=7, dy=-0.5)

# plan for production
ax.plot([101, 101, 5], [7, 2, 2], color="black", lw=1.5, linestyle="--")
ax.plot([5, 5], [2, 7], color="white", lw=0)
ax.plot([5, -1.5, -1.5], [2, 2, 40], color="black", lw=1.5, linestyle="--")
arrow(-1.5, 40, 0, 40)
ax.text(52, 2.8, "plan for production: check the error on new listings every week and train again", ha="center",
        fontsize=10.5, style="italic")
ax.set_xlim(-2.5, 120.5)
plt.savefig(Path(__file__).resolve().parent / "architecture.png", dpi=200, bbox_inches="tight")
