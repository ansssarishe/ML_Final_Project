# yearly PM2.5 of every OpenAQ sensor in Almaty (needs OPENAQ_API_KEY=... in .env)
# usage: python collect/air_quality.py   ->  data/external/openaq_pm25.csv
#
# the sensors worked in different months and winter in Almaty is much dirtier than summer, so:
# - yearly value = mean of the monthly means, and a sensor needs at least 9 months with 10+ good days
# - two years are used, every sensor is compared with the median sensor of the same year
# - a sensor that differs more than 4 times from its 5 neighbours is broken and is removed
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree

PROJECT = Path(__file__).resolve().parent.parent
EXTERNAL = PROJECT / "data" / "external"
CACHE = EXTERNAL / "openaq"                     # every answer is saved here, so it is downloaded only once
API = "https://api.openaq.org/v3"
YEARS = {"2024/25": ("2024-11-01", "2025-11-01"), "2025/26": ("2025-12-01", "2026-12-01")}
WINTER = [11, 12, 1, 2, 3]


def api_key():
    for line in (PROJECT / ".env").read_text().splitlines():
        if line.startswith("OPENAQ_API_KEY="):
            return line.split("=", 1)[1].strip()


def get(path, file, **params):
    file = CACHE / file
    if not file.exists():
        r = requests.get(API + path, params=params, headers={"X-API-Key": api_key()}, timeout=90)
        r.raise_for_status()                    # too many requests: wait a bit and run the script again
        file.write_text(json.dumps(r.json()["results"]), encoding="utf-8")
        time.sleep(1.1)                         # 60 requests per minute are allowed
    return json.loads(file.read_text(encoding="utf-8"))


def yearly_values(days, min_months):
    month = days["date"].dt.to_period("M")
    months = days.groupby(["location_id", "year", month])["pm25"].agg(["mean", "count"])
    months = months[months["count"] >= 10]
    years = months.groupby(["location_id", "year"])["mean"].agg(["mean", "size"]).reset_index()
    years = years[years["size"] >= min_months]
    # compare with the median sensor of that year, then go back to the level of the last year
    median = years.groupby("year")["mean"].transform("median")
    level = years.loc[years["year"] == "2025/26", "mean"].median()
    return (years["mean"] / median).groupby(years["location_id"]).mean() * level


# 1. sensors
sensors = []
for loc in get("/locations", "locations.json", bbox="76.70,43.10,77.15,43.45", parameters_id=2, limit=1000):
    for s in loc["sensors"]:
        if s["parameter"]["name"] == "pm25":
            first, last = [(loc.get(k) or {}).get("utc", "")[:10] for k in ["datetimeFirst", "datetimeLast"]]
            sensors.append({"location_id": loc["id"], "sensor_id": s["id"], "name": loc["name"],
                            "provider": loc["provider"]["name"], "lat": loc["coordinates"]["latitude"],
                            "lon": loc["coordinates"]["longitude"], "first": first, "last": last})
sensors = pd.DataFrame(sensors)

# 2. daily values
days = []
for s in sensors.itertuples():
    for year, (start, end) in YEARS.items():
        if s.first < end and s.last >= start:          # the sensor was working in this year
            for d in get(f"/sensors/{s.sensor_id}/days", f"sensor_{s.sensor_id}_year_{year.replace('/', '-')}.json",
                         date_from=start, date_to=end, limit=400):
                days.append({"location_id": s.location_id, "year": year, "pm25": d["value"],
                             "date": d["period"]["datetimeFrom"]["local"][:10],
                             "coverage": (d.get("coverage") or {}).get("percentCoverage", 0)})
days = pd.DataFrame(days)
days["date"] = pd.to_datetime(days["date"])
days = days[(days["coverage"] >= 50) & days["pm25"].between(0, 1000)]

# 3. yearly value, and winter for comparison
out = sensors.drop_duplicates("location_id").drop(columns=["sensor_id", "first", "last"])
out["pm25_year"] = out["location_id"].map(yearly_values(days, min_months=9))
winter_days = days[days["date"].dt.month.isin(WINTER)]
out["pm25_winter"] = out["location_id"].map(yearly_values(winter_days, min_months=3))
out = out.dropna(subset=["pm25_year"]).reset_index(drop=True)

# 4. remove broken sensors
points = np.radians(out[["lat", "lon"]].to_numpy())
dist, idx = BallTree(points, metric="haversine").query(points, k=6)          # the first one is the sensor itself
weight = 1 / np.maximum(dist[:, 1:] * 6371, 0.05) ** 2
neighbours = (weight * out["pm25_year"].to_numpy()[idx[:, 1:]]).sum(axis=1) / weight.sum(axis=1)
ok = (out["pm25_year"] / neighbours).between(0.25, 4)
print("broken sensors:", out.loc[~ok, "name"].tolist())

out = out[ok].sort_values("pm25_year").round(3)
out.to_csv(EXTERNAL / "openaq_pm25.csv", index=False, encoding="utf-8-sig")
print(len(out), "sensors, median PM2.5:", out["pm25_year"].median())
