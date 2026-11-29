"""
Yearly PM2.5 for Almaty from OpenAQ, turned into one number per station.

Usage (from the project folder; needs OPENAQ_API_KEY in .env):
    python3 model/air_quality.py

Steps
1. List every OpenAQ location in the Almaty box that measures PM2.5 (AirNow, Clarity and AirGradient sensors).
2. Download each sensor's daily averages for two 12-month windows (cached in data/external/openaq/):
       year 1: Nov 2024 – Oct 2025   (most Clarity sensors ran then)
       year 2: Dec 2025 – Nov 2026   (the last 12 months before the listings snapshot; most AirGradient sensors)
3. Keep days with at least 50% hourly coverage. A station-year counts only if it has at least 9 months with
   10+ valid days; its yearly value is the mean of its monthly means, so a station that happened to miss some
   summer months is not biased towards the smoggy winter (or the other way round).
4. Stations come from different years and one year can be dirtier than the other, so each station-year is
   divided by the median of all stations in the same year (1.0 = typical for that year), averaged per station,
   and multiplied by the latest year's citywide median to express it in µg/m³.
5. Quality check: a station whose value is more than 4× above or below the distance-weighted mean of its
   5 nearest neighbours is treated as a faulty sensor and dropped.
   The heating-season (Nov–Mar) average is computed the same way and saved as pm25_winter, for comparison.

Output: data/external/openaq_pm25.csv  (location_id, name, provider, lat, lon, years, n_days,
        pm25_year, pm25_winter, neighbour_ratio)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree

PROJECT = Path(__file__).resolve().parent.parent
CACHE = PROJECT / "data" / "external" / "openaq"
API = "https://api.openaq.org/v3"
BBOX = "76.70,43.10,77.15,43.45"          # lon_min, lat_min, lon_max, lat_max
PM25 = 2                                   # OpenAQ parameter id for PM2.5
YEARS = {"2024/25": ("2024-11-01", "2025-11-01"), "2025/26": ("2025-12-01", "2026-12-01")}
HEATING_MONTHS = {11, 12, 1, 2, 3}


def api_key():
    for line in (PROJECT / ".env").read_text().splitlines():
        if line.startswith("OPENAQ_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("Put OPENAQ_API_KEY=... in .env")


def get(session, path, **params):
    for attempt in range(6):
        try:
            r = session.get(f"{API}{path}", params=params, timeout=90)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code in (408, 429, 500, 502, 503, 504):   # busy or rate limit (60 requests/minute)
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        time.sleep(1.1)
        return r.json()
    raise SystemExit(f"OpenAQ keeps failing on {path}; run again later (finished sensors are cached)")


def locations(session):
    path = CACHE / "locations.json"
    if not path.exists():
        data = get(session, "/locations", bbox=BBOX, parameters_id=PM25, limit=1000)["results"]
        path.write_text(json.dumps(data), encoding="utf-8")
    rows = []
    for loc in json.loads(path.read_text(encoding="utf-8")):
        for s in loc["sensors"]:
            if s["parameter"]["name"] == "pm25":
                rows.append({"location_id": loc["id"], "sensor_id": s["id"], "name": loc["name"],
                             "provider": (loc.get("provider") or {}).get("name"),
                             "lat": loc["coordinates"]["latitude"], "lon": loc["coordinates"]["longitude"],
                             "first": (loc.get("datetimeFirst") or {}).get("utc", "")[:10],
                             "last": (loc.get("datetimeLast") or {}).get("utc", "")[:10]})
    return pd.DataFrame(rows)


def daily(session, sensor_id, first, last):
    """Daily averages of one sensor for each 12-month window it was active in (cached per sensor and year)."""
    rows = []
    for year, (start, end) in YEARS.items():
        if not (first < end and last >= start):          # sensor was not running in that window
            continue
        path = CACHE / f"sensor_{sensor_id}_year_{year.replace('/', '-')}.json"
        if not path.exists():
            data = get(session, f"/sensors/{sensor_id}/days", date_from=start, date_to=end, limit=400)["results"]
            path.write_text(json.dumps(data), encoding="utf-8")
        for d in json.loads(path.read_text(encoding="utf-8")):
            rows.append({"date": d["period"]["datetimeFrom"]["local"][:10], "pm25": d["value"],
                         "coverage": (d.get("coverage") or {}).get("percentCoverage", 0), "year": year})
    return pd.DataFrame(rows, columns=["date", "pm25", "coverage", "year"])


def station_values(days, months_filter=None, min_months=9):
    """Mean of monthly means per station-year, relative to that year's median station."""
    d = days if months_filter is None else days[days["date"].dt.month.isin(months_filter)]
    monthly = d.groupby(["location_id", "year", d["date"].dt.to_period("M")])["pm25"].agg(["mean", "count"])
    monthly = monthly[monthly["count"] >= 10].reset_index()
    sy = monthly.groupby(["location_id", "year"]).agg(value=("mean", "mean"), months=("mean", "size")).reset_index()
    sy = sy[sy["months"] >= min_months]
    sy["relative"] = sy["value"] / sy.groupby("year")["value"].transform("median")
    return sy


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"X-API-Key": api_key(), "User-Agent": "almaty-housing-student-project"})
    sensors = locations(session)
    print(f"{sensors['location_id'].nunique()} PM2.5 locations ({sensors['provider'].value_counts().to_dict()})")

    days = []
    for n, s in enumerate(sensors.itertuples(), 1):
        d = daily(session, s.sensor_id, s.first, s.last)
        d["location_id"] = s.location_id
        days.append(d)
        if n % 25 == 0:
            print(f"  {n}/{len(sensors)} sensors downloaded", flush=True)
    days = pd.concat(days, ignore_index=True)
    days["date"] = pd.to_datetime(days["date"])
    days = days[(days["coverage"] >= 50) & days["pm25"].between(0, 1000)].copy()

    year = station_values(days)                                   # all 12 months, ≥9 months with data
    winter = station_values(days, HEATING_MONTHS, min_months=3)   # Nov–Mar, ≥3 months with data
    print("\nstation-years kept (≥9 months with ≥10 valid days):")
    print(year.groupby("year").agg(stations=("location_id", "count"), median_pm25=("value", "median"))
              .round(1).to_string())

    latest = sorted(YEARS)[-1]
    out = sensors.drop_duplicates("location_id")[["location_id", "name", "provider", "lat", "lon"]]
    for name, sy in [("pm25_year", year), ("pm25_winter", winter)]:
        anchor = sy.loc[sy["year"] == latest, "value"].median()
        per = sy.groupby("location_id")["relative"].mean() * anchor
        out[name] = out["location_id"].map(per)
    out["years"] = out["location_id"].map(year.groupby("location_id")["year"].apply(lambda y: ", ".join(sorted(y))))
    out["n_days"] = out["location_id"].map(days.groupby("location_id").size())
    out = out.dropna(subset=["pm25_year"]).reset_index(drop=True)

    # faulty-sensor check against the 5 nearest other stations
    tree = BallTree(np.radians(out[["lat", "lon"]].to_numpy()), metric="haversine")
    dist, idx = tree.query(np.radians(out[["lat", "lon"]].to_numpy()), k=6)
    w = 1 / np.maximum(dist[:, 1:] * 6371, 0.05) ** 2
    neighbours = (w * out["pm25_year"].to_numpy()[idx[:, 1:]]).sum(axis=1) / w.sum(axis=1)
    out["neighbour_ratio"] = out["pm25_year"] / neighbours
    bad = (out["neighbour_ratio"] > 4) | (out["neighbour_ratio"] < 0.25)
    if bad.any():
        print("\ndropped as faulty (>4× off from neighbours):")
        print(out.loc[bad, ["name", "provider", "years", "pm25_year", "neighbour_ratio"]].round(2).to_string(index=False))
    out = out[~bad].sort_values("pm25_year")

    path = PROJECT / "data" / "external" / "openaq_pm25.csv"
    out.round(3).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\n{len(out)} stations with a yearly PM2.5 value -> {path.relative_to(PROJECT)}")
    print(out[["pm25_year", "pm25_winter"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
