"""
Step 3 of the project: clean the geocoded listings and add location features.

Usage (from the project folder):
    python3 model/build_features.py                 # both daily and monthly, snapshot 2026-11-28
    python3 model/build_features.py --snapshot 2026-12-05

Input:  data/processed/<group>/listings_<snapshot>_geo.csv
Output: data/features/<group>_<snapshot>.csv   (one row per listing, column in_training says if it is used to train)

Cleaning
- drops empty rows, rooms-in-a-flat / dorm listings, and the same flat posted twice (same building, rooms,
  area, floor, price)
- extreme prices (below the 1st or above the 99th percentile of price per m²) stay in the file but get
  in_training = False, so the model is not trained on typos or fake prices; they are still scored later,
  which is how "suspicious" listings are found

Location features (open data, downloaded once and cached in data/external/)
- dist_center_km   distance to Republic Square
- dist_metro_km    distance to the nearest metro station (OpenStreetMap)
- dist_mall_km, dist_park_km, n_food_500m (cafés/restaurants within 500 m: how "lively" the area is)
- elevation_m      height above sea level (SRTM 30 m): in Almaty, higher = further south,
                   closer to the mountains and cleaner winter air
- pm25_year        yearly average PM2.5 (µg/m³) from OpenAQ stations, inverse-distance weighted over the 5 nearest
                   (see model/air_quality.py); pm25_winter = same for Nov–Mar only (used for comparison);
                   dist_aq_station_km = distance to the nearest station
Listings that were only matched to a district centre get NaN for these (their coordinates are not precise
enough); the model handles NaN.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree

PROJECT = Path(__file__).resolve().parent.parent
EXTERNAL = PROJECT / "data" / "external"
UA = {"User-Agent": "almaty-housing-student-project"}
EARTH_KM = 6371.0
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]


# ---------------------------------------------------------------- open data (cached)
def overpass_points(name, selectors):
    """Points (lat, lon, name) for OSM objects inside Almaty; areas/ways are reduced to their centre."""
    path = EXTERNAL / f"osm_{name}.json"
    if path.exists():
        return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    body = "".join(f"nwr{s}(area.a);" for s in selectors)
    q = f'[out:json][timeout:120];area["name:en"="Almaty"]["admin_level"]->.a;({body});out center;'
    for attempt in range(6):                       # the public servers are sometimes busy (502/504/429)
        try:
            r = requests.post(OVERPASS[attempt % 2], data={"data": q}, headers=UA, timeout=180)
            r.raise_for_status()
            elements = r.json()["elements"]
            break
        except (requests.RequestException, ValueError) as err:
            print(f"  overpass busy ({err.__class__.__name__}), retrying in {10 * (attempt + 1)} s")
            time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"Could not download OSM {name} data; try again later.")
    rows = []
    for e in elements:
        lat, lon = (e["lat"], e["lon"]) if "lat" in e else (e["center"]["lat"], e["center"]["lon"])
        rows.append({"lat": lat, "lon": lon, "name": e.get("tags", {}).get("name")})
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    time.sleep(2)
    return pd.DataFrame(rows)


def city_center():
    path = EXTERNAL / "center.json"
    if not path.exists():
        r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=30,
                         params={"q": "Площадь Республики, Алматы", "format": "json", "limit": 1})
        hit = r.json()[0]
        EXTERNAL.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"lat": float(hit["lat"]), "lon": float(hit["lon"])}), encoding="utf-8")
    c = json.loads(path.read_text(encoding="utf-8"))
    return c["lat"], c["lon"]


def elevations(coords):
    """Elevation in metres for each (lat, lon); cached in data/external/elevation.json.
    Source: SRTM 30 m via OpenTopoData (free: 100 points per request, 1 request per second)."""
    coords = list(coords)
    path = EXTERNAL / "elevation.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key = lambda lat, lon: f"{lat:.5f},{lon:.5f}"
    todo = sorted({key(a, b) for a, b in coords} - cache.keys())
    if todo:
        print(f"  elevation: looking up {len(todo)} new points (~{len(todo) // 100 * 2 + 2} s)")
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        for attempt in range(5):
            r = requests.get("https://api.opentopodata.org/v1/srtm30m", params={"locations": "|".join(chunk)},
                             headers=UA, timeout=60)
            if r.status_code != 429:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        for k, res in zip(chunk, r.json()["results"]):
            cache[k] = res["elevation"]
        path.write_text(json.dumps(cache), encoding="utf-8")
        time.sleep(1.2)
    return np.array([cache.get(key(a, b), np.nan) for a, b in coords], dtype=float)


def nearest_km(points_latlon, targets):
    tree = BallTree(np.radians(targets[["lat", "lon"]].to_numpy()), metric="haversine")
    d, _ = tree.query(np.radians(points_latlon), k=1)
    return d[:, 0] * EARTH_KM


def count_within(points_latlon, targets, km):
    tree = BallTree(np.radians(targets[["lat", "lon"]].to_numpy()), metric="haversine")
    return tree.query_radius(np.radians(points_latlon), r=km / EARTH_KM, count_only=True)


def idw_pm25(points_latlon, k=5, power=2):
    """Yearly and winter PM2.5 at each point: inverse-distance-weighted mean of the k nearest OpenAQ stations,
    plus the distance to the nearest station (how much to trust the value)."""
    path = PROJECT / "data" / "external" / "openaq_pm25.csv"
    n = len(points_latlon)
    if not path.exists():
        print("  no air-quality file yet (run model/air_quality.py) -> pm25 columns left empty")
        return np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    st = pd.read_csv(path)
    tree = BallTree(np.radians(st[["lat", "lon"]].to_numpy()), metric="haversine")
    d, idx = tree.query(np.radians(points_latlon), k=min(k, len(st)))
    d_km = np.maximum(d * EARTH_KM, 0.05)                 # avoid dividing by ~0 next to a station
    w = 1 / d_km ** power
    out = []
    for col in ["pm25_year", "pm25_winter"]:
        v = st[col].to_numpy()[idx]
        ok = ~np.isnan(v)
        out.append((np.where(ok, w * v, 0)).sum(axis=1) / np.where(ok, w, 0).sum(axis=1))
    return out[0], out[1], d_km[:, 0]


def haversine_km(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------- cleaning
def clean(df, group):
    n0 = len(df)
    df = df.dropna(subset=["price", "area_m2", "rooms"]).copy()
    df = df[~df["kw_dorm_or_room"].astype(bool)]
    df = df[(df["area_m2"] >= 8) & (df["area_m2"] <= 500)]
    n1 = len(df)
    # the same flat posted by several agents: identical building, rooms, area, floor and price
    df = df.drop_duplicates(subset=["street_address", "district", "rooms", "area_m2", "floor", "price"])
    n2 = len(df)
    # floor above the number of floors is a typo
    bad = df["total_floors"].notna() & (df["floor"] > df["total_floors"])
    df.loc[bad, ["floor", "total_floors"]] = np.nan

    ppm = df["price"] / df["area_m2"]
    lo, hi = ppm.quantile([0.01, 0.99])
    df["in_training"] = ppm.between(lo, hi)
    print(f"[{group}] {n0} rows -> {n1} after dropping empty/room/dorm/odd-area -> {n2} after removing "
          f"repeat posts; {(~df['in_training']).sum()} extreme prices kept but excluded from training "
          f"(price per m² outside {lo:,.0f}–{hi:,.0f} ₸)")
    return df


# ---------------------------------------------------------------- features
def add_features(df):
    df = df.copy()
    df["price_per_m2"] = df["price"] / df["area_m2"]
    df["log_price"] = np.log(df["price"])
    df["floor_ratio"] = df["floor"] / df["total_floors"]
    df["is_first_floor"] = (df["floor"] == 1).astype(float).where(df["floor"].notna())
    df["is_last_floor"] = (df["floor"] == df["total_floors"]).astype(float).where(df["total_floors"].notna())
    df["is_highrise"] = (df["total_floors"] >= 9).astype(float).where(df["total_floors"].notna())
    df["desc_len"] = df["description"].fillna("").str.len()
    df["has_label"] = df["label"].notna()
    # how many listings sit in the same building (big residential complexes / apartment-hotels)
    df["listings_in_building"] = df.groupby(["street_address", "district"], dropna=False)["listing_id"] \
                                   .transform("count")

    precise = df["geo_precision"].isin(["house", "street"]).to_numpy()
    pts = df[["lat", "lon"]].to_numpy()

    lat0, lon0 = city_center()
    metro = overpass_points("metro", ['["station"="subway"]'])
    malls = overpass_points("malls", ['["shop"="mall"]'])
    parks = overpass_points("parks", ['["leisure"="park"]'])
    food = overpass_points("food", ['["amenity"~"^(cafe|restaurant|fast_food)$"]'])
    print(f"  open data: {len(metro)} metro, {len(malls)} malls, {len(parks)} parks, {len(food)} cafés/restaurants")

    feats = {
        "dist_center_km": haversine_km(df["lat"].to_numpy(), df["lon"].to_numpy(), lat0, lon0),
        "dist_metro_km": nearest_km(pts, metro),
        "dist_mall_km": nearest_km(pts, malls),
        "dist_park_km": nearest_km(pts, parks),
        "n_food_500m": count_within(pts, food, 0.5).astype(float),
        "pm25_year": None,
        "pm25_winter": None,
        "dist_aq_station_km": None,
        "elevation_m": np.where(precise, elevations(np.where(precise[:, None], pts, 0)), np.nan),
    }
    feats["pm25_year"], feats["pm25_winter"], feats["dist_aq_station_km"] = idw_pm25(pts)
    for name, values in feats.items():
        df[name] = np.where(precise, values, np.nan)
    df.loc[~precise, ["lat", "lon"]] = np.nan
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="2026-11-28")
    ap.add_argument("--groups", nargs="+", default=["daily", "monthly"])
    a = ap.parse_args()
    out_dir = PROJECT / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    for group in a.groups:
        src = PROJECT / "data" / "processed" / group / f"listings_{a.snapshot}_geo.csv"
        df = add_features(clean(pd.read_csv(src), group))
        out = out_dir / f"{group}_{a.snapshot}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  saved {len(df)} rows -> {out.relative_to(PROJECT)}\n")


if __name__ == "__main__":
    main()
