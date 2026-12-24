# location features and the tourist rating, used for the training data (src/features.py) and in the api
# the files in data/external/ were downloaded once with collect/open_data.py, collect/twogis.py
# and collect/air_quality.py, so nothing is downloaded here
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

PROJECT = Path(__file__).resolve().parent.parent
EXTERNAL = PROJECT / "data" / "external"
RATING_FILE = PROJECT / "data" / "features" / "tourist_score_reference.json"
EARTH_KM = 6371.0
CITY_SIGHTS = ["zenkov_cathedral", "green_bazaar", "arbat", "kok_tobe"]

# tourist rating: part -> (name, weight, features); 1 = more is better, -1 = less is better
RATING = {
    "tr_sights": ("Sights & centre", 0.25, {"n_sights_1km": 1, "dist_top_sight_km": -1, "walk_center_min": -1}),
    "tr_food": ("Food & local cuisine", 0.20, {"tg_food_1km": 1, "tg_food_rating": 1, "tg_local_food_1km": 1}),
    "tr_transport": ("Getting around", 0.25, {"dist_metro_km": -1, "pt_center_min": -1, "pt_station_min": -1,
                                              "car_airport_min": -1}),
    "tr_buzz": ("Hotels & nightlife", 0.15, {"tg_hotels_1km": 1, "n_nightlife_1km": 1}),
    "tr_nature": ("Clean air & nature", 0.15, {"pm25_year": -1, "dist_park_km": -1, "car_medeu_min": -1}),
}
RATING_COLS = ["tourist_rating"] + list(RATING)


def read_json(name):
    return json.loads((EXTERNAL / name).read_text(encoding="utf-8"))


def osm_points(name):
    return pd.DataFrame(read_json(f"osm_{name}.json"), columns=["lat", "lon", "name"])


# ---------- distances ----------
def distance_km(lat, lon, lat0, lon0):
    # haversine formula, distance between two points on the Earth
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def make_tree(df, lat="lat", lon="lon"):
    # BallTree finds the nearest points fast
    return BallTree(np.radians(df[[lat, lon]].to_numpy()), metric="haversine")


def nearest_km(points, places):
    dist, _ = make_tree(places).query(np.radians(points), k=1)
    return dist[:, 0] * EARTH_KM


def count_near(points, places, km):
    return make_tree(places).query_radius(np.radians(points), r=km / EARTH_KM, count_only=True).astype(float)


def pm25(points, column):
    # weighted mean of the 5 nearest air sensors, a closer sensor has a bigger weight
    stations = pd.read_csv(EXTERNAL / "openaq_pm25.csv")
    dist, idx = make_tree(stations).query(np.radians(points), k=5)
    weight = 1 / np.maximum(dist * EARTH_KM, 0.05) ** 2
    values = stations[column].to_numpy()[idx]
    ok = ~np.isnan(values)
    return np.where(ok, weight * values, 0).sum(axis=1) / np.where(ok, weight, 0).sum(axis=1)


def elevations(coords):
    cache = read_json("elevation.json")
    return np.array([cache.get(f"{lat:.5f},{lon:.5f}", np.nan) for lat, lon in coords], dtype=float)


def twogis_values(points):
    # 2GIS data was collected for 1 km cells, a point gets the values of its nearest cell
    out = {}
    for file in ["twogis_grid.csv", "twogis_travel.csv"]:
        cells = pd.read_csv(EXTERNAL / file)
        dist, idx = make_tree(cells, "cell_lat", "cell_lon").query(np.radians(points), k=1)
        close = dist[:, 0] * EARTH_KM <= 0.75
        for col in cells.select_dtypes("number").columns.drop(["cell_lat", "cell_lon"]):
            out[col] = np.where(close, cells[col].to_numpy(dtype=float)[idx[:, 0]], np.nan)
    return out


# ---------- all location features ----------
def location_features(lat, lon):
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    points = np.column_stack([lat, lon])
    center = read_json("center.json")
    marks = {name: (p["lat"], p["lon"]) for name, p in read_json("landmarks.json").items()}

    f = pd.DataFrame({
        "dist_center_km": distance_km(lat, lon, center["lat"], center["lon"]),
        "dist_metro_km": nearest_km(points, osm_points("metro")),
        "dist_mall_km": nearest_km(points, osm_points("malls")),
        "dist_park_km": nearest_km(points, osm_points("parks")),
        "n_food_500m": count_near(points, osm_points("food"), 0.5),
        "pm25_year": pm25(points, "pm25_year"),
        "pm25_winter": pm25(points, "pm25_winter"),
        "n_sights_1km": count_near(points, osm_points("sights"), 1),
        "n_local_food_1km": count_near(points, osm_points("local_food"), 1),
        "n_nightlife_1km": count_near(points, osm_points("nightlife"), 1),
        "n_hotels_1km": count_near(points, osm_points("hotels"), 1),
        "dist_top_sight_km": np.min([distance_km(lat, lon, *marks[s]) for s in CITY_SIGHTS], axis=0),
        "dist_medeu_km": distance_km(lat, lon, *marks["medeu"]),
        "dist_airport_km": distance_km(lat, lon, *marks["airport"]),
    })
    return f.assign(**twogis_values(points))


# ---------- tourist rating ----------
def save_rating_percentiles(df):
    # percentiles 0..100 of every rating feature over all listings, needed to rate a new flat later
    percentiles = {}
    for name, weight, features in RATING.values():
        for col in features:
            percentiles[col] = np.percentile(df[col].dropna(), np.arange(101)).tolist()
    RATING_FILE.write_text(json.dumps({"percentiles": percentiles}, indent=1), encoding="utf-8")


def tourist_rating(df):
    # every part is 0-10 = the percentile of the place among Almaty listings, the rating is their weighted mean
    percentiles = json.loads(RATING_FILE.read_text(encoding="utf-8"))["percentiles"]
    parts = pd.DataFrame(index=df.index)
    for part, (name, weight, features) in RATING.items():
        cols = pd.DataFrame(index=df.index)
        for col, sign in features.items():
            values, p = df[col].to_numpy(dtype=float), percentiles[col]
            rank = (np.searchsorted(p, values, side="left") + np.searchsorted(p, values, side="right")) / 2
            rank = np.clip(rank, 0, 100)
            cols[col] = np.where(np.isnan(values), np.nan, rank if sign == 1 else 100 - rank)
        parts[part] = cols.mean(axis=1) / 10

    weights = pd.Series({part: weight for part, (name, weight, features) in RATING.items()})
    rating = (parts * weights).sum(axis=1) / (parts.notna() * weights).sum(axis=1)
    parts.insert(0, "tourist_rating", rating.where(parts.notna().sum(axis=1) >= 3))   # needs 3 parts of 5
    return parts.round(1)
