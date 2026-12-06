# location + tourist features from open data, shared by src/features.py (training data) and the api (new listings)
#
# open data is downloaded once into data/external/ (needs internet only the first time):
#   openstreetmap via overpass: metro, malls, parks, cafés/restaurants, sights, local-cuisine places, nightlife, hotels
#   nominatim: city centre + a few landmarks tourists go to, srtm elevation (opentopodata), openaq pm2.5 stations
#
# 2GIS (collect/twogis.py, optional): better coordinates for addresses OSM could not place, and per 1 km cell:
#   cafés + restaurants and their rating, Kazakh-cuisine places, hotels and their rating, and travel times
#   (public transport to the centre / airport, car to the airport / Medeu, walking to the centre)
#
# tourist rating (0-10): sights & centre, food & local cuisine, getting around, hotels & nightlife,
#   clean air & nature; each part 0-10 = percentile among Almaty listings (see RATING_GROUPS at the end)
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
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]

# openstreetmap layers: file name -> overpass selectors
OSM_LAYERS = {
    "metro": ['["station"="subway"]'],
    "malls": ['["shop"="mall"]'],
    "parks": ['["leisure"="park"]'],
    "food": ['["amenity"~"^(cafe|restaurant|fast_food)$"]'],
    # tourist layers
    "sights": ['["tourism"~"^(attraction|museum|viewpoint|gallery|zoo|theme_park)$"]',
               '["historic"~"^(monument|memorial|castle|monastery)$"]'],
    "local_food": ['["amenity"~"^(cafe|restaurant|fast_food)$"]["cuisine"~"kazakh|uzbek|uyghur|central_asian|kyrgyz|dungan",i]'],
    "nightlife": ['["amenity"~"^(bar|pub|nightclub)$"]'],
    "hotels": ['["tourism"~"^(hotel|hostel|guest_house|apartment)$"]'],
}

# places tourists go to; approximate coordinates are only a fallback / sanity check for the nominatim lookup
LANDMARKS = {
    "zenkov_cathedral": ("Вознесенский кафедральный собор, Алматы", 43.2587, 76.9533),
    "green_bazaar": ("Зелёный базар, Алматы", 43.2640, 76.9545),
    "arbat": ("улица Жибек Жолы, Алматы", 43.2605, 76.9430),
    "kok_tobe": ("Кок-Тобе, Алматы", 43.2330, 76.9760),
    "medeu": ("Медеу, Алматы", 43.1570, 77.0590),
    "airport": ("Международный аэропорт Алматы", 43.3520, 77.0400),
    "railway_station": ("вокзал Алматы-2", 43.2717, 76.9408),
    "esentai": ("Esentai Mall, Алматы", 43.2186, 76.9283),
}
CITY_SIGHTS = ["zenkov_cathedral", "green_bazaar", "arbat", "kok_tobe"]

LOCATION_COLS = ["dist_center_km", "dist_metro_km", "dist_mall_km", "dist_park_km", "n_food_500m",
                 "pm25_year", "pm25_winter", "dist_aq_station_km"]
TOURIST_COLS = ["n_sights_1km", "n_local_food_1km", "n_nightlife_1km", "n_hotels_1km",
                "dist_top_sight_km", "dist_medeu_km", "dist_airport_km"]
TWOGIS_COLS = ["tg_food_1km", "tg_food_rating", "tg_food_reviews", "tg_local_food_1km", "tg_hotels_1km",
               "tg_hotels_rating", "tg_hotels_reviews"]
TRAVEL_COLS = ["pt_center_min", "pt_airport_min", "pt_station_min", "pt_business_min", "car_airport_min",
               "car_medeu_min", "car_business_min", "rush_business_min", "walk_center_min"]
TWOGIS_GRID = EXTERNAL / "twogis_grid.csv"
TWOGIS_TRAVEL = EXTERNAL / "twogis_travel.csv"
TWOGIS_GEOCODE = EXTERNAL / "twogis_geocode.json"
SCORE_REFERENCE = PROJECT / "data" / "features" / "tourist_score_reference.json"


# ---------------------------------------------------------------- open data (cached in data/external/)
def overpass_points(name, selectors=None):
    # points (lat, lon, name) for OSM objects inside Almaty; areas/ways are reduced to their centre
    path = EXTERNAL / f"osm_{name}.json"
    if path.exists():
        return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")), columns=["lat", "lon", "name"])
    selectors = selectors or OSM_LAYERS[name]
    body = "".join(f"nwr{s}(area.a);" for s in selectors)
    q = f'[out:json][timeout:120];area["name:en"="Almaty"]["admin_level"]->.a;({body});out center;'
    for attempt in range(8):                       # the public servers are sometimes busy (502/504/429)
        try:
            r = requests.post(OVERPASS[attempt % len(OVERPASS)], data={"data": q}, headers=UA, timeout=180)
            r.raise_for_status()
            elements = r.json()["elements"]
            break
        except (requests.RequestException, ValueError) as err:
            wait = min(10 * (attempt + 1), 40)
            print(f"  overpass server {attempt % len(OVERPASS) + 1} busy ({err.__class__.__name__}), "
                  f"trying the next one in {wait} s")
            time.sleep(wait)
    else:
        raise SystemExit(f"Could not download OSM {name} data; try again later.")
    rows = []
    for e in elements:
        lat, lon = (e["lat"], e["lon"]) if "lat" in e else (e["center"]["lat"], e["center"]["lon"])
        rows.append({"lat": lat, "lon": lon, "name": e.get("tags", {}).get("name")})
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    time.sleep(2)
    return pd.DataFrame(rows, columns=["lat", "lon", "name"])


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


def landmarks():
    # {key: (lat, lon)}; looked up once with nominatim, a result more than 3 km from the expected spot is rejected
    path = EXTERNAL / "landmarks.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [k for k in LANDMARKS if k not in cache]
    for key in missing:
        query, lat0, lon0 = LANDMARKS[key]
        found = None
        try:
            r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=30,
                             params={"q": query, "format": "json", "limit": 1})
            hits = r.json()
            if hits:
                lat, lon = float(hits[0]["lat"]), float(hits[0]["lon"])
                if haversine_km(lat, lon, lat0, lon0) < 3:
                    found = (lat, lon)
        except (requests.RequestException, ValueError):
            pass
        cache[key] = {"lat": found[0] if found else lat0, "lon": found[1] if found else lon0,
                      "source": "nominatim" if found else "approximate"}
        print(f"  landmark {key}: {cache[key]}")
        time.sleep(1.1)
    if missing:
        EXTERNAL.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return {k: (v["lat"], v["lon"]) for k, v in cache.items()}


def elevations(coords):
    # elevation in metres for each (lat, lon) from srtm 30 m; cached in data/external/elevation.json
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


# ---------------------------------------------------------------- geometry
def haversine_km(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def nearest_km(points_latlon, targets):
    if len(targets) == 0:
        return np.full(len(points_latlon), np.nan)
    tree = BallTree(np.radians(targets[["lat", "lon"]].to_numpy()), metric="haversine")
    d, _ = tree.query(np.radians(points_latlon), k=1)
    return d[:, 0] * EARTH_KM


def count_within(points_latlon, targets, km):
    if len(targets) == 0:
        return np.zeros(len(points_latlon))
    tree = BallTree(np.radians(targets[["lat", "lon"]].to_numpy()), metric="haversine")
    return tree.query_radius(np.radians(points_latlon), r=km / EARTH_KM, count_only=True)


def idw_pm25(points_latlon, k=5, power=2):
    # yearly and winter PM2.5 at each point: inverse-distance-weighted mean of the k nearest OpenAQ stations
    path = EXTERNAL / "openaq_pm25.csv"
    n = len(points_latlon)
    if not path.exists():
        print("  no air-quality file yet (run src/air_quality.py) -> pm25 columns left empty")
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


# ---------------------------------------------------------------- features for a set of points
def location_features(lat, lon, tourist=True):
    # all location (+ tourist) features for arrays of lat/lon, from the cached open data; no elevation here
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    pts = np.column_stack([lat, lon])
    layers = {name: overpass_points(name) for name in (OSM_LAYERS if tourist else
                                                       ["metro", "malls", "parks", "food"])}
    lat0, lon0 = city_center()
    f = {
        "dist_center_km": haversine_km(lat, lon, lat0, lon0),
        "dist_metro_km": nearest_km(pts, layers["metro"]),
        "dist_mall_km": nearest_km(pts, layers["malls"]),
        "dist_park_km": nearest_km(pts, layers["parks"]),
        "n_food_500m": count_within(pts, layers["food"], 0.5).astype(float),
    }
    f["pm25_year"], f["pm25_winter"], f["dist_aq_station_km"] = idw_pm25(pts)
    if tourist:
        lm = landmarks()
        f["n_sights_1km"] = count_within(pts, layers["sights"], 1.0).astype(float)
        f["n_local_food_1km"] = count_within(pts, layers["local_food"], 1.0).astype(float)
        f["n_nightlife_1km"] = count_within(pts, layers["nightlife"], 1.0).astype(float)
        f["n_hotels_1km"] = count_within(pts, layers["hotels"], 1.0).astype(float)
        f["dist_top_sight_km"] = np.min([haversine_km(lat, lon, *lm[k]) for k in CITY_SIGHTS], axis=0)
        f["dist_medeu_km"] = haversine_km(lat, lon, *lm["medeu"])
        f["dist_airport_km"] = haversine_km(lat, lon, *lm["airport"])
        f.update(twogis_features(pts))
    return pd.DataFrame(f)


# ---------------------------------------------------------------- 2GIS (optional)
def twogis_grid():
    return pd.read_csv(TWOGIS_GRID) if TWOGIS_GRID.exists() else None


def _nearest_cell_values(grid, cols, points_latlon, max_km):
    tree = BallTree(np.radians(grid[["cell_lat", "cell_lon"]].to_numpy()), metric="haversine")
    d, idx = tree.query(np.radians(points_latlon), k=1)
    near = d[:, 0] * EARTH_KM <= max_km
    return {c: np.where(near, grid[c].to_numpy(dtype=float)[idx[:, 0]], np.nan) for c in cols if c in grid}


def twogis_features(points_latlon, max_km=0.75):
    # values of the nearest 1 km cell (cells are 1 km apart, so a point is at most ~0.71 km from its centre)
    out = {}
    grid = twogis_grid()
    if grid is not None and not grid.empty:
        out.update(_nearest_cell_values(grid, TWOGIS_COLS, points_latlon, max_km))
    if TWOGIS_TRAVEL.exists():
        travel = pd.read_csv(TWOGIS_TRAVEL)
        if not travel.empty:
            out.update(_nearest_cell_values(travel, TRAVEL_COLS, points_latlon, max_km))
            if "rush_business_min" in out and "car_business_min" in out:
                # extra minutes the morning rush adds to the drive to the business centre
                out["traffic_penalty_min"] = out["rush_business_min"] - out["car_business_min"]
    return out


def apply_twogis_geocodes(df):
    # listings that OSM placed only in the district centre get the 2GIS coordinates, if 2GIS found the address
    df = df.copy()
    df["geo_source"] = np.where(df["geo_precision"].notna(), "osm", None)
    if not TWOGIS_GEOCODE.exists():
        return df
    geo = json.loads(TWOGIS_GEOCODE.read_text(encoding="utf-8"))
    key = df["street_address"].fillna("") + "|" + df["district"].fillna("")
    hit = key.map(lambda k: geo.get(k) if (geo.get(k) or {}).get("lat") else None)
    use = hit.notna() & ~df["geo_precision"].isin(["house", "street"])
    df.loc[use, "lat"] = hit[use].map(lambda h: h["lat"])
    df.loc[use, "lon"] = hit[use].map(lambda h: h["lon"])
    df.loc[use, "geo_precision"] = hit[use].map(lambda h: h["geo_precision"])
    df.loc[use, "geo_source"] = "2gis"
    print(f"  2GIS geocoding: {use.sum()} listings moved from district level to a real address")
    return df


def layer_counts():
    return {name: len(overpass_points(name)) for name in OSM_LAYERS}


# ---------------------------------------------------------------- tourist rating
# 0-10 overall + five parts. Each part = mean percentile (among all Almaty listings) of its inputs, distances and
# times flipped so that higher is always better; the overall rating = weighted mean of the parts.
# when 2GIS data is missing, the OSM inputs in "fallback" are used instead.
RATING_GROUPS = {
    "sights": {"label": "Sights & centre", "weight": 0.25,
               "inputs": {"n_sights_1km": 1, "dist_top_sight_km": -1, "walk_center_min": -1},
               "fallback": {"n_sights_1km": 1, "dist_top_sight_km": -1, "dist_center_km": -1}},
    "food": {"label": "Food & local cuisine", "weight": 0.20,
             "inputs": {"tg_food_1km": 1, "tg_food_rating": 1, "tg_local_food_1km": 1},
             "fallback": {"n_food_500m": 1, "n_local_food_1km": 1}},
    "transport": {"label": "Getting around", "weight": 0.25,
                  "inputs": {"dist_metro_km": -1, "pt_center_min": -1, "pt_station_min": -1, "car_airport_min": -1},
                  "fallback": {"dist_metro_km": -1, "dist_center_km": -1, "dist_airport_km": -1}},
    "buzz": {"label": "Hotels & nightlife", "weight": 0.15,
             "inputs": {"tg_hotels_1km": 1, "n_nightlife_1km": 1},
             "fallback": {"n_hotels_1km": 1, "n_nightlife_1km": 1}},
    "nature": {"label": "Clean air & nature", "weight": 0.15,
               "inputs": {"pm25_year": -1, "dist_park_km": -1, "car_medeu_min": -1},
               "fallback": {"pm25_year": -1, "dist_park_km": -1, "dist_medeu_km": -1}},
}
RATING_COLS = ["tourist_rating"] + [f"tr_{g}" for g in RATING_GROUPS]
SIGNS = {c: s_ for g in RATING_GROUPS.values() for part in ("inputs", "fallback") for c, s_ in g[part].items()}


def _has(df, col):
    return col in df.columns and df[col].notna().any()


def rating_inputs(df):
    # per group: the 2GIS inputs if the data has them, else the OSM fallback
    out = {}
    for g, spec in RATING_GROUPS.items():
        use = spec["inputs"] if all(_has(df, c) for c in spec["inputs"]) else spec["fallback"]
        out[g] = [c for c in use if _has(df, c)]
    return out


def fit_score_reference(df):
    # percentiles (0..100) of every rating input over the given listings; saved next to the feature files
    groups = rating_inputs(df)
    ref = {"groups": groups, "percentiles": {}}
    for cols in groups.values():
        for col in cols:
            v = df[col].dropna().to_numpy(dtype=float)
            ref["percentiles"][col] = np.percentile(v, np.arange(101)).tolist()
    SCORE_REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    SCORE_REFERENCE.write_text(json.dumps(ref, indent=1), encoding="utf-8")
    return ref


def load_score_reference():
    if not SCORE_REFERENCE.exists():
        return None
    ref = json.loads(SCORE_REFERENCE.read_text(encoding="utf-8"))
    return ref if "groups" in ref else None          # old format (before the 5-part rating): ignore


def _percentile(col, values, ref):
    q = np.asarray(ref["percentiles"][col])
    pct = (np.searchsorted(q, values, side="left") + np.searchsorted(q, values, side="right")) / 2
    pct = np.clip(pct, 0, 100)
    pct = pct if SIGNS.get(col, 1) > 0 else 100 - pct
    return np.where(np.isnan(values), np.nan, pct)


def _nanmean(rows):
    stacked = np.vstack(rows)
    with np.errstate(all="ignore"):
        n = (~np.isnan(stacked)).sum(axis=0)
        return np.where(n > 0, np.nansum(stacked, axis=0) / np.maximum(n, 1), np.nan)


def tourist_rating(df, ref=None):
    # DataFrame: tourist_rating (0-10) and tr_<part> (0-10) for every row; NaN where the location is unknown
    ref = ref or load_score_reference()
    out = pd.DataFrame(index=df.index, columns=RATING_COLS, dtype=float)
    if ref is None:
        return out
    parts, weights = [], []
    for g, cols in ref["groups"].items():
        rows = [_percentile(c, df[c].to_numpy(dtype=float), ref) for c in cols if c in df.columns]
        if not rows:
            continue
        part = _nanmean(rows)
        out[f"tr_{g}"] = np.round(part / 10, 1)
        parts.append(part)
        weights.append(RATING_GROUPS[g]["weight"])
    if parts:
        p = np.vstack(parts)
        w = np.array(weights)[:, None] * ~np.isnan(p)
        with np.errstate(all="ignore"):
            overall = np.where(w.sum(axis=0) > 0, np.nansum(p * w, axis=0) / w.sum(axis=0), np.nan)
        # a row needs at least 3 of the 5 parts to get an overall rating
        overall = np.where((~np.isnan(p)).sum(axis=0) >= 3, overall, np.nan)
        out["tourist_rating"] = np.round(overall / 10, 1)
    return out


def tourist_score(df, ref=None):
    # kept for older code: the overall rating on a 0-100 scale
    return tourist_rating(df, ref)["tourist_rating"] * 10
