# downloads data from the 2GIS API (needs TWOGIS_API_KEY=... in .env)
# usage: python collect/twogis.py geocode    better coordinates for addresses that OpenStreetMap did not find
#        python collect/twogis.py places     cafes, Kazakh food and hotels around every 1 km cell with listings
#        python collect/twogis.py travel     minutes from every cell to the centre, airport, station, ...
#
# a demo key has only 1000 requests for every service, so every answer is saved in data/external/2gis_raw/
# and is never asked again. We already used most of the key, so this should not be started without need!
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT = Path(__file__).resolve().parent.parent
EXTERNAL = PROJECT / "data" / "external"
RAW = EXTERNAL / "2gis_raw"
CATALOG = "https://catalog.api.2gis.com"
MATRIX = "https://routing.api.2gis.com/get_dist_matrix"
MAX_REQUESTS = {"geocoder": 900, "places": 960, "matrix": 980}

STEP_LAT = 1 / 111                                             # about 1 km in degrees
STEP_LON = 1 / (111 * np.cos(np.radians(43.2380)))
# name in landmarks.json for every travel target
TARGETS = {"center": "zenkov_cathedral", "airport": "airport", "medeu": "medeu", "station": "railway_station",
           "business": "esentai"}
NOON = "2026-12-09T07:00:00Z"                                  # Wednesday 12:00 in Almaty
TRAVEL = [("public_transport", "pt", ["center", "airport", "station", "business"]),
          ("driving", "car", ["airport", "medeu", "business"]),
          ("walking", "walk", ["center"])]


def api_key():
    for line in (PROJECT / ".env").read_text().splitlines():
        if line.startswith("TWOGIS_API_KEY="):
            return line.split("=", 1)[1].strip()
    sys.exit("Put TWOGIS_API_KEY=... in .env")


def ask(service, url, params, body=None):
    # one request, or the saved answer if we already asked the same
    if body is None:
        key = [url.replace(CATALOG, ""), sorted(params.items())]
    else:
        key = [url, body, sorted(params.items())]
    text = json.dumps(key, ensure_ascii=False, sort_keys=body is not None)
    file = RAW / f"{service}_{hashlib.sha1(text.encode()).hexdigest()[:16]}.json"
    if file.exists():
        return json.loads(file.read_text(encoding="utf-8"))

    if len(list(RAW.glob(f"{service}_*.json"))) >= MAX_REQUESTS[service]:
        sys.exit(f"{service}: the limit of the demo key is almost reached")
    params = {**params, "key": api_key()}
    if body is None:
        r = requests.get(url, params=params, timeout=30)
        time.sleep(0.2)
    else:
        r = requests.post(url, params=params, json=body, timeout=60)
        time.sleep(7)                                          # 10 requests per minute are allowed
    r.raise_for_status()
    answer = r.json()
    if answer.get("meta", {}).get("code", 200) not in [200, 404]:      # 404 = nothing found, also an answer
        sys.exit(f"2GIS error: {answer['meta']}")
    file.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
    return answer


def items(answer):
    return answer.get("result", {}).get("items", [])


def load_listings():
    files = [PROJECT / "data" / "processed" / g / "listings_2026-11-28_geo.csv" for g in ["daily", "monthly"]]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# ---------- geocoding ----------
def clean_address(address):
    address = re.sub(r"\s+—.*$", "", address)
    address = re.sub(r"\bмкр\.?\s*№?\s*", "мкр ", address)
    return re.sub(r"\bул\.?\s*", "", address).strip(" ,")


def geocode():
    path = EXTERNAL / "twogis_geocode.json"
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    df = load_listings()
    df = df[~df["geo_precision"].isin(["house", "street"])]
    counts = df.fillna({"street_address": "", "district": ""}).groupby(["street_address", "district"]).size()

    for (address, district), n in counts.sort_values(ascending=False).items():
        if not address or f"{address}|{district}" in found:
            continue
        answer = ask("geocoder", f"{CATALOG}/3.0/items/geocode",
                     {"q": clean_address(address), "fields": "items.point", "point": "76.945,43.238",
                      "radius": 40000, "page_size": 1})
        result = {"lat": None, "lon": None, "geo_precision": None, "listings": int(n)}
        for item in items(answer)[:1]:
            kind, point = item.get("type"), item.get("point")
            if kind == "building":
                precision = "house"
            elif kind in ["street", "crossroad"] or item.get("subtype") in ["living_area", "place"]:
                precision = "street"
            else:
                precision = None
            in_almaty = point and 43.10 <= point["lat"] <= 43.45 and 76.70 <= point["lon"] <= 77.15
            if in_almaty and precision:
                result.update(lat=point["lat"], lon=point["lon"], geo_precision=precision)
        found[f"{address}|{district}"] = result
        path.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    print(sum(1 for f in found.values() if f["lat"]), "of", len(found), "addresses found")


# ---------- 1 km cells ----------
def get_cells():
    # centres of all 1 km cells that have listings, the cells with more listings first
    df = load_listings()
    found = json.loads((EXTERNAL / "twogis_geocode.json").read_text(encoding="utf-8"))
    for i in df.index[~df["geo_precision"].isin(["house", "street"])]:
        hit = found.get(f"{df['street_address'].fillna('')[i]}|{df['district'].fillna('')[i]}")
        if hit and hit["lat"]:
            df.loc[i, ["lat", "lon", "geo_precision"]] = [hit["lat"], hit["lon"], hit["geo_precision"]]
    df = df[df["geo_precision"].isin(["house", "street"])]
    cells = pd.Series(list(zip((df["lat"] / STEP_LAT).round().astype(int),
                               (df["lon"] / STEP_LON).round().astype(int)))).value_counts()
    return [(round(i * STEP_LAT, 5), round(j * STEP_LON, 5)) for i, j in cells.index]


def places():
    rubrics = json.loads((EXTERNAL / "twogis_rubrics.json").read_text(encoding="utf-8"))    # category ids
    queries = {"food": {"rubric_id": ",".join(rubrics["food"])},
               "local_food": {"q": "казахская кухня", "type": "branch"},
               "hotels": {"rubric_id": ",".join(rubrics["hotels"])}}
    rows = []
    for lat, lon in get_cells():
        row = {"cell_lat": lat, "cell_lon": lon}
        for name, query in queries.items():
            answer = ask("places", f"{CATALOG}/3.0/items",
                         {"point": f"{lon},{lat}", "location": f"{lon},{lat}", "radius": 1000, "page_size": 10,
                          "fields": "items.point,items.reviews", "sort": "distance", **query})
            row[f"tg_{name}_1km"] = int(answer.get("result", {}).get("total", 0))
            if name != "local_food":
                # rating and number of reviews of the 10 nearest places
                reviews = [item.get("reviews", {}) for item in items(answer)]
                ratings = [float(r["general_rating"]) for r in reviews if r.get("general_rating")]
                row[f"tg_{name}_rating"] = np.mean(ratings) if ratings else np.nan
                row[f"tg_{name}_reviews"] = sum(int(r.get("general_review_count") or 0) for r in reviews)
        rows.append(row)
    pd.DataFrame(rows).to_csv(EXTERNAL / "twogis_grid.csv", index=False, encoding="utf-8-sig")
    print("saved", len(rows), "cells")


def travel():
    marks = json.loads((EXTERNAL / "landmarks.json").read_text(encoding="utf-8"))
    cells = sorted(get_cells())
    table = pd.DataFrame(cells, columns=["cell_lat", "cell_lon"])
    for transport, short, names in TRAVEL:
        for start in range(0, len(cells), 10):                 # the demo key allows 10 x 10 points
            part = cells[start:start + 10]
            points = [{"lat": lat, "lon": lon} for lat, lon in part]
            points += [{"lat": marks[TARGETS[n]]["lat"], "lon": marks[TARGETS[n]]["lon"]} for n in names]
            body = {"points": points, "sources": list(range(len(part))),
                    "targets": list(range(len(part), len(points))), "transport": transport, "start_time": NOON}
            if transport == "public_transport":
                body["public_transport_params"] = {"transport": ["bus", "trolleybus", "metro"],
                                                   "enable_schedule": True}
            for route in ask("matrix", MATRIX, {"version": "2.0"}, body).get("routes", []):
                if route["status"] == "OK":
                    name = names[route["target_id"] - len(part)]
                    table.loc[start + route["source_id"], f"{short}_{name}_min"] = round(route["duration"] / 60, 1)
    table.to_csv(EXTERNAL / "twogis_travel.csv", index=False, encoding="utf-8-sig")
    print("saved", len(table), "cells")


if __name__ == "__main__":
    steps = {"geocode": geocode, "places": places, "travel": travel}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit("usage: python collect/twogis.py geocode | places | travel")
    steps[sys.argv[1]]()
