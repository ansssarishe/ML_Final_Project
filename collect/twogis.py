# downloads what the project needs from the 2GIS API (once; everything is cached)
# usage:  python collect/twogis.py plan      how many requests each step needs (no requests are sent)
#         python collect/twogis.py all       categories -> geocoding -> places
#         python collect/twogis.py travel-probe   then   travel  (or travel --lean): travel times
#         python collect/twogis.py geocode   (or: rubrics / places) one step only
# needs TWOGIS_API_KEY=... in .env
#
# a 2GIS demo key allows 1,000 requests per service in total (Places, Geocoder, Categories, Regions) and
# returns at most 10 objects per page, so the budget is planned:
#   geocoder: listings that OpenStreetMap only placed in the district centre, addresses with most listings first
#   places:   for every 1 km cell with listings, 3 queries around the cell centre (radius 1 km):
#             cafés + restaurants (count, rating of the 10 nearest), Kazakh cuisine (count), hotels (count, rating)
#   travel:   Distance Matrix API, 10 cells per request (demo limit 10 x 10), a weekday at noon: public transport to the centre, the
#             airport, the railway station and the business centre (Esentai / Al-Farabi); car to the airport,
#             Medeu and the business centre, plus the same car trip at 8:30 (rush hour); walking to the centre
# every response is saved in data/external/2gis_raw/ (not in git) and the run can be stopped and resumed;
# the script counts requests per service and stops before the limit (RESERVE requests are kept for the app)
#
# outputs (small, derived): data/external/twogis_geocode.json, twogis_grid.csv, twogis_travel.csv, twogis_rubrics.json
import argparse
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
EXT = PROJECT / "data" / "external"
RAW = EXT / "2gis_raw"
USAGE = RAW / "usage.json"
GEOCODE_OUT = EXT / "twogis_geocode.json"
GRID_OUT = EXT / "twogis_grid.csv"
RUBRICS_OUT = EXT / "twogis_rubrics.json"
TRAVEL_OUT = EXT / "twogis_travel.csv"
API = "https://catalog.api.2gis.com"
ROUTING = "https://routing.api.2gis.com"
LIMIT = 1000                         # demo key: requests per service, in total
RESERVE = {"geocoder": 100, "places": 60, "categories": 900, "regions": 990, "matrix": 20}
CENTER = (43.2380, 76.9450)          # lat, lon roughly in the middle of Almaty
ALMATY_BOX = (43.10, 43.45, 76.70, 77.15)
CELL_KM = 1.0
RADIUS_M = 1000
SNAPSHOT = "2026-11-28"
RUBRIC_QUERIES = {"food": ["Кафе", "Рестораны"], "hotels": ["Гостиницы", "Хостелы"]}
LOCAL_FOOD_QUERY = "казахская кухня"
# travel targets (coordinates from data/external/landmarks.json via src/location.py) and what to compute
TRAVEL_TARGETS = {"center": "zenkov_cathedral", "airport": "airport", "medeu": "medeu",
                  "station": "railway_station", "business": "esentai"}
MATRIX_PAUSE = 7      # Distance Matrix API allows 10 requests and 1,000 route pairs per minute
MATRIX_CELLS = 10     # a demo key allows matrices up to 10 sources x 10 targets
PT_TYPES = ["bus", "trolleybus", "metro"]     # public transport in Almaty (no tram since 2015)
NOON = "2026-12-09T07:00:00Z"              # Wednesday 12:00 in Almaty (UTC+5): typical daytime traffic
RUSH = "2026-12-09T03:30:00Z"              # Wednesday 08:30 in Almaty: morning rush hour
# (transport, column prefix, targets, start time); 10 cells per request, all targets in the same request
TRAVEL_PLAN = [("public_transport", "pt", ["center", "airport", "station", "business"], NOON),
               ("driving", "car", ["airport", "medeu", "business"], NOON),
               ("driving", "rush", ["business"], RUSH),
               ("walking", "walk", ["center"], NOON)]
# if 2GIS counts every cell-target pair as a request (check with `travel-probe`): only the 3 most useful times
TRAVEL_PLAN_LEAN = [("public_transport", "pt", ["center", "airport"], NOON),
                    ("driving", "car", ["airport"], NOON)]


# ---------------------------------------------------------------- plumbing
def api_key():
    env = PROJECT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("TWOGIS_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("Put TWOGIS_API_KEY=... in .env")


def load_usage():
    return json.loads(USAGE.read_text()) if USAGE.exists() else {}


class Budget(Exception):
    pass


class Client:
    # GET with a disk cache (one json file per request) and a per-service request counter
    def __init__(self, key, session=None):
        self.key = key
        self.s = session or requests.Session()
        self.usage = load_usage()
        RAW.mkdir(parents=True, exist_ok=True)

    def left(self, service):
        return LIMIT - RESERVE[service] - self.usage.get(service, 0)

    def get(self, service, path, **params):
        tag = hashlib.sha1(json.dumps([path, sorted(params.items())], ensure_ascii=False).encode()).hexdigest()[:16]
        f = RAW / f"{service}_{tag}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        if self.left(service) <= 0:
            raise Budget(f"{service}: planned budget used ({self.usage.get(service, 0)} requests)")
        for attempt in range(3):
            try:
                r = self.s.get(f"{API}{path}", params={**params, "key": self.key}, timeout=30)
            except requests.RequestException as err:
                print(f"  network error ({err.__class__.__name__}), retrying")
                time.sleep(3 * (attempt + 1))
                continue
            break
        else:
            raise SystemExit("2GIS is not reachable; try again later (everything so far is saved).")
        self.usage[service] = self.usage.get(service, 0) + 1
        USAGE.write_text(json.dumps(self.usage))
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        code = data.get("meta", {}).get("code", r.status_code)
        if code in (401, 403):
            raise SystemExit(f"2GIS refused the key ({code}): {data.get('meta', {}).get('error', {})}. "
                             "Check the key and that the service is in the demo key.")
        if code == 429:
            raise Budget(f"{service}: 2GIS says the limit is reached")
        if code not in (200, 404):          # 404 itemNotFound = nothing found, a valid answer
            print(f"  ! {service} {path} -> {code} {data.get('meta', {}).get('error', {})}")
            return data
        f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        time.sleep(0.15)
        return data


    def post(self, service, url, body, **params):
        tag = hashlib.sha1(json.dumps([url, body, sorted(params.items())], ensure_ascii=False,
                                      sort_keys=True).encode()).hexdigest()[:16]
        f = RAW / f"{service}_{tag}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        if self.left(service) <= 0:
            raise Budget(f"{service}: planned budget used ({self.usage.get(service, 0)} requests)")
        for attempt in range(4):
            try:
                r = self.s.post(url, params={**params, "key": self.key}, json=body, timeout=60)
            except requests.RequestException as err:
                raise SystemExit(f"2GIS routing is not reachable ({err.__class__.__name__}); try again later.")
            if r.status_code == 429 and attempt < 3:     # per-minute throttle: wait for the next minute
                print("  2GIS per-minute limit reached, waiting 65 s")
                time.sleep(65)
                continue
            break
        self.usage[service] = self.usage.get(service, 0) + 1
        USAGE.write_text(json.dumps(self.usage))
        if r.status_code in (401, 403, 429):
            raise Budget(f"{service}: 2GIS answered {r.status_code} ({r.text[:200]})")
        if r.status_code != 200:            # a bad request would fail the same way every time: stop at once
            raise Budget(f"{service}: 2GIS answered {r.status_code} ({r.text[:200]})")
        data = r.json()
        f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        time.sleep(MATRIX_PAUSE)
        return data


def items(data):
    return (data.get("result") or {}).get("items") or []


def total(data):
    return int((data.get("result") or {}).get("total") or 0)


def inside(lat, lon):
    a, b, c, d = ALMATY_BOX
    return a <= lat <= b and c <= lon <= d


# ---------------------------------------------------------------- 1. categories
def step_rubrics(c):
    if RUBRICS_OUT.exists():
        return json.loads(RUBRICS_OUT.read_text(encoding="utf-8"))
    reg = items(c.get("regions", "/2.0/region/search", q="Алматы"))
    if not reg:
        raise SystemExit("Could not find the Almaty region in 2GIS")
    region_id = reg[0]["id"]
    out = {"region_id": region_id, "region_name": reg[0].get("name")}
    for group, queries in RUBRIC_QUERIES.items():
        ids = []
        for q in queries:
            found = items(c.get("categories", "/2.0/catalog/rubric/search", q=q, region_id=region_id))
            exact = [i for i in found if i.get("name", "").lower() == q.lower()] or found[:1]
            ids += [str(i["id"]) for i in exact]
            print(f"  category «{q}»: " + ", ".join(f"{i.get('name')} ({i['id']})" for i in exact))
        out[group] = ids
    RUBRICS_OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ---------------------------------------------------------------- 2. geocoding
def listings():
    frames = []
    for g in ["daily", "monthly"]:
        p = PROJECT / "data" / "processed" / g / f"listings_{SNAPSHOT}_geo.csv"
        if p.exists():
            frames.append(pd.read_csv(p, usecols=["street_address", "district", "lat", "lon", "geo_precision"]))
    if not frames:
        raise SystemExit("No geocoded listings in data/processed/ yet")
    return pd.concat(frames, ignore_index=True)


def normalise(addr):
    a = re.sub(r"\s+—.*$", "", str(addr))                       # drop the landmark part after the dash
    a = re.sub(r"\bмкр\.?\s*№?\s*", "мкр ", a)
    a = re.sub(r"\bул\.?\s*", "", a)
    return a.strip(" ,")


def weak_addresses(df):
    weak = df[~df["geo_precision"].isin(["house", "street"])]
    counts = weak.fillna({"street_address": "", "district": ""}) \
                 .groupby(["street_address", "district"]).size().sort_values(ascending=False)
    return [(a, d, n) for (a, d), n in counts.items() if a]


def precision_of(item):
    t = item.get("type")
    if t == "building":
        return "house"
    if t in ("street", "crossroad") or (t == "adm_div" and item.get("subtype") in ("living_area", "place")):
        return "street"
    return None


def step_geocode(c, limit=None):
    out = json.loads(GEOCODE_OUT.read_text(encoding="utf-8")) if GEOCODE_OUT.exists() else {}
    todo = [(a, d, n) for a, d, n in weak_addresses(listings()) if f"{a}|{d}" not in out]
    if limit:
        todo = todo[:limit]
    print(f"geocoding: {len(todo)} addresses to look up, {c.left('geocoder')} requests left in the plan")
    found = 0
    try:
        for i, (addr, dist, n) in enumerate(todo, 1):
            q = normalise(addr)
            data = c.get("geocoder", "/3.0/items/geocode", q=q, fields="items.point",
                         point=f"{CENTER[1]},{CENTER[0]}", radius=40000, page_size=1)
            hit = None
            for it in items(data)[:1]:
                p, prec = it.get("point") or {}, precision_of(it)
                if prec and p and inside(p["lat"], p["lon"]):
                    hit = {"lat": p["lat"], "lon": p["lon"], "geo_precision": prec,
                           "name": it.get("full_name") or it.get("name"), "listings": int(n)}
            out[f"{addr}|{dist}"] = hit or {"lat": None, "lon": None, "geo_precision": None, "listings": int(n)}
            found += hit is not None
            if i % 50 == 0:
                GEOCODE_OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                print(f"  {i}/{len(todo)} looked up, {found} found")
    except Budget as b:
        print(f"  stopped: {b}")
    GEOCODE_OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    ok = [v for v in out.values() if v.get("lat")]
    print(f"geocoding done: {len(ok)} of {len(out)} addresses placed by 2GIS "
          f"({sum(v['listings'] for v in ok)} listings)")


# ---------------------------------------------------------------- 3. places around every 1 km cell
def located_points():
    # listing coordinates after the 2GIS geocoding (house / street precision only)
    df = listings()
    if GEOCODE_OUT.exists():
        geo = json.loads(GEOCODE_OUT.read_text(encoding="utf-8"))
        key = df["street_address"].fillna("") + "|" + df["district"].fillna("")
        for col in ["lat", "lon", "geo_precision"]:
            better = key.map(lambda k: (geo.get(k) or {}).get(col))
            use = better.notna() & ~df["geo_precision"].isin(["house", "street"])
            df.loc[use, col] = better[use]
    df = df[df["geo_precision"].isin(["house", "street"])]
    return df[["lat", "lon"]].to_numpy(dtype=float)


def grid_cells(points):
    dlat = CELL_KM / 111.0
    dlon = CELL_KM / (111.0 * np.cos(np.radians(CENTER[0])))
    ij = {(int(round(la / dlat)), int(round(lo / dlon))) for la, lo in points}
    cells = sorted(ij)
    return [(round(i * dlat, 5), round(j * dlon, 5)) for i, j in cells]


def summarise(data):
    its = items(data)
    ratings = [float((it.get("reviews") or {}).get("general_rating"))
               for it in its if (it.get("reviews") or {}).get("general_rating")]
    reviews = [int((it.get("reviews") or {}).get("general_review_count") or 0) for it in its]
    return total(data), (np.mean(ratings) if ratings else np.nan), (sum(reviews) if its else 0)


def cells_by_listings(points):
    # grid cells, the ones holding most listings first (so a cut by the budget loses the emptiest cells)
    dlat = CELL_KM / 111.0
    dlon = CELL_KM / (111.0 * np.cos(np.radians(CENTER[0])))
    counts = pd.Series([(int(round(la / dlat)), int(round(lo / dlon))) for la, lo in points]).value_counts()
    return [(round(i * dlat, 5), round(j * dlon, 5)) for i, j in counts.index]


def step_places(c, rubrics, max_new_cells=None):
    cells = cells_by_listings(located_points())
    if GRID_OUT.exists() and max_new_cells is not None:
        old = pd.read_csv(GRID_OUT)
        done = set(zip(old["cell_lat"].round(5), old["cell_lon"].round(5)))
        new = [cl for cl in cells if (round(cl[0], 5), round(cl[1], 5)) not in done][:max_new_cells]
        cells = [cl for cl in cells if (round(cl[0], 5), round(cl[1], 5)) in done] + new
        print(f"places: adding the {len(new)} missing cells with the most listings")
    queries = {
        "food": dict(rubric_id=",".join(rubrics["food"]), sort="distance"),
        "local_food": dict(q=LOCAL_FOOD_QUERY, type="branch", sort="distance"),
        "hotels": dict(rubric_id=",".join(rubrics["hotels"]), sort="distance"),
    }
    print(f"places: {len(cells)} cells of {CELL_KM:g} km x {len(queries)} queries, "
          f"{c.left('places')} requests left in the plan")
    rows = []
    try:
        for i, (lat, lon) in enumerate(cells, 1):
            row = {"cell_lat": lat, "cell_lon": lon}
            for name, extra in queries.items():
                data = c.get("places", "/3.0/items", point=f"{lon},{lat}", location=f"{lon},{lat}",
                             radius=RADIUS_M, page_size=10, fields="items.point,items.reviews", **extra)
                n, rating, nrev = summarise(data)
                row[f"tg_{name}_1km"] = n
                if name != "local_food":
                    row[f"tg_{name}_rating"] = rating
                    row[f"tg_{name}_reviews"] = nrev
                if name == "local_food":
                    row["tg_local_food_names"] = "; ".join(it.get("name", "") for it in items(data)[:3])
            rows.append(row)
            if i % 25 == 0:
                print(f"  {i}/{len(cells)} cells")
    except Budget as b:
        print(f"  stopped: {b} -> {len(rows)} complete cells saved; run again with a fresh budget to finish")
    grid = pd.DataFrame(rows)
    grid.to_csv(GRID_OUT, index=False, encoding="utf-8-sig")
    print(f"places done: {len(grid)} cells -> {GRID_OUT.relative_to(PROJECT)}")
    if len(grid):
        print(grid.drop(columns=["cell_lat", "cell_lon", "tg_local_food_names"]).describe().round(1).T)
        print("examples of 'Kazakh cuisine' matches:", grid["tg_local_food_names"].dropna().head(5).tolist())


# ---------------------------------------------------------------- 4. travel times from every cell
def travel_targets():
    sys.path.insert(0, str(PROJECT / "src"))
    from location import landmarks          # cached in data/external/landmarks.json (nominatim the first time)
    lm = landmarks()
    return {name: lm[key] for name, key in TRAVEL_TARGETS.items()}


def step_travel_probe(c):
    # one tiny request (2 cells x 2 targets) to see how 2GIS counts distance-matrix requests
    t = travel_targets()
    pts = [{"lat": 43.25, "lon": 76.90}, {"lat": 43.22, "lon": 76.85},
           {"lat": t["center"][0], "lon": t["center"][1]}, {"lat": t["airport"][0], "lon": t["airport"][1]}]
    data = c.post("matrix", f"{ROUTING}/get_dist_matrix",
                  {"points": pts, "sources": [0, 1], "targets": [2, 3], "transport": "driving",
                   "start_time": NOON}, version="2.0")
    for r in data.get("routes") or []:
        print(f"  cell {r['source_id']} -> target {r['target_id']}: {r.get('duration', 0) / 60:.0f} min, "
              f"{r.get('distance', 0) / 1000:.1f} km, {r.get('status')}")
    print("\nNow open platform.2gis.com -> Statistics -> Distance Matrix API (it can take a few minutes).\n"
          "  went up by 1 -> counted per request: run `python collect/twogis.py travel` (about 52 requests)\n"
          "  went up by 4 -> counted per route pair: run `python collect/twogis.py travel --lean`")


def step_travel(c, lean=False):
    cells = grid_cells(located_points())
    targets = travel_targets()
    plan_ = TRAVEL_PLAN_LEAN if lean else TRAVEL_PLAN
    out = pd.DataFrame(cells, columns=["cell_lat", "cell_lon"])
    if TRAVEL_OUT.exists():                      # keep times from an earlier (e.g. lean) run
        old = pd.read_csv(TRAVEL_OUT)
        out = out.merge(old, on=["cell_lat", "cell_lon"], how="left")
    n_req = -(-len(cells) // MATRIX_CELLS) * len(plan_)
    print(f"travel: {len(cells)} cells, {sum(len(t) for _, _, t, _ in plan_)} routes per cell, about {n_req} "
          f"requests (~{n_req * MATRIX_PAUSE // 60 + 1} min, 2GIS allows 10 per minute), "
          f"{c.left('matrix')} requests left in the plan")
    try:
        for transport, short, names, start_time in plan_:
            for name in names:
                if f"{short}_{name}_min" not in out:
                    out[f"{short}_{name}_min"] = np.nan
            for start in range(0, len(cells), MATRIX_CELLS):
                chunk = cells[start:start + MATRIX_CELLS]
                pts = [{"lat": la, "lon": lo} for la, lo in chunk] + \
                      [{"lat": targets[n][0], "lon": targets[n][1]} for n in names]
                body = {"points": pts, "sources": list(range(len(chunk))),
                        "targets": list(range(len(chunk), len(chunk) + len(names))),
                        "transport": transport, "start_time": start_time}
                if transport == "public_transport":
                    body["public_transport_params"] = {"transport": PT_TYPES, "enable_schedule": True}
                data = c.post("matrix", f"{ROUTING}/get_dist_matrix", body, version="2.0")
                for route in data.get("routes") or []:
                    if route.get("status") != "OK" or route.get("duration") is None:
                        continue
                    i = start + int(route["source_id"])
                    name = names[int(route["target_id"]) - len(chunk)]
                    out.loc[i, f"{short}_{name}_min"] = round(route["duration"] / 60, 1)
            print(f"  {short} ({transport}): done")
    except Budget as b:
        print(f"  stopped: {b}")
    out.to_csv(TRAVEL_OUT, index=False, encoding="utf-8-sig")
    cols = [c_ for c_ in out.columns if c_.endswith("_min")]
    print(f"travel done -> {TRAVEL_OUT.relative_to(PROJECT)}")
    print(out[cols].describe().round(1).T)


# ---------------------------------------------------------------- main
def plan():
    df = listings()
    weak = weak_addresses(df)
    cells = grid_cells(located_points())
    u = load_usage()
    print(f"geocoder: {len(weak)} district-level addresses ({sum(n for *_, n in weak)} listings); "
          f"plan uses up to {LIMIT - RESERVE['geocoder']} (most listings first), {u.get('geocoder', 0)} used so far")
    print(f"places:   {len(cells)} cells x 3 queries = {3 * len(cells)} requests "
          f"(limit {LIMIT - RESERVE['places']}), {u.get('places', 0)} used so far")
    print("categories + regions: about 5 requests")
    per_mode = -(-len(cells) // MATRIX_CELLS)
    pairs = sum(len(t) for _, _, t, _ in TRAVEL_PLAN) * len(cells)
    lean_pairs = sum(len(t) for _, _, t, _ in TRAVEL_PLAN_LEAN) * len(cells)
    print(f"travel:   {per_mode} requests per mode x {len(TRAVEL_PLAN)} = {per_mode * len(TRAVEL_PLAN)} requests if "
          f"2GIS counts per request; {pairs} if it counts route pairs ({lean_pairs} with --lean). "
          f"Check first with `travel-probe` (1 request).")
    print("(cells are counted with the current coordinates; geocoding first adds a few more cells)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["plan", "rubrics", "geocode", "places", "travel", "travel-probe", "all"])
    ap.add_argument("--lean", action="store_true", help="travel: only the 3 most useful times (if pairs count)")
    ap.add_argument("--add-cells", type=int, help="places: query only this many missing cells (most listings "
                                                   "first), using the reserve")
    ap.add_argument("--limit", type=int, help="geocode at most this many addresses (for a quick test)")
    a = ap.parse_args()
    if a.step == "plan":
        return plan()
    c = Client(api_key())
    if a.add_cells:
        RESERVE["places"] = max(0, RESERVE["places"] - 3 * a.add_cells)
    if a.step in ("rubrics", "all", "places"):
        rubrics = step_rubrics(c)
    if a.step in ("geocode", "all"):
        step_geocode(c, a.limit)
    if a.step in ("places", "all"):
        step_places(c, rubrics, a.add_cells)
    if a.step == "travel-probe":
        step_travel_probe(c)
    if a.step == "travel":
        step_travel(c, lean=a.lean)
    if a.step == "all":
        print("\ntravel times are not part of `all`: run `python collect/twogis.py travel-probe` first")
    print("requests used so far:", load_usage())


if __name__ == "__main__":
    main()
