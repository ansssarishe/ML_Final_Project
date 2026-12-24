# downloads the open data one time into data/external/ (files that already exist are skipped)
# usage: python collect/open_data.py
#
# - OpenStreetMap: metro, malls, parks, cafes, sights, local food, bars, hotels
# - OpenStreetMap Nominatim: city centre and places that tourists visit
# - OpenTopoData: elevation of every listing
import json
import time
from pathlib import Path

import pandas as pd
import requests

EXTERNAL = Path(__file__).resolve().parent.parent / "data" / "external"
PROCESSED = EXTERNAL.parent / "processed"
HEADERS = {"User-Agent": "rentscope-almaty-student-project"}

LAYERS = {
    "metro": ['["station"="subway"]'],
    "malls": ['["shop"="mall"]'],
    "parks": ['["leisure"="park"]'],
    "food": ['["amenity"~"^(cafe|restaurant|fast_food)$"]'],
    "sights": ['["tourism"~"^(attraction|museum|viewpoint|gallery|zoo|theme_park)$"]',
               '["historic"~"^(monument|memorial|castle|monastery)$"]'],
    "local_food": ['["amenity"~"^(cafe|restaurant|fast_food)$"]'
                   '["cuisine"~"kazakh|uzbek|uyghur|central_asian|kyrgyz|dungan",i]'],
    "nightlife": ['["amenity"~"^(bar|pub|nightclub)$"]'],
    "hotels": ['["tourism"~"^(hotel|hostel|guest_house|apartment)$"]'],
}
# if Nominatim gives a wrong place, the coordinates can be corrected by hand in landmarks.json
LANDMARKS = {
    "zenkov_cathedral": "Вознесенский кафедральный собор, Алматы",
    "green_bazaar": "Зелёный базар, Алматы",
    "arbat": "улица Жибек Жолы, Алматы",
    "kok_tobe": "Кок-Тобе, Алматы",
    "medeu": "Медеу, Алматы",
    "airport": "Международный аэропорт Алматы",
    "railway_station": "вокзал Алматы-2",
    "esentai": "Esentai Mall, Алматы",
}


def save(name, data):
    (EXTERNAL / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", name)


def download_layer(name):
    objects = "".join(f"nwr{condition}(area.a);" for condition in LAYERS[name])
    query = f'[out:json][timeout:120];area["name:en"="Almaty"]["admin_level"]->.a;({objects});out center;'
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": query}, headers=HEADERS, timeout=180)
    r.raise_for_status()            # the server is sometimes busy, then just run the script again
    places = []
    for obj in r.json()["elements"]:
        point = obj if "lat" in obj else obj["center"]
        places.append({"lat": point["lat"], "lon": point["lon"], "name": obj.get("tags", {}).get("name")})
    save(f"osm_{name}.json", places)
    time.sleep(2)


def find_place(query):
    r = requests.get("https://nominatim.openstreetmap.org/search", headers=HEADERS, timeout=30,
                     params={"q": query, "format": "json", "limit": 1})
    time.sleep(1.1)                 # 1 request per second is allowed
    return {"lat": float(r.json()[0]["lat"]), "lon": float(r.json()[0]["lon"])}


def download_elevation():
    path = EXTERNAL / "elevation.json"
    elevation = json.loads(path.read_text()) if path.exists() else {}
    points = set()
    for file in PROCESSED.glob("*/*_geo.csv"):
        df = pd.read_csv(file)
        df = df[df["geo_precision"].isin(["house", "street"])]
        points |= {f"{lat:.5f},{lon:.5f}" for lat, lon in zip(df["lat"], df["lon"])}
    # listings with a better address from 2GIS
    for hit in json.loads((EXTERNAL / "twogis_geocode.json").read_text()).values():
        if hit["lat"]:
            points.add(f"{hit['lat']:.5f},{hit['lon']:.5f}")
    todo = sorted(points - elevation.keys())
    print(len(todo), "new points for elevation")
    for i in range(0, len(todo), 100):          # 100 points in one request
        part = todo[i:i + 100]
        r = requests.get("https://api.opentopodata.org/v1/srtm30m", params={"locations": "|".join(part)},
                         headers=HEADERS, timeout=60)
        r.raise_for_status()
        for point, result in zip(part, r.json()["results"]):
            elevation[point] = result["elevation"]
        path.write_text(json.dumps(elevation))
        time.sleep(1.2)


if __name__ == "__main__":
    for name in LAYERS:
        if not (EXTERNAL / f"osm_{name}.json").exists():
            download_layer(name)
    if not (EXTERNAL / "center.json").exists():
        save("center.json", find_place("Площадь Республики, Алматы"))
    if not (EXTERNAL / "landmarks.json").exists():
        save("landmarks.json", {name: find_place(query) for name, query in LANDMARKS.items()})
    download_elevation()
