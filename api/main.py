# RentScope api: fair price and verdict for a flat in Almaty
# run: uvicorn api.main:app --port 8000      docs: http://localhost:8000/docs
import os
from typing import Literal, Optional

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.paste import parse_listing
from src.predict import Engine

app = FastAPI(title="RentScope Almaty API")
engine = Engine()          # loads the daily and monthly models

Market = Literal["daily", "monthly"]


class Flat(BaseModel):
    # either lat and lon, or an address
    address: Optional[str] = Field(None, examples=["Абая 150"])
    lat: Optional[float] = None
    lon: Optional[float] = None
    rooms: int = Field(ge=1, le=10)
    area_m2: float = Field(ge=8, le=500)
    floor: Optional[float] = Field(None, ge=1)
    total_floors: Optional[float] = Field(None, ge=1)
    district: Optional[str] = None
    description: Optional[str] = Field(None, max_length=10000)
    is_studio: bool = False
    kw_furnished: bool = False
    kw_unfurnished: bool = False
    kw_new_renovation: bool = False
    kw_new_building: bool = False
    kw_residential_complex: bool = False
    kw_brick: bool = False
    kw_panel: bool = False
    kw_monolith: bool = False
    kw_deposit: bool = False
    kw_no_commission: bool = False
    kw_near_metro: bool = False
    kw_mountain_view: bool = False


class EvaluateRequest(Flat):
    market: Market = "daily"
    price: Optional[float] = Field(None, gt=0)


class OwnerRequest(Flat):
    occupancy: float = Field(0.6, gt=0, le=1)


class LinkRequest(BaseModel):
    url: str = Field(examples=["https://krisha.kz/a/show/1013206947"])


class PasteRequest(BaseModel):
    text: str = Field(min_length=20, max_length=20000)


def to_json(x):
    # json has no NaN and does not know numpy numbers
    if isinstance(x, dict):
        return {k: to_json(v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_json(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and np.isnan(x):
        return None
    return x


# ---------- address -> coordinates ----------
def in_almaty(lat, lon):
    return 43.10 <= lat <= 43.45 and 76.70 <= lon <= 77.15


def search_2gis(address):
    r = requests.get("https://catalog.api.2gis.com/3.0/items/geocode", timeout=15, params={
        "q": address, "fields": "items.point", "point": "76.945,43.238", "radius": 40000, "page_size": 1,
        "key": os.environ["TWOGIS_API_KEY"]})
    point = r.json()["result"]["items"][0]["point"]
    return point["lat"], point["lon"]


def search_osm(address):
    r = requests.get("https://nominatim.openstreetmap.org/search", timeout=20,
                     headers={"User-Agent": "rentscope-almaty-student-project"},
                     params={"q": f"{address}, Алматы", "format": "json", "limit": 1, "countrycodes": "kz"})
    return float(r.json()[0]["lat"]), float(r.json()[0]["lon"])


addresses = {}         # already found addresses, to not ask twice


def find_address(address):
    if address in addresses:
        return addresses[address]
    # 2GIS knows Almaty better, OpenStreetMap is used when there is no key or 2GIS found nothing
    for search in [search_2gis, search_osm]:
        try:
            lat, lon = search(address)
        except (requests.exceptions.RequestException, KeyError, IndexError, ValueError):
            continue
        if in_almaty(lat, lon):
            addresses[address] = (lat, lon)
            return lat, lon
    raise HTTPException(404, f"Could not find '{address}' in Almaty. Try street and house, for example 'Абая 150'.")


def prepare(flat):
    data = flat.model_dump()
    if data["lat"] is None or data["lon"] is None:
        if not data["address"]:
            raise HTTPException(422, "Give an address or lat and lon")
        data["lat"], data["lon"] = find_address(data["address"])
    return data


# ---------- endpoints ----------
@app.get("/")
def root():
    return {"status": "ok", "models": {name: m.source for name, m in engine.markets.items()}}


@app.get("/model-info")
def model_info():
    return to_json(engine.info())


@app.post("/reload")
def reload():
    # load the new champion from MLflow after retraining, without restarting the api
    global engine
    engine = Engine()
    return root()


@app.post("/evaluate")
def evaluate(req: EvaluateRequest):
    return to_json(engine.evaluate(req.market, prepare(req)))


@app.post("/evaluate-link")
def evaluate_link(req: LinkRequest):
    market, row = engine.find_listing(req.url)
    if row is None:
        raise HTTPException(404, "This listing is not in our dataset. Enter its details instead.")
    return to_json(engine.evaluate_listing(market, row))


@app.post("/parse-listing")
def parse(req: PasteRequest):
    # reads rooms, area, price and so on from the text of a Krisha page
    return parse_listing(req.text)


@app.post("/owner")
def owner(req: OwnerRequest):
    return to_json(engine.owner(prepare(req), req.occupancy))


@app.get("/listings")
def listings(market: Market = "daily"):
    return to_json(engine.map_points(market))
