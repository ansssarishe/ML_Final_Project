# RentScope Almaty: web app for tourists, new residents and flat owners
# run: streamlit run app/app.py       (the api must be running too)
import os

import altair as alt
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
MARKETS = {"daily": "Tourist stay (per night)", "monthly": "Long-term rent (per month)"}
UNIT = {"daily": " / night", "monthly": " / month"}
COLORS = {"suspicious": "#7b3294", "good deal": "#1a9850", "fair price": "#4575b4", "overpriced": "#d73027"}
ADVICE = {
    "suspicious": "Far below similar flats: often a typo, a hidden problem or a scam. Be careful.",
    "good deal": "Cheaper than similar flats. Check the photos and the host before booking.",
    "fair price": "About the same as similar flats nearby.",
    "overpriced": "More expensive than similar flats. Try to negotiate or look at the similar listings below.",
}
RATING_INPUTS = {
    "tr_sights": "sights within 1 km, distance to the main sights, walk to the centre",
    "tr_food": "cafes and restaurants within 1 km, their 2GIS rating, Kazakh cuisine",
    "tr_transport": "metro, public transport to the centre and the railway station, car to the airport",
    "tr_buzz": "hotels and bars within 1 km",
    "tr_nature": "air quality (PM2.5), nearest park, drive to Medeu",
}

st.set_page_config(page_title="RentScope Almaty", page_icon="🏙️", layout="wide")


def call(method, path, **kwargs):
    # request to the api, shows the error text if something is wrong
    try:
        r = requests.request(method, API + path, timeout=60, **kwargs)
    except requests.exceptions.RequestException:
        st.error(f"Cannot connect to the API at {API}. Is it running?")
        st.stop()
    if r.status_code != 200:
        st.error(str(r.json()["detail"]) if r.status_code in [404, 422] else "The API returned an error.")
        return None
    return r.json()


@st.cache_data(ttl=600)
def model_info():
    return call("GET", "/model-info")


@st.cache_data(ttl=600)
def map_points(market):
    return pd.DataFrame(call("GET", "/listings", params={"market": market}))


def money(x, unit=""):
    return "—" if x is None or pd.isna(x) else f"{x:,.0f} ₸{unit}".replace(",", " ")


def number(x):
    return f"{x:,.0f}".replace(",", " ")


# ---------- result of one listing ----------
def price_bar(res):
    # from "suspicious" to "overpriced", with the asking price and the fair price on it
    limits, fair, price = res["limits"], res["fair_price"], res["price"]
    low = min(price or fair, limits["suspicious"]) * 0.85
    high = max(price or fair, limits["overpriced"]) * 1.12
    parts = pd.DataFrame({"verdict": list(COLORS),
                          "start": [low, limits["suspicious"], limits["good"], limits["overpriced"]],
                          "end": [limits["suspicious"], limits["good"], limits["overpriced"], high]})
    parts["middle"] = (parts["start"] + parts["end"]) / 2

    scale = alt.Scale(domain=[low, high], nice=False)
    bar = alt.Chart(parts).mark_rect(stroke="white", strokeWidth=2).encode(
        x=alt.X("start:Q", scale=scale, axis=None), x2="end:Q", y=alt.value(24), y2=alt.value(52),
        color=alt.Color("verdict:N", legend=None,
                        scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values()))))
    names = alt.Chart(parts).mark_text(fontWeight="bold", color="white").encode(
        x=alt.X("middle:Q", scale=scale, axis=None), y=alt.value(38), text="verdict:N")
    chart = bar + names

    # the fair price label is above the bar and the asking price is below, so they do not overlap
    marks = [(fair, "fair", "#808080", 8, 15, 28)]
    if price:
        marks.append((price, "asking", "#d98c00", 68, 48, 61))
    for value, name, color, y_text, y1, y2 in marks:
        point = pd.DataFrame({"x": [value], "text": [f"{name} {money(value)}"]})
        x = alt.X("x:Q", scale=scale, axis=None)
        chart += alt.Chart(point).mark_rule(strokeWidth=3, color=color).encode(
            x=x, y=alt.value(y1), y2=alt.value(y2))
        chart += alt.Chart(point).mark_text(fontSize=13, fontWeight="bold", color=color).encode(
            x=x, y=alt.value(y_text), text="text:N")
    st.altair_chart(chart.properties(height=78))


def show_reasons(reasons):
    st.markdown("#### Why this fair price")
    df = pd.DataFrame(reasons)
    st.altair_chart(alt.Chart(df).mark_bar().encode(
        x=alt.X("effect_pct:Q", title="effect on the fair price, %"),
        y=alt.Y("reason:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        color=alt.condition("datum.effect_pct > 0", alt.value("#d73027"), alt.value("#1a9850")),
        tooltip=["reason", "detail", "effect_pct"]).properties(height=240))
    for r in reasons:
        st.markdown(f"- **{r['reason']}** ({r['effect_pct']:+.0f}%): {r['detail']}")
    st.caption("Compared with an average flat: red makes the price higher, green makes it lower.")


def show_rating(area):
    parts = model_info()["rating_parts"]
    rating = area["tourist_rating"]
    st.markdown(f"#### ⭐ Tourist rating: {'—' if rating is None else f'{rating} / 10'}")
    df = pd.DataFrame([{"part": parts[p]["label"], "score": area[p]} for p in parts if area[p] is not None])
    if len(df):
        st.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("score:Q", scale=alt.Scale(domain=[0, 10]), title=None),
            y=alt.Y("part:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            color=alt.Color("score:Q", legend=None,
                            scale=alt.Scale(domain=[0, 5, 10], range=["#d73027", "#fee08b", "#1a9850"])),
            tooltip=["part", "score"]).properties(height=170))
        st.caption("10 = best place in Almaty, 5 = typical.")


def show_area(area):
    st.markdown("#### The area for a visitor")
    facts = [("District", "district", "{}"),
             ("To the centre", "dist_center_km", "{:.1f} km"),
             ("Nearest metro", "dist_metro_km", "{:.1f} km"),
             ("To the centre by public transport", "pt_center_min", "{:.0f} min"),
             ("Walk to the centre", "walk_center_min", "{:.0f} min"),
             ("Main sights", "dist_top_sight_km", "{:.1f} km"),
             ("Sights within 1 km", "n_sights_1km", "{:.0f}"),
             ("Cafes and restaurants within 1 km", "tg_food_1km", "{:.0f}"),
             ("Their rating in 2GIS", "tg_food_rating", "{:.1f} ★"),
             ("Kazakh cuisine within 1 km", "tg_local_food_1km", "{:.0f}"),
             ("Hotels within 1 km", "tg_hotels_1km", "{:.0f}"),
             ("Bars within 1 km", "n_nightlife_1km", "{:.0f}"),
             ("Railway station by public transport", "pt_station_min", "{:.0f} min"),
             ("Airport by car", "car_airport_min", "{:.0f} min"),
             ("Medeu by car", "car_medeu_min", "{:.0f} min"),
             ("Air (PM2.5, yearly)", "pm25_year", "{:.0f} µg/m³")]
    rows = [(name, text.format(area[key])) for name, key, text in facts if area[key] is not None]
    st.table(pd.DataFrame(rows, columns=["", " "]).set_index(""))


def show_result(res):
    unit = UNIT[res["market"]]
    if "listing" in res:
        st.markdown(f"### [{res['listing']['title']}]({res['listing']['url']})")
        st.caption(res["listing"]["address"] or "")

    if res["verdict"]:
        color = COLORS[res["verdict"]]
        st.markdown(f"<div style='border-left:6px solid {color}; background:{color}1a; padding:12px 18px'>"
                    f"<b style='font-size:28px; color:{color}'>{res['verdict'].capitalize()}</b><br>"
                    f"The asking price is <b>{res['vs_fair_pct']:+.0f}%</b> vs the fair price. "
                    f"{ADVICE[res['verdict']]}</div>", unsafe_allow_html=True)
    price_bar(res)
    sure = res["how_sure"]
    icon = {"high": "🟢 reliable", "medium": "🟡 less certain", "low": "🟠 rough estimate"}[sure["level"]]
    st.caption(f"How sure is the model: **{icon}**. For flats like this it is usually wrong by about "
               f"**{sure['typical_error_pct']:.0f}%**. " + " ".join(sure["notes"]))

    c1, c2, c3, c4 = st.columns(4)
    if res["price"]:
        c1.metric(f"Asking price, ₸{unit}", number(res["price"]))
    c2.metric(f"Fair price, ₸{unit}", number(res["fair_price"]))
    c3.metric("Good deal below, ₸", number(res["limits"]["good"]))
    c4.metric("Overpriced above, ₸", number(res["limits"]["overpriced"]))
    if "other_market" in res:
        other = res["other_market"]
        st.caption(f"The same flat as {MARKETS[other['market']].lower()}: about {money(other['fair_price'])}. "
                   f"One month of rent costs the same as {other['nights_in_month_price']:.0f} nights.")

    left, right = st.columns([3, 2])
    with left:
        show_reasons(res["reasons"])
        show_rating(res["area"])
    with right:
        show_area(res["area"])

    if res["similar"]:
        st.markdown("#### Similar listings nearby")
        st.dataframe(pd.DataFrame(res["similar"]).round(2), hide_index=True, column_config={
            "url": st.column_config.LinkColumn("Krisha", display_text="open"),
            "price": st.column_config.NumberColumn("price, ₸", format="%d"),
            "fair_price": st.column_config.NumberColumn("fair, ₸", format="%d"),
            "distance_km": "distance, km"})


# ---------- tab 1: map ----------
def rgb(color):
    return [int(color[i:i + 2], 16) for i in (1, 3, 5)] + [200]


def mix(color1, color2, t):
    # color between color1 (t = 0) and color2 (t = 1)
    return [int(a + (b - a) * t) for a, b in zip(rgb(color1), rgb(color2))]


def rating_color(x):
    if pd.isna(x):
        return [150, 150, 150, 120]
    if x < 5:
        return mix("#d73027", "#fee08b", x / 5)
    return mix("#fee08b", "#1a9850", (x - 5) / 5)


def open_listing(source, url):
    # opens the last clicked listing, from the map or from the table
    if st.session_state.get(source) != url:
        st.session_state[source] = url
        st.session_state["opened"] = url


def map_tab():
    c1, c2, c3 = st.columns([2, 2, 3])
    market = c1.radio("Market", list(MARKETS), format_func=MARKETS.get)
    color_by = c2.radio("Colour dots by", ["Verdict", "Tourist rating", "Price per m²"])
    verdicts = c3.multiselect("Show verdicts", list(COLORS), default=list(COLORS))

    points = map_points(market)
    low, high = [int(x) for x in model_info()[market]["price_range"]]
    c1, c2, c3 = st.columns([3, 2, 2])
    price = c1.slider(f"Price, ₸{UNIT[market]}", low, high, (low, high), step=1000 if market == "daily" else 10000,
                      key=f"price_{market}", help="At the ends of the slider all cheaper / more expensive listings "
                                                  "are shown too.")
    rooms = c2.multiselect("Rooms", ["1", "2", "3", "4+"], default=["1", "2", "3", "4+"])
    min_rating = c3.slider("Minimum tourist rating", 0.0, 10.0, 0.0, 0.5)

    # filters
    df = points[points["verdict"].isin(verdicts)]
    if price[0] > low:
        df = df[df["price"] >= price[0]]
    if price[1] < high:
        df = df[df["price"] <= price[1]]
    df = df[df["rooms"].map(lambda r: "4+" if r >= 4 else str(int(r))).isin(rooms)]
    df = df[df["tourist_rating"].fillna(0) >= min_rating].copy()
    st.caption(f"{number(len(df))} of {number(len(points))} listings, click a dot to open the listing below")

    if color_by == "Verdict":
        df["color"] = df["verdict"].map(COLORS).map(rgb)
        legend = COLORS
    elif color_by == "Tourist rating":
        df["color"] = df["tourist_rating"].map(rating_color)
        legend = {"low": "#d73027", "average": "#d0a020", "high tourist rating": "#1a9850"}
    else:
        rank = (points["price"] / points["area_m2"]).rank(pct=True)
        df["color"] = [mix("#c6dbef", "#08306b", rank[i]) for i in df.index]
        legend = {"cheap per m²": "#c6dbef", "expensive per m²": "#08306b"}
    df["price_text"] = df["price"].map(money)
    df["fair_text"] = df["fair_price"].map(money)
    df["rating_text"] = df["tourist_rating"].map(lambda x: "—" if pd.isna(x) else str(x))

    columns = ["url", "title", "district", "lat", "lon", "color", "verdict", "price_text", "fair_text",
               "rating_text"]
    layer = pdk.Layer("ScatterplotLayer", data=df[columns].fillna(""), id="listings", get_position="[lon, lat]",
                      get_fill_color="color", get_radius=40, radius_min_pixels=3, radius_max_pixels=14,
                      pickable=True, auto_highlight=True)
    deck = pdk.Deck(
        layers=[layer], map_provider="carto", map_style="light",
        initial_view_state=pdk.ViewState(latitude=43.245, longitude=76.92, zoom=11.2),
        views=[pdk.View(type="MapView", controller={"scrollZoom": False})],     # the wheel scrolls the page
        tooltip={"html": "<b>{title}</b><br/>{district}<br/>{price_text}, fair {fair_text}"
                         "<br/>{verdict}, tourist rating {rating_text}"})
    event = st.pydeck_chart(deck, on_select="rerun", selection_mode="single-object", key=f"map_{market}")
    clicked = event.selection.get("objects", {}).get("listings")
    if clicked:
        open_listing("map_click", clicked[0]["url"])
    st.caption(" · ".join(f"<span style='color:{c}'>●</span> {name}" for name, c in legend.items()),
               unsafe_allow_html=True)

    st.markdown("#### 🏆 Best places to stay" if market == "daily" else "#### 🏆 Best value listings")
    st.caption("Good deal or fair price with tourist rating 7+. High rating and low price come first. "
               "Click a row to open it.")
    best = df[df["verdict"].isin(["good deal", "fair price"]) & (df["tourist_rating"] >= 7)].copy()
    best["points"] = best["tourist_rating"] - best["vs_fair_pct"] / 10
    best = best.sort_values("points", ascending=False).head(25).reset_index(drop=True)
    event = st.dataframe(
        best[["title", "district", "price", "fair_price", "vs_fair_pct", "tourist_rating", "verdict", "url"]],
        hide_index=True, on_select="rerun", selection_mode="single-row", key=f"best_{market}", column_config={
            "url": st.column_config.LinkColumn("Krisha", display_text="open"),
            "price": st.column_config.NumberColumn("price, ₸", format="%d"),
            "fair_price": st.column_config.NumberColumn("fair, ₸", format="%d"),
            "vs_fair_pct": st.column_config.NumberColumn("vs fair, %", format="%.0f"),
            "tourist_rating": st.column_config.NumberColumn("tourist rating", format="%.1f")})
    if event.selection.rows:
        open_listing("table_click", best.loc[event.selection.rows[0], "url"])

    url = st.session_state.get("opened")
    if url in set(points["url"]):
        st.divider()
        res = call("POST", "/evaluate-link", json={"url": url})
        if res:
            show_result(res)


# ---------- tab 2: check a listing ----------
def flat_form(key, market):
    c1, c2 = st.columns([2, 1])
    flat = {"address": c1.text_input("Address in Almaty", "Абая 150", key=f"{key}_address")}
    district = c2.selectbox("District", ["guess from address"] + model_info()[market]["districts"],
                            key=f"{key}_district")
    if district != "guess from address":
        flat["district"] = district
    c1, c2, c3, c4 = st.columns(4)
    flat["rooms"] = c1.number_input("Rooms", 1, 10, 1, key=f"{key}_rooms")
    flat["area_m2"] = c2.number_input("Area, m²", 8, 500, 40, key=f"{key}_area")
    flat["floor"] = c3.number_input("Floor", 1, 50, 5, key=f"{key}_floor")
    flat["total_floors"] = c4.number_input("Floors in the building", 1, 50, 9, key=f"{key}_total")
    flat["kw_furnished"] = c1.checkbox("Furnished", True, key=f"{key}_furnished")
    flat["kw_new_renovation"] = c2.checkbox("New renovation", key=f"{key}_renovation")
    flat["kw_residential_complex"] = c3.checkbox("Residential complex (ЖК)", key=f"{key}_complex")
    flat["kw_mountain_view"] = c4.checkbox("Mountain view", key=f"{key}_view")
    flat["description"] = st.text_area("Description from the listing (optional)", key=f"{key}_description")
    return flat


def check_pasted(market):
    st.caption("Open the listing on Krisha.kz, select all (Cmd+A / Ctrl+A), copy it and paste here.")
    with st.form("paste"):
        text = st.text_area("Listing text", height=180, placeholder=(
            "2-комнатная квартира · 55 м² · 7/12 этаж\n25 000 〒 за сутки\n"
            "Бостандыкский р-н, Абая 150 — Ауэзова\nУютная квартира в ЖК …"))
        clicked = st.form_submit_button("Check the price", type="primary")
    if not clicked or not text.strip():
        return None
    flat = call("POST", "/parse-listing", json={"text": text})
    if flat is None:
        return None

    names = {"rooms": "rooms", "area_m2": "area, m²", "floor": "floor", "price": "price, ₸",
             "district": "district", "address": "address"}
    found = [f"{name} **{number(flat[key]) if key == 'price' else flat[key]}**"
             for key, name in names.items() if key in flat]
    st.markdown("Found in the text: " + ", ".join(found))
    missing = [names[key] for key in ["rooms", "area_m2", "address"] if key not in flat]
    if missing:
        st.warning("Could not find: " + ", ".join(missing) + ". Use “Enter details” instead.")
        return None
    if flat.get("market", market) != market:
        st.info(f"The text says it is {MARKETS[flat['market']].lower()}, so this model is used.")
    return call("POST", "/evaluate", json={"market": market, **flat})


def check_tab():
    market = st.radio("What are you renting?", list(MARKETS), format_func=MARKETS.get, horizontal=True)
    mode = st.radio("Listing", ["Paste the listing", "Enter details", "Krisha link"], horizontal=True)
    res = None
    if mode == "Paste the listing":
        res = check_pasted(market)
    elif mode == "Enter details":
        with st.form("details"):
            flat = flat_form("check", market)
            if market == "daily":
                flat["price"] = st.number_input("Asking price, ₸ per night", 1000, 10_000_000, 20000, 1000)
            else:
                flat["price"] = st.number_input("Asking price, ₸ per month", 1000, 10_000_000, 300000, 10000)
            if st.form_submit_button("Check the price", type="primary"):
                res = call("POST", "/evaluate", json={**flat, "market": market})
    else:
        url = st.text_input("Krisha.kz link", "https://krisha.kz/a/show/1013206947")
        st.caption("Works for listings from our dataset (collected on 28 Nov 2026).")
        if st.button("Check", type="primary"):
            res = call("POST", "/evaluate-link", json={"url": url})
    if res:
        show_result(res)


# ---------- tab 3: owner ----------
def owner_tab():
    st.write("Is it better to rent your flat to tourists by the night or to residents by the month?")
    with st.form("owner"):
        flat = flat_form("owner", "monthly")
        occupancy = st.slider("Share of nights booked (your guess)", 0.2, 1.0, 0.6, 0.05)
        clicked = st.form_submit_button("Compare", type="primary")
    if not clicked:
        return
    res = call("POST", "/owner", json={**flat, "occupancy": occupancy})
    if res is None:
        return

    st.success(f"If {occupancy:.0%} of nights are booked, **{res['better']}** rent earns "
               f"{money(res['difference'])} more per month.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fair price, ₸ / night", number(res["fair_nightly"]))
    c2.metric("Income from daily rent, ₸ / month", number(res["daily_income"]))
    c3.metric("Fair rent, ₸ / month", number(res["fair_monthly"]))

    line = pd.DataFrame({"occupancy, %": range(20, 101, 5)})
    line["daily rent"] = line["occupancy, %"] / 100 * res["fair_nightly"] * 30
    line["monthly rent"] = res["fair_monthly"]
    st.line_chart(line, x="occupancy, %", y=["daily rent", "monthly rent"], y_label="₸ per month",
                  color=["#e8743b", "#4575b4"])
    st.caption(f"Both are equal when {res['break_even']:.0%} of nights are booked. Cleaning, utilities and "
               "empty weeks are not included.")

    st.markdown("#### What price to ask")
    st.table(pd.DataFrame(
        [[money(res[k]["good"], unit), money(res[k]["overpriced"], unit)]
         for k, unit in [("limits_nightly", " / night"), ("limits_monthly", " / month")]],
        index=["Tourists", "Residents"], columns=["looks like a good deal below", "looks overpriced above"]))


# ---------- tab 4: about ----------
def about_tab():
    info = model_info()
    st.markdown("""
1. **Data**: 8 000+ listings from Krisha.kz saved on 28 Nov 2026, with data about the area from OpenStreetMap,
   2GIS and OpenAQ (air quality).
2. **Model**: XGBoost predicts the fair price from the size, floor, location, area and the description text.
   There is one model for daily rent and one for monthly rent.
3. **Verdict**: the asking price is compared with the fair price. The limits come from the errors of the model:
   the lowest 2.5% are *suspicious*, the next 17.5% are *good deals*, the highest 20% are *overpriced*.
4. **Tourist rating**: five parts from 0 to 10, each shows how good the place is compared with other places in Almaty.
5. **Limits of the project**: these are asking prices, not paid prices, and the model does not see the photos.
   So a *good deal* can also be a worse flat, always check the listing.
""")
    st.table(pd.DataFrame([{"rating part": part["label"], "weight": f"{part['weight']:.0%}",
                            "based on": RATING_INPUTS[key]} for key, part in info["rating_parts"].items()]))
    st.table(pd.DataFrame([{
        "market": MARKETS[m], "model": info[m]["source"], "listings": info[m]["n_train"],
        "buildings": info[m]["n_buildings"], "test MAPE": f"{info[m]['test_scores']['MAPE %']:.1f}%",
        "error up to 10%": f"{info[m]['test_scores']['within 10 %']:.0f}% of listings",
        "good deal below": f"{info[m]['limits_pct']['good']:+.0f}%",
        "overpriced above": f"{info[m]['limits_pct']['overpriced']:+.0f}%"} for m in MARKETS]))


# ---------- page ----------
st.title("🏙️ RentScope Almaty")
st.caption("Is this flat in Almaty fairly priced, and is it a good place to stay?")
tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Map", "🔎 Check a listing", "🏠 For owners", "ℹ️ How it works"])
with tab1:
    map_tab()
with tab2:
    check_tab()
with tab3:
    owner_tab()
with tab4:
    about_tab()
