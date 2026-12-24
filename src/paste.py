# reads a Krisha listing that was copied from the browser and finds the rooms, area, price and so on
# only regular expressions, nothing is downloaded from Krisha here
import re

# the same words as in collect/parse_pages.py
FLAGS = {
    "furnished": r"меблир|с мебелью",
    "unfurnished": r"без мебели",
    "new_renovation": r"евроремонт|свеж\w* ремонт|нов\w* ремонт|дизайнерск",
    "new_building": r"новостро|нов\w* дом|сдан\w* в 20[12]\d",
    "residential_complex": r"\bжк\b|жил\w* комплекс",
    "brick": r"кирпич",
    "panel": r"панел",
    "monolith": r"монолит",
    "deposit": r"депозит|залог",
    "no_commission": r"без комисси|от хозя|собственник",
    "near_metro": r"метро",
    "mountain_view": r"вид на горы",
}
DISTRICTS = ["Алатауский", "Алмалинский", "Ауэзовский", "Бостандыкский", "Жетысуский", "Медеуский",
             "Наурызбайский", "Турксибский"]


def find(patterns, text):
    # the first pattern that is found in the text
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            return m
    return None


def find_address(text):
    # "Бостандыкский р-н, Абая 150 — Ауэзова"
    m = re.search(r"р-н[ ,]+([^\n]+)", text)
    if m:
        address = re.split(r"\s+—\s+|показать на карте", m.group(1))[0].strip(" ,")
        if address:
            return address
    # title of the page: "7/12 этаж посуточно, Абая 150 — Ауэзова"
    m = re.search(r"этаж(?:\s+(?:посуточно|помесячно))?,\s*([^\n—]*?\d+[^\n—,]*)", text)
    if m:
        return m.group(1).strip()
    # a separate line like "Розыбакиева 343 — Ескараева"
    for line in text.splitlines():
        if re.search(r"м²|м2|〒|₸|этаж|комнат", line, re.I):
            continue
        m = re.match(r"((?:мкр\.?\s*)?[А-ЯЁA-Z][^\n·,]{1,40}?\s\d+[А-Яа-яA-Za-z]?(?:/\d+)?)(?:\s+—.*)?$", line.strip())
        if m:
            return m.group(1).strip()
    m = re.search(r"(?:адрес|улица|ул\.)\s*:?\s*([^\n,]{3,60}\d+[а-яa-z/]*)", text, re.I)
    return m.group(1).strip() if m else None


def parse_listing(text):
    text = re.sub(r"[ \t\u00a0\u202f]+", " ", text)
    low = text.lower()
    flat = {}

    if re.search(r"за сутки|посуточн|за ночь|в сутки", low):
        flat["market"] = "daily"
    elif re.search(r"в месяц|помесячн|за месяц|долгосроч", low):
        flat["market"] = "monthly"

    if "студи" in low:
        flat["rooms"], flat["is_studio"] = 1, True
    m = find([r"(\d+)\s*-?\s*комнатн", r"количество комнат\D{0,5}(\d+)"], low)
    if m:
        flat["rooms"] = int(m.group(1))

    m = find([r"(\d+(?:[.,]\d+)?)\s*(?:м²|м2|кв\.?\s*м)", r"площадь[^\d\n]{0,20}(\d+(?:[.,]\d+)?)"], low)
    if m:
        flat["area_m2"] = float(m.group(1).replace(",", "."))

    m = find([r"(\d+)\s*/\s*(\d+)\s*этаж", r"этаж\D{0,5}(\d+)\s*из\s*(\d+)"], low)
    if m:
        flat["floor"], flat["total_floors"] = int(m.group(1)), int(m.group(2))
    elif re.search(r"(\d+)\s*этаж", low):
        flat["floor"] = int(re.search(r"(\d+)\s*этаж", low).group(1))

    m = re.search(r"(\d[\d ]{2,12})\s*(?:〒|₸|тг|тенге)", text)
    if m:
        flat["price"] = int(m.group(1).replace(" ", ""))

    for district in DISTRICTS:
        if re.search(district[:5] + r"\w*\s+р-н", text):
            flat["district"] = district
    address = find_address(text)
    if address:
        flat["address"] = address

    # description: the text after "Описание", or just the longest line
    m = re.search(r"описание\s*\n(.+?)(?:\n\s*\n|показать полностью|$)", text, re.I | re.S)
    description = m.group(1).strip() if m else max(text.splitlines(), key=len).strip()
    if len(description) >= 30:
        flat["description"] = description[:5000]

    for name, pattern in FLAGS.items():
        flat[f"kw_{name}"] = bool(re.search(pattern, low))
    return flat
