"""Deterministic parsing of source fields (spec tables, nutrition JSON, names)."""
import html
import json
import re

MASK = "[MASKED]"


def is_blank(v):
    return v is None or (isinstance(v, float) and v != v) or str(v).strip() in ("", "nan", "None")


def clean(v):
    return "" if is_blank(v) else str(v).strip()


def is_masked(v):
    return MASK in clean(v)


# ----------------------------------------------------------------------------------------------
# Specifications table
# ----------------------------------------------------------------------------------------------
def parse_spec_table(spec):
    """Return list of (key, value) pairs. Masked values are kept as MASK."""
    spec = clean(spec)
    if not spec:
        return []
    rows = re.findall(r"<tr>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*</tr>", spec, flags=re.S)
    return [(html.unescape(k).strip(), html.unescape(v).strip()) for k, v in rows]


def snake(s):
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s.strip().lower()).strip("_")
    return s


_UNIT_IN_VALUE = re.compile(r"^\s*([0-9]+(?:[.,][0-9]+)?)\s*([a-zA-Z]+)?\s*$")


def split_value_unit(v):
    m = _UNIT_IN_VALUE.match(v)
    if not m:
        return v, ""
    return m.group(1).replace(",", "."), (m.group(2) or "")


def parse_pack_size_value(v):
    """'110 millilitre (ml)' -> ('110', 'millilitre (ml)'); "60's" -> ('60', 'pack'); '500g' -> ('500','g')."""
    v = clean(v)
    if not v or is_masked(v):
        return None
    m = re.match(r"^\s*([0-9]+(?:[.,][0-9]+)?)\s*(.*)$", v)
    if not m:
        return None
    num, unit = m.group(1).replace(",", "."), m.group(2).strip()
    if unit in ("'s", "s", "’s"):
        unit = "pack"
    return num, unit


SPEC_SKIP = {"brand", "product name", "nutrients", "serving size", "exclusive brands", "unit of size",
             "unit of measure"}


def spec_to_structured(pairs):
    """Map spec table pairs into partial structured outputs. Masked values become hints."""
    out = {
        "pack_size": None, "packaging_type": "", "application_area": [], "packaging_material": [],
        "other": [], "weight": None, "dims": {}, "flavour": [], "shade": [], "fragrance": [],
        "masked_keys": [], "serving_size": None,
    }
    for k, v in pairs:
        kl = k.lower().strip()
        if is_masked(v):
            out["masked_keys"].append(k)
            continue
        if not v:
            continue
        if kl in ("pack size", "pack size ", "quantity", "unit count") and out["pack_size"] is None:
            ps = parse_pack_size_value(v)
            if ps:
                out["pack_size"] = ps
        elif kl == "packaging type":
            out["packaging_type"] = v
        elif kl == "application area":
            out["application_area"] = dedupe([x.strip() for x in v.split(",") if x.strip()])
        elif kl == "packaging material":
            out["packaging_material"] = dedupe([x.strip() for x in v.split(",") if x.strip()])
        elif kl == "weight":
            out["weight"] = split_value_unit(v)
        elif kl in ("height", "width", "depth"):
            out["dims"][kl] = v
        elif kl == "flavour":
            if v.lower() != "free":
                out["flavour"] += [x.strip() for x in re.split(r",|/", v) if x.strip()]
        elif kl in ("shade", "colour", "color"):
            out["shade"].append(v)
        elif kl in ("fragrance", "scent", "fragrance name"):
            out["fragrance"].append(v)
        elif kl == "serving size":
            out["serving_size"] = parse_pack_size_value(v)
        elif kl in ("certifications", "certification"):
            for c in dedupe([x.strip() for x in v.split(",") if x.strip()]):
                out["other"].append({"attribute": "certification", "value": c})
        elif kl in SPEC_SKIP:
            continue
        else:
            if "," in v:  # e.g. 'All, All' -> 'All'
                v = ", ".join(dedupe([x.strip() for x in v.split(",") if x.strip()]))
            out["other"].append({"attribute": snake(k), "value": v})
    return out


def dedupe(items, key=lambda x: x.lower().strip() if isinstance(x, str) else json.dumps(x, sort_keys=True)):
    seen, res = set(), []
    for it in items:
        k = key(it)
        if k and k not in seen:
            seen.add(k)
            res.append(it)
    return res


# ----------------------------------------------------------------------------------------------
# Pack size from product name
# ----------------------------------------------------------------------------------------------
_SIZE_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d+(?:[.,]\d+)?)\s*"
    r"(ml|mL|ML|l|L|lt|litre|liter|litres|g|G|gr|gram|grams|kg|KG|Kg|mg|mcg|oz|"
    r"'s|’s|s|(?i:pk|pack|packs|pc|pcs|piece|pieces|caps|capsules|vcaps|veggie caps|softgels|tablets|tabs|"
    r"sachets|chewables|gummies|lozenges|cards|wipes|nappies|count|ct|sheets|pairs|bags|teabags|units))"
    r"(?![A-Za-z])",
)
_UNIT_NORM = {"mL": "ml", "ML": "ml", "L": "l", "lt": "l", "litre": "l", "liter": "l", "litres": "l",
              "G": "g", "gr": "g", "gram": "g", "grams": "g", "KG": "kg", "Kg": "kg",
              "'s": "pack", "’s": "pack", "s": "pack", "pk": "pack", "packs": "pack", "pc": "pieces",
              "pcs": "pieces", "piece": "pieces", "ct": "count"}


def size_from_name(name):
    name = clean(name)
    matches = list(_SIZE_RE.finditer(name))
    if not matches:
        return None
    # prefer measure units (ml/g/kg/l) appearing last; otherwise last count
    m = matches[-1]
    num = m.group(1).replace(",", ".")
    u = m.group(2)
    unit = _UNIT_NORM.get(u, _UNIT_NORM.get(u.lower(), u.lower()))
    return num, unit


# ----------------------------------------------------------------------------------------------
# Nutrition
# ----------------------------------------------------------------------------------------------
_NUTRIENT_KEYS = {
    "energy (kj)": "energy_kj", "energy (kcal)": "energy_kcal", "carbohydrate (g)": "carbohydrate_g",
    "of which total sugar (g)": "total_sugar_g", "dietary fibre (g)": "dietary_fibre_g",
    "total fat (g)": "total_fat_g", "of which saturated fat (g)": "saturated_fat_g",
    "protein (g)": "protein_g", "total sodium (mg)": "sodium_mg",
    "monounsaturated fat (g)": "monounsaturated_fat_g", "polyunsaturated fat (g)": "polyunsaturated_fat_g",
    "trans fat (g)": "trans_fat_g", "cholesterol (mg)": "cholesterol_mg",
    "omega-3 fatty acids (mg)": "omega_3_fatty_acids_mg",
}


def nutrient_key(name):
    k = name.lower().strip()
    if k in _NUTRIENT_KEYS:
        return _NUTRIENT_KEYS[k]
    m = re.match(r"^(.*?)\s*\((\w+)\)$", k)
    if m:
        base = re.sub(r"^of which\s+", "", m.group(1))
        return snake(base) + "_" + m.group(2)
    return snake(k)


def to_number(v):
    v = clean(v)
    if not v or is_masked(v):
        return None
    try:
        f = float(v.replace(",", "."))
        return int(f) if f.is_integer() and "." not in v else f
    except ValueError:
        return v  # keep things like '<0.1'


def parse_serving(s):
    s = clean(s)
    if not s or is_masked(s):
        return None
    m = re.match(r"^\s*([0-9]+(?:[.,][0-9]+)?)\s*(.*)$", s)
    if not m:
        return {"value": s, "unit": ""}
    unit = m.group(2).strip()
    if unit.count("(") > unit.count(")"):
        unit += ")"
    return {"value": m.group(1).replace(",", "."), "unit": unit}


def parse_nutrition(raw):
    """Return (nutrition_dict or None, masked_count)."""
    raw = clean(raw)
    if not raw or raw == "{}":
        return None, 0
    try:
        d = json.loads(raw)
    except Exception:
        return None, 0
    per100, perserv, masked = {}, {}, 0
    for name, vals in (d.get("nutrients") or {}).items():
        if not isinstance(vals, dict):
            continue
        key = nutrient_key(name)
        for basis, target in (("per_100g", per100), ("per_serving", perserv)):
            v = vals.get(basis)
            if v is not None and is_masked(str(v)):
                masked += 1
            n = to_number(v) if v is not None else None
            if n is not None and n != "":
                target[key] = n
    serving = parse_serving(d.get("serving_size"))
    if serving is None:
        lab = ((d.get("source_column_labels") or {}).get("per_serving") or "")
        m = re.search(r"Serving size:\s*([^)]*\)?)", lab)
        if m:
            serving = parse_serving(m.group(1))
    if not per100 and not perserv and serving is None:
        return None, masked
    return {"serving_size": serving or {"value": "", "unit": ""}, "per_100g": per100, "per_serving": perserv}, masked


def nutrition_labels(raw):
    try:
        d = json.loads(clean(raw) or "{}")
        return d.get("source_column_labels") or {}
    except Exception:
        return {}
