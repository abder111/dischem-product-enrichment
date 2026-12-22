"""End-to-end enrichment pipeline: rules + sibling retrieval + VLM, merged into the submission schema."""
import json
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .evidence import gate
from .llm import LLMClient, encode_image
from .ocr import ocr_cached
from .parsing import (clean, dedupe, is_masked, nutrient_key, parse_nutrition, parse_pack_size_value, parse_serving,
                      parse_spec_table, size_from_name, snake, spec_to_structured, to_number)
from .retrieval import SiblingIndex
from .transfer import same_size, split_list, transfer
from .variants import VARIANT_PROMPT, VARIANT_SCHEMA, build_variant_prompt, clean_variants

OUT_COLS = ["article_id", "online_name", "short_description", "long_description", "ingredient_information",
            "storage_instructions", "variant_attributes", "product_specifications", "weight", "dimensions",
            "nutritional_information"]
BAD_VALUES = {"", "n/a", "na", "none", "unknown", "not specified", "not stated", "null", "-", "not applicable"}


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def ok(v):
    return isinstance(v, str) and v.strip().lower() not in BAD_VALUES and "[masked]" not in v.lower()


def str_list(xs):
    if not isinstance(xs, list):
        return []
    return dedupe([x.strip() for x in xs if isinstance(x, str) and ok(x)])


def truncate(s, n):
    s = clean(s)
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."


def load_images(mapping_csv, image_root):
    m = pd.read_csv(mapping_csv, dtype=str)
    m = m.dropna(subset=["img_filename"])
    imgs = {}
    for rid, fn in zip(m.record_id, m.img_filename):
        p = os.path.join(image_root, fn)
        if os.path.exists(p):
            imgs.setdefault(str(rid), []).append(p)
    return imgs


def nice_name(name, brand):
    """Fallback online name: fix ALL-CAPS brand tokens to brand casing."""
    name = clean(name)
    b = clean(brand)
    if b and name.upper().startswith(b.upper()) and name[: len(b)].isupper():
        name = b.replace("'S", "'s") + name[len(b):]
    return re.sub(r"\s+", " ", name).strip(" .")



def _tok(s):
    s = unicodedata.normalize("NFKD", clean(s)).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", s.replace(",", "."))


def choose_name(rec, llm_name):
    """Keep every identifying token of the source name; accept the LLM name only as a superset (casing/size fixes)."""
    src = nice_name(rec["Product Name"], rec["T_BRAND"])
    if not ok(llm_name):
        return src
    lt = set(_tok(llm_name))
    if all(t in lt for t in _tok(src)) and len(clean(llm_name)) <= len(src) + 25:
        return clean(llm_name)
    return src


def numbers_supported(values, rec, extra_text=""):
    """True if every number in values appears in the record's source text (or the OCR pack text)."""
    text = " ".join([clean(rec[c]) for c in ("Product Name", "Short Description", "Product Description",
                                              "Specifications")] + [extra_text]).replace(",", ".")
    nums = [n for v in values for n in re.findall(r"\d+(?:\.\d+)?", clean(v).replace(",", "."))]
    return bool(nums) and all(re.search(r"(?<![\d.])" + re.escape(n) + r"(?![\d])", text) for n in nums)


# boolean-style claims the references store as {"attribute": "certification", "value": ...}
CERT_ATTRS = {"vegan": "Vegan", "vegetarian": "Vegetarian", "gluten_free": "Gluten Free", "cruelty_free": "Cruelty Free",
              "paraben_free": "Paraben Free", "bpa_free": "BPA Free", "sugar_free": "Sugar Free",
              "alcohol_free": "Alcohol Free", "halaal": "Halaal", "halal": "Halaal", "kosher": "Kosher",
              "sulphate_free": "Sulphate Free", "sulfate_free": "Sulphate Free", "fragrance_free": "Fragrance Free",
              "hypoallergenic": "Hypoallergenic", "dairy_free": "Dairy Free", "lactose_free": "Lactose Free",
              "non_gmo": "Non-GMO", "organic": "Organic", "dermatologically_tested": "Dermatologically Tested"}
TRUEISH = {"true", "yes", "y", "1"}
DROP_ATTRS = {"pack_size", "weight", "dimensions", "height", "width", "depth", "packaging_type", "packaging_material",
              "application_area", "brand", "flavour", "flavor", "shade", "fragrance", "product_name", "serving_size",
              "volume", "net_weight", "net_content", "nutrition", "ingredients", "storage", "price",
              # rare as catalogue spec keys (product type 3% of tables, age range / suitable for ~0%) and free-text
              # values that almost never match exactly -> precision far below F1/2, so they only add false positives
              "product_type", "age_range", "age", "recommended_age", "suitable_for", "skin_type", "hair_type",
              "material", "protein_content", "compatibility", "size", "burn_time", "usage", "benefits"}
# recall mode keeps every descriptive attribute (extras that are true are not penalised); only drop keys that duplicate
# a dedicated field of the schema
DROP_ATTRS_RECALL = {"pack_size", "weight", "dimensions", "height", "width", "depth", "packaging_type",
                     "packaging_material", "application_area", "brand", "flavour", "flavor", "shade", "fragrance",
                     "product_name", "serving_size", "nutrition", "ingredients", "storage", "price"}
FRAGRANCE_TYPE = re.compile(r"eau de|parfum|cologne|toilette|body mist|extrait|perfume oil|aftershave", re.I)
SIZE_LIKE = re.compile(r"^\s*(\d+(?:[.,]\d+)?\s*(ml|g|kg|l|mg|pack|pk|pieces?|pcs|servings?|s|'s|hrs?|hours?|cm|mm)"
                       r"|\d+\s*-\s*\d+\s*months?|\d+\s*months?\s*\+?|value pack|one size|\d+ pack)\s*$", re.I)


FOOD_GROUPS = {"NUTRITION CATEGORY", "BABY FOOD AND FEEDING", "SPORTS RELATED", "VITAMINS / HERBAL"}
_DROP_PART = re.compile(r"compatib|suitab|(^|_)age(_|$)|height|weight|length|capacity|dimension|quantity|count")


def normalise_spec_other(items, group="", recall=False):
    """Map LLM spec_other entries to the reference conventions."""
    out = []
    for o in items or []:
        if not isinstance(o, dict):
            continue
        a = re.sub(r"[^a-z0-9]+", "_", clean(o.get("attribute")).lower()).strip("_")
        v = clean(o.get("value"))
        if not a or not ok(v):
            continue
        if recall:
            if a in DROP_ATTRS_RECALL or v.lower() in ("no", "false"):
                continue
        elif a in DROP_ATTRS or _DROP_PART.search(a):
            continue
        if a == "recyclable_packaging":
            if v.lower() in TRUEISH:
                out.append((a, "Yes"))
            continue
        if a == "preparation_state" and clean(group).upper() not in FOOD_GROUPS:
            continue
        if a in ("certification", "certifications", "certificates", "claims"):
            out += [("certification", c) for c in split_comma(v) if len(c.split()) <= 4]
        elif a in CERT_ATTRS:
            if v.lower() in TRUEISH or v.lower().replace("-", " ") == CERT_ATTRS[a].lower():
                out.append(("certification", CERT_ATTRS[a]))
        elif a == "safety_certification" and v.lower().startswith("no "):
            continue
        elif a == "fragrance_type" and not FRAGRANCE_TYPE.search(v):
            continue
        elif v.lower() in TRUEISH and a.endswith(("_free", "vegetarian", "vegan", "organic", "approved", "tested")):
            out.append(("certification", a.replace("_", " ").title().replace("Bpa", "BPA")))
        else:
            out.append((a, v))
    return out


def sibling_storage(text):
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"(?<=\.)\s+(?=[A-Z])", text) if p.strip()]
    return [p if p.endswith(".") else p + "." for p in parts]


def split_comma(v):
    return [x.strip() for x in re.split(r",|;", v) if x.strip()]


APP_AREA_GROUPS = {"BEAUTY", "COSMETICS", "PERSONAL CARE", "HAIR SALON PROFESSIONAL", "BABY HYGIENE", "PERFUMERY",
                   "BEAUTY EXPENSE", "BEAUTY SALON EXPENSE", "MATERNITY", "BABY HEALTH", "DIAPERS AND WIPES"}
APP_AREAS = {"face", "hair", "lips", "lip", "body", "eyes", "eye", "skin", "nails", "hands", "hand", "feet", "foot",
             "scalp", "cheeks", "underarms", "eyebrows", "eyelashes", "neck", "legs", "bottom", "nappy area", "chest",
             "decolletage", "eye area", "lashes", "brows", "teeth", "mouth", "gums"}

# ----------------------------------------------------------------------------------------------
# context building
# ----------------------------------------------------------------------------------------------
def spec_lines(pairs, masked_note=True):
    lines = []
    for k, v in pairs:
        if is_masked(v):
            if masked_note:
                lines.append(f"- {k}: [MASKED - unknown; fill only if visible on the pack image or stated elsewhere]")
        elif v:
            lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def ocr_block(paths, ocr_dir, per_image=1500, total=4500, run_ocr=False):
    """Concatenate cached OCR text of a record's images (optionally running OCR for missing ones)."""
    parts, used = [], 0
    for k, p in enumerate(paths, 1):
        cp = os.path.join(ocr_dir, os.path.basename(p) + ".txt")
        if os.path.exists(cp):
            with open(cp) as f:
                txt = f.read()
        elif run_ocr:
            txt = ocr_cached(p, ocr_dir)
        else:
            txt = ""
        txt = truncate(txt, per_image)
        if not txt or used >= total:
            continue
        txt = txt[: total - used]
        used += len(txt)
        parts.append(f"[image {k}]\n{txt}")
    return "\n".join(parts)


def build_prompt(rec, siblings, n_images, dnp, ocr_text=""):
    parts = [
        f"RECORD",
        f"Category: {clean(rec['category_group'])} > {clean(rec['T_DEPARTMENT'])} > {clean(rec['T_CATEGORY'])} > {clean(rec['T_BMC'])}",
        f"Brand: {clean(rec['T_BRAND'])}",
        f"Product Name: {clean(rec['Product Name'])}",
        f"Article type: {clean(rec['T_ARTICLE_CATEGORY'])}",
    ]
    sd, pdsc = clean(rec["Short Description"]), clean(rec["Product Description"])
    parts.append(f"Short Description (source): {truncate(sd, 1500) or '(none)'}")
    parts.append(f"Product Description (source): {truncate(pdsc, 5000) or '(none)'}")
    sp = parse_spec_table(rec["Specifications"])
    if sp:
        parts.append("Specifications (source):\n" + spec_lines(sp))
    if clean(rec["Nutritional Information"]) not in ("", "{}"):
        parts.append("Nutrition table supplied separately (do not repeat it).")
    parts.append(f"Fields NOT applicable to this product (leave empty): {', '.join(dnp) if dnp else 'none'}")
    if siblings:
        parts.append("\nRELATED CATALOGUE RECORDS (other variants / same product line - NOT this exact item):")
        for j, (score, s) in enumerate(siblings, 1):
            sdesc = clean(s["Short Description"])
            ldesc = clean(s["Product Description"])
            block = [f"[{j}] {clean(s['Product Name'])}"]
            if sdesc:
                block.append(f"  Short: {truncate(sdesc, 500)}")
            if ldesc and ldesc != sdesc:
                block.append(f"  Description: {truncate(ldesc, 1500)}")
            ssp = parse_spec_table(s["Specifications"])
            if ssp:
                block.append("  Specs: " + "; ".join(f"{k}: {v}" for k, v in ssp if v and not is_masked(v)))
            parts.append("\n".join(block))
    if ocr_text:
        parts.append("\nPACK TEXT (OCR of THIS item's product images):\n" + ocr_text)
    parts.append(f"\nIMAGES: {n_images} product image(s) of THIS item attached." if n_images else "\nIMAGES: none.")
    parts.append("Return the JSON object now.")
    return "\n".join(parts)


# ----------------------------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------------------------
def sibling_fill(rec, rule, sib_index):
    """Fill masked weight/dimension cells from a same-parent sibling with the same pack size."""
    want = [k for k in rule["masked_keys"] if k.lower() in ("weight", "height", "width", "depth")]
    if not want:
        return {}
    my_size = rule["pack_size"] or size_from_name(rec["Product Name"])
    found = {}
    for s in sib_index.same_parent(rec):
        sp = {k.lower(): v for k, v in parse_spec_table(s["Specifications"]) if v and not is_masked(v)}
        their = parse_pack_size_value(sp.get("pack size", "")) or size_from_name(s["Product Name"])
        if not my_size or not their or my_size[0] != their[0]:
            continue
        for k in want:
            if k.lower() in sp and k.lower() not in found:
                found[k.lower()] = sp[k.lower()]
    return found


def llm_nutrition(L, ocr_text, rec):
    """Nutrition rows extracted by the LLM from pack text; every number must appear in the OCR text."""
    n = L.get("nutrition") or {}
    rows = n.get("rows") if isinstance(n, dict) else None
    if not rows or not ocr_text:
        return None
    per100, perserv = {}, {}
    for r in rows:
        if not isinstance(r, dict) or not ok(r.get("nutrient")):
            continue
        key = nutrient_key(r["nutrient"])
        for basis, tgt in (("per_100g", per100), ("per_serving", perserv)):
            v = clean(r.get(basis))
            if v and numbers_supported([v], rec, ocr_text):
                num = to_number(re.sub(r"\s*(kj|kcal|mg|mcg|µg|g|ml)\s*$", "", v, flags=re.I))
                if isinstance(num, (int, float)):
                    tgt[key] = num
    if not any(k.startswith("energy") for k in list(per100) + list(perserv)) or len(set(per100) | set(perserv)) < 3:
        return None  # marketing lines such as "23 g protein" are not a nutrition table
    ss = n.get("serving_size") or {}
    serving = {"value": clean(ss.get("value")), "unit": clean(ss.get("unit"))} if ok(ss.get("value")) else \
        {"value": "", "unit": ""}
    return {"serving_size": serving, "per_100g": per100, "per_serving": perserv}


STORAGE_PRIOR = {
    # catalogue storage sections (unlabelled_data): share mentioning a cool + dry place >= 0.6 in these groups
    g: "Store in a cool, dry place." for g in (
        "BABY FOOD AND FEEDING", "BABY HYGIENE", "BEAUTY", "COSMETICS", "DIAPERS AND WIPES", "MATERNITY",
        "NUTRITION CATEGORY", "PERFUMERY", "PERSONAL CARE", "SPORTS RELATED")}
STORAGE_PRIOR.update({g: "Store in a cool, dry place below 25°C." for g in ("VITAMINS / HERBAL", "BABY HEALTH")})


def weight_labelled(value, rec, ocr_text=""):
    """The product's own record or pack text calls this number a weight (weight / mass / net / gross ... 350 g)."""
    ev = " ".join(clean(rec.get(c)) for c in ("Product Name", "Short Description", "Product Description",
                                              "Specifications")) + " " + (ocr_text or "")
    ev = re.sub(r"<[^>]+>", " ", ev).lower().replace(",", ".")
    return bool(re.search(r"\b(?:weight|weighs|mass|net|netto|gross|nett|wt)\b[^;|\n]{0,40}?(?<![\d.])"
                          + re.escape(str(value).lower().replace(",", ".").strip()) + r"(?![\d.])", ev))


def source_short(rec):
    """The record's own Short Description, cut back to the last full sentence when it is truncated."""
    sd = clean(rec.get("Short Description"))
    if not sd:
        return ""
    sd = re.split(r"\s(?:Specifications|Ingredients|Directions|Usage Instructions)\b", sd)[0].strip()
    if not re.search(r"[.!?)]\s*$", sd):
        k = max(sd.rfind(". "), sd.rfind("! "), sd.rfind("? "))
        if k < 0.5 * len(sd):
            return ""
        sd = sd[:k + 1]
    return sd


def derive_masked_nutrition(raw, nutr):
    """Fill [MASKED] cells from the other basis and the serving size (per serving = per 100 g x serving / 100),
    rounded like the source value. Catalogue check (unlabelled_data, 2979 cells): exact for 73% (per-serving from
    per-100g) and 47% (per-100g from per-serving). Returns the number of cells filled."""
    try:
        d = json.loads(clean(raw) or "{}")
    except Exception:
        return 0
    g = to_number((nutr.get("serving_size") or {}).get("value"))
    if not isinstance(g, (int, float)) or g <= 0:
        return 0
    n = 0
    for name, vals in (d.get("nutrients") or {}).items():
        if not isinstance(vals, dict):
            continue
        k = nutrient_key(name)
        for basis, other_b, f in (("per_serving", "per_100g", g / 100), ("per_100g", "per_serving", 100 / g)):
            v, src = vals.get(basis), nutr[other_b].get(k)
            if v is None or not is_masked(str(v)) or k in nutr[basis] or not isinstance(src, (int, float)):
                continue
            sv = str(vals.get(other_b)) if vals.get(other_b) is not None and not is_masked(str(vals.get(other_b))) \
                else str(src)
            dp = len(sv.replace(",", ".").split(".")[1]) if "." in sv.replace(",", ".") else 0
            x = round(src * f, dp)
            nutr[basis][k] = int(x) if dp == 0 else x
            n += 1
    return n


def merge(rec, llm_out, sib_index, use_transfer=True, ocr_text="", var_extra=None, recall=False, copy_short=False,
          storage_prior=False, nutrition_derive=False, evidence_gate=False, explicit_weight=False, pack_default=True):
    dnp = set(json.loads(clean(rec.get("do_not_predict_fields")) or "[]"))
    pairs = parse_spec_table(rec["Specifications"])
    rule = spec_to_structured(pairs)
    L = llm_out or {}
    fill = sibling_fill(rec, rule, sib_index) if use_transfer else {}  # strict mode: nothing copied from siblings
    my_size = rule["pack_size"] or size_from_name(rec["Product Name"])
    T = transfer(rec, sib_index, my_size) if use_transfer else {}

    def tv(key, min_score=0):
        v = T.get(key)
        return v[0] if v and v[1] >= min_score else None

    # ---- text
    name = choose_name(rec, L.get("online_name"))
    sd_src = clean(rec["Short Description"])
    short = clean(L.get("short_description")) if ok(L.get("short_description")) else sd_src
    if copy_short and source_short(rec):  # references keep the source short description (lightly edited)
        short = source_short(rec)
    long_ = clean(L.get("long_description")) if ok(L.get("long_description")) else ""
    if not long_:
        src = clean(rec["Product Description"]) or sd_src
        long_ = (name + ". " + src.split("\n")[0]) if src else ""
    if not long_:  # last resort: never leave text blank (blank scores 0 when a reference exists)
        cat = clean(rec["T_BMC"]).lower() or clean(rec["T_CATEGORY"]).lower()
        long_ = f"{name} is a {clean(rec['T_BRAND'])} product in the {cat} range." if cat else f"{name}."
    if not short:
        short = long_.split(". ")[0].rstrip(".") + "."

    # ---- variants
    va_l = L.get("variant_attributes") or {}
    variants = {
        "shade": dedupe(rule["shade"] + str_list(va_l.get("shade"))),
        "flavour": dedupe(rule["flavour"] + str_list(va_l.get("flavour"))),
        "fragrance": dedupe(rule["fragrance"] + str_list(va_l.get("fragrance"))),
        "other": str_list(va_l.get("other")),  # sizes/pack counts kept: LB showed removing them hurts
    }
    if var_extra and (recall or not any(variants.values())):  # focused second pass
        variants = {k: dedupe(variants[k] + list(var_extra.get(k) or [])) for k in ("shade", "flavour", "fragrance",
                                                                                   "other")}

    # ---- product specifications
    ps = rule["pack_size"] or size_from_name(rec["Product Name"])
    if not ps:
        lp = L.get("pack_size") or {}
        if ok(lp.get("value")) and re.match(r"^\d+(\.\d+)?$", lp["value"].strip().replace(",", ".")):
            ps = (lp["value"].strip().replace(",", "."), clean(lp.get("unit")))
    if not ps and tv("pack size"):
        ps = tv("pack size")
    if ps and ps[0] == "1" and ps[1].lower() in ("single", "singles", "unit", "units", "each", "item", "single(s)"):
        ps = ("1", "single (s)")  # catalogue convention for single items
    pack_size = {"value": ps[0], "unit": ps[1]} if ps else {"value": "", "unit": ""}
    llm_ptype = clean(L.get("packaging_type")) if ok(L.get("packaging_type")) else ""
    ptype = rule["packaging_type"] or tv("packaging type", 85) or llm_ptype or tv("packaging type") or ""
    app = rule["application_area"]
    if recall and clean(rec["category_group"]).upper() in APP_AREA_GROUPS:
        app = dedupe(app + (split_list(tv("application area", 85)) if tv("application area", 85) else [])
                     + [a for a in str_list(L.get("application_area")) if a.lower() in APP_AREAS])
    if not app and tv("application area", 85):
        app = split_list(tv("application area", 85))
    if not app and clean(rec["category_group"]).upper() in APP_AREA_GROUPS:
        app = [a for a in str_list(L.get("application_area")) if a.lower() in APP_AREAS]
    if not app and tv("application area"):
        app = split_list(tv("application area"))
    pmat = rule["packaging_material"] or (split_list(tv("packaging material")) if tv("packaging material") else []) \
        or str_list(L.get("packaging_material"))
    if recall:
        pmat = dedupe(pmat + str_list(L.get("packaging_material")))
    other = list(rule["other"])
    rule_attrs = {o["attribute"] for o in other}
    if "recyclable_packaging" not in rule_attrs and tv("recyclable packaging"):
        other.append({"attribute": "recyclable_packaging", "value": tv("recyclable packaging")})
    if "preparation_state" not in rule_attrs and tv("preparation state"):
        other.append({"attribute": "preparation_state", "value": tv("preparation state")})
    if "certification" not in rule_attrs and tv("certifications"):
        other += [{"attribute": "certification", "value": c} for c in split_list(tv("certifications"))]
    if recall:  # extra catalogue spec keys from close siblings (see transfer.EXTRA_KEYS)
        flags = {"vegan": "Vegan", "kosher": "Kosher", "cruelty-free": "Cruelty Free", "paraben-free": "Paraben Free"}
        for tk, (v, _sc) in sorted((k, x) for k, x in T.items() if k.startswith("x:")):
            key = tk[2:]
            if key in flags:
                if v.strip().lower() in TRUEISH:
                    other.append({"attribute": "certification", "value": flags[key]})
            elif snake(key) not in rule_attrs and v.strip().lower() not in ("no", "none", "n/a"):
                other.append({"attribute": snake(key), "value": v})
    have_attr = {o["attribute"] for o in other if o["attribute"] != "certification"}
    have_cert = {o["value"].lower() for o in other if o["attribute"] == "certification"}
    have_cert |= {o["value"].lower() for o in other if o["attribute"] == "certification"}
    for a, v in normalise_spec_other(L.get("spec_other"), rec.get("category_group"), recall=recall):
        if a == "certification":
            if v.lower() not in have_cert:
                have_cert.add(v.lower())
                other.append({"attribute": "certification", "value": v})
        elif a not in have_attr or (recall and (a, v.lower()) not in have_attr):
            have_attr.add(a)
            have_attr.add((a, v.lower()))
            other.append({"attribute": a, "value": v})
    if pack_default and not (pack_size["value"] or app or ptype or pmat or other) and not size_from_name(rec["Product Name"]):
        # nothing else known and no size in the name: one item (catalogue convention "1 single (s)"); a blank cell
        # scores 0 whenever the reference has any specification
        pack_size = {"value": "1", "unit": "single (s)"}
    prod_spec = {"pack_size": pack_size, "application_area": app, "packaging_type": ptype,
                 "packaging_material": pmat, "other": other}

    # ---- weight
    weight = None
    if rule["weight"]:
        weight = {"value": rule["weight"][0], "unit": rule["weight"][1]}
    elif "weight" in fill:
        weight = {"value": fill["weight"], "unit": ""}
    else:
        lw = L.get("weight") or {}
        if ok(lw.get("value")) and re.search(r"\d", lw["value"]) and numbers_supported([lw["value"]], rec, ocr_text) \
                and (not explicit_weight or weight_labelled(lw["value"], rec, ocr_text)):
            weight = {"value": clean(lw["value"]), "unit": clean(lw.get("unit"))}
        elif tv("weight") and T["weight_tier"][0] == 1:  # sibling with the same size and packaging volume
            weight = {"value": tv("weight"), "unit": ""}
        elif not explicit_weight and not pairs and ps and ps[1] in ("g", "kg"):  # no spec table: net weight is the best evidence
            weight = {"value": ps[0], "unit": ps[1]}
        elif tv("weight"):
            weight = {"value": tv("weight"), "unit": ""}

    # ---- dimensions
    dims = {"height": "", "width": "", "depth": "", "unit": ""}
    td = tv("dims") or {}
    own_dims = bool(rule["dims"]) or any(k.lower() in ("height", "width", "depth") for k in rule["masked_keys"])
    for k in ("height", "width", "depth"):
        dims[k] = rule["dims"].get(k) or fill.get(k, "") or (td.get(k, "") if own_dims else "")
    if not any(dims[k] for k in ("height", "width", "depth")):
        ld = L.get("dimensions") or {}
        for k in ("height", "width", "depth"):
            if ok(ld.get(k)) and numbers_supported([ld[k]], rec, ocr_text):
                dims[k] = clean(ld[k])
        if ok(ld.get("unit")) and any(dims[k] for k in ("height", "width", "depth")):
            dims["unit"] = clean(ld["unit"])
        if not any(dims[k] for k in ("height", "width", "depth")) and td:
            dims = {"height": td.get("height", ""), "width": td.get("width", ""), "depth": td.get("depth", ""),
                    "unit": ""}
        if not any(dims[k] for k in ("height", "width", "depth")):
            dims = None

    # ---- nutrition
    nutr, n_masked = parse_nutrition(rec["Nutritional Information"])
    ln = llm_nutrition(L, ocr_text, rec)
    if not nutr:
        nutr = ln
    elif ln and n_masked:  # masked cells: fill from the pack's nutrition table (numbers verified in OCR text)
        for basis in ("per_100g", "per_serving"):
            for k, v in ln[basis].items():
                nutr[basis].setdefault(k, v)
        if not nutr["serving_size"].get("value") and ln["serving_size"].get("value"):
            nutr["serving_size"] = ln["serving_size"]
    if nutrition_derive and nutr and n_masked:
        derive_masked_nutrition(rec["Nutritional Information"], nutr)
    tn = tv("nutrition")
    if tn:
        if not nutr:
            nutr = tn
        else:  # fill masked per-100g values only (per-100g does not depend on pack/serving size)
            for k, v in tn["per_100g"].items():
                nutr["per_100g"].setdefault(k, v)

    row = {
        "article_id": clean(rec["record_id"]),
        "online_name": name, "short_description": short, "long_description": long_,
        "ingredient_information": str_list(L.get("ingredient_information")),
        "storage_instructions": str_list(L.get("storage_instructions")) or sibling_storage(tv("storage"))
        or ([STORAGE_PRIOR[clean(rec["category_group"]).upper()]]
            if storage_prior and clean(rec["category_group"]).upper() in STORAGE_PRIOR else []),
        "variant_attributes": variants, "product_specifications": prod_spec,
        "weight": weight, "dimensions": dims, "nutritional_information": nutr,
    }
    if evidence_gate:
        gate(row, rec, ocr_text)
    for f in dnp:
        if f in row and f != "article_id":
            row[f] = None
    return row


def is_empty(v):
    if v is None:
        return True
    if isinstance(v, str):
        return not v.strip()
    if isinstance(v, list):
        return len(v) == 0
    if isinstance(v, dict):
        return all(is_empty(x) for x in v.values())
    return False


def to_cell(v):
    if is_empty(v):
        return ""
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------------------------
def run(input_csv, out_csv, data_dir, cache_dir, backend="ollama", model="qwen3-vl:30b", base_url=None,
        workers=1, max_images=2, image_side=640, limit=None, no_llm=False, ids=None, ocr_dir=None, run_ocr=False,
        use_transfer=True, prompt="v6", recall=False, copy_short=False, storage_prior=False, variant_pass=True,
        nutrition_derive=False, evidence_gate=False, use_siblings=True, num_ctx=12288,
        explicit_weight=False, pack_default=True):
    t0 = time.time()
    inp = pd.read_csv(input_csv, dtype=str)
    if ids:
        inp = inp[inp.record_id.isin(ids)]
    if limit:
        inp = inp.head(limit)
    unl = pd.read_csv(os.path.join(data_dir, "unlabelled_data.csv"), dtype=str)
    extra = [pd.read_csv(os.path.join(data_dir, f), dtype=str) for f in ("Test_Masked.csv", "template_input.csv")
             if os.path.exists(os.path.join(data_dir, f))]
    catalogue = pd.concat([unl] + [e[unl.columns] for e in extra], ignore_index=True)
    catalogue = catalogue.drop_duplicates("record_id")
    sib_index = SiblingIndex(catalogue)
    images = load_images(os.path.join(data_dir, "product_images", "image_mapping.csv"),
                         os.path.join(data_dir, "product_images"))
    os.makedirs(cache_dir, exist_ok=True)
    ocr_dir = ocr_dir or os.path.join(data_dir, "cache", "ocr")
    ocr_texts = {}

    def get_ocr(rid):
        if rid not in ocr_texts:
            ocr_texts[rid] = ocr_block(images.get(rid, []), ocr_dir, run_ocr=run_ocr and not no_llm)
        return ocr_texts[rid]

    client = None if no_llm else LLMClient(backend=backend, model=model, base_url=base_url, prompt=prompt, num_ctx=num_ctx)
    stats = {"done": 0, "fail": 0, "in_tok": 0, "out_tok": 0}

    def process(rec):
        rid = clean(rec["record_id"])
        cpath = os.path.join(cache_dir, f"{rid}.json")
        if os.path.exists(cpath):
            with open(cpath) as f:
                return rid, json.load(f)
        if client is None:
            return rid, None
        dnp = json.loads(clean(rec.get("do_not_predict_fields")) or "[]")
        sibs = sib_index.find(rec, k=3) if use_siblings else []  # strict: the product's own record and pack only
        imgs = [encode_image(p, image_side) for p in images.get(rid, [])[:max_images]]
        prompt = build_prompt(rec, sibs, len(imgs), dnp, get_ocr(rid))
        try:
            out, ti, to = client.chat(prompt, imgs)
            stats["in_tok"] += ti
            stats["out_tok"] += to
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {rid}: {e}")
            stats["fail"] += 1
            if isinstance(e, ValueError):  # malformed output after the one allowed retry
                with open(cpath, "w") as f:
                    json.dump(None, f)
            return rid, None
        with open(cpath, "w") as f:
            json.dump(out, f, ensure_ascii=False)
        return rid, out

    recs = [r for _, r in inp.iterrows()]
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process, r): r for r in recs}
        for fut in as_completed(futs):
            rid, out = fut.result()
            results[rid] = out
            stats["done"] += 1
            if stats["done"] % 10 == 0 or stats["done"] == len(recs):
                el = time.time() - t0
                print(f"{stats['done']}/{len(recs)}  {el/60:.1f} min  fails={stats['fail']}  "
                      f"tok in/out={stats['in_tok']}/{stats['out_tok']}", flush=True)

    # ---- focused variant pass for records whose main pass found no variant attribute
    var_dir = cache_dir.rstrip("/") + "_variants"
    os.makedirs(var_dir, exist_ok=True)

    def needs_variants(rec):
        rid = clean(rec["record_id"])
        if "variant_attributes" in json.loads(clean(rec.get("do_not_predict_fields")) or "[]"):
            return False
        va = (results.get(rid) or {}).get("variant_attributes") or {}
        rule = spec_to_structured(parse_spec_table(rec["Specifications"]))
        return not (rule["shade"] or rule["flavour"] or rule["fragrance"]
                    or any(str_list(va.get(k)) for k in ("shade", "flavour", "fragrance", "other")))

    def process_variants(rec):
        rid = clean(rec["record_id"])
        cpath = os.path.join(var_dir, f"{rid}.json")
        if os.path.exists(cpath):
            with open(cpath) as f:
                return rid, json.load(f)
        if client is None:
            return rid, None
        try:
            out, ti, to = client.chat(build_variant_prompt(rec, get_ocr(rid)), [], system=VARIANT_PROMPT,
                                      schema=VARIANT_SCHEMA, max_tokens=300)
        except Exception as e:  # noqa: BLE001
            print(f"[variant fail] {rid}: {e}")
            return rid, None
        with open(cpath, "w") as f:
            json.dump(out, f, ensure_ascii=False)
        return rid, out

    var_recs = [r for r in recs if needs_variants(r)] if variant_pass else []
    var_out = {}
    print(f"variant pass: {len(var_recs)} records", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rid, out in ex.map(process_variants, var_recs):
            var_out[rid] = out
    by_id = {clean(r["record_id"]): r for r in var_recs}
    var_extra = {rid: clean_variants(out, by_id[rid], get_ocr(rid)) for rid, out in var_out.items() if out}

    rows = [merge(r, results.get(clean(r["record_id"])), sib_index, use_transfer=use_transfer,
                  ocr_text=get_ocr(clean(r["record_id"])), var_extra=var_extra.get(clean(r["record_id"])),
                  recall=recall, copy_short=copy_short, storage_prior=storage_prior,
                  nutrition_derive=nutrition_derive, evidence_gate=evidence_gate,
                  explicit_weight=explicit_weight, pack_default=pack_default)
            for r in recs]
    sub = pd.DataFrame([{c: (r["article_id"] if c == "article_id" else to_cell(r[c])) for c in OUT_COLS}
                        for r in rows])
    sub.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(sub)} rows) in {(time.time()-t0)/60:.1f} min")
    return sub
