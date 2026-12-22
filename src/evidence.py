"""Evidence gate: keep a structured fact only when the product's OWN record or pack text (OCR) states it.

Guardrails: "Every value should be supported"; "an accurate omission is better than a plausible invention". Packaging
type / material, application area, colour and product type can be read from the photo or are plain descriptions, so
they are not text-gated.
"""
import re

SKIP = set("and the of with for in a an to free certified friendly tested approved suitable contains may".split())
VISUAL = {"product_type", "colour", "color", "recyclable_packaging"}


def norm(s):
    return re.sub(r"[^a-z0-9.%]+", " ", str(s).lower().replace(",", "."))


def evidence_text(rec, ocr_text=""):
    cols = ("Product Name", "Short Description", "Product Description", "Specifications", "Nutritional Information",
            "T_BRAND")
    return norm(" ".join("" if rec.get(c) != rec.get(c) or rec.get(c) is None else str(rec.get(c)) for c in cols)
                + " " + (ocr_text or ""))


def supported(value, ev):
    toks = set(ev.split())
    for w in re.findall(r"[a-z0-9.%]+", norm(value)):
        w = w.strip(".")
        if not w or w in SKIP:
            continue
        if w.isalpha():
            if not (w in toks or (len(w) >= 5 and w[:5] in ev)):
                return False
        elif w not in toks and w not in ev:
            return False
    return True


def gate(row, rec, ocr_text=""):
    """Drop unsupported list items / spec attributes from a merged row (in place)."""
    ev = evidence_text(rec, ocr_text)
    for f in ("ingredient_information", "storage_instructions"):
        if row.get(f):
            row[f] = [x for x in row[f] if supported(x, ev)]
    va = row.get("variant_attributes")
    if va:  # a shade can be read from the photo; the other variant facts must be written somewhere
        for k in ("flavour", "fragrance", "other"):
            va[k] = [x for x in va[k] if supported(x, ev)]
    ps = row.get("product_specifications")
    if ps:
        ps["other"] = [o for o in ps["other"] if o["attribute"] in VISUAL or supported(o["value"], ev)]
    return row
