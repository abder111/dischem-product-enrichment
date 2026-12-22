"""Second, focused pass for records whose main pass returned no variant attributes.

variant_attributes is F1-scored and only evaluated when the reference is non-empty, so a blank prediction scores 0
whenever the reference has a value (11 of the 14 template references do). This short text-only prompt asks only
for variant descriptors that are written in the record or on the pack; every returned item is then checked
against that text (words must appear there), so nothing is invented.
"""
import re

from .parsing import clean, parse_spec_table

VARIANT_PROMPT = """You extract the VARIANT ATTRIBUTES of a retail product: the descriptors that distinguish this item
from other variants of the same product line. Use only words found in the product information given.

shade: colour or shade names of the item (e.g. "Jet Black", "Coral", "Pink And Grey", "Natural Beige").
flavour: flavours of foods, drinks, supplements, oral care or lip products (e.g. "Vanilla", "Salted Caramel"). Give
  each flavour as a separate item ("Mango, Peach & Pear" -> ["Mango", "Peach", "Pear"]). A stated taste description
  also counts (e.g. "rich nutty flavour").
fragrance: scent names (e.g. "Lavender", "Coconut & Lime"), the fragrance name of a perfume/deodorant/body mist - the
  words between the brand and the product type (e.g. "Hugo Boss Bottled Night Eau de Toilette 100ml" ->
  "Bottled Night"), "fragrance-free"/"unscented" only when stated, or a stated scent description (e.g. "fresh citrus
  scent").
other: other variant names such as a theme, print, design, character, edition or variant line name
  (e.g. "dinosaur print", "Frozen", "Original", "Extra Strong").
Never put sizes, weights, volumes, pack counts, ages or dimensions here. Leave a list empty when nothing applies.
Return JSON {"shade": [], "flavour": [], "fragrance": [], "other": []}."""

_ARR = {"type": "array", "items": {"type": "string"}}
VARIANT_SCHEMA = {"type": "object", "properties": {k: _ARR for k in ("shade", "flavour", "fragrance", "other")},
                  "required": ["shade", "flavour", "fragrance", "other"]}

_SIZE = re.compile(r"^\s*\d+(?:[.,]\d+)?\s*[a-z'’]*\s*$|\d+\s*-\s*\d+\s*(months?|years?)|\bmonths?\b|\byears?\b",
                   re.I)
_STOP = {"and", "with", "the", "of", "a", "in", "for", "&", "-", "+"}


def build_variant_prompt(rec, ocr_text=""):
    spec = "; ".join(f"{k}: {v}" for k, v in parse_spec_table(rec.get("Specifications")))
    parts = [f"Product Name: {clean(rec.get('Product Name'))}",
             f"Brand: {clean(rec.get('T_BRAND'))}",
             f"Category: {clean(rec.get('category_group'))} / {clean(rec.get('T_CATEGORY'))} / {clean(rec.get('T_BMC'))}"]
    if clean(rec.get("Short Description")):
        parts.append("Short Description: " + clean(rec.get("Short Description"))[:600])
    if clean(rec.get("Product Description")):
        parts.append("Product Description: " + clean(rec.get("Product Description"))[:1800])
    if spec:
        parts.append("Specifications: " + spec[:600])
    if ocr_text:
        parts.append("PACK TEXT (OCR of product images): " + ocr_text[:1200])
    return "\n".join(parts)


def _words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP]


def clean_variants(out, rec, ocr_text=""):
    """Keep only short items whose words all appear in the record text; drop sizes/ages."""
    src = " ".join(clean(rec.get(c)) for c in ("Product Name", "Short Description", "Product Description",
                                               "Specifications")) + " " + (ocr_text or "")
    vocab = set(_words(src))
    res = {}
    for k in ("shade", "flavour", "fragrance", "other"):
        items = []
        for it in (out or {}).get(k) or []:
            it = clean(str(it))
            ws = _words(it)
            if not it or not ws or len(ws) > 5 or _SIZE.search(it):
                continue
            generic = ("free", "fragrance", "unscented", "scented", "scent", "flavour", "theme")
            ok = all(w in vocab or w in generic for w in ws) and any(w in vocab for w in ws)
            if ok and it.lower() not in (x.lower() for x in items):
                items.append(it)
        res[k] = items
    return res
