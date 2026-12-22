"""Predict hidden/masked specification values from sibling records (same brand / product line).

Thresholds were calibrated on unlabelled_data.csv (leave-one-out: does the nearest sibling's value equal the
record's own value?). For F1-scored fields, adding a value with precision p helps whenever p > F1/2, so every
threshold below keeps measured precision >= ~0.4.

  key                  sib>=95  85-95  70-85  60-70
  packaging type        85%     77%    61%    54%
  recyclable packaging 100%     99%   100%   100%
  certifications(set)   81%     73%    56%    37%
  application area      91%     89%    74%    70%
  packaging material    68%     55%    53%    45%
  H/W/D (same size)     80%     63%    40%    35%
  weight (same size)    56%     34%    22%    17%
  nutrition per_100g    80% when the sibling is the same product in another size; 45% for other flavours -> same
                        product only
  storage text          87%     81%    75%     (only scored when the record has storage, so no cost otherwise)

Equal catalogue VOLUME (same packaging volume) is a much stronger signal for dimensions/weight than the name score
(per-axis agreement of the first qualifying sibling, leave-one-out on unlabelled):
  tier 1: equal VOLUME + same size (score>=50)   H/W/D 79/78/75%   weight 53%
  tier 2: same size, score>=70 (VOLUME differs)   H/W/D 45/46/45%   weight 24%  (old rule, all: 65% / 41%)
  tier 3: equal VOLUME, other/unknown size >=50   H/W/D 46/49/46%   weight 16% (not used for weight)
"""
import re

from .parsing import (dedupe, is_masked, parse_nutrition, parse_pack_size_value, parse_spec_table, size_from_name)
from .retrieval import strip_size


def core_name(name):
    """Product name without size tokens, as a sorted word set (same product in another size -> equal)."""
    return " ".join(sorted(re.findall(r"[a-z]+", strip_size(str(name).lower()))))

KEY_THRESHOLDS = {
    "packaging type": 60, "recyclable packaging": 60, "certifications": 70, "application area": 70,
    "packaging material": 70, "preparation state": 60,
}


# extra catalogue spec keys copied into product_specifications.other (attribute = snake_case key), with the minimum
# sibling name score; "core" = same product in another size only. Leave-one-out agreement on unlabelled_data:
#   skin type 89/67/46% (>=95/85-95/70-85), make-up finish 95% (>=95), coverage 89% (>=95), spf 100/80/79%,
#   fragrance type 100/77%, notes 100% (same product) but 0% otherwise, waterproof ~100%, exclusive brands 100%,
#   product type 87% (>=95) / 33% (85-95), vegan/kosher/cruelty-free/paraben-free ~100%.
EXTRA_KEYS = {"skin type": 70, "skin condition": 85, "make-up finish": 85, "coverage": 70, "spf": 60, "hair type": 60,
              "formulation": 85, "fragrance type": 60, "base notes": "core", "middle notes": "core",
              "top notes": "core", "waterproof": 60, "product type": 95, "exclusive brands": 60, "material": 95,
              "vegan": 60, "kosher": 60, "cruelty-free": 60, "paraben-free": 60}


def _spec(row):
    return {k.lower().strip(): v for k, v in parse_spec_table(row.get("Specifications")) if v and not is_masked(v)}


def _size(row, spec):
    return parse_pack_size_value(spec.get("pack size", "")) or size_from_name(row.get("Product Name"))


def same_size(a, b):
    if not a or not b:
        return False
    try:
        if abs(float(a[0]) - float(b[0])) > 1e-9:
            return False
    except ValueError:
        return False
    return a[1].lower()[:2] == b[1].lower()[:2]


def volume(row):
    try:
        v = float(str(row.get("VOLUME")).strip())
    except ValueError:
        return None
    return (v, str(row.get("T_VOLUME_UNIT") or "").strip().lower()) if v > 0 else None


def storage_text(desc):
    if not isinstance(desc, str):
        return None
    m = re.search(r"Storage:\s*(.+?)(?:\n\n|$)", desc, re.S)
    return m.group(1).strip() if m else None


def transfer(rec, sib_index, my_size):
    """Return dict of predicted values with the sibling score that supported them."""
    sibs = sib_index.find(rec, k=100000, min_score=0)  # every same-brand / same-parent record, best name first
    my_vol = volume(rec)
    out = {}
    dims_c, weight_c = [], []  # (tier, -score, value)
    for rank, (score, row) in enumerate(sibs):
        sp = _spec(row)
        eqv = my_vol is not None and volume(row) == my_vol
        ss = same_size(my_size, _size(row, sp))
        tier = 1 if eqv and ss else 2 if ss and score >= 70 else 3 if eqv else None
        if tier and any(k in sp for k in ("height", "width", "depth")):
            dims_c.append((tier, -score, {k: sp.get(k, "") for k in ("height", "width", "depth")}))
        wtier = 1 if eqv and ss else 2 if ss and score >= 85 else None
        if wtier and "weight" in sp:
            weight_c.append((wtier, -score, sp["weight"]))
        if score < 60 or rank >= 10:
            continue
        for key, thr in KEY_THRESHOLDS.items():
            if key not in out and key in sp and score >= thr:
                out[key] = (sp[key], score)
        same_core = None
        for key, thr in EXTRA_KEYS.items():
            if ("x:" + key) in out or key not in sp:
                continue
            if thr == "core":
                if same_core is None:
                    same_core = core_name(row.get("Product Name")) == core_name(rec.get("Product Name"))
                if not same_core:
                    continue
            elif score < thr:
                continue
            out["x:" + key] = (sp[key], score)
        if "pack size" not in out and score >= 85 and "pack size" in sp \
                and not size_from_name(row.get("Product Name")):
            ps = parse_pack_size_value(sp["pack size"])
            if ps:
                out["pack size"] = (ps, score)
        if "storage" not in out and score >= 70:
            st = storage_text(row.get("Product Description"))
            if st:
                out["storage"] = (st, score)
        if "nutrition" not in out and core_name(row.get("Product Name")) == core_name(rec.get("Product Name")):
            n, _ = parse_nutrition(row.get("Nutritional Information"))
            if n and (n["per_100g"] or n["per_serving"]):
                out["nutrition"] = (n, score)
    if dims_c:
        tier, negs, d = min(dims_c, key=lambda x: (x[0], x[1]))
        out["dims"] = (d, -negs)
        out["dims_tier"] = (tier, -negs)
    if weight_c:
        tier, negs, w = min(weight_c, key=lambda x: (x[0], x[1]))
        out["weight"] = (w, -negs)
        out["weight_tier"] = (tier, -negs)
    return out


def split_list(v):
    return dedupe([x.strip() for x in str(v).split(",") if x.strip()])
