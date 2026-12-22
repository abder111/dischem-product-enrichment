"""Rough local proxy of the metric on the 14 labelled template rows (fuzzy matching, not the LLM judge)."""
import json
import re
import sys

import pandas as pd
from rapidfuzz import fuzz

TEXT = ["online_name", "short_description", "long_description"]
STRUCT = ["ingredient_information", "storage_instructions", "variant_attributes", "product_specifications",
          "weight", "dimensions", "nutritional_information"]


def flat(v, prefix=""):
    """Flatten JSON into 'path=value' atoms (list items share the path)."""
    if isinstance(v, dict):
        if set(v) == {"attribute", "value"}:
            return [f"{prefix}{v['attribute']}={v['value']}"]
        out = []
        for k, x in v.items():
            out += flat(x, f"{prefix}{k}.")
        return out
    if isinstance(v, list):
        return [a for x in v for a in flat(x, prefix)]
    s = str(v).strip()
    return [f"{prefix.rstrip('.')}={s}"] if s else []


def _num(v):
    try:
        return float(re.sub(r"[^0-9.\-]", "", v)) if re.fullmatch(r"\s*[<>~]?\s*-?\d+(\.\d+)?\s*[a-zA-Z%()]*\s*", v) else None
    except ValueError:
        return None


def atom_sim(a, b):
    """Path must match (fuzzy); numbers must be equal; long strings fuzzy; short strings near-exact."""
    pa, _, va = a.lower().rpartition("=")
    pb, _, vb = b.lower().rpartition("=")
    if fuzz.ratio(pa, pb) < 85:
        return 0
    na, nb = _num(va), _num(vb)
    if na is not None and nb is not None:
        return 100 if abs(na - nb) < 1e-9 else 0
    if len(va) <= 12 or len(vb) <= 12:
        return 100 if va.strip(" .") == vb.strip(" .") else fuzz.ratio(va, vb) * 0.8
    return fuzz.token_set_ratio(va, vb)


def parse(cell):
    if not isinstance(cell, str) or not cell.strip():
        return None
    try:
        return json.loads(cell)
    except Exception:
        return cell


LIST_PATHS = ("ingredient_information", "storage_instructions", "shade", "flavour", "fragrance", "other",
              "application_area", "packaging_material")


def score(pred_csv, ref_csv="template.csv", lenient=0.3):
    """lenient: weight of an extra list item as a false positive (the judge does not penalise compatible extras;
    1.0 = every extra is an FP). Extras on scalar paths (weight, dims, pack size, packaging type, nutrients) that the
    reference also has are always FPs (conflicts)."""
    P = pd.read_csv(pred_csv, dtype=str).set_index("article_id")
    R = pd.read_csv(ref_csv, dtype=str).set_index("article_id")
    res = {}
    for f in TEXT:
        s = [fuzz.token_set_ratio(str(P.at[i, f]) if i in P.index else "", r) / 100
             for i, r in R[f].dropna().items()]
        res[f] = sum(s) / len(s)
    for f in STRUCT:
        tp = fp = fn = 0
        for i, r in R[f].items():
            ra = flat(parse(r)) if parse(r) is not None else []
            if not ra:
                continue
            pa = flat(parse(P.at[i, f])) if i in P.index and parse(P.at[i, f]) is not None else []
            used = set()
            for a in ra:
                best = max(((atom_sim(a, b), j) for j, b in enumerate(pa) if j not in used), default=(0, None))
                if best[0] >= 80:
                    tp += 1
                    used.add(best[1])
                else:
                    fn += 1
            for j, b in enumerate(pa):
                if j in used:
                    continue
                path = b.lower().rpartition("=")[0]
                is_list = path.split(".")[-1] in LIST_PATHS or "=" in path or path == ""
                fp += lenient if is_list else 1
        res[f] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    for k, v in res.items():
        print(f"{k:26s} {v:.3f}")
    vals = [v for v in res.values() if v == v]
    print(f"{'OVERALL (proxy)':26s} {sum(vals)/len(vals):.3f}")


if __name__ == "__main__":
    f = sys.argv[1] if len(sys.argv) > 1 else "outputs/template_pred.csv"
    lenient = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
    score(f, lenient=lenient)
