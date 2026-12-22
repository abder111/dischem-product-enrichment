"""Structured-field check on the dev set: pseudo-references derived from each record's FULL source (spec table +
"Storage:" section + named ingredients section), scored with lenient extras (see evaluate_template.py)."""
import json, re, sys
sys.path.insert(0, '.')
import pandas as pd
from rapidfuzz import fuzz
from src.parsing import parse_spec_table, spec_to_structured

R = pd.read_csv('dev/dev_ref.csv', dtype=str).set_index('record_id')


def ref_of(rid):
    r = R.loc[rid]
    st = spec_to_structured(parse_spec_table(r['Specifications']))
    d = str(r['Product Description']) if isinstance(r['Product Description'], str) else ''
    m = re.search(r'Storage:\s*(.+?)(?:\n\n|$)', d, re.S)
    ref = {
        'packaging_type': [st['packaging_type']] if st['packaging_type'] else [],
        'application_area': st['application_area'], 'packaging_material': st['packaging_material'],
        'other': [f"{o['attribute']}={o['value']}" for o in st['other']],
        'storage': [m.group(1).strip()] if m else [],
        'weight': [st['weight'][0]] if st['weight'] else [],
        'dims': [st['dims'][k] for k in ('height', 'width', 'depth') if st['dims'].get(k)],
    }
    return ref


def pred_of(row):
    J = lambda x: json.loads(x) if isinstance(x, str) and x.strip() else {}
    ps = J(row['product_specifications']) or {}
    w = J(row['weight']) or {}
    dm = J(row['dimensions']) or {}
    return {
        'packaging_type': [ps.get('packaging_type')] if ps.get('packaging_type') else [],
        'application_area': ps.get('application_area') or [], 'packaging_material': ps.get('packaging_material') or [],
        'other': [f"{o['attribute']}={o['value']}" for o in ps.get('other') or []],
        'storage': J(row['storage_instructions']) or [],
        'weight': [w.get('value')] if w.get('value') else [],
        'dims': [dm[k] for k in ('height', 'width', 'depth') if dm.get(k)],
    }


def match(a, b):
    a, b = str(a).lower().strip(' .'), str(b).lower().strip(' .')
    if re.fullmatch(r'[\d.]+', a) or re.fullmatch(r'[\d.]+', b):
        try:
            return abs(float(a) - float(b)) < 1e-6
        except ValueError:
            return False
    return fuzz.token_set_ratio(a, b) >= 80


for p in sys.argv[1:]:
    P = pd.read_csv(p, dtype=str, keep_default_na=False).set_index('article_id')
    tot = {}
    for rid in R.index:
        ref, pr = ref_of(rid), pred_of(P.loc[rid])
        for k in ref:
            tp = fn = 0
            used = set()
            for a in ref[k]:
                j = next((j for j, b in enumerate(pr[k]) if j not in used and match(a, b)), None)
                if j is None:
                    fn += 1
                else:
                    tp += 1; used.add(j)
            extra = len(pr[k]) - len(used) if ref[k] else 0
            t = tot.setdefault(k, [0, 0, 0])
            t[0] += tp; t[1] += fn; t[2] += extra
    print(p, '  '.join(f"{k}: R={t[0]/(t[0]+t[1]):.2f} (n={t[0]+t[1]}, extra={t[2]})" for k, t in tot.items() if t[0] + t[1]))
