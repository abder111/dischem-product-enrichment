"""How often can a missing nutrition cell be recomputed exactly? (catalogue nutrition tables, unlabelled_data)"""
import json, re, sys, collections
sys.path.insert(0, '.')
import pandas as pd
from src.parsing import parse_serving

u = pd.read_csv('unlabelled_data.csv', dtype=str)

def num(v):
    try:
        return float(str(v).replace(',', '.'))
    except (TypeError, ValueError):
        return None

def decimals(v):
    s = str(v).replace(',', '.')
    return len(s.split('.')[1]) if '.' in s else 0

def fmt_like(x, ref_dec):
    return round(x, ref_dec)

st = collections.Counter()
for raw in u['Nutritional Information'].dropna():
    if raw.strip() in ('', '{}'):
        continue
    d = json.loads(raw)
    ss = parse_serving(d.get('serving_size'))
    if not ss:
        lab = (d.get('source_column_labels') or {}).get('per_serving') or ''
        m = re.search(r'Serving size:\s*([0-9.,]+)', lab)
        ss = {'value': m.group(1)} if m else None
    g = num(ss['value']) if ss else None
    nut = d.get('nutrients') or {}
    for name, v in nut.items():
        a, b = num(v.get('per_100g')), num(v.get('per_serving'))
        if a is None or b is None or not g:
            continue
        # predict per_serving from per_100g, rounded like the per_100g value (min 0 decimals) / like the true value
        pred = a * g / 100
        st['n'] += 1
        st['exact_like100'] += int(abs(round(pred, decimals(v.get('per_100g'))) - b) < 1e-9)
        st['exact_liketrue'] += int(abs(round(pred, decimals(v.get('per_serving'))) - b) < 1e-9)
        st['within2pct'] += int(abs(pred - b) <= max(0.02 * abs(b), 0.051))
        st['within5pct'] += int(abs(pred - b) <= max(0.05 * abs(b), 0.051))
        # reverse
        pred2 = b * 100 / g
        st['rev_exact_like100'] += int(abs(round(pred2, decimals(v.get('per_100g'))) - a) < 1e-9)
        st['rev_within2pct'] += int(abs(pred2 - a) <= max(0.02 * abs(a), 0.051))
    kj = {k: v for k, v in nut.items() if re.search(r'energy.*kj', k, re.I)}
    kc = {k: v for k, v in nut.items() if re.search(r'energy.*kcal', k, re.I)}
    if kj and kc:
        vj, vc = list(kj.values())[0], list(kc.values())[0]
        for basis in ('per_100g', 'per_serving'):
            a, b = num(vj.get(basis)), num(vc.get(basis))
            if a and b:
                st['kj_n'] += 1
                st['kj_from_kcal_exact'] += int(round(b * 4.184) == round(a))
                st['kj_from_kcal_within1pct'] += int(abs(b * 4.184 - a) <= 0.01 * a + 1)
                st['kcal_from_kj_exact'] += int(round(a / 4.184) == round(b))
n = st['n']
print({k: (round(v / n, 3) if not k.startswith('kj') and not k.startswith('kcal') else v) for k, v in st.items()})
print('kj rates', round(st['kj_from_kcal_exact'] / st['kj_n'], 3), round(st['kj_from_kcal_within1pct'] / st['kj_n'], 3),
      round(st['kcal_from_kj_exact'] / st['kj_n'], 3))
