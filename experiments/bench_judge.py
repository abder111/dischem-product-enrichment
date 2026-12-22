"""Official Phase-1 scoring reproduced locally: text 0-1 rubric, structured TP/FP/FN with extras classified by the judge."""
import json, os, sys, hashlib, urllib.request
sys.path.insert(0, '.')
import pandas as pd
MODEL = 'qwen3-vl:30b'
F = pd.read_csv('bench/full.csv', dtype=str).set_index('record_id')
os.makedirs('bench/judge', exist_ok=True)
def call(system, user, schema, n):
    key = hashlib.md5((MODEL + system + user).encode()).hexdigest(); p = f'bench/judge/{key}.json'
    if os.path.exists(p): return json.load(open(p))
    body = {'model': MODEL, 'stream': False, 'think': False, 'format': schema, 'keep_alive': '30m', 'options': {'temperature': 0, 'seed': 42, 'num_ctx': 12288, 'num_predict': n},
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}, {'role': 'assistant', 'content': '<think>\n\n</think>\n\n'}]}
    q = urllib.request.Request('http://localhost:11434/api/chat', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try: out = json.loads(json.load(urllib.request.urlopen(q, timeout=600))['message']['content'])
    except ValueError: out = None  # unusable judge answer: the (record, field) is left out for EVERY setup
    json.dump(out, open(p, 'w')); return out
TXT = ("Compare PREDICTION with REFERENCE for correctness, completeness and preserved material meaning. Equivalent wording gets full credit; missing or incorrect information lowers the score. "
       "1.00 correct and complete; 0.75 mostly correct, minor omissions or differences; 0.50 partially correct; 0.25 limited correct information; 0.00 unusable or materially different.")
STR = ("Match prediction values to reference values by meaning (units, scope and basis matter). Each reference value can be matched once. Return matches as [reference number, prediction number] pairs. "
       "Then list in bad_extras the numbers of unmatched prediction values that are incorrect, conflicting, placed in the wrong kind of field or otherwise unacceptable for this product. Duplicates and harmless compatible details are NOT bad extras. The reference is the source of truth.")
TS = {'type': 'object', 'properties': {'score': {'type': 'number', 'enum': [0, 0.25, 0.5, 0.75, 1]}}, 'required': ['score']}
SS = {'type': 'object', 'properties': {'matches': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}}}, 'bad_extras': {'type': 'array', 'items': {'type': 'integer'}}}, 'required': ['matches', 'bad_extras']}
def atoms(f, v):
    if not v: return []
    if f in ('ingredient_information', 'storage_instructions'): return [str(x) for x in v if str(x).strip()]
    if f == 'variant_attributes': return [f'{k}: {x}' for k in v for x in (v[k] or []) if str(x).strip()]
    if f == 'weight': return [f"weight: {v['value']} {v.get('unit', '')}"] if v.get('value') else []
    if f == 'dimensions': return [f"{k}: {v[k]} {v.get('unit', '')}" for k in ('height', 'width', 'depth') if v.get(k)]
    if f == 'nutritional_information':
        a = [f"{b} {k}: {x}" for b in ('per_100g', 'per_serving') for k, x in (v.get(b) or {}).items()]
        s = v.get('serving_size') or {}; return a + ([f"serving size: {s['value']} {s.get('unit', '')}"] if s.get('value') else [])
    ps = v.get('pack_size') or {}
    return ([f"pack size: {ps['value']} {ps.get('unit', '')}"] if ps.get('value') else []) + [f'application area: {x}' for x in v.get('application_area') or []] + ([f"packaging type: {v['packaging_type']}"] if v.get('packaging_type') else []) \
        + [f'packaging material: {x}' for x in v.get('packaging_material') or []] + [f"{o['attribute']}: {o['value']}" for o in v.get('other') or []]
STRUCT = ['ingredient_information', 'storage_instructions', 'variant_attributes', 'product_specifications', 'weight', 'dimensions', 'nutritional_information']
def ref(rid):
    r = json.load(open(f'bench/ref/{rid}.json')); r['product_specifications'] = {k: r.get(k) for k in ('pack_size', 'application_area', 'packaging_type', 'packaging_material')} | {'other': r.get('spec_other')}
    r['nutritional_information'] = r.get('nutrition') or {}
    for f in json.loads(F.loc[rid, 'do_not_predict_fields']): r[f] = None
    return r
SKIPPED = set(); SCORING = False
for path in sys.argv[1:] + ['--score'] + sys.argv[1:]:
    if path == '--score': print('left out for all setups:', len(SKIPPED), sorted(SKIPPED)); SCORING = True; continue
    P = pd.read_csv(path, dtype=str, keep_default_na=False).set_index('article_id'); res = {}
    for rid in F.index:
        if not os.path.exists(f'bench/ref/{rid}.json'): continue
        R = ref(rid); sp = F.loc[rid, 'split']; name = F.loc[rid, 'Product Name']
        for f in ('online_name', 'short_description', 'long_description'):
            if R.get(f) and (rid, f) not in SKIPPED:
                o = call(TXT, f'PRODUCT: {name}\nFIELD: {f}\nREFERENCE:\n{R[f]}\nPREDICTION:\n{P.loc[rid, f]}', TS, 20)
                if o is None: SKIPPED.add((rid, f))
                else: res.setdefault((sp, f), []).append(o['score'])
        for f in STRUCT:
            a = atoms(f, R.get(f))
            if not a or (rid, f) in SKIPPED: continue
            b = atoms(f, json.loads(P.loc[rid, f]) if P.loc[rid, f] else None); t = res.setdefault((sp, f), [0, 0, 0]); mr, mp, bad = set(), set(), set()
            if b:
                o = call(STR, f'PRODUCT: {name}\nFIELD: {f}\nREFERENCE VALUES:\n' + '\n'.join(f'{i}. {x}' for i, x in enumerate(a, 1)) + '\nPREDICTION VALUES:\n' + '\n'.join(f'{i}. {x}' for i, x in enumerate(b, 1)), SS, min(6000, 400 + 16 * (len(a) + len(b))))
                if o is None: SKIPPED.add((rid, f)); continue
                for k in o['matches']:
                    if len(k) == 2 and 1 <= k[0] <= len(a) and 1 <= k[1] <= len(b) and k[0] not in mr and k[1] not in mp: mr.add(k[0]); mp.add(k[1])
                bad = {x for x in o['bad_extras'] if 1 <= x <= len(b)} - mp
            t[0] += len(mr); t[1] += len(bad); t[2] += len(a) - len(mr)
    if not SCORING: continue
    out = {}
    for sp in ('tune', 'confirm'):
        d = {}
        for f in ['online_name', 'short_description', 'long_description'] + STRUCT:
            v = res.get((sp, f))
            if v: d[f] = sum(v) / len(v) if f in ('online_name', 'short_description', 'long_description') else 2 * v[0] / max(1, 2 * v[0] + v[1] + v[2])
        d['OVERALL'] = sum(d.values()) / len(d); out[sp] = d
    print('==', path); print(pd.DataFrame(out).round(3).to_string(), flush=True)
