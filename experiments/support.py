"""Share of predicted values whose words/numbers occur in the record's OWN evidence (fields + OCR of its images), by source run."""
import json, os, re, sys, collections
sys.path.insert(0, '.')
import pandas as pd
t = pd.read_csv('Test_Masked.csv', dtype=str).set_index('record_id')
m = pd.read_csv('product_images/image_mapping.csv', dtype=str).dropna(subset=['img_filename'])
files = m.groupby('record_id').img_filename.apply(list).to_dict()
norm = lambda s: re.sub(r'[^a-z0-9.%]+', ' ', str(s).lower().replace(',', '.'))
EV = {}
for i in t.index:
    o = ' '.join(open(p).read() for p in (f'cache/ocr/{os.path.basename(f)}.txt' for f in files.get(i, [])) if os.path.exists(p))
    EV[i] = norm(o + ' ' + ' '.join(str(t.loc[i, k]) for k in ('Product Name', 'Short Description', 'Product Description', 'Specifications', 'Nutritional Information', 'T_BRAND')))
SKIP = set('and the of with for in a to free certified friendly tested approved'.split())
def sup(v, i):
    w = [x for x in re.findall(r'[a-z0-9.%]+', norm(v)) if x not in SKIP and x.strip('.')]
    return all((x[:5] if x.isalpha() else x.strip('.')) in EV[i] for x in w) if w else True
def atoms(row):
    J = lambda c: json.loads(row[c]) if row[c] else None
    for x in J('ingredient_information') or []: yield 'ingredient', x
    for x in J('storage_instructions') or []: yield 'storage', x
    for k, xs in (J('variant_attributes') or {}).items():
        for x in xs: yield 'variant.' + k, x
    ps = J('product_specifications') or {}
    for o in ps.get('other', []): yield ('certification' if o['attribute'].startswith('certif') else 'other'), o['value']
    if ps.get('packaging_type'): yield 'packaging_type', ps['packaging_type']
    for x in ps.get('packaging_material', []): yield 'packaging_material', x
    for x in ps.get('application_area', []): yield 'application_area', x
    if (J('weight') or {}).get('value'): yield 'weight', J('weight')['value']
    for k, x in (J('dimensions') or {}).items():
        if x and k != 'unit': yield 'dims', x
if __name__ == '__main__':
    out = {}
    for f in sys.argv[1:]:
        S = pd.read_csv(f, dtype=str, keep_default_na=False).set_index('article_id')
        c = collections.defaultdict(lambda: [0, 0])
        for i in S.index:
            for k, v in atoms(S.loc[i]):
                c[k][0] += 1; c[k][1] += sup(v, i)
        out[os.path.basename(f)] = {k: f'{b}/{a} ({100*b//a}%)' for k, (a, b) in c.items()}
    print(pd.DataFrame(out).fillna('-').to_string())
