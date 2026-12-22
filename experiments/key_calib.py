"""Leave-one-out sibling agreement for extra spec keys (catalogue), by name-score band of the best sibling."""
import sys, re, random, collections
sys.path.insert(0, '.')
import pandas as pd
from src.retrieval import SiblingIndex
from src.transfer import _spec, core_name
u = pd.read_csv('unlabelled_data.csv', dtype=str)
idx = SiblingIndex(u)
KEYS = ['skin type', 'skin condition', 'make-up finish', 'coverage', 'spf', 'hair type', 'hair condition', 'formulation',
        'texture', 'fragrance type', 'base notes', 'middle notes', 'top notes', 'waterproof', 'product type', 'exclusive brands',
        'finish', 'formula', 'form', 'vegan', 'kosher', 'cruelty-free', 'paraben-free', 'material', 'features', 'suitable for',
        'size', 'colour', 'type', 'key ingredients', 'scent']
norm = lambda v: re.sub(r'[^a-z0-9]+', ' ', str(v).lower()).strip()
random.seed(0)
rows = [r for _, r in u.iterrows() if any(k in _spec(r) for k in KEYS)]
random.shuffle(rows); rows = rows[:3000]
st = collections.defaultdict(lambda: [0, 0])
for r in rows:
    sp = _spec(r); mc = core_name(r['Product Name'])
    sibs = idx.find(r, k=10, min_score=60)
    for key in KEYS:
        if key not in sp: continue
        for score, s in sibs:
            ssp = _spec(s)
            if key in ssp:
                band = 'core' if core_name(s['Product Name']) == mc else '>=95' if score >= 95 else '85-95' if score >= 85 else '70-85' if score >= 70 else '60-70'
                st[(key, band)][0] += 1
                st[(key, band)][1] += int(norm(ssp[key]) == norm(sp[key]))
                break
for key in KEYS:
    line = [f'{key:16s}']
    for band in ('core', '>=95', '85-95', '70-85', '60-70'):
        n, c = st[(key, band)]
        line.append(f'{band}:{c/n:.2f}/{n}' if n else f'{band}:-')
    print('  '.join(line))
