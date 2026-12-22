"""80 catalogue records masked like the test (41% without descriptions, ~61% of spec tables removed, 48% of the remaining
spec cells and 57% of nutrition cells masked). Half 'tune', half 'confirm'. None of the 40 dev records is reused."""
import json, random
import numpy as np, pandas as pd
rng = random.Random(7)
u = pd.read_csv('unlabelled_data.csv', dtype=str); t = pd.read_csv('Test_Masked.csv', dtype=str)
m = pd.read_csv('product_images/image_mapping.csv', dtype=str).dropna(subset=['img_filename'])
dev = set(pd.read_csv('dev/dev_ref.csv', dtype=str).record_id)
u = u[~u.record_id.isin(dev)]
has = u.record_id.isin(set(m.record_id))
p_img = t.record_id.isin(set(m.record_id)).mean()
dnp = t.groupby('category_group').do_not_predict_fields.agg(lambda s: s.mode().iloc[0])
share = t.category_group.value_counts(normalize=True)
picks = []
for cat, p in share.items():
    for _ in range(int(round(p * 80))):
        pool = u[(u.category_group == cat) & (has == (rng.random() < p_img)) & ~u.record_id.isin(picks)]
        if len(pool): picks.append(pool.sample(1, random_state=rng.randrange(10**6)).record_id.iloc[0])
full = u[u.record_id.isin(picks)].sample(frac=1, random_state=7).reset_index(drop=True)
full['do_not_predict_fields'] = full.category_group.map(dnp)
full['split'] = ['tune' if i % 2 == 0 else 'confirm' for i in range(len(full))]
full.to_csv('bench/full.csv', index=False)
inp = full.copy()
for i in inp.index:
    if rng.random() < 0.41:
        inp.loc[i, ['Short Description', 'Product Description']] = np.nan
    sp = inp.at[i, 'Specifications']
    if isinstance(sp, str):
        if rng.random() < 0.61: inp.at[i, 'Specifications'] = np.nan
        else:
            import re
            inp.at[i, 'Specifications'] = re.sub(r'(</td><td[^>]*>)(.*?)(</td>)', lambda k: k.group(1) + ('[MASKED]' if rng.random() < .48 else k.group(2)) + k.group(3), sp)
    n = inp.at[i, 'Nutritional Information']
    if isinstance(n, str) and n.strip() not in ('', '{}'):
        if rng.random() < 0.4: inp.at[i, 'Nutritional Information'] = '{}'
        else:
            d = json.loads(n)
            for v in d.get('nutrients', {}).values():
                for b in ('per_100g', 'per_serving'):
                    if v.get(b) is not None and rng.random() < .57: v[b] = '[MASKED]'
            inp.at[i, 'Nutritional Information'] = json.dumps(d)
inp.drop(columns='split').to_csv('bench/input.csv', index=False)
print(len(full), full.split.value_counts().to_dict(), 'no-desc', inp['Product Description'].isna().sum(), 'spec', inp.Specifications.notna().sum(), 'with images', full.record_id.isin(set(m.record_id)).sum(),
      'masked cells', inp.Specifications.fillna('').str.count('MASKED').sum())
