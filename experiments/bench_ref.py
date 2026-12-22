"""Reference answers for the benchmark, written from the FULL (unmasked) record in the style of template.csv."""
import json, os, sys
sys.path.insert(0, '.')
import pandas as pd
from src.llm import LLMClient, JSON_SCHEMA
from src.parsing import clean, parse_spec_table, parse_nutrition
F = pd.read_csv('bench/full.csv', dtype=str); ti = pd.read_csv('template_input.csv', dtype=str).set_index('record_id'); tp = pd.read_csv('template.csv', dtype=str).set_index('article_id')
def show(r): return '\n'.join(f"{c}: {clean(r[c])}" for c in ('Product Name', 'Short Description', 'Product Description')) + '\nSpecifications: ' + '; '.join(f'{k}: {v}' for k, v in parse_spec_table(r['Specifications']))
ex = ''
for i in ('388356', '422169', '161864'):
    r = tp.loc[i]; ps = json.loads(r['product_specifications']); J = lambda c: json.loads(r[c]) if isinstance(r[c], str) else []
    o = {'online_name': r['online_name'], 'short_description': r['short_description'], 'long_description': r['long_description'], 'ingredient_information': J('ingredient_information'), 'storage_instructions': J('storage_instructions'),
         'variant_attributes': J('variant_attributes') or {}, 'pack_size': ps['pack_size'], 'application_area': ps['application_area'], 'packaging_type': ps['packaging_type'], 'packaging_material': ps['packaging_material'], 'spec_other': ps['other'], 'weight': J('weight') or {}, 'dimensions': J('dimensions') or {}}
    ex += f"\n### EXAMPLE RECORD\n{show(ti.loc[i])}\n### EXAMPLE ANSWER\n{json.dumps(o, ensure_ascii=False)}\n"
SYS = ("You write the reference answer for a product enrichment task. Use ONLY the full record given: extract every fact it states into the right field, nothing else, in the same style as the examples. "
       "long_description is a complete neutral prose rewrite starting with the product name. Empty fields stay empty. Leave 'nutrition' empty. Return JSON only.\n" + ex)
c = LLMClient(model=sys.argv[1] if len(sys.argv) > 1 else 'qwen3-vl:30b', num_ctx=16384); os.makedirs('bench/ref', exist_ok=True)
for k, r in F.iterrows():
    p = f'bench/ref/{r.record_id}.json'
    if os.path.exists(p): continue
    try: out, _, _ = c.chat('### RECORD\n' + show(r) + '\n### ANSWER', [], system=SYS, schema=JSON_SCHEMA, max_tokens=3000)
    except Exception as e: print('fail', r.record_id, e); continue
    n, _ = parse_nutrition(r['Nutritional Information']); out['nutrition'] = n or {}
    json.dump(out, open(p, 'w'), ensure_ascii=False)
    if k % 20 == 0: print(k, flush=True)
