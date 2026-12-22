"""Reorder a prediction file to SampleSubmission order, validate JSON cells, and write UTF-8 with BOM."""
import json
import sys

import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
s = pd.read_csv(src, dtype=str, keep_default_na=False)
ss = pd.read_csv("SampleSubmission.csv", dtype=str, keep_default_na=False)
assert list(s.columns) == list(ss.columns) and set(s.article_id) == set(ss.article_id)
s = s.set_index("article_id").loc[ss.article_id].reset_index()
for c in s.columns[4:]:
    for v in s[c]:
        if v:
            json.loads(v)
s.to_csv(dst, index=False, encoding="utf-8-sig")
print(f"OK {dst}: {s.shape}, text blanks={(s.iloc[:, 1:4] == '').sum().sum()}")
