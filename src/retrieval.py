"""Find related catalogue records (sibling variants / same product line) in the unlabelled data."""
import re
from collections import defaultdict

from rapidfuzz import fuzz, process

from .parsing import clean, is_masked, parse_spec_table


def norm_brand(b):
    return re.sub(r"[^a-z0-9]", "", clean(b).lower())


def parent_id(rid):
    rid = clean(rid)
    return rid[:-3] if len(rid) >= 7 else None


def strip_size(name):
    return re.sub(r"\b\d+(?:[.,]\d+)?\s*(ml|g|kg|l|mg|s|'s|pack|pk|caps|tablets)\b", " ", name.lower())


class SiblingIndex:
    def __init__(self, catalogue_df):
        """catalogue_df: dataframe with source columns (unlabelled + any other unmasked rows)."""
        self.df = catalogue_df.reset_index(drop=True)
        self.by_brand = defaultdict(list)
        self.by_parent = defaultdict(list)
        for i, r in self.df.iterrows():
            self.by_brand[norm_brand(r["T_BRAND"])].append(i)
            p = parent_id(r["record_id"])
            if p:
                self.by_parent[p].append(i)
        self.names = self.df["Product Name"].fillna("").map(strip_size).tolist()

    def find(self, rec, k=3, min_score=70):
        """Return list of (score, row) for the most similar records of the same brand."""
        rid = clean(rec["record_id"])
        cand = set(self.by_brand.get(norm_brand(rec["T_BRAND"]), []))
        p = parent_id(rid)
        same_parent = set(self.by_parent.get(p, [])) if p else set()
        cand |= same_parent
        cand = [i for i in cand if clean(self.df.at[i, "record_id"]) != rid]
        if not cand:
            return []
        q = strip_size(clean(rec["Product Name"]))
        scored = []
        for i in cand:
            s = fuzz.token_set_ratio(q, self.names[i]) * 0.5 + fuzz.token_sort_ratio(q, self.names[i]) * 0.5
            if i in same_parent:
                s = max(s, 90) + 5
            if s >= min_score:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [(s, self.df.iloc[i]) for s, i in scored[:k]]

    def same_parent(self, rec):
        p = parent_id(rec["record_id"])
        if not p:
            return []
        return [self.df.iloc[i] for i in self.by_parent.get(p, []) if clean(self.df.at[i, "record_id"]) != clean(rec["record_id"])]


def spec_dict(rec):
    return {k.lower(): v for k, v in parse_spec_table(rec.get("Specifications")) if v and not is_masked(v)}
