"""LLM judge for the dev set text fields, using the competition rubric.

Reference for short_description = the record's original Short Description; for long_description = the original
Product Description (the official references are rewrites of these).
"""
import argparse, json, os, sys, urllib.request
import pandas as pd

RUBRIC = """You are grading product content against the reference information for the same product.
Score the PREDICTION for correctness, completeness, and whether it preserves the material meaning of the REFERENCE.
Exact wording is not required when the meaning is equivalent. Missing or incorrect information lowers the score.
1.00 = Correct and complete
0.75 = Mostly correct, with minor omissions or differences
0.50 = Partially correct
0.25 = Limited correct information
0.00 = Unusable or materially different
Return JSON {"score": one of 0, 0.25, 0.5, 0.75, 1}."""

SCHEMA = {"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"]}


def judge(model, field, ref, pred, base="http://localhost:11434"):
    user = f"FIELD: {field}\n\nREFERENCE:\n{ref}\n\nPREDICTION:\n{pred}\n\nReturn the JSON now."
    msgs = [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}]
    opts = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 30}
    if "qwen3-vl" in model:
        msgs.append({"role": "assistant", "content": "<think>\n\n</think>\n\n"})
    else:
        opts.update({"presence_penalty": 0, "repeat_penalty": 1.0, "top_k": 1})
    body = {"model": model, "stream": False, "think": False, "format": SCHEMA, "keep_alive": "30m",
            "options": opts, "messages": msgs}
    req = urllib.request.Request(base + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return float(json.loads(r["message"]["content"])["score"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--judge", default="qwen3-vl:30b")
    ap.add_argument("--ref", default="dev/dev_ref.csv")
    a = ap.parse_args()
    R = pd.read_csv(a.ref, dtype=str).set_index("record_id")
    for p in a.preds:
        P = pd.read_csv(p, dtype=str, keep_default_na=False).set_index("article_id")
        cache_p = p + f".judge_{a.judge.replace(':', '_')}.json"
        cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
        res = {"short_description": [], "long_description": []}
        for rid in R.index:
            for f, rc in (("short_description", "Short Description"), ("long_description", "Product Description")):
                k = f"{rid}|{f}"
                if k not in cache:
                    cache[k] = judge(a.judge, f, R.loc[rid, rc], P.loc[rid, f] if rid in P.index else "")
                res[f].append(cache[k])
        json.dump(cache, open(cache_p, "w"))
        print(f"{p}: short {sum(res['short_description'])/len(R):.3f}  long {sum(res['long_description'])/len(R):.3f}")
