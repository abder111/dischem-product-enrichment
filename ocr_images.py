"""Transcribe all product images of the given input CSV(s) with GLM-OCR (cached in cache/ocr/)."""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.ocr import ocr_cached

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=[os.path.join(HERE, "template_input.csv"),
                                                     os.path.join(HERE, "Test_Masked.csv")])
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "cache", "ocr"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    ids = set()
    for p in a.inputs:
        ids |= set(pd.read_csv(p, dtype=str).record_id)
    m = pd.read_csv(os.path.join(HERE, "product_images", "image_mapping.csv"), dtype=str).dropna()
    paths = [os.path.join(HERE, "product_images", f) for f in m[m.record_id.isin(ids)].img_filename]
    paths = [p for p in dict.fromkeys(paths) if os.path.exists(p)]
    t0 = time.time()
    print(f"{len(paths)} images", flush=True)
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for _ in ex.map(lambda p: ocr_cached(p, a.cache_dir), paths):
            done += 1
            if done % 25 == 0 or done == len(paths):
                print(f"{done}/{len(paths)} {(time.time()-t0)/60:.1f} min", flush=True)
