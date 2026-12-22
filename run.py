"""Dis-Chem Product Data Enrichment - inference entry point.

Examples
  # Ollama (Mac or a single 24 GB GPU; on GPU start the server with OLLAMA_NUM_PARALLEL=4 and use --workers 4)
  python run.py --input Test_Masked.csv --out outputs/submission.csv
  # vLLM (OpenAI-compatible) serving a 4-bit AWQ build of Qwen3-VL-30B-A3B-Instruct (fits in 24 GB)
  python run.py --backend openai --base-url http://localhost:8000/v1 --model <served-model-name> --workers 16
"""
import argparse
import os

from src.pipeline import run

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(HERE, "Test_Masked.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "submission.csv"))
    ap.add_argument("--data-dir", default=HERE)
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "cache", "llm"))
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--model", default="qwen3-vl:30b")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-images", type=int, default=2)
    ap.add_argument("--image-side", type=int, default=640)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true", help="rules-only baseline (uses cached LLM outputs if present)")
    ap.add_argument("--ocr-dir", default=os.path.join(HERE, "cache", "ocr"))
    ap.add_argument("--run-ocr", action="store_true", help="OCR images missing from the OCR cache (GLM-OCR)")
    ap.add_argument("--no-transfer", action="store_true", help="disable sibling spec transfer")
    ap.add_argument("--prompt", default="v6", choices=["v3", "v6"], help="system prompt version")
    ap.add_argument("--recall", action="store_true", help="recall-first merge of structured fields")
    ap.add_argument("--copy-short", action="store_true", help="keep the source Short Description when present")
    ap.add_argument("--storage-prior", action="store_true", help="category storage prior when none is stated")
    ap.add_argument("--no-variant-pass", action="store_true")
    ap.add_argument("--nutrition-derive", action="store_true", help="fill masked nutrition cells from the other basis")
    ap.add_argument("--evidence-gate", action="store_true", help="keep only facts stated in the product's own evidence")
    ap.add_argument("--no-siblings", action="store_true", help="do not show related catalogue records to the model")
    ap.add_argument("--explicit-weight", action="store_true", help="weight only where the own record or pack calls the number a weight")
    ap.add_argument("--no-pack-default", action="store_true", help="leave pack size blank when nothing states it")
    ap.add_argument("--num-ctx", type=int, default=12288)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    run(a.input, a.out, a.data_dir, a.cache_dir, backend=a.backend, model=a.model, base_url=a.base_url,
        workers=a.workers, max_images=a.max_images, image_side=a.image_side, limit=a.limit, no_llm=a.no_llm,
        ocr_dir=a.ocr_dir, run_ocr=a.run_ocr, use_transfer=not a.no_transfer, prompt=a.prompt, recall=a.recall,
        copy_short=a.copy_short, storage_prior=a.storage_prior, variant_pass=not a.no_variant_pass,
        nutrition_derive=a.nutrition_derive, evidence_gate=a.evidence_gate,
        use_siblings=not a.no_siblings, num_ctx=a.num_ctx,
        explicit_weight=a.explicit_weight, pack_default=not a.no_pack_default)
