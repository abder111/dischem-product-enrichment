# Product data enrichment for a pharmacy retailer

My solution to the [Dis-Chem Product Data Enrichment Challenge](https://zindi.world/competitions/dischem-product-data-entichment-challenge) (Zindi, Phase 1, November and December 2026).

**In one line:** complete partly masked product records from their own text and pack photos, with rules for the numbers, one local vision-language model for the text, and a gate that rejects any fact the evidence does not state.

| | |
|---|---|
| Task | Fill 10 catalogue fields for 1,157 products |
| Metric | LLM judge on 3 text fields, F1 on 7 structured fields |
| Local benchmark | 0.587 (tuning half), 0.635 (confirmation half) |
| Model | Qwen3-VL-30B-A3B-Instruct (Apache-2.0), run locally with Ollama |
| Stack | Python, pandas, RapidFuzz, Pillow, Ollama or vLLM |

## The problem

Dis-Chem's product information is spread over several systems and is often incomplete. For each product, the challenge gives a record with missing or masked fields, and sometimes pack photos. The system must return a clean name, short and long descriptions, ingredients, storage, variants, specifications, weight, dimensions and nutrition.

The retailer's guardrails set the tone: *an accurate omission is better than a plausible invention*. A wrong dose, allergen or "sugar-free" claim is worse than a blank.

## Pipeline

```mermaid
flowchart TD
    A[Masked product record] --> B[Rule parsers<br/>spec tables, nutrition JSON, pack size]
    A --> C[Pack photos]
    C --> D[OCR transcription<br/>GLM-OCR, cached]
    C --> E[Vision-language model<br/>Qwen3-VL, JSON schema output]
    D --> E
    A --> E
    F[13,864 unmasked catalogue records] -. optional .-> G[Sibling retrieval<br/>same brand and product line]
    G -.-> E
    B --> H[Merge<br/>rules win for numbers,<br/>the model fills text and lists]
    E --> H
    H --> I[Evidence gate<br/>keep a fact only if the record<br/>or the pack text states it]
    D --> I
    I --> J[Schema-exact CSV]
```

1. **Rules first** (`src/parsing.py`). Spec tables, nutrition tables and sizes in product names are parsed exactly.
2. **Vision-language model** (`src/llm.py`). It reads the record, the OCR text and the photos, then returns JSON that follows a fixed schema. Decoding is deterministic (temperature 0, fixed seed) and answers are cached, so a run can be resumed.
3. **Merge** (`src/pipeline.py`). Parsed values always win for numbers. Names keep every identifying word of the source.
4. **Evidence gate** (`src/evidence.py`). A structured value stays only when its words and numbers occur in the product's own evidence.
5. **Sibling transfer** (`src/transfer.py`). Copies packaging or dimensions from another size of the same product. Thresholds were measured by leave-one-out on the catalogue. It is **off** in the strict profile, because the guardrails ask for evidence on the exact product.

## Local evaluation

The leaderboard allows few uploads, so I rebuilt the evaluation on my machine:

- `experiments/bench_build.py` masks 81 complete catalogue records the way the test set is masked, and splits them into a *tune* and a *confirm* half.
- `experiments/bench_judge.py` reproduces the scoring rubric with a local judge model.

| Field | Tune | Confirm |
|---|---|---|
| Online name | 0.951 | 0.938 |
| Short description | 0.732 | 0.675 |
| Long description | 0.695 | 0.644 |
| Ingredients | 0.696 | 0.522 |
| Storage | 0.533 | 0.222 |
| Variants | 0.812 | 0.714 |
| Specifications | 0.580 | 0.595 |
| Weight | 0.800 | 0.947 |
| Dimensions | 0.071 | 0.462 |
| Nutrition | 0.000 | 0.627 |
| **Overall** | **0.587** | **0.635** |

This is the strict profile: own record and own pack only. The version that also shows sibling records scored 0.590 / 0.641, a gain too small to justify weaker evidence. Fields with few reference values, such as nutrition and dimensions, vary a lot between the two halves. The judge is a local model and its references were written by a model from the full record, so these numbers rank my own versions; they are not leaderboard scores.

## Run

```bash
pip install -r requirements.txt
ollama pull qwen3-vl:30b
# put the challenge files (Test_Masked.csv, unlabelled_data.csv, product_images/) in this folder

python run.py --no-llm                      # rules-only baseline
python run.py --recall --copy-short --no-variant-pass --image-side 1200 --max-images 6 \
    --no-transfer --evidence-gate --no-siblings --num-ctx 20480   # strict profile
```

On a 24 GB GPU, start `OLLAMA_NUM_PARALLEL=4 ollama serve` and add `--workers 4`. An OpenAI-compatible server such as vLLM also works (`--backend openai`).

## Repository

| Path | Content |
|---|---|
| `run.py`, `make_submission.py`, `ocr_images.py` | entry points |
| `src/` | parsing, retrieval, OCR, model client, evidence gate, merge |
| `evaluate_template.py` | quick proxy score on the 14 labelled rows |
| `experiments/` | benchmark, judge and calibration scripts |

The challenge data and photos are not included, because they belong to the organisers.
