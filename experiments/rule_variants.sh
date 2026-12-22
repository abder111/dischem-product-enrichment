#!/bin/bash
# stricter versions of config H, built from cached answers (no model calls)
B="--recall --no-variant-pass --image-side 1200 --max-images 6 --no-transfer --evidence-gate --no-siblings --num-ctx 20480 --model qwen3-vl:30b --input bench/input.csv --cache-dir cache/bench_q3vl_own"
python3 run.py $B --copy-short --out bench/_chk.csv | tail -1 && cmp bench/_chk.csv bench/H_q3vl_own.csv && echo BENCH_REPRODUCED
python3 run.py $B --out bench/I_nocopy.csv | tail -1
python3 run.py $B --copy-short --explicit-weight --out bench/J_weight.csv | tail -1
python3 run.py $B --copy-short --no-pack-default --out bench/K_nopack.csv | tail -1
python3 run.py $B --explicit-weight --no-pack-default --out bench/L_all3.csv | tail -1
