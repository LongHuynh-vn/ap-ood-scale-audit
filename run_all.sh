#!/usr/bin/env bash
# End-to-end reproduction script for ap-ood-scale-audit.
# Requires .venv set up per README.md (requirements.txt + ml-jku/ap-ood at 50dd0ba).
# Set DEVICE=mps (Apple Silicon) or DEVICE=cpu (default: auto).

set -euo pipefail

cd "$(dirname "$0")"
DEVICE="${DEVICE:-auto}"
PY=(nice -n 10 env OMP_NUM_THREADS=3 .venv/bin/python)

run_resumable() {
  local out
  while true; do
    out=$("${PY[@]}" "$@" 2>&1 | tee /dev/stderr)
    if [[ "$out" != *"run again to continue"* ]]; then
      break
    fi
  done
}

# 1. Data, embeddings and the optimizer ladder
"${PY[@]}" src/data.py
for S in cal xsum_test cnn_test dm_test; do
  run_resumable src/embed.py --manifest "cache/manifest/${S}.jsonl" --max-len 192 --batch-docs 32 --device "$DEVICE" --out "cache/emb/L192/${S}"
  run_resumable src/embed.py --manifest "cache/manifest/${S}.jsonl" --max-len 512 --batch-docs 16 --device "$DEVICE" --out "cache/emb/L512/${S}"
done
run_resumable src/embed.py --manifest cache/manifest/train.jsonl --max-len 192 --batch-docs 32 --limit 1200 --device "$DEVICE" --out cache/emb/L192/train
run_resumable src/embed.py --manifest cache/manifest/train.jsonl --max-len 512 --batch-docs 16 --device "$DEVICE" --out cache/emb/L512/train

"${PY[@]}" src/check_padded.py compare --max-len 192 --batch 64 --batches 3 --out results/ladder/padded_check_L192.json
"${PY[@]}" src/check_padded.py compare --max-len 512 --batch 16 --batches 2 --out results/ladder/padded_check_L512.json

run_resumable src/fit.py --rung R0 --arms A B C --seeds 0 1 2 --device "$DEVICE" --maha
for R in R1 R2 R3; do
  run_resumable src/fit.py --rung "$R" --arms A B C --seeds 0 1 2 --device "$DEVICE" --padded --maha
done
run_resumable src/fit.py --rung R4 --arms A B C --seeds 0 1 2 --batch 192 --device cpu --padded --maha
run_resumable src/fit.py --rung R3 --label R3epoch --sampler epoch --arms A B --seeds 0 1 2 --device "$DEVICE" --padded
run_resumable src/fit.py --rung R3 --label R3cpu --arms B --seeds 0 --device cpu --padded
"${PY[@]}" src/ladder_stats.py

# 2. Quote test, placebos, attribution and summary check
"${PY[@]}" src/variants.py
"${PY[@]}" src/cue_stats.py
for L in 192 512; do
  for V in cnn_test_rep dm_test_rep cnn_test_rep_s2d dm_test_rep_s2d dm_test_rep_s2d_fold xsum_test_d2s \
           xsum_test_dcurly xsum_test_scurly xsum_test_nomarks xsum_test_semi xsum_test_semi_doc; do
    run_resumable src/embed.py --manifest "cache/manifest/variants/${V}.L${L}.jsonl" --max-len "$L" --device "$DEVICE" --out "cache/emb/L${L}/variants/${V}"
  done
done
OMP_NUM_THREADS=1 .venv/bin/python src/score_variants.py --rung R0
for R in R1 R2 R3 R4; do
  "${PY[@]}" src/score_variants.py --rung "$R" --batch-docs 4
done
for R in R0 R1 R2 R3 R4; do
  "${PY[@]}" src/attribution.py --rung "$R"
done
run_resumable src/summary_check.py generate --device cpu --batch-docs 1
"${PY[@]}" src/summary_check.py report

# 3. Outlier-exposure contrast and final quote summary
"${PY[@]}" src/oe_contrast.py manifest --n 3000
run_resumable src/embed.py --manifest cache/manifest/c4_aux.jsonl --max-len 512 --device "$DEVICE" --out cache/emb/L512/c4_aux
run_resumable src/oe_contrast.py fit --rung R3 --device "$DEVICE"
"${PY[@]}" src/score_variants.py --rung R3 --detector-dir cache/detectors_oe/R3 --arms OE --out-name R3oe --batch-docs 4
run_resumable src/embed.py --manifest cache/manifest/c4_aux.jsonl --max-len 192 --batch-docs 32 --device "$DEVICE" --out cache/emb/L192/c4_aux
run_resumable src/oe_contrast.py fit --rung R0 --device "$DEVICE"
"${PY[@]}" src/score_variants.py --rung R0 --detector-dir cache/detectors_oe/R0 --arms OE --out-name R0oe
"${PY[@]}" src/quote_stats.py

# 4. Final offline spot check
python3 src/spot_check.py
