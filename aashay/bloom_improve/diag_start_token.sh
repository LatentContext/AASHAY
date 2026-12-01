#!/bin/bash
# Experiment 0 (CPU only, no GPU needed): does the start token / casing change the English dev perplexity of BLOOM-560m (and OPT-350m for reference)?
# Dev set = aashay/data/corpora/en/dev.txt (335 sentences), per-character perplexity as in train_lm.py (the metric the adapters were selected with).  One JSON line per run -> results/bloom_start_token_diag_dev.jsonl
cd "$(dirname "$0")/../train" || exit 1
PY=${AASHAY_PYTHON:-python3}; OUT=../results/bloom_start_token_diag_dev.jsonl; : > "$OUT"
export OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SHIPPED=../../indic-generative-aac/backend/lm_adapters/en.pt; CTRL=ckpt/lm_en_ctrl/adapter_final.pt; NEW=ckpt/lm_en_s2/adapter_final.pt
run() {   # label model adapter bos case
  local label=$1 model=$2 adapter=$3 bos=$4 case=$5
  line=$($PY -I train_lm.py --eval-only --model "$model" --adapter "$adapter" --langs en --device cpu --bos "$bos" --case "$case" 2>/dev/null | grep '^{')
  echo "{\"label\": \"$label\", \"model\": \"$model\", \"adapter\": \"$adapter\", \"bos\": \"${bos:-default}\", \"case\": \"$case\", \"result\": $line}" >> "$OUT"; echo "done $label bos=${bos:-default} case=$case"
}
for case in lower auto; do for bos in "" "</s>" $'\n'; do run bloom_frozen bigscience/bloom-560m none "$bos" $case; done; done
for bos in "" "</s>"; do
  run bloom_shipped bigscience/bloom-560m $SHIPPED "$bos" lower; run bloom_ctrl bigscience/bloom-560m $CTRL "$bos" lower; run bloom_new bigscience/bloom-560m $NEW "$bos" lower
done
for case in lower auto; do run opt350_frozen facebook/opt-350m none "" $case; done
echo ALL_DONE
