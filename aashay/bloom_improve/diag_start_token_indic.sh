#!/bin/bash
# Experiment 0b (CPU only): start token </s> against <s> for Hindi, Marathi, Gujarati: frozen BLOOM-560m, the shipped adapters and the interim stage-1 adapter (trained with <s>).  Dev per-character perplexity.
# One JSON line per run -> results/bloom_start_token_diag_indic_dev.jsonl
cd "$(dirname "$0")/../train" || exit 1
PY=${AASHAY_PYTHON:-python3}; OUT=../results/bloom_start_token_diag_indic_dev.jsonl; : > "$OUT"
export OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run() {   # label lang adapter bos
  local label=$1 lang=$2 adapter=$3 bos=$4
  line=$($PY -I train_lm.py --eval-only --model bigscience/bloom-560m --adapter "$adapter" --langs "$lang" --device cpu --bos "$bos" 2>/dev/null | grep '^{')
  echo "{\"label\": \"$label\", \"lang\": \"$lang\", \"adapter\": \"$adapter\", \"bos\": \"${bos:-default}\", \"result\": $line}" >> "$OUT"; echo "done $label $lang bos=${bos:-default}"
}
for lang in hi mr gu; do
  for bos in "" "</s>"; do
    run frozen $lang none "$bos"; run shipped $lang ../../indic-generative-aac/backend/lm_adapters/$lang.pt "$bos"; run stage1_interim $lang ckpt/lm_indic_s1/best_dev.pt "$bos"
  done
done
echo ALL_DONE
