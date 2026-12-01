#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd $ROOT/aashay/bloom_improve
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
TR=../train/ckpt
${AASHAY_PYTHON:-python3} -I crossfit_score.py en dev --dir ../train/ckpt/crossfit/en_synth_all_AG --adapter $TR/bi2/r2_anchor_best_drop01/adapter_final.pt --sel ../train/ckpt/crossfit/en_synth_all_AG/sel_dev.npy --out lm_dev.npy --mem-frac 0.3 > ../train/logs/score_synthdev_plain.log 2>&1
${AASHAY_PYTHON:-python3} -I crossfit_score.py en dev --dir ../train/ckpt/crossfit/en_synth_all_AG --adapter $TR/synth_en/s5_r32/adapter_final.pt --sel ../train/ckpt/crossfit/en_synth_all_AG/sel_dev.npy --out lm_s5_dev.npy --mem-frac 0.3 > ../train/logs/score_synthdev_s5.log 2>&1
${AASHAY_PYTHON:-python3} -I crossfit_score.py en dev --dir ../train/ckpt/crossfit/en_synth_all_AG --model facebook/opt-350m --case auto --adapter $TR/bi2/o5_best_auto/adapter_final.pt --sel ../train/ckpt/crossfit/en_synth_all_AG/sel_dev.npy --out lm_opt_dev.npy --mem-frac 0.3 > ../train/logs/score_synthdev_opt.log 2>&1
