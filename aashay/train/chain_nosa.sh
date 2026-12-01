#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd $ROOT/aashay/bloom_improve
until [ -f ../results/crossfit_stack_gu.json ]; do sleep 15; done
OMP_NUM_THREADS=6 taskset -c 8-13 ${AASHAY_PYTHON:-python3} -I crossfit_final.py en eval --tag dev --views lm=lm_dev.npy --train-views lm=lm --train-splits cf0,cf1,cf2,cf3,cf4 --force-set cpu50 --force-kind mlp --no-sa --save-ranker ../train/ckpt/rankers/en_dev_nosa.npz --out ../results/crossfit_final_en_dev_nosa.json > ../train/logs/crossfit_final_en_dev_nosa.log 2>&1
