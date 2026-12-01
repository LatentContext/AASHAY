#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# runs the stackers as soon as all scores of a language (or of the OPT control) exist; CPU only, cores 8-13
cd $ROOT/aashay/bloom_improve
waitfor() { until [ -f "$1" ]; do sleep 20; done; }
for l in hi mr gu; do
  for t in cf0 cf1 cf2 cf3 cf4 dev; do waitfor ../train/ckpt/crossfit/$l/lm_$t.npy.json; done
  OMP_NUM_THREADS=6 taskset -c 8-13 ${AASHAY_PYTHON:-python3} -I crossfit_stack.py $l --sets cpu50,a50 --kinds hgb,mlp --gammas 0,0.5 --iters 200 --mlp-epochs 20 > ../train/logs/crossfit_stack_$l.log 2>&1
done
for t in cf0 cf1 cf2 cf3 cf4 dev; do waitfor ../train/ckpt/crossfit/en/lm_opt_$t.npy.json; done
OMP_NUM_THREADS=6 taskset -c 8-13 ${AASHAY_PYTHON:-python3} -I crossfit_stack.py en --lm lm_opt --tag _opt --sets cpu50,a50 --kinds hgb,mlp --gammas 0,0.5 --iters 200 --mlp-epochs 20 > ../train/logs/crossfit_stack_en_opt.log 2>&1
