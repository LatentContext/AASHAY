#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd $ROOT/aashay/bloom_improve
until [ -f ../train/ckpt/crossfit/hi/lm_cf2.npy.json ]; do sleep 20; done
# wait until the other (mr) stacker of chain_stack.sh is done to avoid oversubscribing cores 8-13
while pgrep -f "[c]rossfit_stack.py mr" > /dev/null; do sleep 20; done
OMP_NUM_THREADS=6 taskset -c 8-13 ${AASHAY_PYTHON:-python3} -I crossfit_stack.py hi --sets cpu50,a50 --kinds hgb,mlp --gammas 0,0.5 --iters 200 --mlp-epochs 20 > ../train/logs/crossfit_stack_hi.log 2>&1
