#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd $ROOT/aashay/bloom_improve
until grep -q "all scoring jobs finished" ../train/logs/crossfit_driver3.log; do sleep 20; done
${AASHAY_PYTHON:-python3} -I crossfit_driver.py --langs hi,mr,gu --splits dev --full-dir $ROOT/aashay/train/ckpt/lm_adapters_v3 --tag _new --max-parallel 1 --need-gb 4.5 --stop-file /nonexistent_stop_new > ../train/logs/crossfit_driver_new.log 2>&1
${AASHAY_PYTHON:-python3} -I crossfit_driver.py --langs hi,mr,gu --splits dev --full-dir $ROOT/indic-generative-aac/backend/lm_adapters --tag _shipped --max-parallel 1 --need-gb 4.5 --stop-file /nonexistent_stop_shipped > ../train/logs/crossfit_driver_shipped.log 2>&1
