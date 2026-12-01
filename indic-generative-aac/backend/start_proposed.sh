#!/usr/bin/env bash
# Starts the AAC app (local Redis + backend + GUI at http://localhost:8000) with the PROPOSED models switched on.
# Everything here is opt-in: start_server.sh (no variables) is the unchanged default system, and every piece falls back automatically
#   ranker error -> fixed mixture 0.1*CPU + 0.9*LM  |  language model unavailable -> CPU order  |  v3 unavailable -> predictor_v2 -> legacy HMM  |  neural word-order solver unavailable -> n-gram solver -> legacy route.
# Models behind the switches (numbers: aashay/results/PROPOSED_VS_BASELINES.md):
#   next word : CPU stack v3 (English: + 259k OPT-generated messages)  ->  BLOOM-560m + one LoRA adapter per language  ->  learned re-ranker (2-layer network, numpy)
#   word order: constrained neural solver (BLOOM-560m + jumble adapter) -> n-gram re-ranking -> n-gram solver
#   AAC_DEVICE=cpu keeps the sentence generator (Qwen) and the speech engine on the CPU, so the next-word and word-order models can share a busy GPU.
set -euo pipefail
BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${AAC_PYTHON:-${AASHAY_PYTHON:-python3}}"
export AAC_PREDICTOR=v3
export AAC_LM_ADAPTERS="${AAC_LM_ADAPTERS:-$BACKEND_DIR/lm_adapters_proposed}"
export AAC_RANKERS="${AAC_RANKERS:-$BACKEND_DIR/rankers_proposed}"
export AAC_V3_SYNTH="${AAC_V3_SYNTH:-synth_all}"
export AAC_V3_GENERAL="${AAC_V3_GENERAL:-200000}"
export AAC_UNJUMBLE=v3
exec "$PYTHON_BIN" "$BACKEND_DIR/run_local.py" start
