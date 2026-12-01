# Running and re-running AASHAY

## 1. Environment
Linux, Python 3.10. Everything runs on CPU; a GPU only makes speech and the language-model steps faster
(`aashay/requirements-lock.txt` pins the versions of the reference environment).
```
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
export AASHAY_PYTHON=$(which python3)        # the helper scripts use this interpreter
```

## 2. Models (optional, see MODELS.md)
```
python3 scripts/fetch_pretrained_models.py
```
Speech needs the IndicF5 checkpoint (`INDICF5_LOCAL_SETUP.md`); speech input needs Whisper-turbo in `.runtime/asr/whisper-turbo`.

## 3. Tests
```
python3 -I aashay/tests/run_all.py                                   # research tests, CPU, a few seconds
python3 -I indic-generative-aac/tests/test_audio_cache_limits.py     # server audio-cache limits
python3 -I aashay/tools/make_vocabulary_extra.py --check             # vocabulary and symbol files agree
python3 scripts/check_release.py                                     # secrets, personal paths, addresses, oversized files
```

## 4. Run the application (http://localhost:8000)
Accounts and personal lists need Redis: `bash indic-generative-aac/scripts/setup_personal_storage.sh` then
`python3 indic-generative-aac/backend/run_local.py start`, or point `AAC_REDIS_URL` at your own server, or use Docker:
```
docker compose up --build
```
Create an account on `/signup`; there is no default account (`docs/ACCOUNTS.md`). Switches are listed in the README (Configuration).
Every piece falls back on its own: ranker error → fixed mixture; language model unavailable → count-model order; v3 unavailable → predictor v2 → HMM.

## 5. Adapters and word-order data
Adapter training and the evaluation helpers are in `aashay/train/` (`train_lm.py`, `train_jumble*.py`, job queue `run_queue.py`) and
`aashay/bloom_improve/` (shortlists from the count model: `crossfit_build.py`, then `crossfit_final.py LANG select`). Each script's header
documents its arguments; word scoring is defined once in `aashay/lm_scoring/lmscore.py`. Word-order data are generated deterministically
by `aashay/jumble/make_jumble.py` (hash-seeded). Comparisons with other published systems are not part of this repository.

## 6. Symbols and vocabulary
`aashay/tools/make_vocabulary_extra.py` builds `frontend/vocabulary-extra.js` from `aashay/tools/vocabulary-extra-source.tsv`
(each word tied to a Bliss symbol by its BCI-AV number); `--check` verifies that the files match the table.
