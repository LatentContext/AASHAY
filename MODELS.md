# Models and data

Nothing heavy is stored in this repository. Prediction and word order run with no model download at all (count models and the small
learned re-rankers in `indic-generative-aac/backend/rankers_proposed/`); sentence generation and speech need the models below.

## 1. Public pretrained models (fetched at pinned revisions)

```
python3 scripts/fetch_pretrained_models.py            # runtime set, about 3.5 GB, into ./pretrained
python3 scripts/fetch_pretrained_models.py --all      # also the models used as controls in the experiments
```

| Model | Role | Licence |
|---|---|---|
| bigscience/bloom-560m | base language model for the re-ranking adapters | BigScience RAIL |
| facebook/opt-350m | English control model | OPT licence (research) |
| Qwen/Qwen2.5-0.5B-Instruct | sentence generator | Apache-2.0 |
| charactr/vocos-mel-24khz | vocoder of the speech engine | MIT |
| ai4bharat/IndicF5 | speech engine for Hindi, Marathi, Gujarati (`INDICF5_LOCAL_SETUP.md`) | MIT as listed on its model page |
| SWivid/F5-TTS (`F5TTS_Base`) | English speech (`.runtime/models/f5-english/F5TTS_Base`) | code MIT, weights CC-BY-NC |
| openai/whisper-large-v3-turbo | optional speech input | MIT |

## 2. Adapters trained for this project (not in this repository)

| Path the code expects | What |
|---|---|
| `indic-generative-aac/backend/lm_adapters_proposed/{en,hi,mr,gu}.pt` | LoRA adapters on BLOOM-560m for next-word re-ranking (about 50 MB each) |
| `indic-generative-aac/backend/rankers_proposed/*.npz` | learned re-rankers (small; **included**) |
| `indic-generative-aac/backend/lm_adapters_v3/jumble_run*.pt` | adapters of the word-order solver |

They are produced by the scripts in `aashay/train/` and `aashay/bloom_improve/` (see `REPRODUCE.md`). Without them every layer
falls back to the count-model order, so the application stays usable.

## 3. Data

No corpus is redistributed. `aashay/data/` holds the scripts that build the training and evaluation files from public sources the
person running them has obtained, and `indic-generative-aac/backend/predictor_data/` holds the small word lists the predictors load.
