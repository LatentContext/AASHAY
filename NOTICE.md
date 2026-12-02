# Third-party components

The project's own code, documentation and artefacts are under CC BY-NC-SA 4.0 (`LICENSE`). Everything below keeps the licence its
authors chose; check the upstream project for the current terms before redistributing.

| Component | Used for | Licence |
|---|---|---|
| React, ReactDOM, Babel standalone (`frontend/vendor/`) | the board runs in the browser without a build step | MIT |
| Noto Sans, Noto Sans Devanagari, Noto Sans Gujarati (`frontend/fonts/`, WOFF2 subsets) | text in the three scripts | SIL Open Font License 1.1 (`frontend/fonts/LICENSE-NOTO.txt`) |
| Blissymbols (`frontend/bliss/`), symbol numbers of the W3C AAC Registry | symbols on the board | CC BY-SA 4.0, credit to Blissymbolics Communication International; used unmodified |
| FastAPI, Uvicorn, Pydantic | application server | MIT / BSD-3-Clause |
| Redis (server), redis-py | accounts and personal lists | BSD-3-Clause / MIT |
| PyTorch, Transformers, Tokenizers, Safetensors, Accelerate | language models | BSD-3-Clause / Apache-2.0 |
| bigscience/bloom-560m | base language model that the adapters modify | BigScience RAIL licence |
| Qwen/Qwen2.5-0.5B-Instruct | sentence generator | Apache-2.0 |
| ai4bharat/IndicF5 | speech synthesis for Hindi, Marathi and Gujarati | MIT as listed on its model page (the page asks you to accept access terms; check it for current terms) |
| F5-TTS (SWivid/F5-TTS) | English speech synthesis and the base of IndicF5 | code MIT; the released English weights (`F5TTS_Base`) CC-BY-NC, because of their training data |
| charactr/vocos-mel-24khz | vocoder | MIT |
| Whisper (large-v3-turbo) | optional speech input | MIT |
| `indic-generative-aac/backend/reference_audio/` | one short reference voice clip per language used for synthesis | the licence of the public recording it comes from (see the README in that folder) |

`indic-generative-aac/frontend/speech/` holds short speech samples for the welcome page: the sentences "I want water" and "I want food" in English, Hindi, Marathi and Gujarati, and the single words and the checked sentences of the two walk-through examples (English and Hindi). They were made with the models listed above (F5-TTS for English, IndicF5 for the others), so the terms of those models apply; the Gujarati voice follows the FLEURS clip described in the README of `reference_audio/`.

`assets/readme/concept-strip.png` shows three of these Bliss symbols unmodified (credit printed in the image); `assets/readme/gallery-*.png` are screenshots of the application.

Model weights are never stored in this repository (`MODELS.md`).
