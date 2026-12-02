# Data and metrics

## 📂 Data

AASHAY ships the small files the board needs and the word-order evaluation sets. It does not redistribute any text corpus. To evaluate on your own text, arrange it as described below (`<lang>` is `en`, `hi`, `mr` or `gu`).

### What is in the repository

```
indic-generative-aac/
├── backend/
│   ├── predictor_data/<lang>.txt         # One message per line; used by the next-word predictors
│   ├── board_concepts.json               # Board concepts and their labels
│   └── reference_audio/                  # Reference recording for the Gujarati voice
└── frontend/
    ├── demo/sentences.json               # Ready-made sentences for offline use
    ├── quick-pack.json                   # Quick phrases for offline use
    └── bliss/                            # Blissymbols (SVG) and their index
aashay/jumble/data/
├── <lang>_dev.jsonl · <lang>_test.jsonl  # Word-order evaluation sets
└── STATS.json                            # Item counts by language, split, difficulty and mode
```

| Language | Lines in `predictor_data` | Word-order development set | Word-order test set |
|---|---|---|---|
| English | 3,799 | 668 | 1,604 |
| Hindi | 5,450 | 1,017 | 1,996 |
| Marathi | 3,606 | 636 | 1,470 |
| Gujarati | 3,529 | 594 | 1,455 |

- 🗣️ **Offline pack:** 80 ready-made sentences (20 per language) and 16 quick phrases (4 per language).
- 🔣 **Symbols:** 6,551 Blissymbols, plus 312 added words linked to them by BCI-AV number.
- ⚠️ **Scores:** `predictor_data` serves the running board. It is built from all available messages, including ones that an evaluation keeps apart, so a score measured with it is too high. Measure on messages the predictor has not seen.
- 🧩 **Word-order items** are JSON lines with `lang`, `mode` (`word` or `chunk`), `tier`, `jumbled`, `gold`, `text` and `id`. The tiers follow the number of units: `tiny` (2), `basic` (3–5), `intermediate` (6–9) and `hard` (10 or more).
- 🏗️ **Training sets** for word order are not included. `aashay/jumble/make_jumble.py` makes them from your own text; the shuffling is deterministic, seeded by a hash of the sentence.
- 📜 **Licences:** source texts keep the licences of their original datasets. Check them before reuse.

### Bring your own data

```
<bundle>/
├── index/<lang>.idx                      # N-gram index built from the training text
└── data/<lang>/aac_train.txt             # Training messages, one per line
messages.txt                              # Evaluation messages, one per line
```

- 🧱 Build a bundle with `aashay/phone/build_bundle.py` (its header lists the options).
- ✏️ Write each message as Unicode NFC text with words separated by single spaces. Spaces and punctuation count as typing units, so normalise first.
- ▶️ Score it: `aashay ksr --bundle DIR --lang hi --file messages.txt`.
- 🔁 Optional helpers `aashay/data/mt_nllb.py` and `aashay/data/mt_back_to_en.py` translate training text between English and Hindi, Marathi and Gujarati with NLLB-200. The second can draw conversational text from IndicVoices. Neither corpus nor translations are included.

### Speech and symbols

- 🎙️ **Reference recording:** the Gujarati voice follows a clip from FLEURS (CC BY 4.0) in `backend/reference_audio/`. Hindi and Marathi use the prompt recording that comes with IndicF5, which is not included.
- 🔣 **Blissymbols:** used unmodified (CC BY-SA 4.0); see [`NOTICE.md`](../NOTICE.md).

## 📏 Metrics

### Keystroke savings rate (KSR@5)

KSR@5 = 100 × (L − P) / L

- **L** is the number of actions needed to type the messages in full: one per typing unit, spaces and punctuation included.
- **P** is the number of actions when the five best suggestions are shown after every typed unit.
- 👆 Choosing a suggestion is one action. It supplies the rest of the word and the following space. If the word is not among the five, the next unit is typed.
- 🧑 The person is assumed to be perfect: a correct suggestion is always chosen, rejected suggestions are not remembered, and choosing costs nothing extra.
- 🔤 A **unit** is one grapheme by default: a letter together with its vowel signs and joined conjunct consonants (an approximation, not the number of key presses of a given keyboard). `codepoint` counts one per character.
- 📊 L and P are summed over all messages before the ratio is taken. Higher is better; 0 means no saving.
- 🧪 KSR is a simulation. It does not show how much a person benefits.

`aashay ksr` prints `ksr5`, `literal_actions`, `prediction_actions` and `messages`.

### Word-order metrics

- ✅ **Exact match:** the proposed order equals the reference. The alternative-aware form also accepts any listed alternative.
- ✏️ **Normalised edit distance:** the edit distance between the two orders divided by the reference length; 0 means identical.
- 🧮 **Multiset violation:** a word was added, dropped or repeated. The solver must score zero here.
- 📉 Results are split by language, mode and difficulty tier. `aashay/jumble/eval_jumble.py` compares the solver with the unchanged order and a seeded random order, and gives a paired bootstrap interval (10,000 resamples).

### Mean Opinion Score (MOS)

- 🎧 **Definition:** the average of listeners' ratings of speech quality on a five-point scale (5 excellent, 4 good, 3 fair, 2 poor, 1 bad), as in the absolute category rating of ITU-T P.800.
- 📋 **Report** the number of listeners, the rating scale and a 95 % confidence interval, and the same sentences for every system compared.
- 🚫 **In this repository:** there are no listening-test scores and no MOS tool. `indic-generative-aac/tests/check_speech_intelligibility.py` is an automatic recognition check and, in its own words, not a human speech-quality or MOS test. MOS needs listeners.

## 🙏 Acknowledgements

This page builds on the keystroke-saving analysis of Higginbotham (1992) and the listening-test practice of ITU-T P.800. The speech uses F5-TTS and IndicF5, the Gujarati reference recording is from FLEURS, and the symbols are the Blissymbols of Blissymbolics Communication International. The optional data helpers use NLLB-200 and IndicVoices.

## 📚 References

- Higginbotham, D. J. 1992. Evaluation of keystroke savings across five assistive communication technologies. *Augmentative and Alternative Communication*, 8(4), 258–272. <https://doi.org/10.1080/07434619212331276303>
- ITU-T. 1996. *Recommendation P.800: Methods for subjective determination of transmission quality.* International Telecommunication Union. <https://www.itu.int/itu-t/recommendations/rec.aspx?rec=p.800>
- Chen, Y. et al. 2024. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching. arXiv:2410.06885.
- Praveen S V et al. 2025. IndicF5: High-Quality Text-to-Speech for Indian Languages. AI4Bharat. <https://github.com/AI4Bharat/IndicF5>
- Conneau, A. et al. 2022. FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. *IEEE Spoken Language Technology Workshop (SLT)*. <https://research.google/pubs/fleurs-few-shot-learning-evaluation-of-universal-representations-of-speech/>
- Javed, T. et al. 2024. IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages. *Findings of the Association for Computational Linguistics: ACL 2024*, 10740–10782. <https://aclanthology.org/2024.findings-acl.639>
- NLLB Team. 2022. No Language Left Behind: Scaling Human-Centered Machine Translation. Meta AI. <https://ai.meta.com/research/publications/no-language-left-behind-scaling-human-centered-machine-translation/>
- Bliss, C. K. 1949. *Semantography.*
- Blissymbolics Communication International. Blissymbols. <https://www.blissymbolics.org/>
- W3C. AAC Symbol Registry. <https://www.w3.org/TR/aac-registry/>
