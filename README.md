<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/aashay-hero-dark-v2.svg">
    <img src="assets/brand/aashay-hero-light-v2.svg" alt="AASHAY: Augmentative Alternative System for Indic Languages" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#-quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#-python-api">Python API</a> &nbsp;·&nbsp;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &nbsp;·&nbsp;
  <a href="docs/API.md">REST API</a> &nbsp;·&nbsp;
  <a href="MODELS.md">Models</a> &nbsp;·&nbsp;
  <a href="LICENSE">License</a>
</p>

<img align="left" width="112" src="assets/brand/aashay-loader-v2.gif" alt="AASHAY">

**An open AAC board for Hindi, Marathi and Gujarati.**<br>
👆 choose words &nbsp;→&nbsp; 🔮 get suggestions &nbsp;→&nbsp; ✅ check the sentence &nbsp;→&nbsp; 🔊 speak it

[![License](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/docker-compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![Languages](https://img.shields.io/badge/languages-hi%20%C2%B7%20mr%20%C2%B7%20gu-08745D?style=flat-square)
![Access](https://img.shields.io/badge/access-tap%20%C2%B7%20scan%20%C2%B7%20dwell-111B2E?style=flat-square)

<br clear="left">

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/concept-strip.png">
    <img src="assets/readme/concept-strip.gif" width="860" alt="Bliss symbols for I, want and water become one sentence in Hindi, Marathi and Gujarati">
  </picture>
</p>

---

## 🌟 Highlights

- 🇮🇳 **3 Indic languages** — Hindi · Marathi · Gujarati, each with its own script, font and voice (+ an English board)
- 🔮 **Next-word prediction** — works on CPU; a language model makes it better
- 🔀 **Word-order repair** — scrambled words → the most likely sentence
- ✅ **Checked sentences** — yes / no is never lost; nothing is spoken by surprise
- 🔊 **Local speech** — IndicF5 voice, personal voice upload, repeat words replay in ≈ 10 ms
- ♿ **Any way to choose** — tap · switch scanning · dwell · adjustable timing
- 🔣 **Bliss symbols** — 6,551 symbols, 312 added words, emoji fallback
- 📴 **Offline pack** — pre-generated phrases and saved audio
- 🔒 **Private** — your own Redis, no analytics, no default account

## 🏆 Key contributions

1. 🧭 **Open AAC for three Indic languages**: board, symbols, voices and typing in one free system.
2. ✅ **Concept → checked sentence**: chosen concepts and polarity are verified before anything is spoken.
3. 🔮 **Prediction that never breaks**: count models → language-model re-ranking → learned re-ranker; every layer falls back to the one below.
4. 🔀 **Word-order solver** for scrambled input (n-gram beam search, CPU only).
5. ⚡ **Latency by design**: server cache + browser store + background download that always yields to the person (HTTP 429).
6. ♿ **Switch access built in**: scanning, two-switch mode, dwell, timing, word-type colours.
7. 🔣 **Grounded symbols**: Bliss symbols linked to W3C AAC Registry (BCI-AV) numbers.
8. 🧪 **Reproducible and deployable**: research core, Python client, REST API, Docker, tests.

## 🧩 How it works

```mermaid
flowchart LR
    A["👆 Person<br/>tap · scan · dwell"] --> B["🧩 Board<br/>words + Bliss symbols"]
    B --> C["🔮 Next-word<br/>prediction"]
    B --> D["🔀 Word-order<br/>solver"]
    B --> E["✅ Sentence<br/>+ semantic check"]
    E --> F["🔊 Speech<br/>+ caches"]
    C --> B
    D --> B
```

## 🖼️ Screenshots

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/gallery-dark.png">
    <img src="assets/readme/gallery-light.png" width="900" alt="The AASHAY board on a laptop and a phone: chosen words, the checked sentence and the colour-grouped core page">
  </picture>
</p>

<sub>Hindi shown. Core page: words of one colour form one block (answers · pronouns · verbs · describing words).</sub>

## 🚀 Quick start

**🐳 Docker**

```bash
docker compose up --build          # → http://localhost:8000
```

**💻 Local**

```bash
pip install -r requirements.txt
bash indic-generative-aac/scripts/setup_personal_storage.sh   # local Redis (or set AAC_REDIS_URL)
python3 indic-generative-aac/backend/run_local.py start       # → http://localhost:8000
```

Open **`/signup`** and create an account. There is no default account.

> 🧠 Sentence generation and speech need the models in [`MODELS.md`](MODELS.md). Prediction and word order work without them.

## 🐍 Python API

```python
# pip install -e aashay        (standard library only)
from aashay_lm.client import AashayClient

c = AashayClient("http://localhost:8000")
c.sign_in("my-username", "my-password")                 # or AASHAY_USER / AASHAY_PASSWORD

c.predict_next(["मुझे"], "hi")                          # next words: ['पानी', 'चाहिए', ...]
c.unjumble(["पानी", "चाहिए", "मुझे"], "hi")["words"]    # word order: ['मुझे', 'पानी', 'चाहिए']
c.speak("पानी चाहिए", "hi", path="water.wav")           # speech; repeats come from the cache
```

<details>
<summary>🔌 <b>REST API</b></summary>

| Method · path | What |
|---|---|
| `GET /api/health` | status (no sign-in) |
| `POST /api/auth/signup` · `/api/auth/login` | accounts |
| `POST /predict_next` | next-word suggestions |
| `POST /api/unjumble` | word order |
| `POST /generate` | checked sentence from concepts |
| `POST /api/tts` | speech (`priority: "low"` for background downloads) |
| `GET` · `DELETE /api/audio-cache` | audio cache |

Examples: [`docs/API.md`](docs/API.md). Interactive pages: `/docs`.
</details>

<details>
<summary>⚙️ <b>Configuration</b></summary>

| Variable | Meaning |
|---|---|
| `PORT` | server port (default 8000) |
| `AAC_REDIS_URL` | Redis for accounts and personal lists |
| `AAC_DEVICE` · `AAC_TTS_DEVICE` | `cpu` or `cuda` for the sentence model and for speech |
| `AAC_PREDICTOR=v3` · `AAC_UNJUMBLE=v3` | opt in to the third-generation predictor and solver |
| `AAC_LM_ADAPTERS` · `AAC_RANKERS` | language-model adapters and learned re-rankers |
| `AAC_AUDIO_CACHE_MAX` | clips kept in the server cache (default 30000) |
| `AAC_DEMO_USERNAME` · `AAC_DEMO_PASSWORD` | optional private test account (set both, or neither) |
| `OPENAI_API_KEY` | optional, picture generation (can also be set in Settings) |
</details>

<details>
<summary>📁 <b>Repository layout</b></summary>

```
.
├── README.md  LICENSE  NOTICE.md  MODELS.md  REPRODUCE.md
├── Dockerfile  docker-compose.yml  requirements.txt
├── assets/            brand kit + README figures
├── docs/              ARCHITECTURE · API · ACCOUNTS · UI_REDESIGN
├── examples/          quickstart.py
├── indic-generative-aac/
│   ├── backend/       FastAPI: accounts, prediction, word order, sentences, speech
│   ├── frontend/      board, account pages, styles, fonts, Bliss symbols
│   ├── scripts/       icons, headless page checks, layout rollback
│   └── tests/         backend tests (no server needed)
├── aashay/            dependency-free core, jumble search, tools, training scripts, tests
└── scripts/           fetch_pretrained_models.py · check_release.py
```
</details>

<details>
<summary>🧪 <b>Tests and checks</b></summary>

```bash
python3 -I aashay/tests/run_all.py                              # research core + client, CPU, seconds
python3 -I indic-generative-aac/tests/test_audio_cache_limits.py
python3 scripts/check_release.py                                # secrets, personal paths, oversized files
```
Full steps: [`REPRODUCE.md`](REPRODUCE.md).
</details>

## ⚠️ Limitations

- 🧪 Research prototype, not a medical device.
- 🗣️ Hindi, Marathi and Gujarati labels were prepared with machine help and still need review by native speakers and AAC professionals.
- 🔊 Synthetic speech can mispronounce, so the sentence is always shown before it is spoken.

## 📄 License

**CC BY-NC-SA 4.0**, see [`LICENSE`](LICENSE). Third-party models, fonts and symbols keep their own licences: [`NOTICE.md`](NOTICE.md).
Blissymbols © Blissymbolics Communication International (BCI), CC BY-SA 4.0.
