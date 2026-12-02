<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/aashay-hero-dark-v2.svg">
    <img src="assets/brand/aashay-hero-light-v2.svg" alt="AASHAY: Augmentative Alternative System for Indic Languages" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#-quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#-architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#-python-api-and-command-line">Python API</a> &nbsp;·&nbsp;
  <a href="#-rest-api">REST API</a> &nbsp;·&nbsp;
  <a href="#-docker-in-detail">Docker</a> &nbsp;·&nbsp;
  <a href="#-troubleshooting">Troubleshooting</a> &nbsp;·&nbsp;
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

1. 🧭 **Open AAC for three Indic languages** — board, Bliss symbols, voices and typing in one free system.
   - 📍 `indic-generative-aac/`
2. ✅ **Concept → checked sentence** — the chosen concepts and their polarity (yes / no) are verified before anything is spoken; the person always sees the sentence first.
   - 📍 `backend/pipeline.py` · `semantic.py` · `templates.py`
3. 🔮 **Prediction that never breaks** — count models → language-model re-ranking (top 50) → learned re-ranker; every layer falls back to the one below.
   - 📍 `backend/predictor_v2.py` · `predictor_v3.py` · `lm_rerank.py` · `aashay/aashay_lm/`
4. 🔀 **Word-order solver** — beam search over orderings that keep exactly the chosen words, scored by n-grams (and an optional adapter).
   - 📍 `backend/unjumble_v3.py` · `aashay/aashay_lm/jumble.py`
5. ⚡ **Latency by design** — server audio cache + browser clip store + a background download that always yields to the person (HTTP 429); a repeated word replays in ≈ 10 ms, a new one takes ≈ 3.5 s on a 12 GB GPU.
   - 📍 `backend/audio_cache.py` · `frontend/offline-speech.js`
6. ♿ **Switch access built in** — group → row → button scanning with one or two switches, dwell, timing, word-type colours, 44 px targets.
   - 📍 `frontend/aac-access.js`
7. 🔣 **Grounded symbols** — 6,551 Bliss SVGs; 312 added words linked to the W3C AAC Registry (BCI-AV) numbers.
   - 📍 `frontend/bliss/` · `frontend/vocabulary-extra.js` · `aashay/tools/`
8. 🧪 **Reproducible and deployable** — dependency-free research core, Python client, installable package, REST API, Docker, tests.
   - 📍 `aashay/` · `examples/` · `Dockerfile`

## 🧩 Architecture

<p align="center">
  <img src="assets/readme/architecture.png" width="900" alt="Architecture: the browser talks JSON to five endpoints behind an account gate; each endpoint uses its own optional models and stores">
</p>

<p align="center"><sub><b>Architecture.</b> The browser holds the board, the ways to choose and a local store. Every request passes the account gate and reaches one of four endpoints (prediction, word order, sentences, speech). Each endpoint has its own optional models, so a missing model never stops the board.</sub></p>

| | Component | What it does | Where |
|---|---|---|---|
| 🧩 | **Board and interface** | React page served as static files: word tiles, sentence strip, My Words, quick phrases, account pages | `indic-generative-aac/frontend/` |
| 🔐 | **Accounts and storage** | local accounts, optional Google sign-in, cookie sessions, personal lists, personal voices (Redis) | `backend/personal_service.py` · `local_accounts.py` · `voice_profiles.py` |
| 🔮 | **Next-word prediction** | count models, suffix index, optional adapters and learned re-ranker | `backend/predictor_v2.py` · `predictor_v3.py` · `lm_rerank.py` |
| 🔀 | **Word-order solver** | orders scrambled chips | `backend/unjumble_v3.py` · `word_order.py` |
| ✅ | **Sentences and semantic gate** | concepts → templates / small instruction model → check | `backend/pipeline.py` · `semantic.py` · `templates.py` · `llm.py` |
| 🔊 | **Speech and caches** | IndicF5 synthesis, personal voices, audio cache, browser store | `backend/tts.py` · `audio_cache.py` · `frontend/offline-speech.js` |
| ♿ | **Access layer** | scanning, dwell, Access settings panel | `frontend/aac-access.js` |
| 🐍 | **Core, client and CLI** | suffix index, keystroke-saving harness, jumble search, Python client | `aashay/aashay_lm/` |

## 🔍 How it works

### 🔮 Next-word prediction
- 1️⃣ **Count models** propose a shortlist: word and character n-grams and a suffix index with a context cap. CPU only. The original HMM path is still selectable with `AAC_PREDICTOR=legacy` (its model file is not included).
- 2️⃣ An optional **language model** (default `bigscience/bloom-560m`) with a per-language **LoRA adapter** scores the top 50 candidates (`AAC_LM_K`). The final order is a fixed mixture (0.1 × count model + 0.9 × language model, `AAC_LM_W`) or, in the opt-in v3 stack, a small **learned re-ranker** (numpy, included in `rankers_proposed/`). This layer needs a CUDA GPU and the adapters listed in [`MODELS.md`](MODELS.md), which are not part of this repository.
- 3️⃣ **Fallbacks:** ranker error → fixed mixture · language model unavailable → count-model order · v3 unavailable → v2 → original HMM · neural word-order solver unavailable → n-gram solver.
- 🧠 The board also learns the person's own words and phrases (`predictor_v2.Personal`).

### 🔀 Word-order repair
- The chips in the sentence strip (up to 24) are ordered by a beam search over **permutations that keep exactly the same words**: none added, dropped or repeated.
- Count-model beam of 32; with an adapter, a neural beam of 8 proposes 4 candidates that are re-scored with the n-gram model.
- A sentence that is already in order is kept unless the new order is clearly better (`AAC_UNJUMBLE_KEEP_DELTA`).
- Opt in with `AAC_UNJUMBLE=v3`; the default solver stays available.

### ✅ Checked sentences
- Every tile carries a **concept id**; a request holds the concepts, the act (request, question, …) and the **polarity**.
- Deterministic **templates** per language come first; a small instruction model can rephrase when it is loaded.
- A **semantic gate** compares the sentence with the selection, including yes / no. It is a heuristic, not a proof. When a sentence cannot be built, a labelled literal preview of the chosen symbols is shown.
- **Nothing is spoken until the person chooses it:** Speak uses the visible text only.

### 🔊 Speech and caches
- **IndicF5** speaks Hindi, Marathi and Gujarati and the English-trained **F5-TTS** speaks English, each conditioned on a short reference recording (a Gujarati clip from FLEURS is bundled; Hindi and Marathi use the prompt recording that comes with IndicF5, see `INDICF5_LOCAL_SETUP.md`). A **personal voice** can be uploaded per account and language.
- **Three layers:** server audio cache (≤ 30,000 clips, least recently used dropped first) → browser store (IndexedDB) → background download of the words on screen while the person is idle.
- The background download uses `priority: "low"`; the server refuses it (HTTP 429) while the person's own speech is running.
- A saved clip is replayed only for the voice that made it; changing the personal voice drops that language's generated clips.
- If synthesis fails the board shows the error; it does not switch to the browser's own voice.

### 📴 Offline
- A service worker caches the public pack; **Set up offline phrases** copies 80 pre-generated sentences (20 per language) and 16 quick phrases (4 per language) into the browser store.
- Offline mode uses checked templates and saved audio; new speech needs Online mode, and the board says so.

## ♿ Ways to choose a button

| Mode | How it works | Keys · timing |
|---|---|---|
| 👆 **Tap or click** | the default | — |
| 🔁 **Switch scanning** | highlights **groups**, then **rows**, then **buttons**; the chosen button is pressed and scanning restarts from the top | one switch: auto-advance, scan speed 0.8 · 1.2 · 1.6 · 2.2 · 3 s (default 1.2 s), `Space` or `Enter` chooses |
| 🔀 **Two switches** | one switch moves, the other chooses | `Space` moves · `Enter` chooses · `Esc` back to the top |
| ⏱️ **Dwell** | hold the pointer still on a button; move off and back to press it again | dwell time 0.6 · 1 · 1.5 · 2 · 3 s (default 1 s) |
| 🎨 **Word-type colours** | on or off | green actions · orange things and places · blue describing words · yellow people · pink social words · red no and urgent |

- 🛡️ A held switch counts once (tremor guard); an optional tap guard ignores accidental touches.
- 🔎 Text size 85 – 150 %, night mode, grayscale, high contrast, playback speed, comfort profiles (standard · calm · focus · large), animation on / off and speed.
- 🎯 Suggestion, category and composer buttons are at least 44 px high; icon buttons carry a name for screen readers and a tooltip.

| Header button | What it opens |
|---|---|
| language letter (A · अ · ગ · म) | the language list |
| Wi-Fi | **Communication mode**: online / offline, offline phrases, saving options |
| pin | **My Words**: your own words, phrases and pictures |
| speaker | toggle: speak each word as soon as it is chosen |
| figure | **Accessibility options**: text size, day / night mode, grayscale, high contrast, speech speed |
| pointer | **Access settings**: tap · scanning · dwell · timing · colours |
| gear | **Preferences** (three tabs): layout, button colours, symbol appearance, animation · **Voice controls** · **History** |

## 📸 Screenshots

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/gallery-dark.png">
    <img src="assets/readme/gallery-light.png" width="900" alt="The AASHAY board on a laptop and a phone: chosen words, the checked sentence and the colour-grouped core page">
  </picture>
</p>

<p align="center"><sub>Hindi shown. Core page: words of one colour form one block (answers · pronouns · verbs · describing words).</sub></p>

<p align="center">
  <img src="assets/readme/interfaces.png" width="900" alt="Sign-in page, the Access settings panel and the Communication mode window">
</p>

<p align="center"><sub>Left to right: sign-in · Access settings panel · Communication mode (online / offline, offline phrases).</sub></p>

## 📁 Folder structure

```
AASHAY/
├── README.md · LICENSE · NOTICE.md · MODELS.md · REPRODUCE.md
├── Dockerfile · docker-compose.yml · requirements.txt
├── INDICF5_LOCAL_SETUP.md · PERSONAL_SERVICE_SETUP.md
├── assets/
│   ├── brand/                  # marks, animated loader, banners, theme tokens, brand guide
│   └── readme/                 # figures used by this README
├── docs/                       # ARCHITECTURE · API · ACCOUNTS · UI_REDESIGN
├── examples/quickstart.py      # the Python client in a dozen lines
├── indic-generative-aac/
│   ├── backend/
│   │   ├── app.py              # FastAPI entry point, routes, account gate
│   │   ├── run_local.py        # start / stop / status (app + local Redis)
│   │   ├── personal_service.py · local_accounts.py · voice_profiles.py   # accounts, sessions, personal data
│   │   ├── predictor_v2.py · predictor_v3.py · lm_rerank.py · concept_predict.py   # next-word prediction
│   │   ├── unjumble_v3.py · word_order.py    # word-order repair
│   │   ├── pipeline.py · semantic.py · templates.py · llm.py · aac_lexicon.py   # concepts → checked sentence
│   │   ├── tts.py · audio_cache.py           # speech and the server audio cache
│   │   ├── image_provider.py                 # optional pictures for My Words
│   │   ├── predictor_data/ · rankers_proposed/ · reference_audio/ · board_concepts.json
│   │   └── test_*.py                         # backend tests
│   ├── frontend/
│   │   ├── index.html                        # the board (React in the browser, no build step)
│   │   ├── welcome.html · login.html · signup.html   # public pages
│   │   ├── aac-access.js                     # switch scanning, dwell, Access settings panel
│   │   ├── offline-speech.js · aac-sw.js · offline-adapter.js   # browser store, service worker, offline pack
│   │   ├── bliss.js · bliss/ · vocabulary-extra.js · all_emojis.js   # symbols and added words
│   │   ├── locales.js · locales-pro.js       # interface strings (hi, mr, gu)
│   │   ├── brand-theme.css · studio-theme.css · pro-ui.css · mobile.css · …   # styles
│   │   └── fonts/ · brand/ · demo/ · audio/ · vendor/ · photos/
│   ├── scripts/                              # board and template builders, speech setup, headless page checks
│   └── tests/                                # tests that need no server
├── aashay/
│   ├── aashay_lm/              # dependency-free core: suffix index, KSR harness, jumble search, client, CLI
│   ├── lm_scoring/             # word scoring with any causal language model
│   ├── jumble/                 # word-order data and evaluation
│   ├── bloom_improve/          # shortlists, re-ranker training and evaluation
│   ├── train/                  # adapter training, job queue
│   ├── phone/ · tools/ · data/ · tests/
│   └── pyproject.toml · README_PACKAGE.md · MANIFEST.in · build_package.sh   # the installable package
└── scripts/                    # fetch_pretrained_models.py · check_release.py
```

## ⚡ Quick start

**Prerequisites**

- 🐍 **Python 3.10 or newer**
- 🗄️ **Redis** (accounts and personal lists): started for you by the steps below, or your own server, or Docker
- 🌐 a current browser; **no Node.js or npm** is needed, the board is served as static files
- 🎮 optional: a GPU for faster speech and language-model re-ranking

### 🐳 Option A: Docker

```bash
git clone https://github.com/LatentContext/AASHAY.git
cd AASHAY
docker compose up --build          # → http://localhost:8000
```

### 💻 Option B: Local, step by step

**a. Get the code**

```bash
git clone https://github.com/LatentContext/AASHAY.git
cd AASHAY
```

**b. Install the dependencies**

```bash
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
```

**c. Start Redis** (Debian / Ubuntu: fetches Redis and the account service's Python packages into `.runtime/`; nothing is installed system-wide)

```bash
bash indic-generative-aac/scripts/setup_personal_storage.sh
```

> Other systems: run any Redis (for example `docker run -p 6380:6379 redis:7`) and set `AAC_REDIS_URL=redis://127.0.0.1:6380/0`.

**d. Models (optional)**: prediction and word order work without them.

```bash
python3 scripts/fetch_pretrained_models.py      # language models, about 3.5 GB (MODELS.md)
```

Speech needs the IndicF5 checkpoint: follow [`INDICF5_LOCAL_SETUP.md`](INDICF5_LOCAL_SETUP.md).

**e. Start the app**

```bash
python3 indic-generative-aac/backend/run_local.py start      # app + Redis, log in .runtime/aac-server.log
python3 indic-generative-aac/backend/run_local.py status     # health check
```

**f. Open** <http://localhost:8000> (you are sent to `/welcome`) and create an account on **`/signup`**. There is no default account.

**g. Stop**

```bash
python3 indic-generative-aac/backend/run_local.py stop       # Redis keeps running so sessions and data survive
```

To run the server in the foreground instead: `cd indic-generative-aac/backend && PORT=8000 python3 app.py`.

**Opt-in model stack:** `bash indic-generative-aac/backend/start_proposed.sh` starts the app with the v3 predictor, the learned re-rankers and the neural word-order solver (needs the adapters of [`MODELS.md`](MODELS.md); every piece falls back by itself).

## 🔧 Configuration

**Server**

| Variable | Meaning · default |
|---|---|
| `PORT` | server port · 8000 (8001 if 8000 is busy) |
| `AAC_REDIS_URL` | Redis for accounts and personal lists · `redis://127.0.0.1:6380/0` |
| `AAC_DEVICE` · `AAC_LLM_DEVICE` · `AAC_TTS_DEVICE` | `cpu` or `cuda` for the sentence model and for speech |
| `AAC_SECRETS_DIR` | where an optional picture-provider key is kept (never shown again) |

**Prediction**

| Variable | Meaning · default |
|---|---|
| `AAC_PREDICTOR` | `v2` (default) · `v3` (opt in) · `legacy` (original HMM path) |
| `AAC_LM` | language-model re-ranking: `auto` (default: used where an adapter exists and a GPU is present) · `1` (also log why it is off) · `0` / `off` |
| `AAC_LM_MODEL` | base model · `bigscience/bloom-560m` |
| `AAC_LM_ADAPTERS` · `AAC_RANKERS` | folders with the per-language adapters and learned re-rankers |
| `AAC_LM_K` · `AAC_LM_W` | shortlist size · 50, weight of the count models · 0.1 |
| `AAC_V3_GENERAL` | cap of general-text lines loaded by v3 · 150,000 (prediction), 100,000 (word order) |
| `AAC_V3_SYNTH` · `AAC_V3_MT` | extra synthetic text sets (comma-separated) · machine-translated AAC text, `0` to skip |
| `AAC_AASHAY_DIR` | folder of the `aashay` package · `../../aashay` |

**Word order**

| Variable | Meaning · default |
|---|---|
| `AAC_UNJUMBLE` | `legacy` (default) or `v3` (opt in) |
| `AAC_UNJUMBLE_BEAM` · `AAC_UNJUMBLE_COUNT_BEAM` | neural beam · 8, count-model beam · 32 |
| `AAC_UNJUMBLE_NBEST` · `AAC_UNJUMBLE_NG_WEIGHT` | candidates re-scored · 4, n-gram weight (per language by default) |
| `AAC_UNJUMBLE_KEEP_DELTA` · `AAC_UNJUMBLE_ADAPTER` · `AAC_UNJUMBLE_DTYPE` | keep-order margin · 1.0, adapter file or map, adapter precision `fp16` (default) or `fp32` |

**Speech, accounts and pictures**

| Variable | Meaning · default |
|---|---|
| `AAC_INDICF5_CHECKPOINT` | folder of the IndicF5 checkpoint |
| `AAC_AUDIO_CACHE_MAX` | clips kept in the server cache · 30000 |
| `AAC_DEMO_USERNAME` · `AAC_DEMO_PASSWORD` | optional private test account (set both, or neither) · none |
| `AAC_FIREBASE_PROJECT_ID` | project of the optional Google sign-in |
| `OPENAI_API_KEY` | optional, picture generation for My Words (can also be entered in Settings) |

## 🔐 Accounts and sign-in

- 📝 **Sign up** on `/signup`: name (1 – 80 characters), username (3 – 64 characters: English letters, digits and `. _ @ + -`, starting with a letter or digit, stored in lower case) and password (8 – 128 characters).
- 🔑 **Sign in** on `/login`. The session is an HTTP-only cookie that lasts 7 days (a Google session at most 1 hour); **Sign out** is in the account menu.
- 👤 There is **no default account and no admin role**: every account sees only its own words, history and voices.
- 🧪 **Private test account:** set both `AAC_DEMO_USERNAME` and `AAC_DEMO_PASSWORD`. Never do this on a server other people can reach.
- 🚦 More than 20 sign-up or sign-in attempts from one address within 10 minutes are answered with HTTP 429.
- 🔒 Passwords are stored as salted scrypt hashes in Redis; a request whose `Origin` header names another site is refused (403).
- 🌐 **Google sign-in (optional):** create a web app in your own Firebase project, paste its web configuration into `indic-generative-aac/frontend/accounts.js` and `index.html` (the files contain `YOUR_…` placeholders), set `AAC_FIREBASE_PROJECT_ID`, and add your domain to the authorised domains. The pages load the Firebase scripts from Google's CDN (`www.gstatic.com`) for this feature; without them only Google sign-in is unavailable.

More: [`docs/ACCOUNTS.md`](docs/ACCOUNTS.md).

## 🐍 Python API and command line

```python
# pip install -e aashay        (standard library only)
from aashay_lm.client import AashayClient

c = AashayClient("http://localhost:8000")
c.sign_in("my-username", "my-password")                 # or AASHAY_USER / AASHAY_PASSWORD

c.predict_next(["मुझे"], "hi")                          # next words, e.g. ['लगता', 'आशा', 'मैं', 'पानी', ...]
c.unjumble(["पानी", "चाहिए", "मुझे"], "hi")["words"]    # word order: ['मुझे', 'पानी', 'चाहिए']
c.speak("पानी चाहिए", "hi", path="water.wav")           # speech; repeats come from the cache
```

- 📦 **Install** from the repository: `pip install -e aashay` · **build** a wheel and source archive: `bash aashay/build_package.sh` (into `dist/`).
- 💻 **Command line** (works on a model bundle built with `aashay/phone/build_bundle.py`):

```bash
aashay info     --bundle DIR
aashay predict  --bundle DIR --lang hi --context "मुझे पानी" --top 5
aashay unjumble --bundle DIR --lang en --chips water want I
aashay ksr      --bundle DIR --lang hi --file messages.txt     # keystroke savings KSR@5
```

- 🧾 A runnable example: [`examples/quickstart.py`](examples/quickstart.py).

## 🔌 REST API

| Method · path | What |
|---|---|
| `GET /api/health` | status (no sign-in) |
| `POST /api/auth/signup` · `/api/auth/login` | accounts; sets the `aac_session` cookie |
| `POST /predict_next` | next-word suggestions |
| `POST /api/unjumble` | word order |
| `POST /generate` | checked sentence from concepts |
| `POST /api/tts` | speech (`priority: "low"` for background downloads) |
| `GET` · `DELETE /api/audio-cache` | audio cache status and clearing |

```bash
B=http://localhost:8000
curl -c jar -H 'Content-Type: application/json' -H "Origin: $B" -d '{"username":"my-username","password":"my-password"}' $B/api/auth/login
curl -b jar -H 'Content-Type: application/json' -H "Origin: $B" \
     -d '{"context":"","current_words":["मुझे"],"language":"hi","prefix":""}' $B/predict_next
```

Every call except `health` and `auth` needs the session cookie; a request that carries an `Origin` header must come from the server's own address (otherwise 403). Details and replies: [`docs/API.md`](docs/API.md) · interactive pages at `/docs`.

## 🐳 Docker in detail

**A. Build and start**

```bash
docker compose up --build -d       # redis + aashay, http://localhost:8000
```

**B. What starts**

- 🗄️ `redis` (Redis 7, append-only file) with the volume `redis-data`
- 🧩 `aashay` (Python 3.10, CPU build of PyTorch, non-root user, health check on `/api/health`), volumes `aashay-audio` (speech cache) and `aashay-state` (personal voices)

**C. Models and settings**

- 📂 Mount models read-only: `./pretrained:/app/pretrained:ro` (already in `docker-compose.yml`)
- ⚙️ Environment: edit the `environment:` block (for example `AAC_PREDICTOR`, `AAC_UNJUMBLE`, `AAC_DEMO_*`)

**D. Without compose**

```bash
docker build -t aashay .
docker run -p 8000:8000 -e AAC_REDIS_URL=redis://<redis-host>:6379/0 aashay
```

**E. Logs and health**

```bash
docker compose logs -f aashay
curl http://localhost:8000/api/health
```

**F. Stop**

```bash
docker compose down                # add -v to delete the volumes (accounts, cache) as well
```

The image is CPU only; a GPU needs a CUDA build of PyTorch, which is not part of this repository.

## 📦 Data stores

**Redis** (prefix `aac:v1:`)

| Key | Holds |
|---|---|
| `user:<username>` | account record (name, scrypt hash) |
| `session:<sha256 of token>` | session, expires with the cookie |
| `account:<owner>:<language>:word` | frequent words (sorted set) |
| `account:<owner>:<language>:conversation` | recent spoken messages (list) |
| `account:<owner>:<language>:bookmarks` | bookmarks (hash) |
| `voice:<owner>:<language>` | personal voice metadata (the WAV stays on disk, outside the static files) |
| `google-user:<digest>` · `auth-rate:<digest>` | Google sign-in link · sign-in throttle |

**Browser**

| Where | Holds |
|---|---|
| IndexedDB `indic_aac_offline_v1` | stores `speech` (clips), `sentences` (checked sentences), `history` |
| localStorage | `aac_access_methods_v1` (scanning · dwell · timing · colours) · `aac_access_v1` (online / offline, saving options) · `aac_theme_v2` · `aac_motion_v2` · `aac_comfort_v1` |
| sessionStorage | `aac_speech_speed` |
| service worker | the public pack only (vocabulary, pre-generated phrases); never APIs, sessions or personal media |

**Server files**

| Path | Holds |
|---|---|
| `audio_datastore/cache/<sha256>.wav` | generated speech (bounded, least recently used dropped first) |
| `.runtime/` | local Redis, log files, `voice_profiles/<owner>/<id>.wav` (personal voices, file mode 0600) |

## 🧪 Tests and checks

```bash
python3 -I aashay/tests/run_all.py                                # research core and client, CPU, seconds
python3 -I indic-generative-aac/tests/test_audio_cache_limits.py  # server audio-cache limits
python3 -I aashay/tools/make_vocabulary_extra.py --check          # vocabulary and symbol files agree
python3 scripts/check_release.py                                  # secrets, personal paths, oversized files
AAC_TEST_USER=... AAC_TEST_PASSWORD=... python3 -I indic-generative-aac/scripts/check_access_storage.py   # needs the app running: access settings and online / offline stay apart
```

Backend tests (`indic-generative-aac/backend/test_*.py`) cover accounts, sessions, predictors, word order and speech errors; the account tests need a Redis. Full steps: [`REPRODUCE.md`](REPRODUCE.md).

## 🩺 Troubleshooting

- 🔌 **Port already in use** — see what holds it with `lsof -i :8000`, stop that process, or start on another port: `PORT=8001 python3 app.py`.
- 🗄️ **"Account storage is unavailable" (503)** — Redis is not running. Run `run_local.py status`, read `.runtime/redis/redis.log`, or point `AAC_REDIS_URL` at your own Redis.
- 🔑 **"Sign in to continue" (401)** — the API call has no session cookie, or it expired. Sign in again; for scripts use the Python client.
- 🚦 **Sign-in answers 429** — more than 20 attempts from one address in 10 minutes; wait 10 minutes.
- 🔊 **"IndicF5 speech unavailable" (503)** — the checkpoint was not found. Follow `INDICF5_LOCAL_SETUP.md` or set `AAC_INDICF5_CHECKPOINT`; the board shows the error instead of switching to another voice.
- ⏳ **First sentence or word is slow** — models load on first use. `GET /api/health` shows `tts_ready`; the log is `.runtime/aac-server.log`.
- 🖥️ **Page looks old after an update** — scripts and styles are re-checked on every load; if something still looks old, hard-reload once (`Ctrl+Shift+R`) or clear the site data to renew the offline pack.
- 🐳 **Docker build fails** — check that the Docker daemon runs and that `download.pytorch.org` is reachable (the CPU build of PyTorch is fetched there).
- 🪟 **Not on Debian / Ubuntu** — `setup_personal_storage.sh` uses `apt-get download`; run Redis another way and set `AAC_REDIS_URL`.

## 🚧 Limitations

- 🧪 Research prototype, not a medical device.

## 🔗 Relevant links

- 📘 Documentation: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/API.md`](docs/API.md) · [`docs/ACCOUNTS.md`](docs/ACCOUNTS.md) · [`MODELS.md`](MODELS.md) · [`REPRODUCE.md`](REPRODUCE.md)
- 🔣 W3C AAC Symbol Registry: <https://www.w3.org/TR/aac-registry/>
- 🧩 Blissymbolics: <https://www.blissymbolics.org/>

## 👀 Built with

- 🔣 [Blissymbolics](https://www.blissymbolics.org/) · [W3C AAC Registry](https://www.w3.org/TR/aac-registry/)
- 🔊 [IndicF5](https://huggingface.co/ai4bharat/IndicF5) · [F5-TTS](https://github.com/SWivid/F5-TTS) · [Vocos](https://huggingface.co/charactr/vocos-mel-24khz) · [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo)
- 🔮 [BLOOM-560m](https://huggingface.co/bigscience/bloom-560m) · [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- 🖥️ [FastAPI](https://fastapi.tiangolo.com/) · [Redis](https://redis.io/) · [React](https://react.dev/) · [Noto fonts](https://fonts.google.com/noto)
- 🎙️ [FLEURS](https://huggingface.co/datasets/google/fleurs) (the bundled Gujarati reference clip, CC BY 4.0)

## 🙏 Acknowledgements

AASHAY exists because other people shared their work openly. Thank you to:

### 🔊 F5-TTS
- 👥 **Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, Jian Zhao, Kai Yu and Xie Chen**
- 📄 *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching*, arXiv:2410.06885 (2024) · [abstract](https://arxiv.org/abs/2410.06885) · [PDF](https://arxiv.org/pdf/2410.06885) · [code](https://github.com/SWivid/F5-TTS)
- 🎯 In AASHAY: the English voice, and the model that IndicF5 is built on. The code is MIT; the released English weights are CC-BY-NC.

### 🗣️ IndicF5
- 👥 **Praveen S V, Srija Anand, Soma Siddhartha and Mitesh M. Khapra** (AI4Bharat)
- 📄 *IndicF5: High-Quality Text-to-Speech for Indian Languages* (2025). The authors released it as a project, not as a paper, and ask to cite the project page: [code and citation](https://github.com/AI4Bharat/IndicF5) · [model](https://huggingface.co/ai4bharat/IndicF5)
- 🎯 In AASHAY: the Hindi, Marathi and Gujarati voice. The authors trained it on 1,417 hours of speech in 11 Indian languages.

### 🔣 Blissymbolics
- 👥 Created by **Charles K. Bliss** (1897 – 1985); kept alive and published by **Blissymbolics Communication International (BCI)**
- 📄 *Semantography* by Charles K. Bliss (first published 1949), the book that introduced the language · [BCI](https://www.blissymbolics.org/) · [W3C AAC Symbol Registry](https://www.w3.org/TR/aac-registry/)
- 🎯 In AASHAY: all 6,551 symbols (BCI Authorized Vocabulary, used unmodified, CC BY-SA 4.0) and the BCI-AV numbers behind the 312 added words. BCI is not responsible for this application.

<details>
<summary>📎 How to cite</summary>

```bibtex
@article{chen-etal-2024-f5tts,
  title   = {F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching},
  author  = {Yushen Chen and Zhikang Niu and Ziyang Ma and Keqi Deng and Chunhui Wang and Jian Zhao and Kai Yu and Xie Chen},
  journal = {arXiv preprint arXiv:2410.06885},
  year    = {2024},
  url     = {https://arxiv.org/abs/2410.06885}
}

@misc{AI4Bharat_IndicF5_2025,
  author = {Praveen S V and Srija Anand and Soma Siddhartha and Mitesh M. Khapra},
  title  = {IndicF5: High-Quality Text-to-Speech for Indian Languages},
  year   = {2025},
  url    = {https://github.com/AI4Bharat/IndicF5}
}
```

Both entries are the ones the authors publish in their own repositories. Blissymbols: credit Blissymbolics Communication International (<https://www.blissymbolics.org/>).

</details>

Every other component and its licence is listed in [`NOTICE.md`](NOTICE.md).

## 📄 License

**CC BY-NC-SA 4.0**, see [`LICENSE`](LICENSE). Third-party models, fonts and symbols keep their own licences: [`NOTICE.md`](NOTICE.md).
Blissymbols © Blissymbolics Communication International (BCI), CC BY-SA 4.0.
