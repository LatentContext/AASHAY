<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/aashay-hero-dark-v2.svg">
    <img src="assets/brand/aashay-hero-light-v2.svg" alt="AASHAY: Augmentative Alternative System for Indic Languages" width="100%">
  </picture>
</p>

<br>

<p align="center">
  <a href="https://latentcontext.github.io/AASHAY/"><b>Website</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#-architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#-python-api-and-command-line">Python API</a> &nbsp;·&nbsp;
  <a href="#-rest-api">REST API</a> &nbsp;·&nbsp;
  <a href="#-docker-in-detail">Docker</a> &nbsp;·&nbsp;
  <a href="#-troubleshooting">Troubleshooting</a> &nbsp;·&nbsp;
  <a href="LICENSE">License</a>
</p>

<br>

<img align="left" width="112" src="assets/brand/aashay-loader-v2.gif" alt="AASHAY">

**An open AAC board for Hindi, Marathi and Gujarati.**<br>
👆 Choose words &nbsp;→&nbsp; 🔮 Get suggestions &nbsp;→&nbsp; ✅ Check the sentence &nbsp;→&nbsp; 🔊 Speak it

[![PyPI](https://img.shields.io/pypi/v/aashay-aac?style=flat-square&color=08745D&label=pypi)](https://pypi.org/project/aashay-aac/)
[![License](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/docker-compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![Languages](https://img.shields.io/badge/languages-hi%20%C2%B7%20mr%20%C2%B7%20gu-08745D?style=flat-square)
![Access](https://img.shields.io/badge/access-tap%20%C2%B7%20scan%20%C2%B7%20dwell-111B2E?style=flat-square)

<br clear="left">

<br>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/concept-strip.png">
    <img src="assets/readme/concept-strip.gif" width="860" alt="Animated walk-through: the words I, want and water are chosen with next-word suggestions; AASHAY reads the act and the polarity, puts the words in order, sets the word forms, checks the candidate sentences (red wrong, green right), writes the sentence in Hindi, Marathi and Gujarati, and a person speaks it">
  </picture>
</p>

---

## 🌟 Highlights

- 🇮🇳 **Indic languages:** Hindi, Marathi and Gujarati; easy to extend to others in the same script
- 🔮 **Next-word prediction:** count models on any CPU, refined by a language model on a GPU
- 🔀 **Word ordering:** scrambled words become the most likely sentence, using exactly the words chosen
- ✅ **Checked sentences:** yes and no are verified before anything is spoken
- 🔊 **Local speech:** IndicF5 voices and offline phrases; repeated words replay instantly
- ♿ **Open access:** tap, switch scanning, dwell and adjustable timing
- 🔣 **Bliss symbols:** the BCI Authorized Vocabulary, plus added everyday words
- 🔒 **Private and reproducible:** your own Redis, no analytics; Python package, REST API, Docker

## 🧭 Select, verify, voice

AASHAY keeps what you meant, including a clear yes or no, before it speaks.

- 👆 **Select:** tap symbols or words in हिन्दी, मराठी or ગુજરાતી, or type them. The next word is suggested as you go.
- ✅ **Verify:** AASHAY checks the selected concepts and their polarity, then proposes a sentence you can read and edit.
- 🔊 **Voice:** hear the message in a clear Indic voice, or in your own voice if you choose to add it.

## 🧩 Architecture

<p align="center">
  <img src="assets/readme/architecture.png" width="900" alt="Architecture: the browser sends JSON requests through an account check to four services, each with its own optional models and stores">
</p>

<p align="center"><sub><b>Figure 1.</b> System architecture. The browser holds the board, the access methods and a local store. Each request passes the account check and reaches one of four services: prediction, word ordering, sentences or speech. Every service has its own optional models, so a missing model does not stop the board.</sub></p>

| Component | Role | Location |
|---|---|---|
| 🧩 Board and interface | Static React page: word tiles, sentence strip, My Words, quick phrases, account pages | `indic-generative-aac/frontend/` |
| 🔐 Accounts and storage | Local accounts, optional Google sign-in, cookie sessions, personal lists and voices (Redis) | `backend/personal_service.py` · `local_accounts.py` · `voice_profiles.py` |
| 🔮 Next-word prediction | Count models, suffix index, optional language-model adapters and a learned re-ranker | `backend/predictor_v2.py` · `predictor_v3.py` · `lm_rerank.py` |
| 🔀 Word ordering | Beam search over orderings that keep exactly the chosen words | `backend/unjumble_v3.py` · `word_order.py` |
| ✅ Sentence construction | Concepts, then templates or a small instruction model, then a meaning check | `backend/pipeline.py` · `semantic.py` · `templates.py` · `llm.py` |
| 🔊 Speech and caches | IndicF5 synthesis, personal voices, server audio cache, browser store | `backend/tts.py` · `audio_cache.py` · `frontend/offline-speech.js` |
| ♿ Access layer | Switch scanning, dwell and the Access settings panel | `frontend/aac-access.js` |
| 🔣 Symbols | 6,551 Bliss SVGs and 312 added words | `frontend/bliss/` · `frontend/vocabulary-extra.js` · `aashay/tools/` |
| 🐍 Research core and client | Suffix index, keystroke-saving harness, word-order search, Python client | `aashay/aashay_lm/` |

## 🔍 How it works

### 🔮 Next-word prediction
- 📊 **Count models** (word and character n-grams, a suffix index) suggest the likely next words on any CPU.
- 🧠 An optional **language model** with a small adapter per language re-ranks the shortlist; the v3 stack adds a learned re-ranker.
- 🙋 The board also learns the person's own words and phrases.
- 🎮 The language model needs a GPU and the adapters listed in [`MODELS.md`](MODELS.md), which are not part of this repository. Without them, the count models rank the words.

### 🔀 Word ordering
- 🧩 Scrambled words are arranged into the most likely sentence.
- 🔎 **Key idea:** a beam search over orderings that use exactly the chosen words, so none is added, dropped or repeated.
- 📊 N-gram models score the orderings; an optional language model suggests better candidates.
- ✋ A sentence that is already in order is kept unless a new order is clearly better.

### ✅ Checked sentences
- 🧩 Each tile stands for a concept. The chosen concepts, the kind of message and yes or no form the request.
- 📝 Templates in each language build the sentence; a small instruction model can rephrase it when loaded.
- 🔍 A meaning check compares the sentence with the selection, including yes and no. It is approximate, not a proof.
- 🛑 Nothing is spoken until the person chooses it. Speak uses only the visible text.

### 🔊 Speech and caches
- 🗣️ **IndicF5** speaks Hindi, Marathi and Gujarati; the English-trained **F5-TTS** speaks English. Each follows a short reference recording (see [`INDICF5_LOCAL_SETUP.md`](INDICF5_LOCAL_SETUP.md)).
- 🎙️ A **personal voice** can be uploaded per account and language; saved clips match the voice that made them.
- ⚡ **Three layers** keep speech fast: a server audio cache, a browser store and a background download of the words on screen, which always yields to the person's own speech.
- 🛡️ If synthesis fails, the board shows the error. No substitute voice is used.

### 📴 Offline
- 📦 A service worker keeps the public pack. **Set up offline phrases** stores ready-made sentences and quick phrases in the browser.
- 📴 Offline mode uses checked templates and saved audio. New speech needs Online mode, and the board says so.

## ♿ Ways to choose a button

| Mode | How it works | Keys and timing |
|---|---|---|
| 👆 Tap or click | The default | None |
| 🔁 Switch scanning | Highlights groups, then rows, then buttons; the chosen button is pressed and scanning restarts from the top | One switch, automatic advance; scan speed 0.8 · 1.2 · 1.6 · 2.2 · 3 s (default 1.2 s); `Space` or `Enter` chooses |
| 🔀 Two switches | One switch moves, the other chooses | `Space` moves · `Enter` chooses · `Esc` returns to the top |
| ⏱️ Dwell | Hold the pointer still on a button; move off and back to press it again | Dwell time 0.6 · 1 · 1.5 · 2 · 3 s (default 1 s) |
| 🎨 Word-type colours | On or off | Green actions · orange things and places · blue describing words · yellow people · pink social words · red no and urgent |

- 🛡️ A held switch counts once (tremor guard). An optional tap guard ignores accidental touches.
- 🔎 Text size 85–150 %, night mode, grayscale, high contrast, playback speed, comfort profiles (standard · calm · focus · large), animation on or off and its speed.
- 🎯 Suggestion, category and composer buttons are at least 44 px high. Icon buttons have a name for screen readers and a tooltip.

| Header button | Opens |
|---|---|
| Language letter (A · अ · ગ · म) | The language list |
| Wi-Fi | **Communication mode**: online or offline, offline phrases, saving options |
| Pin | **My Words**: your own words, phrases and pictures |
| Speaker | A toggle: speak each word as soon as it is chosen |
| Figure | **Accessibility options**: text size, day or night mode, grayscale, high contrast, speech speed |
| Pointer | **Access settings**: tap · scanning · dwell · timing · colours |
| Gear | **Preferences** (layout, button colours, symbol appearance, animation), **Voice controls** and **History** |

## 📸 Screenshots

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/gallery-dark.png">
    <img src="assets/readme/gallery-light.png" width="900" alt="The AASHAY board on a laptop and a phone: chosen words, the checked sentence and the colour-grouped core page">
  </picture>
</p>

<p align="center"><sub><b>Figure 2.</b> The board on a laptop and a phone (Hindi). On the core page, words of one colour form one block: answers, pronouns, verbs and describing words.</sub></p>

<p align="center">
  <img src="assets/readme/interfaces.png" width="900" alt="Sign-in page, the Access settings panel and the Communication mode window">
</p>

<p align="center"><sub><b>Figure 3.</b> Sign-in page, Access settings panel and Communication mode window, from left to right.</sub></p>

## 📁 Folder structure

```
AASHAY/
├── README.md · LICENSE · NOTICE.md · MODELS.md · REPRODUCE.md
├── Dockerfile · docker-compose.yml · requirements.txt
├── INDICF5_LOCAL_SETUP.md · PERSONAL_SERVICE_SETUP.md
├── assets/
│   ├── brand/                  # Marks, animated loader, banners, theme tokens, brand guide
│   └── readme/                 # Figures used by this README
├── docs/                       # ARCHITECTURE · API · ACCOUNTS · UI_REDESIGN · DATA · index.html and assets/ (the website)
├── examples/quickstart.py      # The Python client in a dozen lines
├── indic-generative-aac/
│   ├── backend/
│   │   ├── app.py              # FastAPI entry point, routes, account check
│   │   ├── run_local.py        # Start / stop / status (app + local Redis)
│   │   ├── personal_service.py · local_accounts.py · voice_profiles.py   # Accounts, sessions, personal data
│   │   ├── predictor_v2.py · predictor_v3.py · lm_rerank.py · concept_predict.py   # Next-word prediction
│   │   ├── unjumble_v3.py · word_order.py    # Word ordering
│   │   ├── pipeline.py · semantic.py · templates.py · llm.py · aac_lexicon.py   # Concepts to checked sentence
│   │   ├── tts.py · audio_cache.py           # Speech and the server audio cache
│   │   ├── image_provider.py                 # Optional pictures for My Words
│   │   ├── predictor_data/ · rankers_proposed/ · reference_audio/ · board_concepts.json
│   │   └── test_*.py                         # Backend tests
│   ├── frontend/
│   │   ├── index.html                        # The board (React in the browser, no build step)
│   │   ├── welcome.html · login.html · signup.html   # Public pages
│   │   ├── aac-access.js                     # Switch scanning, dwell, Access settings panel
│   │   ├── offline-speech.js · aac-sw.js · offline-adapter.js   # Browser store, service worker, offline pack
│   │   ├── bliss.js · bliss/ · vocabulary-extra.js · all_emojis.js   # Symbols and added words
│   │   ├── locales.js · locales-pro.js       # Interface strings (hi, mr, gu)
│   │   ├── brand-theme.css · studio-theme.css · pro-ui.css · mobile.css · …   # Styles
│   │   └── fonts/ · brand/ · demo/ · audio/ · vendor/ · photos/
│   ├── scripts/                              # Board and template builders, speech setup, headless page checks
│   └── tests/                                # Tests that need no server
├── aashay/
│   ├── aashay_lm/              # Dependency-free core: suffix index, KSR harness, word-order search, client, CLI, start command
│   ├── aashay_app/             # Empty here; the package build puts the server and the page in it
│   ├── lm_scoring/             # Word scoring with any causal language model
│   ├── jumble/                 # Word-order data and evaluation
│   ├── bloom_improve/          # Shortlists, re-ranker training and evaluation
│   ├── train/                  # Adapter training, job queue
│   ├── phone/ · tools/ · data/ · tests/
│   └── pyproject.toml · README_PACKAGE.md · MANIFEST.in · build_package.sh   # The installable package
└── scripts/                    # fetch_pretrained_models.py · check_release.py
```

## ⚡ Quick start

**Prerequisites**

- 🐍 Python 3.10 or newer
- 🗄️ Redis for accounts and personal lists: started by the steps below, or use your own server or Docker
- 🌐 A current browser; no Node.js or npm is needed
- 🎮 Optional: a GPU for faster speech and language-model re-ranking

### 📦 Option A: pip package

```bash
pip install aashay_aac      # The board and every library it needs
aashay start                # → http://127.0.0.1:8000
```

- 📦 **Package:** [`aashay-aac` on PyPI](https://pypi.org/project/aashay-aac/). `pip install aashay_aac` always installs the newest release; no version number is needed. `aashay_aac` and `aashay-aac` are the same name to pip.
- 🗄️ **Storage:** accounts are kept in Redis. `aashay start` runs it for you when it is installed. To use your own: `aashay start --redis-url redis://HOST:6379/0`.
- ⏱️ **First start** can take a few minutes while the board downloads what it needs; later starts are quick.
- 📁 **All data** is kept in `~/.aashay` (`--home DIR` or `AASHAY_HOME` to change it).
- 🛑 `aashay status` shows whether it runs; `aashay stop` stops it and saves the data.
- 🔄 **Update:** `pip install --upgrade aashay_aac`.
- 💡 No graphics card? Add `--extra-index-url https://download.pytorch.org/whl/cpu` to the install command for a lighter download.
- 🧪 **Research core only** (standard library, no board): `pip install aashay_aac --no-deps`.
- 🔧 **Build it yourself:** `python3 -m pip install build`, then `bash aashay/build_package.sh` (wheel and source archive in `dist/`), then `pip install dist/aashay_aac-0.1.2-py3-none-any.whl`.

### 🐳 Option B: Docker

```bash
git clone https://github.com/LatentContext/AASHAY.git
cd AASHAY
docker compose up --build          # → http://localhost:8000
```

### 💻 Option C: Local, step by step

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

**c. Start Redis.** On Debian or Ubuntu this fetches Redis and the account service's Python packages into `.runtime/`; nothing is installed system-wide.

```bash
bash indic-generative-aac/scripts/setup_personal_storage.sh
```

> On other systems, run any Redis (for example `docker run -p 6380:6379 redis:7`) and set `AAC_REDIS_URL=redis://127.0.0.1:6380/0`.

**d. Models (optional).** Prediction and word ordering work without them.

```bash
python3 scripts/fetch_pretrained_models.py      # Language models, about 3.5 GB (see MODELS.md)
```

Speech needs the IndicF5 checkpoint: follow [`INDICF5_LOCAL_SETUP.md`](INDICF5_LOCAL_SETUP.md).

**e. Start the app**

```bash
python3 indic-generative-aac/backend/run_local.py start      # App + Redis, log in .runtime/aac-server.log
python3 indic-generative-aac/backend/run_local.py status     # Health check
```

**f. Open** <http://localhost:8000>. Without an account you land on the sign-in page; create one on `/signup`. There is no default account.

**g. Stop**

```bash
python3 indic-generative-aac/backend/run_local.py stop       # Redis keeps running, so sessions and data survive
```

To run the server in the foreground instead: `cd indic-generative-aac/backend && PORT=8000 python3 app.py`.

**Opt-in model stack:** `bash indic-generative-aac/backend/start_proposed.sh` starts the app with the v3 predictor, the learned re-rankers and the neural word-order solver. It needs the adapters listed in [`MODELS.md`](MODELS.md); any piece that is missing is simply left out.

## 🔧 Configuration

**Server**

| Variable | Purpose (default) |
|---|---|
| `PORT` | Server port (8000; 8001 if 8000 is busy) |
| `AAC_REDIS_URL` | Redis for accounts and personal lists (`redis://127.0.0.1:6380/0`) |
| `AAC_DEVICE` · `AAC_LLM_DEVICE` · `AAC_TTS_DEVICE` | `cpu` or `cuda`: all models, or the sentence model and speech separately |
| `AAC_SECRETS_DIR` | Folder for the optional picture-provider key (never shown again) |
| `AASHAY_HOME` | Folder for the speech cache, personal voices and other state (`aashay start`: `~/.aashay`; otherwise the repository folder) |
| `AASHAY_REDIS_SERVER` · `AASHAY_APP_DIR` | Path of `redis-server` for `aashay start` · folder that holds `indic-generative-aac/` |

**Prediction**

| Variable | Purpose (default) |
|---|---|
| `AAC_PREDICTOR` | `v2` (default), `v3` (opt in) or `legacy` (original HMM path) |
| `AAC_LM` | Language-model re-ranking: `auto` (default; used where an adapter and a GPU exist), `1` (also logs why it is off), `0` or `off` |
| `AAC_LM_MODEL` | Base model (`bigscience/bloom-560m`) |
| `AAC_LM_ADAPTERS` · `AAC_RANKERS` | Folders with the per-language adapters and learned re-rankers |
| `AAC_LM_K` · `AAC_LM_W` | Shortlist size (50) · weight of the count models (0.1) |
| `AAC_V3_GENERAL` | General-text lines loaded by v3 (150,000 for prediction, 100,000 for word ordering) |
| `AAC_V3_SYNTH` · `AAC_V3_MT` | Extra synthetic text sets, comma-separated · translated AAC text (`0` skips it) |
| `AAC_AASHAY_DIR` | Folder of the `aashay` package (`../../aashay`) |

**Word ordering**

| Variable | Purpose (default) |
|---|---|
| `AAC_UNJUMBLE` | `legacy` (default) or `v3` (opt in) |
| `AAC_UNJUMBLE_BEAM` · `AAC_UNJUMBLE_COUNT_BEAM` | Neural beam (8) · count-model beam (32) |
| `AAC_UNJUMBLE_NBEST` · `AAC_UNJUMBLE_NG_WEIGHT` | Candidates re-scored (4) · n-gram weight (set per language) |
| `AAC_UNJUMBLE_KEEP_DELTA` · `AAC_UNJUMBLE_ADAPTER` · `AAC_UNJUMBLE_DTYPE` | Margin for keeping the current order (1.0) · adapter file or map · adapter precision (`fp16` default, or `fp32`) |

**Speech, accounts and pictures**

| Variable | Purpose (default) |
|---|---|
| `AAC_INDICF5_CHECKPOINT` | Folder of the IndicF5 checkpoint |
| `AAC_AUDIO_CACHE_MAX` | Clips kept in the server cache (30000) |
| `AAC_DEMO_USERNAME` · `AAC_DEMO_PASSWORD` | Optional private test account; set both or neither (none) |
| `AAC_FIREBASE_PROJECT_ID` | Project for the optional Google sign-in |
| `OPENAI_API_KEY` | Optional key for the picture provider in My Words (it can also be entered in Settings) |

## 🔐 Accounts and sign-in

- 📝 **Sign up** on `/signup`: name (1–80 characters), username (3–64 characters: letters, digits and `. _ @ + -`; stored in lower case) and password (8–128 characters).
- 🔑 **Sign in** on `/login`. The session is an HTTP-only cookie that lasts 7 days (Google sessions: 1 hour at most). **Sign out** is in the account menu.
- 👤 There is no default account and no admin role. Each account sees only its own words, history and voices.
- 🧪 **Private test account:** set both `AAC_DEMO_USERNAME` and `AAC_DEMO_PASSWORD`. Never on a server that others can reach.
- 🚦 More than 20 sign-up or sign-in attempts from one address in 10 minutes return HTTP 429.
- 🔒 Passwords are stored as salted scrypt hashes in Redis. A request whose `Origin` header names another site is refused (403).
- 🌐 **Google sign-in (optional):** add your own Firebase web configuration to `indic-generative-aac/frontend/accounts.js` and `index.html` (the `YOUR_…` placeholders), set `AAC_FIREBASE_PROJECT_ID` and authorise your domain.
- 📡 Google sign-in loads the Firebase scripts from Google's CDN (`www.gstatic.com`). Without them, only Google sign-in is unavailable.

More: [`docs/ACCOUNTS.md`](docs/ACCOUNTS.md).

## 🐍 Python API and command line

```python
# pip install aashay_aac --no-deps     (the client needs the standard library only)
from aashay_lm.client import AashayClient

c = AashayClient("http://localhost:8000")
c.sign_in("my-username", "my-password")                 # Or AASHAY_USER / AASHAY_PASSWORD

c.predict_next(["मुझे"], "hi")                          # Next words, e.g. ['लगता', 'आशा', 'मैं', 'पानी', ...]
c.unjumble(["पानी", "चाहिए", "मुझे"], "hi")["words"]    # Word order: the words arranged as a sentence
c.speak("पानी चाहिए", "hi", path="water.wav")           # Speech; repeats come from the cache
```

- 📦 **Install** from PyPI with `pip install aashay_aac` (see Option A). To work on the code, use `pip install -e aashay` from a clone.
- 💻 **Command line**, on a model bundle built with `aashay/phone/build_bundle.py`:

```bash
aashay info     --bundle DIR
aashay predict  --bundle DIR --lang hi --context "मुझे पानी" --top 5
aashay unjumble --bundle DIR --lang en --chips water want I
aashay ksr      --bundle DIR --lang hi --file messages.txt     # Keystroke savings, KSR@5
```

- 🧾 A runnable example: [`examples/quickstart.py`](examples/quickstart.py).

## 🔌 REST API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Status (no sign-in) |
| `POST /api/auth/signup` · `/api/auth/login` | Accounts; sets the `aac_session` cookie |
| `POST /predict_next` | Next-word suggestions |
| `POST /api/unjumble` | Word order |
| `POST /generate` | Checked sentence from concepts |
| `POST /api/tts` | Speech (`priority: "low"` for background downloads) |
| `GET` · `DELETE /api/audio-cache` | Audio cache status and clearing |

```bash
B=http://localhost:8000
curl -c jar -H 'Content-Type: application/json' -H "Origin: $B" -d '{"username":"my-username","password":"my-password"}' $B/api/auth/login
curl -b jar -H 'Content-Type: application/json' -H "Origin: $B" \
     -d '{"context":"","current_words":["मुझे"],"language":"hi","prefix":""}' $B/predict_next
```

- 🍪 Every call except `health` and `auth` needs the session cookie.
- 🛡️ A request with an `Origin` header must come from the server's own address, otherwise 403.
- 📘 Details and replies: [`docs/API.md`](docs/API.md). Interactive pages: `/docs`.

## 🐳 Docker in detail

**A. Build and start**

```bash
docker compose up --build -d       # redis + aashay, http://localhost:8000
```

**B. What starts**

- 🗄️ `redis`: Redis 7 with an append-only file and the volume `redis-data`
- 🧩 `aashay`: Python 3.10, CPU build of PyTorch, non-root user, health check on `/api/health`; volumes `aashay-audio` (speech cache) and `aashay-state` (personal voices)

**C. Models and settings**

- 📂 Mount models read-only with `./pretrained:/app/pretrained:ro` (already in `docker-compose.yml`).
- ⚙️ Edit the `environment:` block for settings such as `AAC_PREDICTOR`, `AAC_UNJUMBLE` or `AAC_DEMO_*`.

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
docker compose down                # Add -v to delete the volumes (accounts, cache) as well
```

The image is CPU only. A GPU needs a CUDA build of PyTorch, which is not part of this repository.

## 📦 Data stores

**Redis** (prefix `aac:v1:`)

| Key | Holds |
|---|---|
| `user:<username>` | Account record (name, scrypt hash) |
| `session:<sha256 of token>` | Session; expires with the cookie |
| `account:<owner>:<language>:word` | Frequent words (sorted set) |
| `account:<owner>:<language>:conversation` | Recent spoken messages (list) |
| `account:<owner>:<language>:bookmarks` | Bookmarks (hash) |
| `voice:<owner>:<language>` | Personal voice metadata; the WAV stays on disk, outside the static files |
| `google-user:<digest>` · `auth-rate:<digest>` | Google sign-in link · sign-in throttle |

**Browser**

| Where | Holds |
|---|---|
| IndexedDB `indic_aac_offline_v1` | Stores `speech` (clips), `sentences` (checked sentences) and `history` |
| Local storage | `aac_access_methods_v1` (scanning · dwell · timing · colours) · `aac_access_v1` (online or offline, saving options) · `aac_theme_v2` · `aac_motion_v2` · `aac_comfort_v1` |
| Session storage | `aac_speech_speed` |
| Service worker | The public pack only (vocabulary, ready-made phrases); never APIs, sessions or personal media |

**Server files**

| Path | Holds |
|---|---|
| `audio_datastore/cache/<sha256>.wav` | Speech clips (bounded; least recently used dropped first) |
| `.runtime/` | Local Redis, log files and `voice_profiles/<owner>/<id>.wav` (personal voices, file mode 0600) |
| `~/.aashay/` | With `aashay start`, the same things in one folder: `redis/`, `audio_datastore/`, `.runtime/voice_profiles/`, `server.log`, `server.json` |

## 🧪 Tests and checks

```bash
python3 -I aashay/tests/run_all.py                                # Research core, client and start command, CPU, seconds
python3 -I indic-generative-aac/tests/test_audio_cache_limits.py  # Server audio-cache limits
python3 -I aashay/tools/make_vocabulary_extra.py --check          # Vocabulary and symbol files agree
python3 scripts/check_release.py                                  # Secrets, personal paths, oversized files
AAC_TEST_USER=... AAC_TEST_PASSWORD=... python3 -I indic-generative-aac/scripts/check_access_storage.py   # Needs the app running: access settings and online / offline stay apart
```

Backend tests (`indic-generative-aac/backend/test_*.py`) cover accounts, sessions, predictors, word ordering and speech errors. The account tests need a Redis. Full steps: [`REPRODUCE.md`](REPRODUCE.md).

## 🩺 Troubleshooting

- 🔌 **Port in use:** find the process with `lsof -i :8000`, or start on another port: `PORT=8001 python3 app.py`.
- 🗄️ **503 "Account storage is unavailable":** Redis is not running. Run `run_local.py status`, read `.runtime/redis/redis.log`, or set `AAC_REDIS_URL`.
- 🔑 **401 "Sign in to continue":** the call has no valid session cookie. Sign in again; scripts can use the Python client.
- 🚦 **429 on sign-in:** more than 20 attempts in 10 minutes. Wait 10 minutes.
- 🔊 **503 "IndicF5 speech unavailable":** the checkpoint was not found. See `INDICF5_LOCAL_SETUP.md` or set `AAC_INDICF5_CHECKPOINT`.
- 📦 **`aashay start` reports missing libraries:** run `pip install --upgrade aashay_aac` (a `--no-deps` install leaves them out).
- 🗄️ **`aashay start` finds no Redis:** install `redis-server`, or pass `--redis-url`.
- ⏱️ **First `aashay start` takes minutes:** the board downloads what it needs once; `aashay status` and `~/.aashay/server.log` show progress.
- ⏳ **First word or sentence is slow:** models load on first use. `GET /api/health` shows `tts_ready`; the log is `.runtime/aac-server.log`.
- 🖥️ **Page looks old after an update:** hard-reload once (`Ctrl+Shift+R`) or clear the site data to renew the offline pack.
- 🐳 **Docker build fails:** check that the Docker daemon runs and that `download.pytorch.org` is reachable.
- 🪟 **Not Debian or Ubuntu:** `setup_personal_storage.sh` uses `apt-get download`. Run Redis another way and set `AAC_REDIS_URL`.

## 🚧 Limitations

AASHAY requires user-specific manual calibration to match target use cases and is not intended for urgent or emergency communication. Please note that this artifact remains a research prototype rather than a medical device.

## 🔗 Relevant links

- 📊 Data, metrics (KSR, MOS) and references: [`docs/DATA.md`](docs/DATA.md)
- 🌐 Website: <https://latentcontext.github.io/AASHAY/>
- 📦 Package: <https://pypi.org/project/aashay-aac/>
- 📘 Documentation: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/API.md`](docs/API.md) · [`docs/ACCOUNTS.md`](docs/ACCOUNTS.md) · [`docs/DATA.md`](docs/DATA.md) · [`MODELS.md`](MODELS.md) · [`REPRODUCE.md`](REPRODUCE.md)
- 🔣 W3C AAC Symbol Registry: <https://www.w3.org/TR/aac-registry/>
- 🧩 Blissymbolics: <https://www.blissymbolics.org/>

## 👀 Built with

- 🔣 [Blissymbolics](https://www.blissymbolics.org/) · [W3C AAC Registry](https://www.w3.org/TR/aac-registry/)
- 🔊 [IndicF5](https://huggingface.co/ai4bharat/IndicF5) · [F5-TTS](https://github.com/SWivid/F5-TTS) · [Vocos](https://huggingface.co/charactr/vocos-mel-24khz) · [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo)
- 🔮 [BLOOM-560m](https://huggingface.co/bigscience/bloom-560m) · [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- 🖥️ [FastAPI](https://fastapi.tiangolo.com/) · [Redis](https://redis.io/) · [React](https://react.dev/) · [Noto fonts](https://fonts.google.com/noto)
- 🎙️ [FLEURS](https://huggingface.co/datasets/google/fleurs): the bundled Gujarati reference clip (CC BY 4.0)

## 🙏 Acknowledgements

AASHAY builds on the open work of the people below.

### 🔊 F5-TTS
- 👥 **Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, Jian Zhao, Kai Yu and Xie Chen**
- 📄 *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching*, arXiv:2410.06885 (2024) · [Abstract](https://arxiv.org/abs/2410.06885) · [PDF](https://arxiv.org/pdf/2410.06885) · [Code](https://github.com/SWivid/F5-TTS)
- 🎯 Used for the English voice and as the base of IndicF5. The code is MIT; the released English weights are CC-BY-NC.

### 🗣️ IndicF5
- 👥 **Praveen S V, Srija Anand, Soma Siddhartha and Mitesh M. Khapra** (AI4Bharat)
- 📄 *IndicF5: High-Quality Text-to-Speech for Indian Languages* (2025). The authors released it as a project, not as a paper, and ask to cite the project page: [Code and citation](https://github.com/AI4Bharat/IndicF5) · [Model](https://huggingface.co/ai4bharat/IndicF5)
- 🎯 Used for the Hindi, Marathi and Gujarati voice. The authors trained it on 1,417 hours of speech in 11 Indian languages.

### 🔣 Blissymbolics
- 👥 Created by **Charles K. Bliss** (1897–1985); maintained and published by **Blissymbolics Communication International (BCI)**
- 📄 *Semantography*, Charles K. Bliss (first published 1949) · [BCI](https://www.blissymbolics.org/) · [W3C AAC Symbol Registry](https://www.w3.org/TR/aac-registry/)
- 🎯 Used for all 6,551 symbols (BCI Authorized Vocabulary, unmodified, CC BY-SA 4.0) and for the BCI-AV numbers of the 312 added words. BCI is not responsible for this application.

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

Both entries are the ones the authors publish in their own repositories. For Blissymbols, credit Blissymbolics Communication International (<https://www.blissymbolics.org/>).

</details>

Every other component and its licence is listed in [`NOTICE.md`](NOTICE.md).

## 📄 License

**CC BY-NC-SA 4.0**, see [`LICENSE`](LICENSE). Third-party models, fonts and symbols keep their own licences: [`NOTICE.md`](NOTICE.md).
Blissymbols © Blissymbolics Communication International (BCI), CC BY-SA 4.0.
