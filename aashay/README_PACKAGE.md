# aashay_aac

**An open AAC board for Hindi, Marathi and Gujarati, started with one command.**

👆 Choose words → 🔮 Get suggestions → ✅ Check the sentence → 🔊 Speak it

## Install and start

```
pip install "aashay_aac[app]"      # the board and the libraries it needs
aashay start                   # opens on http://127.0.0.1:8000; create an account on first use
```

- 🗄️ **Redis** keeps accounts and personal lists. `aashay start` launches a private one when `redis-server` is installed (Debian or Ubuntu: `sudo apt install redis-server`; macOS: `brew install redis`). To use your own: `aashay start --redis-url redis://HOST:6379/0`.
- ⬇️ **First start** downloads the sentence model (about 1 GB, from Hugging Face) once.
- 📁 **One folder** holds all state: `~/.aashay` (change it with `--home DIR` or `AASHAY_HOME`).
- 🔒 The board listens on this computer only (`--host 127.0.0.1`).
- 🛑 `aashay status` shows whether it runs; `aashay stop` stops it and saves the data.
- 🔊 **Speech** needs the IndicF5 checkpoint, which is not in the package. Without it the board works and Speak shows a message.
- 🧠 The language-model adapters are not in the package. Without them the count models rank the next words.
- 💡 Smaller install without a GPU: `pip install "aashay_aac[app]" --extra-index-url https://download.pytorch.org/whl/cpu`

More options: `aashay start --help`. The command is `aashay`. Source, setup guide and the full README: <https://github.com/LatentContext/AASHAY>

## The core alone

`pip install aashay_aac` (no extras) installs only the dependency-free core: a suffix index, the keystroke-saving (KSR@5) harness, n-gram word-order search, a command line and a Python client. It runs on the CPU with the standard library only (Python 3.10 or newer).

```
pip install "aashay_aac[ranker]"    # adds numpy, needed only for the learned re-ranker
```

The commands below work on a model bundle (an `index/` and a `data/` folder, built with `aashay/phone/build_bundle.py` in the repository). `--lang` is one of `en`, `hi`, `mr`, `gu`.

```
aashay info     --bundle DIR
aashay predict  --bundle DIR --lang hi --context "मुझे पानी" --top 5
aashay unjumble --bundle DIR --lang en --chips water want I
aashay ksr      --bundle DIR --lang hi --file messages.txt
```

```python
from aashay_lm.client import AashayClient

client = AashayClient("http://localhost:8000")
client.sign_in("user", "password")
client.predict_next(["मुझे"], language="hi")
```

## Licence

CC BY-NC-SA 4.0 (non-commercial, share alike). The package also carries third-party material under its own licences: Blissymbols (CC BY-SA 4.0, © Blissymbolics Communication International) and fonts. See `NOTICE.md`.
