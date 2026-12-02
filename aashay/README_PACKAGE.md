# aashay

Dependency-free core of **AASHAY** (Augmentative Alternative System for Indic Languages): a suffix index, the keystroke-saving
(KSR@5) harness, n-gram word-order search, a command line, and a Python client for a running AASHAY server. It runs on the CPU with
the Python standard library only (Python 3.10 or newer).

The web app, the language-model adapters, the speech engine and the training code are **not** in this package; they live in the
repository: <https://github.com/LatentContext/AASHAY>

## Install

```
pip install aashay              # command line, suffix index, KSR harness, word-order search, client
pip install "aashay[ranker]"    # adds numpy, needed only by aashay_lm.stack_predictor (the learned re-ranker)
```

## Command line

The commands work on a model bundle (an `index/` and a `data/` folder, built with `aashay/phone/build_bundle.py` in the repository).

```
aashay info     --bundle DIR
aashay predict  --bundle DIR --lang hi --context "मुझे पानी" --top 5
aashay unjumble --bundle DIR --lang en --chips water want I
aashay ksr      --bundle DIR --lang hi --file messages.txt
```

`--lang` is one of `en`, `hi`, `mr`, `gu`.

## Python

```python
from aashay_lm.client import AashayClient

client = AashayClient("http://localhost:8000")
client.sign_in("user", "password")
client.predict_next(["मुझे"], language="hi")
```

## Licence

CC BY-NC-SA 4.0 (non-commercial, share alike). Third-party components keep their own licences; see `NOTICE.md` in the repository.
