# aashay

Dependency-free core of AASHAY (Augmentative Alternative System for Indic Languages): suffix index, keystroke-saving (KSR@5)
harness, word-order search, command line and a Python client for a running AASHAY server.

```
from aashay_lm.client import AashayClient
client = AashayClient("http://localhost:8000"); client.sign_in("user", "password")
client.predict_next(["मुझे"], language="hi")
```
License: CC BY-NC-SA 4.0.
