"""Minimal use of the Python client. Start a server first (README, Quick start), create an account on /signup, then:

    AASHAY_USER=my-username AASHAY_PASSWORD=my-password python3 examples/quickstart.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "aashay"))
from aashay_lm.client import AashayClient  # noqa: E402

client = AashayClient(os.environ.get("AASHAY_URL", "http://127.0.0.1:8000"))
print("server:", client.health().get("status"))
client.sign_in()                                           # AASHAY_USER / AASHAY_PASSWORD

print("next words after 'मुझे':", client.predict_next(["मुझे"], language="hi")[:5])
print("word order:", client.unjumble(["पानी", "चाहिए", "मुझे"], language="hi")["words"])
audio = client.speak("पानी चाहिए", language="hi", path="water.wav")
print("speech: %d bytes written to water.wav" % len(audio))
