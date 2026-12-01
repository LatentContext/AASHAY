"""Python client for a running AASHAY server (standard library only).

    from aashay_lm.client import AashayClient

    client = AashayClient("http://127.0.0.1:8000")
    client.sign_in("my-username", "my-password")          # or set AASHAY_USER / AASHAY_PASSWORD
    client.predict_next(["मुझे"], language="hi")           # -> ['पानी', 'खाना', ...]
    client.unjumble(["पानी", "चाहिए", "मुझे"], language="hi")
    client.speak("पानी चाहिए", language="hi", path="out.wav")

The server keeps every request behind an account, so a username and password are needed. The client never stores them and has
no built-in account; create one on the sign-up page of your own server (or with `sign_up`).
"""
from __future__ import annotations

import base64
import http.cookiejar
import json
import os
import urllib.error
import urllib.request
from typing import Any

LANGUAGES = ("hi", "mr", "gu", "en")


class AashayError(RuntimeError):
    """The server answered with an error (`status` is the HTTP status, `detail` the server's message)."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status, self.detail = status, detail


class AashayClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self._jar))

    # ------------------------------------------------------------------ transport
    def _request(self, method: str, path: str, body: dict | None = None) -> Any:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.base_url + path, data=data, method=method)
        request.add_header("Origin", self.base_url)                    # the server only accepts same-origin writes
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                detail = json.loads(raw).get("detail", raw.decode("utf-8", "replace"))
            except (ValueError, AttributeError):
                detail = raw.decode("utf-8", "replace")
            raise AashayError(error.code, str(detail)) from None
        return json.loads(raw) if raw else None

    @staticmethod
    def _language(language: str) -> str:
        if language not in LANGUAGES:
            raise ValueError(f"language must be one of {LANGUAGES}, not {language!r}")
        return language

    # ------------------------------------------------------------------ account
    def sign_up(self, name: str, username: str, password: str) -> dict:
        """Create an account on the server and stay signed in."""
        return self._request("POST", "/api/auth/signup", {"name": name, "username": username, "password": password})

    def sign_in(self, username: str | None = None, password: str | None = None) -> dict:
        """Sign in; without arguments the environment variables AASHAY_USER and AASHAY_PASSWORD are used."""
        username = username or os.environ.get("AASHAY_USER", "")
        password = password or os.environ.get("AASHAY_PASSWORD", "")
        if not username or not password:
            raise ValueError("give a username and password, or set AASHAY_USER and AASHAY_PASSWORD")
        return self._request("POST", "/api/auth/login", {"username": username, "password": password})

    # ------------------------------------------------------------------ service
    def health(self) -> dict:
        """Server and speech-engine status (needs no sign-in)."""
        return self._request("GET", "/api/health")

    def predict_next(self, words: list[str], language: str = "hi", context: str = "", prefix: str = "") -> list[str]:
        """Next-word suggestions for the words chosen so far (best first)."""
        reply = self._request("POST", "/predict_next", {"context": context, "current_words": list(words),
                                                        "language": self._language(language), "prefix": prefix})
        return [item["word"] if isinstance(item, dict) else str(item) for item in (reply or {}).get("suggestions", [])]

    def unjumble(self, words: list[str], language: str = "hi", context: str = "") -> dict:
        """Put scrambled words into the most likely order; returns {'words': [...], 'score': float, 'raw': server reply}."""
        reply = self._request("POST", "/api/unjumble", {"context": context, "current_words": list(words),
                                                        "language": self._language(language)}) or {}
        ordered = reply.get("unjumbled", reply.get("words", list(words)))
        if isinstance(ordered, str):
            ordered = ordered.split()
        return {"words": list(ordered), "score": reply.get("score"), "raw": reply}

    def speak(self, text: str, language: str = "hi", path: str | None = None) -> bytes:
        """Speech for `text` as WAV bytes; written to `path` when given. Repeated texts come from the server's audio cache."""
        reply = self._request("POST", "/api/tts", {"text": text, "language": self._language(language), "voice_id": language})
        audio = base64.b64decode(reply["audio_b64"])
        if path:
            with open(path, "wb") as handle:
                handle.write(audio)
        return audio
