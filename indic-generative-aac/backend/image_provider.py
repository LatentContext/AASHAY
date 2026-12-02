"""
image_provider.py - the OpenAI key and the picture request for AI symbols (My Words pictures).

Where the key comes from (first that exists):
  1. the key saved from the Settings screen:  <repo>/.runtime/secrets/openai_api_key   (folder 0700, file 0600, ignored by git; AAC_SECRETS_DIR moves it)
  2. the OPENAI_API_KEY environment variable of the server
The key never goes back to the browser (only a masked form such as sk-...AbCd), is never written to a log, and is checked against OpenAI before it is saved.
Environment: SYMBOL_IMAGE_MODEL (default gpt-image-1; dall-e-3 is tried next when the account has no access to it),
             OPENAI_IMAGES_URL / OPENAI_MODELS_URL (only for tests against a local stand-in server).
"""
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("AASHAY_HOME") or Path(__file__).resolve().parents[2])
SECRETS = Path(os.environ.get("AAC_SECRETS_DIR") or (ROOT / ".runtime" / "secrets"))
KEY_FILE = SECRETS / "openai_api_key"
IMAGES_URL = os.environ.get("OPENAI_IMAGES_URL", "https://api.openai.com/v1/images/generations")
MODELS_URL = os.environ.get("OPENAI_MODELS_URL", "https://api.openai.com/v1/models")
KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_\-]{16,300}")


class ProviderError(Exception):
    """a problem the user can act on; status is the HTTP status the API answers with"""
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


def saved_key():
    try:
        value = KEY_FILE.read_text(encoding="utf-8").strip()
        return value or None
    except OSError:
        return None


def resolve():
    """-> (key, source) with source 'settings' | 'environment', or (None, None)"""
    key = saved_key()
    if key:
        return key, "settings"
    key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    return (key, "environment") if key else (None, None)


def mask(key):
    return None if not key else (key[:3] + "…" + key[-4:] if len(key) > 10 else "…")


def status():
    key, source = resolve()
    return {"configured": bool(key), "source": source, "masked": mask(key), "model": os.environ.get("SYMBOL_IMAGE_MODEL", "gpt-image-1")}


def save_key(key):
    SECRETS.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(SECRETS, 0o700)
    except OSError:
        pass
    tmp = KEY_FILE.with_name(KEY_FILE.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(key)
    os.replace(tmp, KEY_FILE)
    os.chmod(KEY_FILE, 0o600)


def delete_key():
    try:
        KEY_FILE.unlink()
        return True
    except FileNotFoundError:
        return False


def _call(req, timeout):
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8") or "{}")
        except Exception:
            body = {}
        return exc.code, body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(502, "Could not reach OpenAI (" + type(exc).__name__ + "). Check the internet connection and try again.")


def _explain(status_code, body):
    err = (body or {}).get("error") or {}
    code, text = (err.get("code") or ""), (err.get("message") or "")
    if status_code == 401:
        return ProviderError(401, "OpenAI rejected this key. Check that it was copied completely and has not been revoked.")
    if status_code == 429:
        if "quota" in code or "quota" in text.lower() or "billing" in text.lower():
            return ProviderError(402, "This OpenAI account has no credit left for pictures. Add credit in the OpenAI billing page, then try again.")
        return ProviderError(429, "OpenAI says too many requests right now. Wait a moment and try again.")
    if status_code == 403:
        return ProviderError(403, "This OpenAI key has no access to picture generation (the organisation may need to be verified for this model).")
    if status_code == 400 and ("content_policy" in code or "safety" in text.lower()):
        return ProviderError(422, "OpenAI did not accept this word for a picture. Try a different word.")
    return ProviderError(502, "OpenAI could not make the picture (HTTP %s)." % status_code)


def verify(key):
    """-> 'ok' | 'invalid' | 'unreachable'  (a cheap read-only call; it uses no picture credit)"""
    req = urllib.request.Request(MODELS_URL, headers={"Authorization": "Bearer " + key})
    try:
        code, _ = _call(req, 20)
    except ProviderError:
        return "unreachable"
    if code == 200:
        return "ok"
    if code in (401, 403):
        return "invalid" if code == 401 else "ok"            # 403 on /models: the key is real but restricted; the picture call decides
    return "unreachable"


def generate(word, key=None):
    """-> base64 PNG of a pictogram for the word; raises ProviderError with a message that can be shown to the user"""
    key = key or resolve()[0]
    if not key:
        raise ProviderError(501, "No OpenAI key yet. Add it in Settings > AI pictures.")
    prompt = ("A simple, clear AAC communication pictogram representing the word '%s'. Flat vector icon style, bold outlines, bright friendly colors, centered subject, "
              "plain white background, no text or letters." % word)
    models = [os.environ.get("SYMBOL_IMAGE_MODEL", "gpt-image-1"), "dall-e-3"]
    last = None
    for index, model in enumerate(dict.fromkeys(models)):
        payload = {"model": model, "prompt": prompt, "n": 1, "size": "1024x1024"}
        if model.startswith("dall-e"):
            payload["response_format"] = "b64_json"
        req = urllib.request.Request(IMAGES_URL, data=json.dumps(payload).encode("utf-8"), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        code, body = _call(req, 120)
        if code == 200:
            data = (body.get("data") or [{}])[0]
            if data.get("b64_json"):
                return data["b64_json"]
            last = ProviderError(502, "OpenAI returned no picture data.")
            continue
        err = _explain(code, body)
        if code in (401, 429) or err.status in (402, 422):
            raise err                                          # a wrong key, no credit or a refused word does not change with another model
        last = err                                             # no access to this model (403/404/400): try the next one
    raise last or ProviderError(502, "OpenAI could not make the picture.")
