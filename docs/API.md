# REST API

All endpoints except `/api/health` and `/api/auth/*` need a signed-in session cookie. Writes must come from the same origin (send an
`Origin` header equal to the server address). The Python client (`aashay/aashay_lm/client.py`) does both.

## Account
```
POST /api/auth/signup   {"name": "...", "username": "...", "password": "..."}
POST /api/auth/login    {"username": "...", "password": "..."}        -> sets the aac_session cookie
```
Usernames: 3–64 characters from `a-z 0-9 . _ @ + -`; passwords at least 8 characters. More than 20 attempts from one address within 10 minutes are answered with `429`.

## Prediction and word order
```
POST /predict_next      {"context": "", "current_words": ["मुझे"], "language": "hi", "prefix": ""}
  -> {"suggestions": [{"word": "पानी", ...}, ...]}                      languages: hi, mr, gu, en

POST /api/unjumble      {"context": "", "current_words": ["पानी", "चाहिए", "मुझे"], "language": "hi"}
  -> {"status": "suggested", "unjumbled": [the words in sentence order], "sentence": "...", "score": ..., "order": [...]}
```

## Speech
```
POST /api/tts           {"text": "पानी चाहिए", "language": "hi", "voice_id": "hi", "priority": "normal"}
  -> {"audio_b64": "<WAV, base64>", "cache_hit": false, "sample_rate": 24000, "voice_source": "default", ...}
```
`priority: "low"` is for background downloads: the server answers `429` with `Retry-After` while a normal request is running.
`GET /api/audio-cache` reports the cache, `DELETE /api/audio-cache` clears generated clips (bundled recordings are kept).

## Sentence from concepts
```
POST /generate          {"entities": ["WATER"], "concept_ids": ["WANT", "WATER"], "language": "hi", "intent": "REQUEST", ...}
```
The full request model is `AACRequest` in `indic-generative-aac/backend/app.py`.

## Status and interactive docs
`GET /api/health` -> `{"status": "ok", "tts_ready": true, ...}`; `GET /api/models` lists the loaded components. FastAPI's interactive OpenAPI pages are at `/docs` and `/redoc`.
