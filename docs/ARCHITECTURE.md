# Architecture

```
 browser (React page, static files)                       application server (FastAPI)                  models and stores
┌──────────────────────────────────┐   HTTPS/JSON   ┌───────────────────────────────────────┐   ┌────────────────────────────┐
│ board · sentence strip · access  │ ─────────────▶ │ account gate (cookie session)         │──▶│ Redis: accounts, sessions, │
│ panel · account pages            │                │ /predict_next   next-word prediction  │   │        personal lists      │
│ IndexedDB: saved speech clips    │ ◀───────────── │ /api/unjumble   word order            │   │ count models (word/char    │
│ service worker: offline pack     │                │ /generate       checked sentence      │   │   n-gram, suffix index,HMM)│
└──────────────────────────────────┘                │ /api/tts        speech + audio cache  │   │ LoRA adapters + re-rankers │
                                                    └───────────────────────────────────────┘   │ sentence model, IndicF5    │
                                                                                                └────────────────────────────┘
```

## Prediction
1. The count-model stack proposes a shortlist (word and character n-grams, a suffix index with a context cap, an HMM for the legacy path).
2. A language model with a per-language LoRA adapter scores the shortlist; a small learned re-ranker (numpy) mixes both signals.
3. Each layer is optional: if a file or model is missing the previous layer answers (ranker → fixed mixture → count order → HMM).

## Word order
Scrambled words are ordered by a beam search over permutations with the remaining-multiset constraint (no word is added, dropped or
repeated), scored by an n-gram model and, when present, a language-model adapter.

## Sentences
Chosen concepts and polarity go to a small instruction model; a semantic gate compares the sentence with the selection (including
yes / no) and shows the result as a suggestion. Nothing is spoken until the person chooses it.

## Speech and caches
`/api/tts` synthesises with IndicF5 and stores the clip in the server audio cache (bounded, least recently used dropped first). The
browser keeps every clip it has played in IndexedDB and replays it without a request; while the person is idle it downloads the words
on screen with `priority: "low"`, which the server refuses (HTTP 429) while the person's own speech is running. A saved clip is reused
only for the voice that made it.

## Interface
The new layout and the classic layout are one page: every rule of the new one is scoped to `html[data-ui="pro"]`. `frontend/ui-mode.js`
switches them (settings, `Ctrl+Alt+U`, `?ui=classic`, `indic-generative-aac/scripts/ui_rollback.sh`). On the Core page the words fill
the grid column by column in colour order so that every colour forms one connected block (`placeColourColumns` in `frontend/index.html`).

## Accounts
Local accounts (scrypt password hashes) and optional Google sign-in; sessions are cookies backed by Redis. See `ACCOUNTS.md`.
