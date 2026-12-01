"""Normalisation, tokenisation and character units (plan: NFC + pinned lexical tokenizer, grapheme proxy for Indic scripts)."""
import re, unicodedata
_WORD = re.compile(r"[\wऀ-ॿ઀-૿']+", re.UNICODE)

def nfc(s): return unicodedata.normalize("NFC", s)

def tokens(text, lower=True):
    """Pinned lexical tokenizer: NFC, optional lowercase, word characters incl. Devanagari/Gujarati marks and apostrophe.
    Punctuation is dropped (policy recorded in every export)."""
    t = nfc(text)
    return _WORD.findall(t.lower() if lower else t)

def _is_ext(ch):
    c = unicodedata.category(ch)
    return c in ("Mn", "Mc", "Me") or ch in "‍‌"

def units(text, unit="grapheme"):
    """Typing units. 'codepoint' = one per code point; 'grapheme' = extended-grapheme proxy: a base character plus following
    combining marks / ZWJ / ZWNJ, and a virama joins the next consonant (conjunct) -- an approximation of UAX #29 sufficient for
    Devanagari and Gujarati; documented as a proxy, not an IME action count."""
    if unit == "codepoint": return list(text)
    out, join_next = [], False
    for ch in text:
        if out and (_is_ext(ch) or join_next):
            out[-1] += ch
        else:
            out.append(ch)
        join_next = ch in ("्", "્")   # virama: next consonant joins
    return out
