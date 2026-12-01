"use strict";
/* Blissymbolics for AASHAY: the symbol files live in /static/bliss/svg (BCI Authorized Vocabulary, CC BY-SA 4.0, unmodified; see bliss/ATTRIBUTION.md).
   bliss-index.json is fetched once, when the "Bliss symbols" appearance is first used.  A word without a Bliss symbol falls back to the line drawing / emoji (aac-visuals.js). */
(function () {
  const BASE = '/static/bliss/';
  let index = null, loading = null; const listeners = new Set();
  const norm = text => String(text || '').toLowerCase().replace(/_/g, ' ').replace(/\s*\([^)]*\)/g, '').replace(/["'“”‘’!?.,;:]/g, '').replace(/\s+/g, ' ').trim();
  function load() {
    if (index) return Promise.resolve(index);
    if (!loading) loading = fetch(BASE + 'bliss-index.json?v=3', { credentials: 'same-origin' }).then(r => { if (!r.ok) throw new Error('Bliss index ' + r.status); return r.json(); })
      .then(json => { index = json; listeners.forEach(fn => { try { fn(); } catch (_) {} }); return index; }).catch(() => { loading = null; return null; });
    return loading;
  }
  // the symbol file for a board item ({k, labels:{en}}), a typed or predicted word ({word}) or a plain string; null when there is none
  function slugFor(item) {
    if (!index) return null;
    const entry = typeof item === 'string' ? { word: item } : (item || {});
    if (entry.bciav && index.ids && index.ids[entry.bciav]) return index.ids[entry.bciav];               // the word's BCI-AV number (W3C AAC Registry)
    if (entry.k && index.concepts[entry.k]) return index.concepts[entry.k];
    const tries = [entry.labels && entry.labels.en, entry.word, entry.label, entry.k && String(entry.k).replace(/_/g, ' ')];
    for (const raw of tries) {
      const w = norm(raw); if (!w) continue;
      if (index.words[w]) return index.words[w];
      if (w.length > 3 && w.endsWith('s') && index.words[w.slice(0, -1)]) return index.words[w.slice(0, -1)];            // plural
      if (w.length > 4 && w.endsWith('es') && index.words[w.slice(0, -2)]) return index.words[w.slice(0, -2)];
    }
    return null;
  }
  window.AACBliss = {
    load, slugFor, ready: () => !!index, url: slug => BASE + 'svg/' + slug + '.svg', onReady: fn => { listeners.add(fn); return () => listeners.delete(fn); },
    credit: { text: 'Bliss symbols © Blissymbolics Communication International (BCI), CC BY-SA 4.0; symbol numbers follow the W3C AAC Registry (BCI-AV)', link: 'https://www.blissymbolics.org/', licence: 'https://creativecommons.org/licenses/by-sa/4.0/' }
  };
})();
