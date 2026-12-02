# Bliss symbols in AASHAY

The Blissymbols in `svg/` and the word lookup in `bliss-index.json` come from the **BCI Authorized Vocabulary**,
published by **Blissymbolics Communication International (BCI)** — https://www.blissymbolics.org/ —
under the **Creative Commons Attribution-ShareAlike 4.0 International** licence (CC BY-SA 4.0):
https://creativecommons.org/licenses/by-sa/4.0/

* Packaged by `@bci-av/assets` 0.1.0 (Karl Norling, MIT licence for the packaging code), https://github.com/karlnorling/bci-av
* The 6,551 SVG files are included **unmodified**. The app only scales them on screen and, in dark mode, inverts their colour with a CSS filter (a display change; no file was edited).
* `bliss-index.json` maps English glosses (and the board's concept keys) to symbol file names; the mapping was made for this app.
* Share-alike applies to the symbols: if you redraw or recolour them and redistribute them, release those versions under CC BY-SA 4.0 too. It does not apply to the application code.
* BCI is not responsible for this application. Credit BCI, not the packaging, when you reuse the symbols.
* **Symbol numbers (W3C AAC Registry).** The extra vocabulary (`../vocabulary-extra.js`, 312 words) names each symbol by its BCI-AV number, the identifier used by the W3C AAC Registry (https://www.w3.org/TR/aac-registry/, a draft co-published with BCI; it lists the same BCI Authorized Vocabulary). `bliss-index.json` → `ids` maps those numbers to the files in `svg/`; the table with the registry glosses each word was matched on is `aashay/tools/vocabulary-extra-source.tsv`.
