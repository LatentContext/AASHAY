"""Lightweight rule chunker (no POS tagger).  Keeps together what a person keeps together when solving a jumble:
English  : determiner+word, preposition+(determiner)+word, auxiliary+next word.
Hindi/Marathi/Gujarati (verb-final, postpositional): a postposition or auxiliary attaches to the PREVIOUS word.
chunks(tokens, lang) -> list of units (each a tuple of tokens, order preserved)."""
EN_DET = {"a", "an", "the", "my", "your", "his", "her", "its", "our", "their", "this", "that", "these", "those", "some", "any", "many", "much", "every", "each", "no"}
EN_PREP = {"in", "on", "at", "by", "for", "with", "to", "from", "of", "about", "into", "over", "under", "after", "before", "near", "like"}
EN_AUX = {"am", "is", "are", "was", "were", "be", "been", "can", "could", "will", "would", "shall", "should", "may", "might", "must", "do", "does", "did", "have", "has", "had"}
POST = {
    "hi": {"को", "से", "में", "पर", "का", "की", "के", "ने", "तक", "लिए", "साथ", "बाद", "पहले", "है", "हैं", "था", "थी", "थे", "हो", "रहा", "रही", "रहे", "होगा", "होगी", "सकता", "सकती", "चाहिए"},
    "mr": {"ला", "ने", "मध्ये", "साठी", "चा", "ची", "चे", "च्या", "वर", "पासून", "आहे", "आहेत", "होता", "होती", "होते", "नाही", "आणि"},
    "gu": {"ને", "થી", "માં", "પર", "નો", "ની", "નું", "ના", "માટે", "છે", "છો", "છીએ", "હતું", "હતી", "હતા", "નથી", "સાથે"},
}
def chunks(tokens, lang):
    n = len(tokens); units = []; i = 0
    if lang == "en":
        while i < n:
            t = tokens[i]; j = i + 1
            if t in EN_PREP:
                if j < n and tokens[j] in EN_DET: j += 1
                if j < n: j += 1
            elif t in EN_DET:
                if j < n: j += 1
            elif t in EN_AUX and j < n and tokens[j] not in EN_DET and tokens[j] not in EN_PREP:
                j += 1
            units.append(tuple(tokens[i:j])); i = j
        return units
    post = POST.get(lang, set())
    for t in tokens:
        if units and t in post: units[-1] = units[-1] + (t,)
        else: units.append((t,))
    return units
