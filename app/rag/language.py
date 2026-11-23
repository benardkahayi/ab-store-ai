"""Detect whether a customer wrote in Kiswahili or English.

Used when the website does not send a language. Deliberately simple: counts
common Kiswahili and English words, plus typical Kiswahili verb forms
(e.g. "unafunga", "umefika", "nataka").
"""

import re

SWAHILI_WORDS = {
    "na", "ni", "ya", "wa", "za", "la", "kwa", "je", "nini", "gani", "vipi",
    "ngapi", "lini", "wapi", "kwanini", "mimi", "wewe", "sisi", "nyinyi",
    "yangu", "wangu", "langu", "zangu", "yako", "wako", "yenu", "wenu",
    "hii", "hiyo", "huu", "huo", "hapa", "pale", "tu", "sana", "bado",
    "habari", "mambo", "samahani", "asante", "tafadhali", "karibu", "hapana",
    "ndiyo", "ndio", "sawa", "naomba", "nataka", "naweza", "nina", "mna",
    "mzigo", "bei", "bidhaa", "malipo", "namba", "shilingi", "siku", "wiki",
    "kutoka", "kwenda", "mpaka", "hadi", "kuagiza", "oda", "muda", "mrefu",
}

ENGLISH_WORDS = {
    "the", "is", "are", "was", "what", "how", "when", "where", "why", "which",
    "do", "does", "did", "can", "could", "will", "would", "i", "my", "me",
    "you", "your", "we", "our", "to", "of", "and", "for", "with", "from",
    "it", "this", "that", "please", "hello", "hi", "thanks", "much", "many",
}

# Subject prefix + tense marker + stem, e.g. u-na-funga, u-me-fika, ni-ta-lipa.
SWAHILI_VERB = re.compile(r"^(ni|u|a|tu|m|wa)(na|me|ta|li|ki)[a-z]{3,}$")

# Words that fit the verb pattern but are brands or English.
NOT_SWAHILI = {
    "alibaba", "aliexpress", "unable", "america", "american", "amend",
    "amenity", "anatomy", "analysis", "analyst", "atlantic", "akita",
}


def detect_language(text: str) -> str:
    """Return "sw" for Kiswahili or "en" for English (the default on a tie)."""
    words = re.findall(r"[a-z]+", text.casefold())
    swahili = sum(word in SWAHILI_WORDS or (word not in NOT_SWAHILI and bool(SWAHILI_VERB.match(word))) for word in words)
    english = sum(word in ENGLISH_WORDS for word in words)
    return "sw" if swahili > english else "en"
