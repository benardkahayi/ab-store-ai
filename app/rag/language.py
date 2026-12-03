"""Detect whether a customer wrote in Kiswahili or English.

Used when the website does not send a language. Deliberately simple: counts
common Kiswahili and English words, plus typical Kiswahili verb forms
(e.g. "unafunga", "umefika", "nataka", "nalipaje", "sijapata").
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

# Other common spoken forms (added 2026-12-03):
#   na-lipa, na-tuma   short "ni-na-": I am paying / sending (ends in a vowel)
#   -je                "how?" question ending: nalipa-je, nifanye-je
#   si-ja-, ha-ja-     "not yet": si-ja-pata, ha-ja-fika
SWAHILI_SPOKEN = re.compile(r"^(na[a-z]{2,}[aeiou]|[a-z]{3,}je|(si|ha|hatu|ham|hawa)ja[a-z]{2,})$")

# Words that fit the verb pattern but are brands or English.
NOT_SWAHILI = {
    "alibaba", "aliexpress", "unable", "america", "american", "amend",
    "amenity", "anatomy", "analysis", "analyst", "atlantic", "akita",
    # English words that start with "na" and end in a vowel.
    "name", "nature", "native", "narrate", "narrative", "navigate", "nausea",
    "nadine", "nairobi", "namibia", "nano", "napa", "nape",
    "naive", "nationwide", "nationalize", "naturalize", "namesake", "nacho", "navigable",
}


def _looks_swahili(word: str) -> bool:
    if word in SWAHILI_WORDS:
        return True
    if word in NOT_SWAHILI:
        return False
    return bool(SWAHILI_VERB.match(word) or SWAHILI_SPOKEN.match(word))


def detect_language(text: str) -> str:
    """Return "sw" for Kiswahili or "en" for English (the default on a tie)."""
    words = re.findall(r"[a-z]+", text.casefold())
    swahili = sum(_looks_swahili(word) for word in words)
    english = sum(word in ENGLISH_WORDS for word in words)
    return "sw" if swahili > english else "en"
