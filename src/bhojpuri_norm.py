"""
bhojpuri_norm.py  --  FROZEN Tier-1 normalizer for Bhojpuri / Devanagari ASR evaluation
=========================================================================================
Version : T1-1.0   (do NOT edit after you start scoring models; if you must, bump the
                    version and re-score EVERYTHING. `rules_fingerprint()` prints a hash
                    of the rule tables so you can cite it in the paper / repo.)

Design principle
----------------
Tier 1 = ONLY deterministic, meaning-preserving orthographic folds.
Anything that can change the identity of a word is NOT here:
    * vowel length (कि/की, दिन/दीन, कृषि/कृषी, रउआ/रऊआ)  -> Tier 2 (kept distinct)
    * split / fused words (यूपी आई / यूपीआई)              -> lattice (Condition C)
    * dialect / lexical variants (जीरो / शून्य)            -> lattice (Condition C)
    * digits <-> number words                             -> NOT touched here

Rules (applied in this exact order)
-----------------------------------
 R1  Unicode NFC
 R2  Remove zero-width chars (ZWJ U+200D, ZWNJ U+200C, ZWSP U+200B, BOM U+FEFF)
 R3  Nukta standardisation: precomposed nukta letters (U+0958..U+095F) are decomposed,
     then the nukta sign (U+093C) is DELETED (ज़->ज, फ़->फ, ड़->ड, ढ़->ढ, ...)
     [ड़/ढ़ -> ड/ढ is a deliberate, documented over-fold: transcribers use them
      inconsistently; flag as an assumption in the paper]
 R4  Chandrabindu -> anusvara  (ँ U+0901 -> ं U+0902)
 R5  Homorganic-nasal-conjunct -> anusvara:
        ङ् + ka-varga | ञ् + ca-varga | ण् + ṭa-varga | न् + ta-varga | म् + pa-varga
     (geminate nasals like न्न, म्म are NOT touched: next letter is not a stop)
 R6  Avagraha (ऽ U+093D) deleted   (हऽ -> ह)
 R7  Punctuation (danda, comma, full stop, ?, !, quotes, hyphen, etc.) -> space
 R8  Whitespace collapse + strip

Usage
-----
    from bhojpuri_norm import normalize_bhojpuri_tier1 as n1
    n1("हऽ पाँच")   ->  "ह पांच"
"""
import hashlib
import re
import unicodedata

NORMALIZER_VERSION = "T1-1.0"

# ---------------- R2 ----------------
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)

# ---------------- R3 ----------------
_NUKTA = "\u093c"
_PRECOMPOSED_NUKTA = {  # U+0958..U+095F  ->  base letter (+ nukta, which is removed)
    "\u0958": "\u0915",  # क़ -> क
    "\u0959": "\u0916",  # ख़ -> ख
    "\u095a": "\u0917",  # ग़ -> ग
    "\u095b": "\u091c",  # ज़ -> ज
    "\u095c": "\u0921",  # ड़ -> ड
    "\u095d": "\u0922",  # ढ़ -> ढ
    "\u095e": "\u092b",  # फ़ -> फ
    "\u095f": "\u092f",  # य़ -> य
}

# ---------------- R4 / R5 ----------------
_ANUSVARA = "\u0902"
_CHANDRABINDU = "\u0901"
_VIRAMA = "\u094d"

_VARGA = {
    "\u0919": "कखगघ",    # ङ  -> ka-varga
    "\u091e": "चछजझ",    # ञ  -> ca-varga
    "\u0923": "टठडढ",    # ण  -> ṭa-varga
    "\u0928": "तथदध",    # न  -> ta-varga
    "\u092e": "पफबभ",    # म  -> pa-varga
}
_NASAL_CONJUNCT = re.compile(
    "(" + "|".join(re.escape(n) for n in _VARGA) + ")" + _VIRAMA + "([\u0915-\u0939])"
)


def _nasal_repl(m: re.Match) -> str:
    nasal, nxt = m.group(1), m.group(2)
    return _ANUSVARA + nxt if nxt in _VARGA[nasal] else m.group(0)


# ---------------- R6 ----------------
_AVAGRAHA = "\u093d"

# ---------------- R7 ----------------
_PUNCT = re.compile(r"[\u0964\u0965.,;:!?\"'\u2018\u2019\u201c\u201d()\[\]{}\-\u2013\u2014/\\|_*#@%&+=<>~`^]")
_WS = re.compile(r"\s+")


def normalize_bhojpuri_tier1(text: str) -> str:
    if text is None:
        return ""
    t = unicodedata.normalize("NFC", str(text))                    # R1
    t = t.translate(_ZERO_WIDTH)                                   # R2
    for pc, base in _PRECOMPOSED_NUKTA.items():                    # R3
        t = t.replace(pc, base)
    t = unicodedata.normalize("NFC", t).replace(_NUKTA, "")        # R3 (nukta sign)
    t = t.replace(_CHANDRABINDU, _ANUSVARA)                        # R4
    t = _NASAL_CONJUNCT.sub(_nasal_repl, t)                        # R5
    t = t.replace(_AVAGRAHA, "")                                   # R6
    t = _PUNCT.sub(" ", t)                                         # R7
    t = _WS.sub(" ", t).strip()                                    # R8
    return t


def rules_fingerprint() -> str:
    """Short hash of all rule tables -> cite in the paper / repo README."""
    blob = repr((NORMALIZER_VERSION, sorted(_PRECOMPOSED_NUKTA.items()), sorted(_VARGA.items()),
                 _PUNCT.pattern, _NASAL_CONJUNCT.pattern))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# ---------------- Tier-2 helper (NOT applied in Tier 1) ----------------
_VOWEL_LEN = str.maketrans({
    "\u093f": "\u0940", "\u0907": "\u0908",   # ि -> ी , इ -> ई
    "\u0941": "\u0942", "\u0909": "\u090a",   # ु -> ू , उ -> ऊ
    "\u0943": "\u093f",                        # ृ -> ि  (कृषि ~ किषि) used only for diagnosis
})


def vowel_length_key(word: str) -> str:
    """Key that collapses short/long vowels. Used ONLY to *detect* Tier-2 pairs
    (diagnosis in the error taxonomy), never to merge words for scoring."""
    return normalize_bhojpuri_tier1(word).translate(_VOWEL_LEN)


# ---------------- self-tests ----------------
def _selftest():
    n = normalize_bhojpuri_tier1
    cases = [
        # (input, expected)
        ("हऽ", "ह"),
        ("पाँच", "पांच"),                       # chandrabindu -> anusvara
        ("पन्च", "पंच"),                        # न् + च is NOT same varga (ta vs ca) -> unchanged below
        ("गङ्गा", "गंगा"),                       # ङ् + ग
        ("चञ्चल", "चंचल"),                       # ञ् + च
        ("दण्ड", "दंड"),                         # ण् + ड
        ("सन्त", "संत"),                         # न् + त
        ("सम्बन्ध", "संबंध"),                    # म् + ब , न् + ध
        ("अन्न", "अन्न"),                        # geminate nasal untouched
        ("सम्मान", "सम्मान"),                    # geminate untouched
        ("ज़रूर", "जरूर"),                       # nukta removed
        ("\u095b\u0930\u0942\u0930", "जरूर"),   # precomposed ज़
        ("फ़ोन", "फोन"),
        ("कि", "कि"), ("की", "की"),              # Tier 2: stay distinct
        ("दिन", "दिन"), ("दीन", "दीन"),
        ("कृषि", "कृषि"), ("कृषी", "कृषी"),
        ("यूपी आई", "यूपी आई"), ("यूपीआई", "यूपीआई"),   # split/fused untouched (lattice job)
        ("जीरो", "जीरो"), ("शून्य", "शून्य"),            # lexical untouched (lattice job)
        ("  राम,  श्याम। ", "राम श्याम"),
        ("a\u200db", "ab"),
    ]
    # NOTE: the second case is deliberately expected to stay "पन्च" -> fix expectation:
    cases[2] = ("पन्च", "पन्च")
    bad = [(i, e, n(i)) for i, e in cases if n(i) != e]
    assert not bad, f"selftest failures: {bad}"
    # idempotence
    for i, _ in cases:
        assert n(n(i)) == n(i), f"not idempotent on {i!r}"
    return True


if __name__ == "__main__":
    _selftest()
    print("normalizer", NORMALIZER_VERSION, "| fingerprint", rules_fingerprint(), "| selftest OK")
