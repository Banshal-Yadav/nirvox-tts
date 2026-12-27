"""CPU-only ARPAbet G2P front-end for microTTS Milestone 2.

Pure Python stdlib (no pip packages). Parses ``data/cmudict.dict`` and exposes
``text_to_tokens`` / ``encode`` producing ARPAbet phone tokens + per-token
emphasis flags for the fixed 77-token vocabulary.
"""

from __future__ import annotations

import collections
import re
import unicodedata
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CMUDICT_PATH = ROOT_DIR / "data" / "cmudict.dict"

# --------------------------------------------------------------------------- phones
VOWELS = (
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
)
CONSONANTS = (
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG",
    "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
)
VALID_PHONES = frozenset(v + s for v in VOWELS for s in ("0", "1", "2")) | frozenset(CONSONANTS)
assert len(VALID_PHONES) == 69, len(VALID_PHONES)

SPECIAL_TOKENS = ("<pad>", "<sp>", ",", ".", "?", "!", "<laugh>", "<breath>")
PHONE_TOKENS = tuple(sorted(VALID_PHONES))
VOCAB_TOKENS = SPECIAL_TOKENS + PHONE_TOKENS  # 8 + 69 = 77
TOKEN2ID = {t: i for i, t in enumerate(VOCAB_TOKENS)}
PUNCT_CHARS = ",.?!"
TAG_TOKENS = ("<laugh>", "<breath>")
TAG_RE = re.compile(r"(<laugh>|<breath>)")

STATS: collections.Counter = collections.Counter()


def reset_stats() -> None:
    STATS.clear()


# --------------------------------------------------------------------------- cmudict
_CMU: dict[str, list[str]] | None = None


def load_cmudict(path: Path | str = CMUDICT_PATH) -> dict[str, list[str]]:
    """Parse cmudict.dict -> {word: [phones]} (first pronunciation kept)."""
    path = Path(path)
    cmu: dict[str, list[str]] = {}
    bad_phones: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith(";;;"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            word = re.sub(r"\(\d+\)$", "", parts[0]).strip().lower()
            phones = parts[1:]
            for p in phones:
                if p not in VALID_PHONES:
                    bad_phones.add(p)
            if bad_phones:
                raise AssertionError(f"invalid ARPAbet phones in cmudict: {sorted(bad_phones)[:10]}")
            if word not in cmu:
                cmu[word] = phones
    return cmu


def _cmu() -> dict[str, list[str]]:
    global _CMU
    if _CMU is None:
        _CMU = load_cmudict()
    return _CMU


# --------------------------------------------------------------------------- overrides
OVERRIDES: dict[str, list[str]] = {
    # top Expresso OOVs (interjections / slang / acronyms / proper nouns)
    "ew": ["Y", "UW1"],
    "s'mores": ["S", "M", "AO1", "R", "Z"],
    "covid": ["K", "OW1", "V", "IH0", "D"],
    "masala": ["M", "AH0", "S", "AA1", "L", "AH0"],
    "roomba": ["R", "UW1", "M", "B", "AH0"],
    "youtuber": ["Y", "UW1", "T", "UW2", "B", "ER0"],
    "lmao": ["EH1", "L", "EH2", "M", "EY2", "OW1"],
    "aquaman": ["AE1", "K", "W", "AH0", "M", "AE2", "N"],
    "momoa": ["M", "OW0", "M", "OW1", "AH0"],
    "ej": ["IY1", "JH", "EY1"],
    "pb": ["P", "IY1", "B", "IY1"],
    "pst": ["P", "IY1", "EH1", "S", "T", "IY1"],
    "mv": ["EH1", "M", "V", "IY1"],
    "nm": ["EH1", "N", "EH1", "M"],
    "bitly": ["B", "IH1", "T", "L", "IY0"],
    "masterclass": ["M", "AE1", "S", "T", "ER0", "K", "L", "AE2", "S"],
    "fugu": ["F", "UW1", "G", "UW0"],
    "shonda": ["SH", "AA1", "N", "D", "AH0"],
    "rhimes": ["R", "AY1", "M", "Z"],
    "scrubs": ["S", "K", "R", "AH1", "B", "Z"],
    "smoothes": ["S", "M", "UW1", "DH", "Z"],
    "pitty": ["P", "IH1", "T", "IY0"],
    "trippingly": ["T", "R", "IH1", "P", "IH0", "NG", "L", "IY0"],
    "ralphie": ["R", "AE1", "L", "F", "IY0"],
    "victorville": ["V", "IH1", "K", "T", "ER0", "V", "IH2", "L"],
    "sanibel": ["S", "AE1", "N", "AH0", "B", "EH2", "L"],
    "chenowith": ["CH", "EH1", "N", "AH0", "W", "IH0", "TH"],
    "ratajkowski": ["R", "AE2", "T", "AH0", "K", "AW1", "S", "K", "IY0"],
    "agusta": ["AH0", "G", "AH1", "S", "T", "AH0"],
    "brutale": ["B", "R", "UW0", "T", "AA1", "L", "EY0"],
    "cadderbury": ["K", "AE1", "D", "ER0", "B", "EH2", "R", "IY0"],
    "hellhole": ["HH", "EH1", "L", "HH", "OW2", "L"],
    "ridgeview": ["R", "IH1", "JH", "V", "Y", "UW2"],
    "steamboy": ["S", "T", "IY1", "M", "B", "OY2"],
    "yagnik": ["Y", "AA1", "G", "N", "IH0", "K"],
    "abi": ["AE1", "B", "IY0"],
    "rothko's": ["R", "AA1", "TH", "K", "OW0", "Z"],
    "cherrie's": ["CH", "EH1", "R", "IY0", "Z"],
    "talib's": ["T", "AH0", "L", "IY1", "B", "Z"],
}

# single-letter spelling map (also used for all-consonant acronyms)
LETTER_PHONES: dict[str, list[str]] = {
    "a": ["EY1"], "b": ["B", "IY1"], "c": ["S", "IY1"], "d": ["D", "IY1"],
    "e": ["IY1"], "f": ["EH1", "F"], "g": ["JH", "IY1"], "h": ["EY1", "CH"],
    "i": ["AY1"], "j": ["JH", "EY1"], "k": ["K", "EY1"], "l": ["EH1", "L"],
    "m": ["EH1", "M"], "n": ["EH1", "N"], "o": ["OW1"], "p": ["P", "IY1"],
    "q": ["K", "Y", "UW1"], "r": ["AA1", "R"], "s": ["EH1", "S"], "t": ["T", "IY1"],
    "u": ["Y", "UW1"], "v": ["V", "IY1"], "w": ["D", "AH1", "B", "AH0", "L", "Y", "UW2"],
    "x": ["EH1", "K", "S"], "y": ["W", "AY1"], "z": ["Z", "IY1"],
}

CONTRACTION_SUFFIXES = {
    "n't": ["N", "T"],
    "'re": ["R"],
    "'ve": ["V"],
    "'ll": ["L"],
    "'d": ["D"],
    "'m": ["M"],
}

VOICELESS = {"P", "T", "K", "F", "TH", "S", "SH", "CH", "HH"}
SIBILANT = {"S", "Z", "SH", "ZH", "CH", "JH"}


def _last_base_phone(phones: list[str]) -> str:
    return re.sub(r"[0-9]", "", phones[-1]) if phones else ""


def _s_suffix(phones: list[str]) -> list[str]:
    base = _last_base_phone(phones)
    if base in SIBILANT:
        return ["IH0", "Z"]
    if base in VOICELESS:
        return ["S"]
    return ["Z"]


def _ed_suffix(phones: list[str]) -> list[str]:
    base = _last_base_phone(phones)
    if base in ("T", "D"):
        return ["IH0", "D"]
    if base in VOICELESS:
        return ["T"]
    return ["D"]


# --------------------------------------------------------------------------- rule G2P
# ordered (grapheme, phones) rewrite table used only by the deterministic fallback
_RULES: list[tuple[str, list[str]]] = [
    ("tion", ["SH", "AH0", "N"]), ("sion", ["ZH", "AH0", "N"]), ("ture", ["CH", "ER0"]),
    ("ough", ["AO1"]), ("augh", ["AE1", "F"]), ("eigh", ["EY1"]),
    ("igh", ["AY1"]), ("tch", ["CH"]), ("dge", ["JH"]), ("sch", ["S", "K"]),
    ("ch", ["CH"]), ("sh", ["SH"]), ("th", ["TH"]), ("ph", ["F"]), ("wh", ["W"]),
    ("ck", ["K"]), ("qu", ["K", "W"]), ("ng", ["NG"]), ("nk", ["NG", "K"]),
    ("ll", ["L"]), ("ss", ["S"]), ("tt", ["T"]), ("pp", ["P"]), ("mm", ["M"]),
    ("nn", ["N"]), ("ff", ["F"]), ("rr", ["R"]), ("dd", ["D"]), ("gg", ["G"]),
    ("bb", ["B"]), ("cc", ["K"]), ("zz", ["Z"]),
    ("ee", ["IY1"]), ("ea", ["IY1"]), ("ie", ["IY1"]),
    ("oo", ["UW1"]), ("ou", ["AW1"]), ("ow", ["OW1"]), ("oi", ["OY1"]), ("oy", ["OY1"]),
    ("ai", ["EY1"]), ("ay", ["EY1"]), ("au", ["AO1"]), ("aw", ["AO1"]),
    ("oa", ["OW1"]), ("oe", ["OW1"]), ("ue", ["UW1"]), ("ui", ["UW1"]),
    ("ar", ["AA1", "R"]), ("er", ["ER0"]), ("ir", ["ER0"]), ("ur", ["ER0"]),
    ("or", ["AO1", "R"]),
]

_SINGLE: dict[str, list[str]] = {
    "a": ["AE1"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH1"], "f": ["F"],
    "g": ["G"], "h": ["HH"], "i": ["IH1"], "j": ["JH"], "k": ["K"], "l": ["L"],
    "m": ["M"], "n": ["N"], "o": ["AA1"], "p": ["P"], "q": ["K"], "r": ["R"],
    "s": ["S"], "t": ["T"], "u": ["AH1"], "v": ["V"], "w": ["W"], "x": ["K", "S"],
    "y": ["Y"], "z": ["Z"],
}


def _is_acronym(word: str) -> bool:
    """all-consonant word (no aeiouy) -> spell letter by letter."""
    letters = re.sub(r"[^a-z]", "", word)
    return bool(letters) and not any(c in "aeiouy" for c in letters)


def _letter_spell(word: str) -> list[str]:
    out: list[str] = []
    for ch in re.sub(r"[^a-z]", "", word):
        out.extend(LETTER_PHONES[ch])
    return out


def _rule_g2p(word: str) -> list[str]:
    """Deterministic English letter-to-ARPAbet rule fallback."""
    letters = re.sub(r"[^a-z]", "", word)
    if not letters:
        return []
    if _is_acronym(letters) and len(letters) <= 5:
        return _letter_spell(letters)
    phones: list[str] = []
    i, n = 0, len(letters)
    while i < n:
        ch = letters[i]
        nxt = letters[i + 1] if i + 1 < n else ""
        # silent final 'e' (e.g. "house", "make")
        if i == n - 1 and ch == "e" and n > 3 and letters[i - 1] not in "aeiouy":
            i += 1
            continue
        # soft c / soft g
        if ch == "c" and nxt in ("e", "i", "y"):
            phones.append("S")
            i += 1
            continue
        if ch == "g" and nxt in ("e", "i", "y") and i + 1 < n - 1:
            phones.append("JH")
            i += 1
            continue
        matched = False
        for graphemes, ph in _RULES:
            if letters.startswith(graphemes, i):
                phones.extend(ph)
                i += len(graphemes)
                matched = True
                break
        if matched:
            continue
        phones.extend(_SINGLE.get(ch, []))
        i += 1
    return phones


# --------------------------------------------------------------------------- word lookup
def lookup_word(word: str) -> tuple[list[str], str]:
    """Resolve one lowercase word -> (phones, method)."""
    w = word.lower().strip("'-")
    if not w:
        return [], "rule"
    cmu = _cmu()

    if w in OVERRIDES:                                             # 1. override dict
        return list(OVERRIDES[w]), "override"
    if w in cmu:                                                   # 2. cmudict exact
        return list(cmu[w]), "dict"

    # 3. possessive / contraction split
    if w.endswith("'s") and w[:-2] in cmu:
        stem = cmu[w[:-2]]
        return stem + _s_suffix(stem), "split"
    for suf, ph in CONTRACTION_SUFFIXES.items():
        if w.endswith(suf) and w[: -len(suf)] in cmu:
            return list(cmu[w[: -len(suf)]]) + list(ph), "split"

    # 4. hyphen split
    if "-" in w:
        parts = [p for p in w.split("-") if p]
        if parts:
            out: list[str] = []
            ok = True
            for p in parts:
                ph, method = lookup_word(p)
                if method == "rule" and p not in OVERRIDES:
                    ok = False
                    break
                out.extend(ph)
            if ok:
                return out, "hyphen"

    # 5. inflection stem fallback
    candidates: list[tuple[str, str]] = []
    if w.endswith("ies") and len(w) > 4:
        candidates.append((w[:-3] + "y", "s"))
    if w.endswith("es") and len(w) > 3:
        candidates.append((w[:-2], "es"))
    if w.endswith("s") and not w.endswith("ss") and len(w) > 2:
        candidates.append((w[:-1], "s"))
    if w.endswith("ed") and len(w) > 3:
        candidates.append((w[:-2], "ed"))
        candidates.append((w[:-1], "ed"))
    if w.endswith("ing") and len(w) > 4:
        candidates.append((w[:-3], "ing"))
        candidates.append((w[:-3] + "e", "ing"))
    if w.endswith("ly") and len(w) > 3:
        candidates.append((w[:-2], "ly"))
    for stem_word, kind in candidates:
        if stem_word in cmu:
            stem = list(cmu[stem_word])
            if kind in ("s", "es"):
                return stem + _s_suffix(stem), "morph"
            if kind == "ed":
                return stem + _ed_suffix(stem), "morph"
            if kind == "ing":
                return stem + ["IH0", "NG"], "morph"
            if kind == "ly":
                return stem + ["L", "IY0"], "morph"

    # 6. deterministic rule fallback
    return _rule_g2p(w), "rule"


# --------------------------------------------------------------------------- numbers
_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_SCALES = ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (10 ** 3, "thousand"))
_DECADE_WORDS = {
    20: "twenties", 30: "thirties", 40: "forties", 50: "fifties",
    60: "sixties", 70: "seventies", 80: "eighties", 90: "nineties",
}
_ORD_IRREGULAR = {
    "one": "first", "two": "second", "three": "third", "five": "fifth",
    "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] + ("-" + _ONES[r] if r else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " hundred" + (" " + int_to_words(r) if r else "")
    for scale, name in _SCALES:
        if n >= scale:
            q, r = divmod(n, scale)
            return int_to_words(q) + " " + name + (" " + int_to_words(r) if r else "")
    return str(n)


def _ordinal_word(w: str) -> str:
    if w in _ORD_IRREGULAR:
        return _ORD_IRREGULAR[w]
    if w.endswith("y"):
        return w[:-1] + "ieth"
    if w.endswith("t"):
        return w + "h"
    return w + "th"


def ordinal_words(n: int) -> str:
    words = int_to_words(n).split(" ")
    last = words[-1]
    if "-" in last:
        head, tail = last.split("-", 1)
        words[-1] = head + "-" + _ordinal_word(tail)
    else:
        words[-1] = _ordinal_word(last)
    return " ".join(words)


def decade_words(n: int) -> str:
    if 1000 <= n <= 9999:
        if n % 100 == 0:
            return int_to_words(n // 100) + " hundreds"
        if n % 10 == 0:
            hi, lo = divmod(n, 100)
            return int_to_words(hi) + " " + _DECADE_WORDS.get(lo, int_to_words(lo) + "s")
    if n in _DECADE_WORDS:
        return _DECADE_WORDS[n]
    return int_to_words(n) + "s"


def _time_words(h: int, mi: int) -> str:
    if mi == 0:
        return int_to_words(h) + " o'clock"
    if mi < 10:
        return int_to_words(h) + " oh " + int_to_words(mi)
    return int_to_words(h) + " " + int_to_words(mi)


def _normalize_numbers(s: str) -> str:
    def _money(m: re.Match) -> str:
        whole = int(m.group(1).replace(",", ""))
        frac = m.group(2)
        out = int_to_words(whole) + (" dollar" if whole == 1 else " dollars")
        if frac is not None:
            cents = int(frac)
            if cents:
                out += " and " + int_to_words(cents) + (" cent" if cents == 1 else " cents")
        return " " + out + " "

    s = re.sub(r"\$\s?([0-9][0-9,]*)(?:\.([0-9]{2}))?", _money, s)
    s = re.sub(
        r"([0-9][0-9,]*)\s?%",
        lambda m: " " + int_to_words(int(m.group(1).replace(",", ""))) + " percent ",
        s,
    )

    s = re.sub(
        r"\b([0-9]{1,2}):([0-9]{2})\b",
        lambda m: " " + _time_words(int(m.group(1)), int(m.group(2))) + " ",
        s,
    )
    s = re.sub(
        r"\b([0-9]{1,2})'([0-9]{1,2})\b",
        lambda m: " " + int_to_words(int(m.group(1))) + " foot " + int_to_words(int(m.group(2))) + " ",
        s,
    )
    s = re.sub(
        r"\b([0-9]+)\s?[xX]\s?([0-9]+)\b",
        lambda m: " " + int_to_words(int(m.group(1))) + " by " + int_to_words(int(m.group(2))) + " ",
        s,
    )
    # separate glued letters/digits (M40s, K95, SV5D, D20) before ordinals/decades
    s = re.sub(r"(?<=[A-Za-z])(?=[0-9])", " ", s)
    s = re.sub(r"\b([0-9]+)(?:st|nd|rd|th)\b", lambda m: " " + ordinal_words(int(m.group(1))) + " ", s)
    s = re.sub(r"\b([0-9]+)s\b", lambda m: " " + decade_words(int(m.group(1))) + " ", s)
    s = re.sub(r"\b([0-9]+)\s?[Kk]\b", lambda m: " " + int_to_words(int(m.group(1))) + " thousand ", s)
    s = re.sub(r"(?<=[0-9])(?=[A-Za-z])", " ", s)
    s = re.sub(
        r"\b([0-9][0-9,]*)[.]([0-9]+)\b",
        lambda m: " " + int_to_words(int(m.group(1).replace(",", ""))) + " point "
        + " ".join(_ONES[int(d)] for d in m.group(2)) + " ",
        s,
    )
    s = re.sub(
        r"\b([0-9][0-9,]*)\b",
        lambda m: " " + int_to_words(int(m.group(1).replace(",", ""))) + " ",
        s,
    )
    return s


# --------------------------------------------------------------------------- text normalization
def normalize(text: str) -> str:
    """Full normalization (steps 1-4 + 6). Emphasis ``*`` markers are preserved."""
    t = text
    # 1. punctuation / tag cleanup
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u00b4", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"').replace('\u2033', '"')
    t = t.replace("\u2047", "?")
    t = t.replace('"', " ").replace(")", " ")
    t = t.replace("<articulated>", " ").replace("<reduced>", " ")
    # 2. fold pause punctuation, collapse ellipsis (times resolved before ':' folding)
    t = re.sub(
        r"\b([0-9]{1,2}):([0-9]{2})\b",
        lambda m: " " + _time_words(int(m.group(1)), int(m.group(2))) + " ",
        t,
    )
    t = t.replace("\u2014", ",").replace("\u2013", ",")
    t = t.replace("|", ",").replace(";", ",").replace(":", ",")
    t = re.sub(r"\.{2,}", ".", t)
    t = re.sub(r"-{2,}", ",", t)
    # 3. fold accents / keep ASCII only
    t = unicodedata.normalize("NFKD", t)
    t = t.encode("ascii", "ignore").decode("ascii")
    # 4. (tags are split out in tokenization) ; 6. numbers
    t = _normalize_numbers(t)
    t = re.sub(r"\s+", " ", t).strip()
    if re.search(r"[0-9]", t):
        raise AssertionError(f"digits survived normalization: {t!r} (from {text!r})")
    return t


# --------------------------------------------------------------------------- tokenization
EMPH_RE = re.compile(r"\*([^*]*)\*")


def _split_emphasis(norm: str) -> list[tuple[str, int]]:
    """Split normalized text into (segment, emphasis_flag) pairs (balanced *...*)."""
    segments: list[tuple[str, int]] = []
    pos = 0
    for m in EMPH_RE.finditer(norm):
        if m.start() > pos:
            segments.append((norm[pos:m.start()], 0))
        segments.append((m.group(1), 1))
        pos = m.end()
    if pos < len(norm):
        segments.append((norm[pos:], 0))
    if not segments:
        segments.append(("", 0))
    return segments


def _items_from_segment(segment: str, emph: int) -> list[tuple[str, str, int]]:
    """-> list of ('word'|'tag'|'punct', value, emphasis)."""
    items: list[tuple[str, str, int]] = []
    for chunk in TAG_RE.split(segment):
        if not chunk:
            continue
        if chunk in TAG_TOKENS:
            items.append(("tag", chunk, 0))
            continue
        for raw in chunk.split():
            lead = ""
            while raw and raw[0] in PUNCT_CHARS:
                lead += raw[0]
                raw = raw[1:]
            trail = ""
            while raw and raw[-1] in PUNCT_CHARS:
                trail = raw[-1] + trail
                raw = raw[:-1]
            for p in lead:
                items.append(("punct", p, 0))
            if raw:
                core = raw.strip("-").replace(".", "").strip("'")
                if core:
                    items.append(("word", core.lower(), emph))
            for p in trail:
                items.append(("punct", p, 0))
    return items


def text_to_tokens(text: str) -> tuple[list[str], list[int]]:
    """Normalize + G2P -> (tokens, emphasis_flags)."""
    norm = normalize(text)
    items: list[tuple[str, str, int]] = []
    for seg, emph in _split_emphasis(norm):
        items.extend(_items_from_segment(seg, emph))

    tokens: list[str] = []
    flags: list[int] = []
    prev_kind = None
    for kind, val, emph in items:
        if kind == "punct":
            if not tokens:
                continue
            if tokens[-1] == val:
                continue
            tokens.append(val)
            flags.append(0)
        else:
            if prev_kind in ("word", "tag"):
                tokens.append("<sp>")
                flags.append(0)
            if kind == "word":
                phones, method = lookup_word(val)
                STATS[method] += 1
                for p in phones:
                    tokens.append(p)
                    flags.append(emph)
            else:
                tokens.append(val)
                flags.append(0)
        prev_kind = kind
    return tokens, flags


def encode(text: str, vocab: dict[str, int] | None = None) -> tuple[list[int], list[int]]:
    """-> (token_ids, emphasis_flags)."""
    mapping = TOKEN2ID if vocab is None else vocab
    tokens, flags = text_to_tokens(text)
    ids: list[int] = []
    for t in tokens:
        if t not in mapping:
            raise KeyError(f"token {t!r} not in vocab")
        ids.append(int(mapping[t]))
    return ids, flags


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:] or ["Haha, <breath> my *lips* are sealed!"]:
        toks, fl = text_to_tokens(arg)
        print(f"{arg!r}\n  norm={normalize(arg)!r}\n  n={len(toks)} emph={sum(fl)} {toks}")
