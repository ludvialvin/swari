"""Language-aware text preparation: numbers, dates, currency and abbreviations.

Neural TTS front-ends are trained on words, so "2024" or "Rp1.500.000" read badly
or not at all. This module rewrites those tokens into something speakable
*before* phonemization, separately for Indonesian and English.

Design notes
------------
* Everything is a pure function of ``(text, language)`` so it is easy to test.
* Rewrites are conservative: when a pattern is ambiguous (e.g. a dotted number
  that could be a version string) the text is left alone rather than mangled.
* ``TTS_TEXT_NORMALIZATION=auto`` runs the matching language rules; ``off``
  disables them for callers that already provide phoneme-ready text.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------- number words
_ONES_ID = [
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
    "sepuluh",
    "sebelas",
    "dua belas",
    "tiga belas",
    "empat belas",
    "lima belas",
    "enam belas",
    "tujuh belas",
    "delapan belas",
    "sembilan belas",
]
_TENS_ID = [
    "",
    "",
    "dua puluh",
    "tiga puluh",
    "empat puluh",
    "lima puluh",
    "enam puluh",
    "tujuh puluh",
    "delapan puluh",
    "sembilan puluh",
]
_SCALES_ID = [(10**12, "triliun"), (10**9, "miliar"), (10**6, "juta"), (10**3, "ribu")]

_ONES_EN = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS_EN = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES_EN = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand")]

#: Cardinal words for Indonesian, 0..999 only (recursion handles the rest).
_DIGIT_WORDS_ID = {
    "0": "nol",
    "1": "satu",
    "2": "dua",
    "3": "tiga",
    "4": "empat",
    "5": "lima",
    "6": "enam",
    "7": "tujuh",
    "8": "delapan",
    "9": "sembilan",
}
_DIGIT_WORDS_EN = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

#: Symbols that are read aloud.
_SYMBOLS_ID = {
    "%": " persen ",
    "&": " dan ",
    "@": " at ",
    "+": " plus ",
    "=": " sama dengan ",
}
_SYMBOLS_EN = {
    "%": " percent ",
    "&": " and ",
    "@": " at ",
    "+": " plus ",
    "=": " equals ",
}

#: Common Indonesian abbreviations worth expanding.
_ABBREVIATIONS_ID = {
    "Rp": "rupiah",
    "Rp.": "rupiah",
    "dsb.": "dan sebagainya",
    "dll.": "dan lain-lain",
    "dst.": "dan seterusnya",
    "dgn": "dengan",
    "yg": "yang",
    "tdk": "tidak",
    "utk": "untuk",
    "krn": "karena",
    "spt": "seperti",
    "jl.": "jalan",
    "no.": "nomor",
    "No.": "nomor",
    "km": "kilometer",
    "kg": "kilogram",
    "cm": "sentimeter",
    "mm": "milimeter",
}
_ABBREVIATIONS_EN = {
    "Dr.": "Doctor",
    "Mr.": "Mister",
    "Mrs.": "Missus",
    "Ms.": "Miss",
    "St.": "Street",
    "Ave.": "Avenue",
    "vs.": "versus",
    "etc.": "etcetera",
    "e.g.": "for example",
    "i.e.": "that is",
}

_MONTHS_ID = [
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember",
]
_MONTHS_EN = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

_CURRENCY_ID = {"Rp": "rupiah", "rp": "rupiah", "IDR": "rupiah", "USD": "dolar Amerika", "$": "dolar"}
_CURRENCY_EN = {"Rp": "rupiah", "rp": "rupiah", "IDR": "rupiah", "USD": "US dollars", "$": "dollars"}

_NUMBER_RE = re.compile(r"\d[\d.,]*\d|\d")
_DATE_ID_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
_DATE_EN_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_CURRENCY_RE = re.compile(r"\b(Rp|IDR|USD)\s?([\d.,]+)\b|\$\s?([\d.,]+)")
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3])[.:и]?([0-5]\d)\b")


# ------------------------------------------------------------------ numbers
def number_to_words_id(value: int) -> str:
    """Cardinal Indonesian words for a non-negative integer."""
    if value < 0:
        return "minus " + number_to_words_id(-value)
    if value < 20:
        return _ONES_ID[value]
    if value < 100:
        tens, rest = divmod(value, 10)
        return _TENS_ID[tens] + (f" {number_to_words_id(rest)}" if rest else "")
    if value < 200:
        return "seratus" + (f" {number_to_words_id(value - 100)}" if value > 100 else "")
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        return f"{_ONES_ID[hundreds]} ratus" + (f" {number_to_words_id(rest)}" if rest else "")
    if value < 2000:
        return "seribu" + (f" {number_to_words_id(value - 1000)}" if value > 1000 else "")
    for scale, name in _SCALES_ID:
        if value >= scale:
            count, rest = divmod(value, scale)
            head = f"{number_to_words_id(count)} {name}"
            return head + (f" {number_to_words_id(rest)}" if rest else "")
    return str(value)  # pragma: no cover - unreachable for int inputs


def number_to_words_en(value: int) -> str:
    if value < 0:
        return "minus " + number_to_words_en(-value)
    if value < 20:
        return _ONES_EN[value]
    if value < 100:
        tens, rest = divmod(value, 10)
        return _TENS_EN[tens] + (f"-{number_to_words_en(rest)}" if rest else "")
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        return f"{_ONES_EN[hundreds]} hundred" + (f" {number_to_words_en(rest)}" if rest else "")
    for scale, name in _SCALES_EN:
        if value >= scale:
            count, rest = divmod(value, scale)
            head = f"{number_to_words_en(count)} {name}"
            return head + (f" {number_to_words_en(rest)}" if rest else "")
    return str(value)  # pragma: no cover


def _digits_to_words(digits: str, language: str) -> str:
    """Read a long string digit by digit (phone numbers, years, codes)."""
    table = _DIGIT_WORDS_EN if language == "en" else _DIGIT_WORDS_ID
    return " ".join(table.get(char, char) for char in digits)


def _decimals_to_words(token: str, language: str, decimal_sep: str) -> str:
    """Convert "1.234,56" (id) or "1,234.56" (en) to spoken words."""
    converter = number_to_words_en if language == "en" else number_to_words_id
    int_part, _, frac_part = token.partition(decimal_sep)
    int_part = int_part.replace(".", "").replace(",", "").replace(" ", "")
    if not int_part.isdigit():
        return token
    if len(int_part) > 15:  # too large for readability: read the digits
        return _digits_to_words(int_part, language)
    words = converter(int(int_part))
    if frac_part:
        digits = re.sub(r"\D", "", frac_part)
        if digits:
            spoken = " ".join((_DIGIT_WORDS_EN if language == "en" else _DIGIT_WORDS_ID)[d] for d in digits)
            words += f" koma {spoken}" if language != "en" else f" point {spoken}"
    return words


def _replace_numbers(text: str, language: str) -> str:
    """Replace numeric tokens with words, respecting locale separators.

    A dot in Indonesian text is *usually* a thousands separator (1.500.000), but
    "3.14" or "1.5" are decimals written the international way. The rule used
    here: a dot only means "thousands" when every group after it is exactly three
    digits (and there is more than one group, or the whole number is >= 4
    digits). Otherwise it is treated as a decimal point.
    """
    decimal_sep = "." if language == "en" else ","
    thousands_sep = "," if language == "en" else "."
    converter = number_to_words_en if language == "en" else number_to_words_id

    def looks_like_thousands(token: str) -> bool:
        groups = token.split(thousands_sep)
        if len(groups) < 2:
            return False
        if not groups[0].isdigit() or not all(len(g) == 3 and g.isdigit() for g in groups[1:]):
            return False
        return len(groups) > 2 or len(groups[0]) <= 3

    def repl(match: re.Match[str]) -> str:
        token = match.group(0)
        if re.fullmatch(r"\d{4}", token) and 1900 <= int(token) <= 2100:
            # A bare year reads naturally as a cardinal number in both languages.
            return converter(int(token))

        if looks_like_thousands(token):
            plain = token.replace(thousands_sep, "")
            if plain.isdigit() and len(plain) <= 15:
                return converter(int(plain))

        # Locale decimal separator, or the "other" dot used as a decimal point.
        if decimal_sep in token:
            return _decimals_to_words(token, language, decimal_sep)
        if thousands_sep in token and not looks_like_thousands(token):
            return _decimals_to_words(token, language, thousands_sep)

        if token.isdigit():
            if len(token) > 6:  # phone/code-like: digit by digit
                return _digits_to_words(token, language)
            return converter(int(token))
        return token

    return _NUMBER_RE.sub(repl, text)


# ------------------------------------------------------------------ patterns
def _replace_dates(text: str, language: str) -> str:
    months = _MONTHS_EN if language == "en" else _MONTHS_ID

    def id_repl(match: re.Match[str]) -> str:
        day, month, year = (int(group) for group in match.groups())
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return match.group(0)
        day_words = number_to_words_id(day) if language != "en" else number_to_words_en(day)
        return f"{day_words} {months[month - 1]} {number_to_words_en(year) if language == 'en' else number_to_words_id(year)}"

    def en_iso_repl(match: re.Match[str]) -> str:
        year, month, day = (int(group) for group in match.groups())
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return match.group(0)
        day_words = number_to_words_en(day)
        return f"{months[month - 1]} {day_words}, {number_to_words_en(year)}"

    if language == "en":
        return _DATE_EN_RE.sub(en_iso_repl, text)
    return _DATE_ID_RE.sub(id_repl, text)


def _replace_currency(text: str, language: str) -> str:
    table = _CURRENCY_EN if language == "en" else _CURRENCY_ID

    def repl(match: re.Match[str]) -> str:
        unit = match.group(1) or "$"
        amount = match.group(2) or match.group(3) or ""
        spoken_unit = table.get(unit, unit)
        amount_words = _replace_numbers(amount, language)
        return f"{amount_words} {spoken_unit}"

    return _CURRENCY_RE.sub(repl, text)


def normalize_for_speech(text: str, language: str = "id", mode: str = "auto") -> str:
    """Expand numbers, dates, currency and abbreviations into spoken words.

    ``mode`` may be ``auto`` (use the language rules), ``off`` (return unchanged)
    or a language code to force it. Unknown languages fall back to Indonesian
    behaviour, which is the project's primary language.
    """
    if not text or mode == "off":
        return text

    language = (mode if mode not in {"auto", ""} else language or "id").strip().lower()
    language = language.split("-")[0].split("_")[0]
    if language not in {"id", "en"}:
        language = "id"

    result = text

    # Order matters: currency and dates own their tokens before plain numbers.
    result = _replace_currency(result, language)
    result = _replace_dates(result, language)
    result = _replace_numbers(result, language)

    abbreviations = _ABBREVIATIONS_EN if language == "en" else _ABBREVIATIONS_ID
    for short, long_form in abbreviations.items():
        # Word-boundary replace that tolerates the trailing dot we sometimes keep.
        result = re.sub(rf"(?<!\w){re.escape(short)}(?!\w)", long_form, result)

    symbols = _SYMBOLS_EN if language == "en" else _SYMBOLS_ID
    for symbol, spoken in symbols.items():
        result = result.replace(symbol, spoken)

    # Collapse the extra whitespace the substitutions can introduce.
    return re.sub(r"\s{2,}", " ", result).strip()


def detect_language(text: str, default: str = "id") -> str:
    """Heuristic language guess from currency, separators, function words.

    Deliberately simple, but it must not be fooled by short sentences: "Tahun
    2024 harganya Rp1.500.000" has no spaced marker words, so a plain
    function-word check used to report English. Signals are ordered from
    strongest (currency and number formatting) to weakest (function words).

    Only used to choose normalisation rules; engines still take an explicit voice.
    """
    lowered = f" {text.lower()} "
    scores = {"id": 0, "en": 0}

    # Strongest: currency tokens are unambiguous.
    if "rp" in lowered:
        scores["id"] += 3
    if "$" in text or " usd " in lowered:
        scores["en"] += 3

    # Separator conventions: Indonesian groups thousands with dots and writes
    # decimals with a comma; English does the opposite.
    if re.search(r"\d\.\d{3}(?:\.\d{3})*", text):
        scores["id"] += 2
    if re.search(r"\d,\d{3}", text):
        scores["en"] += 2

    id_markers = (
        " yang ",
        " dan ",
        " dengan ",
        " untuk ",
        " saya ",
        " tidak ",
        " ini ",
        " itu ",
        " dari ",
        " pada ",
        " adalah ",
        " akan ",
        " juga ",
        " bisa ",
        " sudah ",
        " belum ",
        " tahun ",
        " harga ",
        " orang ",
        " kata ",
        " kalimat ",
        " hari ",
        " kabar ",
        " apa ",
        " bagaimana ",
        " silakan ",
        " mohon ",
        " selamat ",
        " terima kasih ",
        " pagi ",
        " siang ",
        " malam ",
        " nama ",
        " halo ",
        " kabar ",
    )
    en_markers = (
        " the ",
        " and ",
        " with ",
        " for ",
        " this ",
        " that ",
        " you ",
        " is ",
        " are ",
        " was ",
        " were ",
        " have ",
        " has ",
        " will ",
        " not ",
        " from ",
        " year ",
        " price ",
        " people ",
        " sentence ",
        " today ",
        " hello ",
        " please ",
        " morning ",
        " evening ",
        " good ",
        " name ",
        " thank ",
    )
    scores["id"] += sum(lowered.count(marker) for marker in id_markers)
    scores["en"] += sum(lowered.count(marker) for marker in en_markers)

    # Weak morphology: Indonesian suffixes are common and cheap to spot.
    for suffix in ("nya ", "kan ", "lah ", "kah "):
        scores["id"] += lowered.count(suffix)

    if scores["id"] == scores["en"]:
        return default
    return "id" if scores["id"] > scores["en"] else "en"
