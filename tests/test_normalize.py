"""Tests for text normalisation (``app.normalize``)."""

from __future__ import annotations

import pytest

from app.normalize import (
    detect_language,
    normalize_for_speech,
    number_to_words_en,
    number_to_words_id,
)


class TestIndonesianNumbers:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (0, "nol"),
            (7, "tujuh"),
            (11, "sebelas"),
            (19, "sembilan belas"),
            (21, "dua puluh satu"),
            (100, "seratus"),
            (101, "seratus satu"),
            (200, "dua ratus"),
            (1000, "seribu"),
            (1100, "seribu seratus"),
            (2000, "dua ribu"),
            (1_000_000, "satu juta"),
            (1_234_567, "satu juta dua ratus tiga puluh empat ribu lima ratus enam puluh tujuh"),
        ],
    )
    def test_cardinals(self, value, expected):
        assert number_to_words_id(value) == expected

    def test_negative(self):
        assert number_to_words_id(-5) == "minus lima"


class TestEnglishNumbers:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (0, "zero"),
            (13, "thirteen"),
            (21, "twenty-one"),
            (100, "one hundred"),
            (101, "one hundred one"),
            (2000, "two thousand"),
            (1_000_000, "one million"),
        ],
    )
    def test_cardinals(self, value, expected):
        assert number_to_words_en(value) == expected

    def test_negative(self):
        assert number_to_words_en(-3) == "minus three"


class TestNormalizeIndonesian:
    def test_year(self):
        assert "dua ribu dua puluh empat" in normalize_for_speech("Tahun 2024", "id")

    def test_thousands_separator(self):
        result = normalize_for_speech("1.500.000 orang", "id")
        assert "satu juta lima ratus ribu" in result

    def test_decimal_dot_is_decimal_not_thousands(self):
        # "3.14" must not become 314.
        assert "tiga koma satu empat" in normalize_for_speech("Nilai 3.14", "id")

    def test_decimal_comma(self):
        assert "satu koma lima" in normalize_for_speech("Berat 1,5 kg", "id")

    def test_currency(self):
        result = normalize_for_speech("Harga Rp25.000", "id")
        assert "rupiah" in result
        assert "dua puluh lima ribu" in result

    def test_percent_symbol(self):
        assert "persen" in normalize_for_speech("Diskon 25%", "id")

    def test_date(self):
        result = normalize_for_speech("Pada 17/08/1945", "id")
        assert "Agustus" in result
        assert "tujuh belas" in result

    def test_abbreviation(self):
        assert "dan lain-lain" in normalize_for_speech("apel, jeruk, dll.", "id")

    def test_long_digits_read_one_by_one(self):
        result = normalize_for_speech("081234567890", "id")
        assert result.count(" ") >= 5

    def test_symbol_expansion(self):
        assert "dan" in normalize_for_speech("Rina & Budi", "id")

    def test_plain_text_unchanged(self):
        text = "Halo, apa kabar?"
        assert normalize_for_speech(text, "id") == text


class TestNormalizeEnglish:
    def test_currency_symbol(self):
        result = normalize_for_speech("It costs $1,250", "en")
        assert "dollars" in result
        assert "one thousand two hundred fifty" in result

    def test_thousands_comma(self):
        assert "one thousand" in normalize_for_speech("1,000 people", "en")

    def test_decimal_point(self):
        assert "three point one four" in normalize_for_speech("pi is 3.14", "en")

    def test_iso_date(self):
        result = normalize_for_speech("on 2024-08-17", "en")
        assert "August" in result


class TestModes:
    def test_off_returns_input_verbatim(self):
        text = "Tahun 2024 harga 25%"
        assert normalize_for_speech(text, "id", "off") == text

    def test_empty_text(self):
        assert normalize_for_speech("", "id") == ""

    def test_explicit_mode_overrides_language(self):
        # mode="en" should win over the id language hint.
        result = normalize_for_speech("$5", "id", "en")
        assert "dollars" in result

    def test_unknown_language_falls_back_to_indonesian(self):
        result = normalize_for_speech("Rp5", "xx", "auto")
        assert "rupiah" in result

    def test_auto_uses_language_argument(self):
        assert "dollars" in normalize_for_speech("$5", "en", "auto")

    def test_region_codes_are_reduced(self):
        # "id-ID" and "en_US" must both resolve.
        assert "rupiah" in normalize_for_speech("Rp5", "id-ID", "auto")
        assert "dollars" in normalize_for_speech("$5", "en_US", "auto")


class TestLanguageDetection:
    def test_detects_indonesian(self):
        assert detect_language("ini adalah aplikasi yang bagus dan cepat") == "id"

    def test_detects_english(self):
        assert detect_language("this is the best app and it works") == "en"

    def test_default_when_ambiguous(self):
        assert detect_language("halo", default="id") == "id"
        assert detect_language("123", default="en") == "en"


class TestLanguageDetectionRobustness:
    """Detection must not be fooled by short sentences without spaced markers."""

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Tahun 2024 harganya Rp1.500.000.", "id"),
            ("Halo, apa kabar?", "id"),
            ("Selamat pagi", "id"),
            ("Terima kasih banyak", "id"),
            ("The price is 30 dollars", "en"),
            ("this is the best app", "en"),
            ("Good morning", "en"),
            ("Thank you so much", "en"),
        ],
    )
    def test_detects_short_sentences(self, text, expected):
        assert detect_language(text, default="xx") == expected

    def test_currency_tokens_are_decisive(self):
        assert detect_language("Rp25.000 saja", default="en") == "id"
        assert detect_language("$5 only", default="id") == "en"

    def test_separator_conventions_count(self):
        assert detect_language("1.500.000 orang", default="en") == "id"
        assert detect_language("1,500 people", default="id") == "en"

    def test_ambiguous_falls_back_to_default(self):
        assert detect_language("123", default="id") == "id"
        assert detect_language("!!", default="en") == "en"
