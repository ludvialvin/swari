"""Tests for text normalisation and chunking (``app.text``)."""

from __future__ import annotations

import pytest

from app.text import chunk_text, normalize_text, split_sentences, summarize


class TestNormalize:
    def test_collapses_whitespace_and_newlines(self):
        assert normalize_text("halo   dunia\n\nini   uji") == "halo dunia ini uji"

    def test_strips_control_characters(self):
        assert normalize_text("a\x00b\x07c") == "abc"

    def test_keeps_punctuation_and_accents(self):
        result = normalize_text("Apakah café-nya bagus? Ya!")
        assert result == "Apakah café-nya bagus? Ya!"

    def test_empty_input(self):
        assert normalize_text("") == ""
        assert normalize_text("   \n\t ") == ""


class TestSentences:
    def test_splits_on_terminal_punctuation(self):
        assert split_sentences("Satu. Dua! Tiga?") == ["Satu.", "Dua!", "Tiga?"]

    def test_single_sentence_without_punctuation(self):
        assert split_sentences("tanpa titik") == ["tanpa titik"]

    def test_empty_string_yields_nothing(self):
        assert split_sentences("") == []


class TestChunking:
    def test_short_text_is_one_chunk(self):
        assert chunk_text("Halo dunia.", max_chars=100) == ["Halo dunia."]

    def test_empty_text_yields_no_chunks(self):
        assert chunk_text("   ", max_chars=100) == []

    def test_respects_max_chars(self):
        text = " ".join(["kata"] * 200)
        chunks = chunk_text(text, max_chars=50)
        assert len(chunks) > 1
        assert all(len(chunk) <= 50 for chunk in chunks)

    def test_prefers_sentence_boundaries(self):
        text = "Kalimat pertama pendek. Kalimat kedua juga pendek."
        chunks = chunk_text(text, max_chars=30)
        assert chunks == ["Kalimat pertama pendek.", "Kalimat kedua juga pendek."]

    @pytest.mark.parametrize("max_chars", [20, 60, 140])
    def test_never_splits_mid_word(self, max_chars):
        text = "Satu dua tiga empat lima enam tujuh delapan sembilan sepuluh."
        for chunk in chunk_text(text, max_chars=max_chars):
            assert not chunk.startswith(" ")
            assert not chunk.endswith(" ")
            # No word may exceed the budget on its own.
            assert max(len(word) for word in chunk.split(" ")) <= max_chars

    def test_hard_wraps_a_single_giant_word(self):
        chunks = chunk_text("x" * 250, max_chars=100)
        assert [len(chunk) for chunk in chunks] == [100, 100, 50]

    def test_long_text_round_trips_all_words(self):
        text = " ".join(f"w{index}" for index in range(500))
        chunks = chunk_text(text, max_chars=80)
        assert " ".join(chunks).split() == text.split()


class TestSummarize:
    def test_short_text_unchanged(self):
        assert summarize("halo", limit=20) == "halo"

    def test_long_text_truncated_with_ellipsis(self):
        result = summarize("a" * 50, limit=10)
        assert result.endswith("…")
        assert len(result) == 10

    def test_collapses_whitespace(self):
        assert summarize("halo   dunia", limit=50) == "halo dunia"
