"""
Tests for Repetition and Lexical Diversity Metrics
--------------------------------------------------
Verifies the exact mathematical formulas for:
- Distinct-1, Distinct-2, Distinct-3
- Repeat n-gram rates (n=2, 3, 4)
- Repetition Score % = 100 * (1 - Distinct-3)
- Longest repeated phrase extraction
- Graceful edge-case handling (empty, 1-word, 2-word inputs)
"""

import pytest
from core.metrics_repetition import (
    tokenize_words,
    get_ngrams,
    compute_distinct_n,
    compute_repeat_ngram_rate,
    find_longest_repeated_phrase,
    get_top_repeated_ngrams,
    compute_repetition_metrics,
    RepetitionMetrics
)


def test_tokenize_words():
    """Verify regex tokenization strips punctuation and lowercases."""
    text = "Hello, World! This is CSE-472: Deep Learning... right?"
    tokens = tokenize_words(text)
    assert tokens == ["hello", "world", "this", "is", "cse", "472", "deep", "learning", "right"]


def test_ground_truth_repeated_pattern():
    """
    Test exact values on known hand-calculated string:
    'the cat the cat the cat' (6 words)
    """
    text = "the cat the cat the cat"
    metrics = compute_repetition_metrics(text)

    # 1-grams: 6 total, 2 unique ('the', 'cat') -> 2/6 = 0.3333
    assert metrics.distinct_1 == round(2 / 6, 4)

    # 2-grams: 5 total [('the','cat'), ('cat','the'), ('the','cat'), ('cat','the'), ('the','cat')]
    # Unique = 2 -> distinct_2 = 2/5 = 0.4
    assert metrics.distinct_2 == 0.4
    assert metrics.repeat_rate_2 == 0.6  # 1 - 0.4

    # 3-grams: 4 total [('the','cat','the'), ('cat','the','cat'), ('the','cat','the'), ('cat','the','cat')]
    # Unique = 2 -> distinct_3 = 2/4 = 0.5
    assert metrics.distinct_3 == 0.5
    assert metrics.repeat_rate_3 == 0.5

    # Repetition score % = 100 * (1 - distinct_3) = 100 * (1 - 0.5) = 50.0%
    assert metrics.repetition_score_percent == 50.0

    # Longest repeated phrase should be found
    assert metrics.longest_repeated_phrase in ["the cat the", "cat the cat"]
    assert metrics.longest_repeated_phrase_len == 3

    # Top repeated 3-grams
    top_grams = dict(metrics.top_repeated_ngrams)
    assert top_grams["the cat the"] == 2
    assert top_grams["cat the cat"] == 2


def test_unique_text_zero_repetition():
    """Verify completely unique text gives 0% repetition score and 1.0 distinct-n."""
    text = "The quick brown fox jumps over a lazy dog."
    metrics = compute_repetition_metrics(text)

    assert metrics.distinct_1 == 1.0
    assert metrics.distinct_2 == 1.0
    assert metrics.distinct_3 == 1.0
    assert metrics.repeat_rate_2 == 0.0
    assert metrics.repeat_rate_3 == 0.0
    assert metrics.repeat_rate_4 == 0.0
    assert metrics.repetition_score_percent == 0.0
    assert metrics.longest_repeated_phrase == ""
    assert metrics.longest_repeated_phrase_len == 0
    assert len(metrics.top_repeated_ngrams) == 0


def test_pathological_loop_high_repetition():
    """Verify severely repeating text gives near 100% repetition score."""
    text = "loop " * 40
    metrics = compute_repetition_metrics(text)

    # Only 1 unique word across 40 tokens
    assert metrics.distinct_1 == round(1 / 40, 4)
    # Only 1 unique 3-gram across 38 tokens -> distinct_3 = 1/38 ≈ 0.0263
    # Repetition score % = 100 * (1 - 1/38) ≈ 97.37%
    assert metrics.repetition_score_percent > 95.0
    assert metrics.repeat_rate_3 > 0.95


def test_edge_cases():
    """Verify empty string, single word, and two words don't crash and yield clean metrics."""
    # Empty text
    empty_m = compute_repetition_metrics("")
    assert empty_m.word_count == 0
    assert empty_m.repetition_score_percent == 0.0
    assert empty_m.distinct_1 == 1.0
    assert empty_m.distinct_3 == 1.0

    # Single word
    single_m = compute_repetition_metrics("Hello")
    assert single_m.word_count == 1
    assert single_m.repetition_score_percent == 0.0
    assert single_m.distinct_1 == 1.0
    assert single_m.distinct_3 == 1.0
    assert single_m.longest_repeated_phrase == ""

    # Two words
    two_m = compute_repetition_metrics("Hello world")
    assert two_m.word_count == 2
    assert two_m.repetition_score_percent == 0.0
    assert two_m.distinct_1 == 1.0
    assert two_m.distinct_2 == 1.0
    assert two_m.distinct_3 == 1.0

