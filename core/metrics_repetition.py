"""
Repetition Metrics Module
-------------------------
Implements comprehensive lexical diversity and repetition analysis for
generated natural language text.

Metrics Computed:
1. Distinct-1, Distinct-2, Distinct-3 (Unique n-grams / Total n-grams)
2. Repeated n-gram rate for n=2, 3, 4 (Share of n-gram occurrences that repeat earlier ones)
3. Longest repeated phrase (in words) and Top 5 repeated n-grams with counts
4. Repetition Score (%) = 100 * (1 - Distinct-3)

Viva Defense Notes:
- Formula: Repetition Score (%) = 100 * (1.0 - Distinct-3)
  A score of 0% indicates completely unique trigrams (no 3-word repetitions).
  A score near 100% indicates severe pathological degenerate looping.
- Edge cases (empty string, single word, shorter than n words) are handled gracefully
  without division-by-zero errors.
"""

from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Any
from collections import Counter
import re


@dataclass
class RepetitionMetrics:
    """
    Structured outcome of repetition and lexical diversity analysis.
    """
    distinct_1: float
    distinct_2: float
    distinct_3: float
    repeat_rate_2: float
    repeat_rate_3: float
    repeat_rate_4: float
    repetition_score_percent: float
    longest_repeated_phrase: str
    longest_repeated_phrase_len: int
    top_repeated_ngrams: List[Tuple[str, int]]
    word_count: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for logging and storage."""
        return asdict(self)


def tokenize_words(text: str) -> List[str]:
    """
    Tokenizes text into lowercase alphanumeric words.
    Punctuation is stripped to focus on lexical token identity.
    """
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


def get_ngrams(words: List[str], n: int) -> List[Tuple[str, ...]]:
    """
    Extracts contiguous n-grams from a list of words.
    
    Args:
        words: List of tokenized words.
        n: Window size of the n-gram.
        
    Returns:
        List of n-gram tuples.
    """
    if n <= 0 or len(words) < n:
        return []
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def compute_distinct_n(words: List[str], n: int) -> float:
    """
    Computes distinct-n: (number of unique n-grams) / (total number of n-grams).
    Returns 1.0 if total n-grams is 0 (by convention: no repetition detected).
    """
    ngrams = get_ngrams(words, n)
    if not ngrams:
        return 1.0
    return len(set(ngrams)) / len(ngrams)


def compute_repeat_ngram_rate(words: List[str], n: int) -> float:
    """
    Computes repeated n-gram rate: share of n-gram occurrences that are repeats
    of an earlier n-gram.
    Formula: (Total n-grams - Unique n-grams) / Total n-grams = 1 - Distinct-n.
    Returns 0.0 if total n-grams is 0.
    """
    ngrams = get_ngrams(words, n)
    if not ngrams:
        return 0.0
    unique_count = len(set(ngrams))
    total_count = len(ngrams)
    return (total_count - unique_count) / total_count


def find_longest_repeated_phrase(words: List[str]) -> Tuple[str, int]:
    """
    Finds the longest contiguous sequence of words (length >= 2) that occurs
    at least twice in the text.
    
    Returns:
        Tuple of (phrase_string, word_length). If none, returns ("", 0).
    """
    n_words = len(words)
    if n_words < 2:
        return "", 0

    # Search from max possible repeated length down to 2
    for phrase_len in range(n_words // 2, 1, -1):
        seen = set()
        for i in range(n_words - phrase_len + 1):
            gram = tuple(words[i : i + phrase_len])
            if gram in seen:
                return " ".join(gram), phrase_len
            seen.add(gram)

    return "", 0


def get_top_repeated_ngrams(words: List[str], n: int = 3, top_k: int = 5) -> List[Tuple[str, int]]:
    """
    Identifies the top-k most frequent n-grams that occur more than once.
    
    Returns:
        List of tuples: [("word1 word2 word3", count), ...]
    """
    ngrams = get_ngrams(words, n)
    if not ngrams:
        return []

    counts = Counter(ngrams)
    # Filter to only n-grams that repeat (count > 1)
    repeats = [(" ".join(gram), cnt) for gram, cnt in counts.most_common() if cnt > 1]
    return repeats[:top_k]


def compute_repetition_metrics(text: str) -> RepetitionMetrics:
    """
    Computes all repetition and diversity metrics for the given text.
    
    Args:
        text: Input string (typically generated continuation text).
        
    Returns:
        RepetitionMetrics dataclass instance.
    """
    words = tokenize_words(text)
    word_count = len(words)

    if word_count == 0:
        return RepetitionMetrics(
            distinct_1=1.0,
            distinct_2=1.0,
            distinct_3=1.0,
            repeat_rate_2=0.0,
            repeat_rate_3=0.0,
            repeat_rate_4=0.0,
            repetition_score_percent=0.0,
            longest_repeated_phrase="",
            longest_repeated_phrase_len=0,
            top_repeated_ngrams=[],
            word_count=0
        )

    d1 = compute_distinct_n(words, 1)
    d2 = compute_distinct_n(words, 2)
    d3 = compute_distinct_n(words, 3)

    r2 = compute_repeat_ngram_rate(words, 2)
    r3 = compute_repeat_ngram_rate(words, 3)
    r4 = compute_repeat_ngram_rate(words, 4)

    # Repetition score % based on Distinct-3: 100 * (1 - distinct_3)
    # If text is shorter than 3 words, distinct_3 is 1.0 -> repetition_score = 0.0%
    repetition_score = max(0.0, min(100.0, 100.0 * (1.0 - d3)))

    longest_phrase, longest_len = find_longest_repeated_phrase(words)
    top_repeats = get_top_repeated_ngrams(words, n=3, top_k=5)

    return RepetitionMetrics(
        distinct_1=round(d1, 4),
        distinct_2=round(d2, 4),
        distinct_3=round(d3, 4),
        repeat_rate_2=round(r2, 4),
        repeat_rate_3=round(r3, 4),
        repeat_rate_4=round(r4, 4),
        repetition_score_percent=round(repetition_score, 2),
        longest_repeated_phrase=longest_phrase,
        longest_repeated_phrase_len=longest_len,
        top_repeated_ngrams=top_repeats,
        word_count=word_count
    )

