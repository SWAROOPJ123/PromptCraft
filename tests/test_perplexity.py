"""
Tests for Conditional Perplexity Calculation
--------------------------------------------
Verifies:
1. PPL calculation on realistic prompt + continuation
2. Natural/fluent text yields lower PPL than random gibberish words
3. Repetitive text yields low PPL (validating the self-evaluation bias / loop paradox)
4. Empty and whitespace continuations are handled gracefully without exceptions
5. PPL is always positive and finite for standard valid texts
"""

import math
import pytest
from core.model_loader import load_model
from core.metrics_perplexity import compute_conditional_perplexity, PerplexityResult


@pytest.fixture(scope="module")
def model_and_tokenizer():
    """Load model and tokenizer once for the perplexity test module."""
    model, tokenizer, device = load_model()
    return model, tokenizer


def test_perplexity_fluent_vs_gibberish(model_and_tokenizer):
    """
    Core validation: A natural English continuation should have substantially lower
    perplexity under GPT-2 than an unnatural sequence of random disconnected words.
    """
    model, tokenizer = model_and_tokenizer
    prompt = "The scientist looked through the microscope and"

    fluent_continuation = " discovered a completely new species of bacteria."
    gibberish_continuation = " banana refrigerator quantum yesterday quickly zebra bicycle."

    res_fluent = compute_conditional_perplexity(model, tokenizer, prompt, fluent_continuation)
    res_gibberish = compute_conditional_perplexity(model, tokenizer, prompt, gibberish_continuation)

    assert res_fluent.is_valid is True
    assert res_gibberish.is_valid is True
    assert res_fluent.perplexity > 1.0
    assert res_gibberish.perplexity > 1.0

    # Fluent continuation MUST have noticeably lower perplexity than gibberish
    assert res_fluent.perplexity < res_gibberish.perplexity
    assert res_fluent.loss < res_gibberish.loss


def test_repetitive_loop_perplexity_paradox(model_and_tokenizer):
    """
    Viva defense validation: Repetitive degeneracies yield extremely low perplexity
    because GPT-2 becomes overconfident once locked into a repeating loop.
    Demonstrates that lower perplexity != better quality.
    """
    model, tokenizer = model_and_tokenizer
    prompt = "The story was repeating itself"
    repetitive_continuation = " again and again and again and again and again and again."

    res = compute_conditional_perplexity(model, tokenizer, prompt, repetitive_continuation)
    assert res.is_valid is True
    assert res.evaluated_tokens > 0
    # A repeating n-gram phrase yields very low perplexity under GPT-2
    assert res.perplexity < 30.0


def test_empty_and_whitespace_continuation(model_and_tokenizer):
    """Verify empty or blank continuations do not raise an exception."""
    model, tokenizer = model_and_tokenizer
    prompt = "Once upon a time"

    res_empty = compute_conditional_perplexity(model, tokenizer, prompt, "")
    assert res_empty.is_valid is False
    assert math.isnan(res_empty.perplexity)
    assert res_empty.evaluated_tokens == 0

    res_space = compute_conditional_perplexity(model, tokenizer, prompt, "   \n\t  ")
    assert res_space.is_valid is False
    assert math.isnan(res_space.perplexity)
    assert res_space.evaluated_tokens == 0


def test_result_structure_and_dict(model_and_tokenizer):
    """Verify PerplexityResult dataclass fields and dictionary conversion."""
    model, tokenizer = model_and_tokenizer
    prompt = "In the heart of the forest"
    continuation = " stood an ancient stone tower."

    res = compute_conditional_perplexity(model, tokenizer, prompt, continuation)
    d = res.to_dict()

    assert "perplexity" in d
    assert "loss" in d
    assert "evaluated_tokens" in d
    assert "is_valid" in d
    assert "note" in d
    assert isinstance(d["perplexity"], float)
    assert d["evaluated_tokens"] > 0
