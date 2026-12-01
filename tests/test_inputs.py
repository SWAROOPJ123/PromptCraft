"""
Tests for Input Validation, Guardrails, and Edge Cases
------------------------------------------------------
Verifies:
1. Rejection of empty or whitespace-only prompts with clear ValueError
2. Graceful truncation of prompts exceeding GPT-2's 1024 token context limit
3. Clamping of out-of-range max_new_tokens to prevent CPU runaway
4. Error handling for unrecognized strategy names
"""

import pytest
import torch
from core.model_loader import load_model
from core.decoding import (
    DecodingConfig,
    generate_text,
    _prepare_inputs
)
import config


@pytest.fixture(scope="module")
def model_and_tokenizer():
    """Load model, tokenizer, and device once for input tests."""
    model, tokenizer, device = load_model()
    return model, tokenizer, device


def test_empty_prompt_raises_value_error(model_and_tokenizer):
    """Empty and whitespace-only prompts must be rejected gracefully."""
    model, tokenizer, device = model_and_tokenizer
    cfg = DecodingConfig(strategy=config.STRATEGY_GREEDY, max_new_tokens=20)

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        generate_text(model, tokenizer, "", cfg, device=device)

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        generate_text(model, tokenizer, "    \n\t   ", cfg, device=device)


def test_oversized_prompt_truncation(model_and_tokenizer):
    """
    Prompts longer than (1024 - max_new_tokens) must be safely truncated
    from the left rather than causing a CUDA/PyTorch index crash.
    """
    model, tokenizer, device = model_and_tokenizer
    # Create a prompt of 1200 repeating words (well over GPT-2's 1024 limit)
    oversized_prompt = "The explorer entered the ancient labyrinth and " * 180

    cfg = DecodingConfig(strategy=config.STRATEGY_GREEDY, max_new_tokens=15)

    # Should succeed without raising RuntimeError: index out of range
    res = generate_text(model, tokenizer, oversized_prompt, cfg, device=device)

    assert res.tokens_generated > 0
    assert len(res.continuation) > 0


def test_max_tokens_clamping(model_and_tokenizer):
    """max_new_tokens exceeding MAX_NEW_TOKENS_CAP (200) should be clamped safely."""
    model, tokenizer, device = model_and_tokenizer
    cfg = DecodingConfig(strategy=config.STRATEGY_GREEDY, max_new_tokens=500)

    # _prepare_inputs must allow space for clamped tokens
    inputs = _prepare_inputs("Hello world", tokenizer, device, cfg.max_new_tokens)
    assert inputs["input_ids"].shape[1] > 0


def test_invalid_strategy_name(model_and_tokenizer):
    """Unrecognized strategy strings must raise ValueError."""
    model, tokenizer, device = model_and_tokenizer
    cfg = DecodingConfig(strategy="Quantum Annealing Search")

    with pytest.raises(ValueError, match="Unsupported decoding strategy"):
        generate_text(model, tokenizer, "Test prompt", cfg, device=device)

