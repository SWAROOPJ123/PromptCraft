"""
Unit Tests for Phase 3: Four Decoding Strategies
------------------------------------------------
Verifies:
1. All four strategies (Greedy, Beam Search, Top-k, Nucleus) execute independently and return text.
2. Greedy search is deterministic across multiple calls.
3. Beam search with num_beams=1 mathematically reduces to Greedy search.
4. Stochastic sampling with identical seeds produces reproducible output.
5. Stochastic sampling with differing seeds produces different outputs.
6. Top-k with k=1 behaves identically to Greedy search.
7. Hyperparameters have measurable effects (repetition_penalty, beam width).
"""

import sys
from pathlib import Path
import pytest
import torch

# Ensure promptcraft root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from core.model_loader import load_model
from core.decoding import (
    DecodingConfig,
    generate_text,
    generate_greedy,
    generate_beam_search,
    generate_top_k,
    generate_nucleus,
)

# Load model once for all decoding tests
@pytest.fixture(scope="module")
def gpt2_setup():
    """Module-level fixture to load GPT-2 once and reuse across tests."""
    model, tokenizer, device = load_model()
    return model, tokenizer, device


def test_four_strategies_run_independently(gpt2_setup):
    """Verify that all four strategies run independently and generate valid continuations."""
    model, tokenizer, device = gpt2_setup
    prompt = "The future of artificial intelligence will"

    for strategy in config.ALL_STRATEGIES:
        cfg = DecodingConfig(
            strategy_name=strategy,
            max_new_tokens=20,
            random_seed=42
        )
        res = generate_text(model, tokenizer, prompt, cfg, device)

        assert res.strategy == strategy
        assert res.prompt == prompt
        assert len(res.generated_text) > 0, f"Continuation for {strategy} must not be empty"
        assert res.full_text.startswith(prompt)
        assert res.tokens_generated > 0
        assert res.generation_time_sec > 0.0


def test_greedy_is_deterministic(gpt2_setup):
    """Greedy decoding must produce byte-for-byte identical text across runs."""
    model, tokenizer, device = gpt2_setup
    prompt = "Once upon a time in a distant realm"

    cfg = DecodingConfig(
        strategy_name=config.STRATEGY_GREEDY,
        max_new_tokens=25,
        repetition_penalty=1.0
    )
    res1 = generate_greedy(model, tokenizer, prompt, cfg, device)
    res2 = generate_greedy(model, tokenizer, prompt, cfg, device)

    assert res1.generated_text == res2.generated_text


def test_beam_width_1_equals_greedy(gpt2_setup):
    """Beam search with num_beams=1 must equal Greedy decoding."""
    model, tokenizer, device = gpt2_setup
    prompt = "The secret recipe requires fresh"

    cfg_greedy = DecodingConfig(
        strategy_name=config.STRATEGY_GREEDY,
        max_new_tokens=20,
        repetition_penalty=1.0
    )
    cfg_beam1 = DecodingConfig(
        strategy_name=config.STRATEGY_BEAM,
        max_new_tokens=20,
        num_beams=1,
        no_repeat_ngram_size=0,
        repetition_penalty=1.0
    )

    res_greedy = generate_greedy(model, tokenizer, prompt, cfg_greedy, device)
    res_beam = generate_beam_search(model, tokenizer, prompt, cfg_beam1, device)

    assert res_beam.generated_text == res_greedy.generated_text


def test_top_k_1_equals_greedy(gpt2_setup):
    """Top-k with k=1 truncates candidate pool to argmax, equaling Greedy search."""
    model, tokenizer, device = gpt2_setup
    prompt = "The solar panels absorb incoming"

    cfg_greedy = DecodingConfig(
        strategy_name=config.STRATEGY_GREEDY,
        max_new_tokens=20,
        repetition_penalty=1.0
    )
    cfg_top1 = DecodingConfig(
        strategy_name=config.STRATEGY_TOP_K,
        max_new_tokens=20,
        top_k=1,
        temperature=1.0,
        repetition_penalty=1.0,
        random_seed=42
    )

    res_greedy = generate_greedy(model, tokenizer, prompt, cfg_greedy, device)
    res_top1 = generate_top_k(model, tokenizer, prompt, cfg_top1, device)

    assert res_top1.generated_text == res_greedy.generated_text


def test_sampling_seed_reproducibility_and_variation(gpt2_setup):
    """Sampling with same seed must match; different seeds should yield different text."""
    model, tokenizer, device = gpt2_setup
    prompt = "In the middle of the enchanted forest,"

    # Top-k with seed 42 vs 42 vs 999
    cfg_seed42 = DecodingConfig(
        strategy_name=config.STRATEGY_TOP_K,
        max_new_tokens=30,
        top_k=50,
        temperature=0.9,
        random_seed=42
    )
    cfg_seed999 = DecodingConfig(
        strategy_name=config.STRATEGY_TOP_K,
        max_new_tokens=30,
        top_k=50,
        temperature=0.9,
        random_seed=999
    )

    res_k_a = generate_top_k(model, tokenizer, prompt, cfg_seed42, device)
    res_k_b = generate_top_k(model, tokenizer, prompt, cfg_seed42, device)
    res_k_diff = generate_top_k(model, tokenizer, prompt, cfg_seed999, device)

    assert res_k_a.generated_text == res_k_b.generated_text, "Identical seeds must produce identical text"
    assert res_k_a.generated_text != res_k_diff.generated_text, "Different seeds should produce differing text"

    # Top-p with seed 42 vs 42 vs 999
    cfg_p_seed42 = DecodingConfig(
        strategy_name=config.STRATEGY_TOP_P,
        max_new_tokens=30,
        top_p=0.9,
        temperature=0.9,
        random_seed=42
    )
    cfg_p_seed999 = DecodingConfig(
        strategy_name=config.STRATEGY_TOP_P,
        max_new_tokens=30,
        top_p=0.9,
        temperature=0.9,
        random_seed=999
    )

    res_p_a = generate_nucleus(model, tokenizer, prompt, cfg_p_seed42, device)
    res_p_b = generate_nucleus(model, tokenizer, prompt, cfg_p_seed42, device)
    res_p_diff = generate_nucleus(model, tokenizer, prompt, cfg_p_seed999, device)

    assert res_p_a.generated_text == res_p_b.generated_text
    assert res_p_a.generated_text != res_p_diff.generated_text


def test_repetition_penalty_effect(gpt2_setup):
    """Higher repetition penalty should alter the output on a repetitive loop prompt."""
    model, tokenizer, device = gpt2_setup
    prompt = "The cat sat on the mat. The cat sat on the mat. The cat sat on the"

    cfg_no_penalty = DecodingConfig(
        strategy_name=config.STRATEGY_GREEDY,
        max_new_tokens=25,
        repetition_penalty=1.0
    )
    cfg_high_penalty = DecodingConfig(
        strategy_name=config.STRATEGY_GREEDY,
        max_new_tokens=25,
        repetition_penalty=1.6
    )

    res_no_pen = generate_greedy(model, tokenizer, prompt, cfg_no_penalty, device)
    res_high_pen = generate_greedy(model, tokenizer, prompt, cfg_high_penalty, device)

    # High penalty must break or alter the deterministic greedy trajectory
    assert res_no_pen.generated_text != res_high_pen.generated_text

