"""
Unit Tests for Phase 2: GPT-2 Model Loader and Caching
------------------------------------------------------
Verifies:
1. Model and tokenizer load successfully.
2. Singleton pattern: repeated calls return the exact same object in memory.
3. Model is placed in evaluation mode with gradients disabled.
4. Tokenizer and model configuration have pad_token_id aligned with eos_token_id.
5. Device selection properly identifies CPU/CUDA device.
"""

import sys
from pathlib import Path
import pytest
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Ensure promptcraft root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from core.model_loader import load_model, get_device


def test_device_selection():
    """Verify that get_device returns a valid torch.device instance."""
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in ("cpu", "cuda")


def test_model_and_tokenizer_loading():
    """Verify that load_model returns correct types and configured instances."""
    model, tokenizer, device = load_model()

    assert isinstance(model, GPT2LMHeadModel)
    assert isinstance(tokenizer, GPT2Tokenizer)
    assert isinstance(device, torch.device)

    # Verification of evaluation mode and disabled gradients
    assert not model.training, "Model must be in evaluation mode (eval())"
    for param in model.parameters():
        assert not param.requires_grad, "Model parameters must not track gradients"

    # Verification of pad_token alignment
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert model.config.pad_token_id == model.config.eos_token_id


def test_singleton_cache_reuse():
    """Verify that multiple invocations reuse the same in-memory object instance."""
    model1, tokenizer1, device1 = load_model()
    model2, tokenizer2, device2 = load_model()

    # Exact object identity verification
    assert model1 is model2, "Model instance must be identical across calls (singleton)"
    assert tokenizer1 is tokenizer2, "Tokenizer instance must be identical across calls"
    assert device1 == device2
