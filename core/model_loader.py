"""
Model Loader Module
-------------------
Provides singleton cached loading for the pretrained Hugging Face GPT-2 (124M)
model and Byte-Pair Encoding (BPE) tokenizer.

Key features for CSE472 viva defense:
1. Shared singleton: Model & tokenizer load once via @st.cache_resource
   and internal memoization, preventing memory bloat across repeated generations.
2. Device Agnostic: Seamlessly targets CUDA GPU if available; otherwise CPU.
3. Pad Token Alignment: Sets pad_token = eos_token to ensure attention masks
   and batch tensor operations are well-defined.
4. Comprehensive Error Handling: Actionable explanations for network/first-run
   download issues and CUDA OOM failures.
5. Offline Resilient: Gracefully falls back to local cached files if offline.
"""

from typing import Tuple
import logging
import sys
from pathlib import Path
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import streamlit as st

# Ensure promptcraft root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config

logger = logging.getLogger(__name__)

# Fallback in-memory singleton cache for non-Streamlit environments (e.g. pytest)
_IN_MEMORY_CACHE = {}


def get_device() -> torch.device:
    """
    Selects the optimal computation device for tensor operations.
    Defaults to CUDA GPU if available on the host machine, otherwise seamlessly
    falls back to CPU.

    Returns:
        torch.device: 'cuda' if GPU is detected, else 'cpu'.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _fetch_tokenizer_and_model(model_name: str) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer]:
    """
    Helper to fetch tokenizer and model.
    Checks local cache first for instant loading and offline resilience;
    falls back to downloading from Hugging Face Hub on initial setup.
    """
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)

    try:
        model = GPT2LMHeadModel.from_pretrained(model_name, local_files_only=True)
    except Exception:
        model = GPT2LMHeadModel.from_pretrained(model_name)

    return model, tokenizer


@st.cache_resource(show_spinner="Loading GPT-2 model (124M parameters)...")
def _load_model_cached(model_name: str) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer, torch.device]:
    """
    Internal Streamlit-cached loader.
    Loads pretrained weights, applies evaluation settings, and moves to device.
    """
    device = get_device()

    try:
        model, tokenizer = _fetch_tokenizer_and_model(model_name)
        
        # GPT-2 has no dedicated pad token; standard NLP practice is to align pad with EOS
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id

        # Place model into deterministic inference mode
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        model.to(device)
        return model, tokenizer, device

    except (OSError, ConnectionError) as exc:
        err_msg = (
            f"Failed to download or load model checkpoint '{model_name}'. "
            "The initial execution requires an active internet connection to download "
            "the GPT-2 weights (~500MB) from Hugging Face Hub. "
            "Once downloaded, weights are cached locally and work fully offline. "
            f"Original error: {exc}"
        )
        logger.error(err_msg)
        raise RuntimeError(err_msg) from exc

    except torch.cuda.OutOfMemoryError as exc:
        err_msg = (
            "CUDA Out of Memory encountered while allocating GPT-2 weights onto GPU. "
            "Please close other GPU-intensive tasks or enforce CPU execution. "
            f"Original error: {exc}"
        )
        logger.error(err_msg)
        raise RuntimeError(err_msg) from exc


def load_model(model_name: str = config.MODEL_NAME) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer, torch.device]:
    """
    Public entry point to load model and tokenizer.
    Ensures identical object reuse across both Streamlit and standalone test runners.

    Args:
        model_name (str): Hugging Face checkpoint name (defaults to 'gpt2').

    Returns:
        Tuple[GPT2LMHeadModel, GPT2Tokenizer, torch.device]: The loaded model, tokenizer, and device.
    """
    if model_name in _IN_MEMORY_CACHE:
        return _IN_MEMORY_CACHE[model_name]

    # Use cached resource loader
    model, tokenizer, device = _load_model_cached(model_name)
    _IN_MEMORY_CACHE[model_name] = (model, tokenizer, device)
    return model, tokenizer, device
