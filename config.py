"""
PromptCraft Configuration Module
--------------------------------
Defines centralized constants, default hyperparameter values, UI limits,
palette settings, and relative file paths for the entire application.

Designed for CSE472 viva defense: every parameter has an explicit comment
explaining its NLP significance and practical constraints.
"""

from pathlib import Path

# ==============================================================================
# Path Configurations (All relative to project root via pathlib)
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "promptcraft.db"
SAMPLE_PROMPTS_PATH = DATA_DIR / "sample_prompts.json"
DOCS_DIR = PROJECT_ROOT / "docs"

# ==============================================================================
# Model Configurations (Pretrained GPT-2 Small, 124M Parameters)
# ==============================================================================
# Using official Hugging Face checkpoint for GPT-2 base architecture
MODEL_NAME = "gpt2"
MODEL_PARAMETER_COUNT = "124M"
# GPT-2 max context length (absolute positional embedding limit)
MAX_CONTEXT_LENGTH = 1024

# ==============================================================================
# Generation Limits & Guardrails (Protects local CPU/RAM from runaway decoding)
# ==============================================================================
MIN_NEW_TOKENS = 10
DEFAULT_MAX_NEW_TOKENS = 80
MAX_NEW_TOKENS_CAP = 200

# ==============================================================================
# Decoding Strategies & Default Hyperparameters
# ==============================================================================
STRATEGY_GREEDY = "Greedy"
STRATEGY_BEAM = "Beam Search"
STRATEGY_TOP_K = "Top-k Sampling"
STRATEGY_TOP_P = "Nucleus (Top-p) Sampling"

ALL_STRATEGIES = [
    STRATEGY_GREEDY,
    STRATEGY_BEAM,
    STRATEGY_TOP_K,
    STRATEGY_TOP_P,
]

# Consistent UI Colors across cards, charts, and metrics for clarity
STRATEGY_COLORS = {
    STRATEGY_GREEDY: "#2563EB",   # Vibrant Blue
    STRATEGY_BEAM: "#7C3AED",     # Purple
    STRATEGY_TOP_K: "#059669",    # Emerald Green
    STRATEGY_TOP_P: "#D97706",    # Amber / Warm Gold
}

# Plain-language explanations for student viva & UI tooltips
STRATEGY_DESCRIPTIONS = {
    STRATEGY_GREEDY: (
        "Deterministically selects the single token with the highest conditional probability "
        "at each step. Fast, but prone to repetitive loops and sub-optimal global sequences."
    ),
    STRATEGY_BEAM: (
        "Maintains the top-N (beam width) most probable candidate token sequences at each step. "
        "Finds higher global sequence probability, but can suffer from generic phrases or repetition."
    ),
    STRATEGY_TOP_K: (
        "Filters the vocabulary to only the top-K highest probability tokens, renormalizes the "
        "probabilities, and samples. Eliminates the low-probability tail of nonsensical words."
    ),
    STRATEGY_TOP_P: (
        "Dynamically accumulates tokens in descending probability order until their cumulative "
        "sum reaches threshold p. The candidate pool expands when uncertain and shrinks when confident."
    ),
}

# Parameter Defaults and Boundaries
DEFAULTS = {
    # General
    "max_new_tokens": 80,
    "repetition_penalty": 1.0,  # 1.0 = no penalty
    "random_seed": 42,

    # Beam Search
    "num_beams": 5,
    "min_beams": 2,
    "max_beams": 8,
    "no_repeat_ngram_size": 0,  # 0 means disabled

    # Top-k Sampling
    "top_k": 50,
    "min_top_k": 1,
    "max_top_k": 100,

    # Nucleus Sampling (Top-p)
    "top_p": 0.9,
    "min_top_p": 0.1,
    "max_top_p": 1.0,

    # Temperature (Sampling strategies)
    "temperature": 0.8,
    "min_temperature": 0.1,
    "max_temperature": 2.0,
}

# ==============================================================================
# UI & Dashboard Configurations
# ==============================================================================
APP_TITLE = "PromptCraft – Story & Content Generator"
APP_SUBTITLE = "Exploring & Benchmarking Natural Language Decoding Strategies with Pretrained GPT-2"
COURSE_TITLE = "CSE472: Deep Learning for NLP"
