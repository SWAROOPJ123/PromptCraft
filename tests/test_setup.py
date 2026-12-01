"""
Tests for Phase 1: Environment Setup, Configuration, and File Structure
-----------------------------------------------------------------------
Verifies that:
1. Python dependencies import cleanly without error.
2. config.py constants and paths exist and resolve relative to project root.
3. sample_prompts.json is structurally valid and non-empty.
"""

import json
from pathlib import Path
import config


def test_core_dependencies_import():
    """Verify that all pinned tech-stack dependencies are functional."""
    import torch
    import transformers
    import streamlit
    import plotly
    import pandas
    import numpy
    import pytest
    import sqlite3

    assert torch.__version__ is not None
    assert transformers.__version__ is not None
    assert streamlit.__version__ is not None
    assert plotly.__version__ is not None
    assert pandas.__version__ is not None
    assert numpy.__version__ is not None
    assert pytest.__version__ is not None
    assert sqlite3.sqlite_version is not None


def test_config_constants():
    """Verify that core constants in config.py adhere to specifications."""
    assert config.MODEL_NAME == "gpt2"
    assert config.MODEL_PARAMETER_COUNT == "124M"
    assert config.MAX_CONTEXT_LENGTH == 1024
    assert config.DEFAULT_MAX_NEW_TOKENS == 80
    assert config.MAX_NEW_TOKENS_CAP == 200
    assert len(config.ALL_STRATEGIES) == 4
    assert config.STRATEGY_GREEDY in config.ALL_STRATEGIES
    assert config.STRATEGY_BEAM in config.ALL_STRATEGIES
    assert config.STRATEGY_TOP_K in config.ALL_STRATEGIES
    assert config.STRATEGY_TOP_P in config.ALL_STRATEGIES


def test_config_paths():
    """Verify that paths in config.py are pathlib instances and relative."""
    assert isinstance(config.PROJECT_ROOT, Path)
    assert isinstance(config.DATA_DIR, Path)
    assert isinstance(config.DATABASE_PATH, Path)
    assert isinstance(config.SAMPLE_PROMPTS_PATH, Path)
    assert config.DATA_DIR.exists()
    assert config.SAMPLE_PROMPTS_PATH.exists()


def test_sample_prompts_validity():
    """Verify that sample_prompts.json contains expected categories."""
    assert config.SAMPLE_PROMPTS_PATH.is_file()
    with open(config.SAMPLE_PROMPTS_PATH, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    assert isinstance(prompts, list)
    assert len(prompts) >= 4
    categories = {p.get("category") for p in prompts}
    assert "Story Starters" in categories
    assert "Product Descriptions" in categories
    assert "Article Intros" in categories
    for item in prompts:
        assert "title" in item and len(item["title"]) > 0
        assert "prompt" in item and len(item["prompt"]) > 0

