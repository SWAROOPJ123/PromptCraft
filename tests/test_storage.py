"""
Tests for SQLite Storage Layer
------------------------------
Verifies:
1. Schema initialization and table creation
2. Insertion of generation records with full metrics
3. Rating updates (1-5 range validation)
4. Hallucination flag toggles
5. Querying by ID, batch, and historical list
6. Grouped aggregate statistics computation
"""

import pytest
import tempfile
from pathlib import Path
from core.storage import (
    init_db,
    save_generation,
    update_rating,
    update_hallucination_flag,
    get_generation_by_id,
    get_generations_by_batch,
    get_all_generations,
    get_aggregate_stats,
    clear_all_generations
)


@pytest.fixture
def temp_db(tmp_path):
    """Provides a fresh isolated SQLite DB path for each test."""
    db_file = tmp_path / "test_promptcraft.db"
    init_db(db_file)
    return db_file


def test_save_and_retrieve_generation(temp_db):
    """Verify storing a record saves all columns and returns a valid ID."""
    rep_metrics = {
        "repetition_score_percent": 12.5,
        "distinct_1": 0.85,
        "distinct_2": 0.90,
        "distinct_3": 0.875,
        "repeat_rate_2": 0.10,
        "repeat_rate_3": 0.125,
        "repeat_rate_4": 0.05,
        "longest_repeated_phrase": "once upon a time",
        "longest_repeated_phrase_len": 4
    }
    ppl_metrics = {
        "perplexity": 18.45,
        "loss": 2.915,
        "is_valid": True
    }
    params = {"max_new_tokens": 50, "temperature": 0.8}

    rec_id = save_generation(
        prompt="Once upon a time",
        strategy="Top-k Sampling",
        continuation=" in a kingdom far away lived an inventor.",
        tokens_generated=9,
        generation_time_sec=0.45,
        params=params,
        repetition_metrics=rep_metrics,
        perplexity_metrics=ppl_metrics,
        batch_id="batch_001",
        db_path=temp_db
    )

    assert rec_id == 1

    row = get_generation_by_id(rec_id, db_path=temp_db)
    assert row is not None
    assert row["prompt"] == "Once upon a time"
    assert row["strategy"] == "Top-k Sampling"
    assert row["tokens_generated"] == 9
    assert row["repetition_score"] == 12.5
    assert row["perplexity"] == 18.45
    assert row["user_rating"] is None
    assert row["hallucination_flag"] == 0


def test_update_rating_and_validation(temp_db):
    """Verify updating 1-5 star user rating and rejecting out-of-range values."""
    rec_id = save_generation(
        prompt="Prompt A",
        strategy="Greedy",
        continuation="Output A",
        tokens_generated=5,
        generation_time_sec=0.2,
        params={},
        repetition_metrics={},
        perplexity_metrics={},
        db_path=temp_db
    )

    # Valid rating
    assert update_rating(rec_id, 4, db_path=temp_db) is True
    row = get_generation_by_id(rec_id, db_path=temp_db)
    assert row["user_rating"] == 4

    # Update to another valid rating
    assert update_rating(rec_id, 5, db_path=temp_db) is True
    row = get_generation_by_id(rec_id, db_path=temp_db)
    assert row["user_rating"] == 5

    # Out of range ratings
    with pytest.raises(ValueError):
        update_rating(rec_id, 0, db_path=temp_db)

    with pytest.raises(ValueError):
        update_rating(rec_id, 6, db_path=temp_db)


def test_toggle_hallucination_flag(temp_db):
    """Verify toggling manual hallucination flag."""
    rec_id = save_generation(
        prompt="Prompt B",
        strategy="Beam Search",
        continuation="Output B",
        tokens_generated=5,
        generation_time_sec=0.3,
        params={},
        repetition_metrics={},
        perplexity_metrics={},
        db_path=temp_db
    )

    assert update_hallucination_flag(rec_id, True, db_path=temp_db) is True
    row = get_generation_by_id(rec_id, db_path=temp_db)
    assert row["hallucination_flag"] == 1

    assert update_hallucination_flag(rec_id, False, db_path=temp_db) is True
    row = get_generation_by_id(rec_id, db_path=temp_db)
    assert row["hallucination_flag"] == 0


def test_batch_and_aggregate_stats(temp_db):
    """Verify batch retrieval and grouped aggregate statistics."""
    batch_key = "run_compare_123"

    # Insert 2 greedy records
    id1 = save_generation(
        prompt="P", strategy="Greedy", continuation="C1",
        tokens_generated=10, generation_time_sec=0.2, params={},
        repetition_metrics={"repetition_score_percent": 20.0, "distinct_3": 0.8},
        perplexity_metrics={"perplexity": 15.0},
        batch_id=batch_key, db_path=temp_db
    )
    update_rating(id1, 3, db_path=temp_db)

    id2 = save_generation(
        prompt="P", strategy="Greedy", continuation="C2",
        tokens_generated=10, generation_time_sec=0.3, params={},
        repetition_metrics={"repetition_score_percent": 30.0, "distinct_3": 0.7},
        perplexity_metrics={"perplexity": 25.0},
        batch_id=batch_key, db_path=temp_db
    )
    update_rating(id2, 5, db_path=temp_db)
    update_hallucination_flag(id2, True, db_path=temp_db)

    # Insert 1 nucleus record
    save_generation(
        prompt="P", strategy="Nucleus (Top-p) Sampling", continuation="C3",
        tokens_generated=10, generation_time_sec=0.4, params={},
        repetition_metrics={"repetition_score_percent": 5.0, "distinct_3": 0.95},
        perplexity_metrics={"perplexity": 40.0},
        batch_id=batch_key, db_path=temp_db
    )

    # Batch retrieval
    batch_items = get_generations_by_batch(batch_key, db_path=temp_db)
    assert len(batch_items) == 3

    # Aggregates
    stats = get_aggregate_stats(db_path=temp_db)
    assert len(stats) == 2  # Greedy and Nucleus

    stats_by_strategy = {s["strategy"]: s for s in stats}
    greedy_stats = stats_by_strategy["Greedy"]
    assert greedy_stats["sample_count"] == 2
    assert greedy_stats["avg_repetition_score"] == 25.0  # (20 + 30) / 2
    assert greedy_stats["avg_perplexity"] == 20.0        # (15 + 25) / 2
    assert greedy_stats["avg_rating"] == 4.0            # (3 + 5) / 2
    assert greedy_stats["hallucination_count"] == 1

    nucleus_stats = stats_by_strategy["Nucleus (Top-p) Sampling"]
    assert nucleus_stats["sample_count"] == 1
    assert nucleus_stats["avg_repetition_score"] == 5.0
    assert nucleus_stats["avg_rating"] is None  # unrated

