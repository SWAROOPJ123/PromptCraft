"""
Storage Module (SQLite)
-----------------------
Provides lightweight persistent storage for PromptCraft generations,
automated repetition & perplexity metrics, user human ratings (1-5 stars),
and manual questionable content / hallucination flags.

Uses Python standard library `sqlite3` without external database dependencies.
All queries use parameterized SQL to prevent SQL injection.
"""

from typing import Optional, List, Dict, Any
import sqlite3
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import sys

# Ensure promptcraft root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config

logger = logging.getLogger(__name__)


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """
    Opens and returns a connection to the SQLite database.
    Ensures parent directories exist. Configures row_factory for dict-like access.
    """
    target_path = Path(db_path) if db_path else config.DATABASE_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """
    Initializes the SQLite schema if it does not already exist.
    Creates indexes on strategy and batch_id for efficient querying.
    """
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS generations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    continuation TEXT NOT NULL,
                    tokens_generated INTEGER NOT NULL,
                    generation_time_sec REAL NOT NULL,
                    params_json TEXT NOT NULL,
                    repetition_score REAL NOT NULL,
                    distinct_1 REAL NOT NULL,
                    distinct_2 REAL NOT NULL,
                    distinct_3 REAL NOT NULL,
                    repeat_rate_2 REAL NOT NULL,
                    repeat_rate_3 REAL NOT NULL,
                    repeat_rate_4 REAL NOT NULL,
                    longest_phrase TEXT DEFAULT '',
                    longest_phrase_len INTEGER DEFAULT 0,
                    perplexity REAL,
                    loss REAL,
                    user_rating INTEGER DEFAULT NULL,
                    hallucination_flag INTEGER DEFAULT 0
                );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_strategy ON generations(strategy);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_batch ON generations(batch_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON generations(timestamp);")
    finally:
        conn.close()


def save_generation(
    prompt: str,
    strategy: str,
    continuation: str,
    tokens_generated: int,
    generation_time_sec: float,
    params: Dict[str, Any],
    repetition_metrics: Dict[str, Any],
    perplexity_metrics: Dict[str, Any],
    batch_id: Optional[str] = None,
    user_rating: Optional[int] = None,
    hallucination_flag: bool = False,
    db_path: Optional[Path] = None
) -> int:
    """
    Persists a generated output and its associated computed metrics to SQLite.

    Returns:
        int: The auto-incremented primary key ID of the inserted record.
    """
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    if batch_id is None:
        batch_id = now_iso

    params_str = json.dumps(params)
    ppl = perplexity_metrics.get("perplexity")
    loss = perplexity_metrics.get("loss")

    # If perplexity was NaN or undefined, store as None (SQL NULL)
    if ppl is not None and (ppl != ppl):  # math.isnan check
        ppl = None
    if loss is not None and (loss != loss):
        loss = None

    sql = """
        INSERT INTO generations (
            timestamp, batch_id, prompt, strategy, continuation,
            tokens_generated, generation_time_sec, params_json,
            repetition_score, distinct_1, distinct_2, distinct_3,
            repeat_rate_2, repeat_rate_3, repeat_rate_4,
            longest_phrase, longest_phrase_len, perplexity, loss,
            user_rating, hallucination_flag
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?
        );
    """
    values = (
        now_iso,
        batch_id,
        prompt,
        strategy,
        continuation,
        tokens_generated,
        round(generation_time_sec, 4),
        params_str,
        repetition_metrics.get("repetition_score_percent", 0.0),
        repetition_metrics.get("distinct_1", 1.0),
        repetition_metrics.get("distinct_2", 1.0),
        repetition_metrics.get("distinct_3", 1.0),
        repetition_metrics.get("repeat_rate_2", 0.0),
        repetition_metrics.get("repeat_rate_3", 0.0),
        repetition_metrics.get("repeat_rate_4", 0.0),
        repetition_metrics.get("longest_repeated_phrase", ""),
        repetition_metrics.get("longest_repeated_phrase_len", 0),
        ppl,
        loss,
        user_rating,
        1 if hallucination_flag else 0
    )

    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(sql, values)
            record_id = cursor.lastrowid
            return record_id
    finally:
        conn.close()


def update_rating(generation_id: int, rating: Optional[int], db_path: Optional[Path] = None) -> bool:
    """
    Updates the 1-5 star user rating for an existing generation record.
    """
    if rating is not None and (rating < 1 or rating > 5):
        raise ValueError(f"Rating must be between 1 and 5 stars, got {rating}")

    init_db(db_path)
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE generations SET user_rating = ? WHERE id = ?;",
                (rating, generation_id)
            )
            return cursor.rowcount > 0
    finally:
        conn.close()


def update_hallucination_flag(generation_id: int, flag: bool, db_path: Optional[Path] = None) -> bool:
    """
    Updates the manual user hallucination / questionable content flag (0 or 1).
    """
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE generations SET hallucination_flag = ? WHERE id = ?;",
                (1 if flag else 0, generation_id)
            )
            return cursor.rowcount > 0
    finally:
        conn.close()


def get_generation_by_id(generation_id: int, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Fetches a single generation record by its primary key ID.
    """
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.execute("SELECT * FROM generations WHERE id = ?;", (generation_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def get_generations_by_batch(batch_id: str, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Retrieves all generations associated with a specific batch comparison run.
    """
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            "SELECT * FROM generations WHERE batch_id = ? ORDER BY id ASC;",
            (batch_id,)
        )
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def get_all_generations(limit: int = 500, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Retrieves history of generations ordered chronologically backwards (newest first).
    """
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            "SELECT * FROM generations ORDER BY id DESC LIMIT ?;",
            (limit,)
        )
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def get_aggregate_stats(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Aggregates metrics and ratings across all historical generations grouped by strategy.
    
    Returns:
        List of dicts containing:
        - strategy
        - sample_count
        - avg_repetition_score
        - avg_distinct_3
        - avg_perplexity
        - avg_generation_time
        - rated_count
        - avg_rating
        - hallucination_count
    """
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        sql = """
            SELECT
                strategy,
                COUNT(*) AS sample_count,
                ROUND(AVG(repetition_score), 2) AS avg_repetition_score,
                ROUND(AVG(distinct_3), 4) AS avg_distinct_3,
                ROUND(AVG(perplexity), 2) AS avg_perplexity,
                ROUND(AVG(generation_time_sec), 3) AS avg_generation_time,
                COUNT(user_rating) AS rated_count,
                ROUND(AVG(user_rating), 2) AS avg_rating,
                SUM(hallucination_flag) AS hallucination_count
            FROM generations
            GROUP BY strategy
            ORDER BY strategy ASC;
        """
        cursor = conn.execute(sql)
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def clear_all_generations(db_path: Optional[Path] = None) -> None:
    """
    Truncates the generations table. Useful for automated test cleanup.
    """
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute("DELETE FROM generations;")
    finally:
        conn.close()

