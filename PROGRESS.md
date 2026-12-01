# PromptCraft – Development Progress Tracker

## Phase Status Summary

| Phase | Description | Status | Verification / Tests |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Project setup (venv, requirements, folder structure, config, .gitignore, architecture docs) | **COMPLETED** | `test_setup.py` (4/4 passed) |
| **Phase 2** | GPT-2 loading and verification (cached loader, device selection, error handling, test) | **COMPLETED** | `test_model_loader.py` (3/3 passed) |
| **Phase 3** | Four decoding strategies with tests (Greedy, Beam Search, Top-k, Nucleus/Top-p) | **COMPLETED** | `test_decoding.py` (6/6 passed) |
| **Phase 4** | Repetition and perplexity metrics with tests (distinct-n, masked PPL) | **COMPLETED** | `test_repetition.py` (5/5 passed), `test_perplexity.py` (4/4 passed) |
| **Phase 5** | Streamlit dashboard (all six pages, charts, example prompts, explanations) | **COMPLETED** | All 6 pages implemented, verified in `app.py` |
| **Phase 6** | SQLite history, ratings, hallucination flags | **COMPLETED** | `test_storage.py` (4/4 passed) |
| **Phase 7** | Integration, error handling, edge cases, CPU timings, full test suite | **COMPLETED** | `test_inputs.py` (4/4 passed), full suite (30/30 passed) |
| **Phase 8** | Documentation (README.md, CONCEPT_NOTES.md) & final requirement verification | **COMPLETED** | Comprehensive docs, conceptual notes, full verification |

---

### Phase Details & Log
- **Phase 1 (Verified)**: Pinned dependencies installed, project structure created, config and architecture docs in place. 4/4 tests passed.
- **Phase 2 (Verified)**: Cached singleton loader (`core/model_loader.py`) with device detection, `pad_token_id` alignment, local cache-first offline loading, and eval mode. 3/3 tests passed.
- **Phase 3 (Verified)**: Four decoding strategies implemented (`core/decoding.py`): Greedy, Beam Search (with width/no-repeat n-grams), Top-k (with k, temperature, seeds), Nucleus (pure top-p with top_k=0). All 6 unit tests passed (`test_decoding.py`).
- **Phase 4 (Verified)**: Implemented `core/metrics_repetition.py` (distinct 1-3, repeat rates, longest phrase, top 5 repeated n-grams, repetition score %) and `core/metrics_perplexity.py` (prompt-masked conditional perplexity with GPT-2). Verified with 9 tests (`test_repetition.py` 5/5 passed, `test_perplexity.py` 4/4 passed).
- **Phase 5 (Verified)**: Built Streamlit research dashboard UI (`ui/components.py`, `ui/pages_home.py`, `ui/pages_studio.py`, `ui/pages_comparison.py`, `ui/pages_dashboard.py`, `ui/pages_history.py`, `ui/pages_methodology.py`). Included Plotly charts, metric cards, sample prompt loader, star rating widgets, and data-driven empirical trade-off summarizer.
- **Phase 6 (Verified)**: Implemented lightweight SQLite layer (`core/storage.py`) for generation history, star ratings, hallucination flags, and grouped aggregate metrics. Verified with 4 tests (`test_storage.py` 4/4 passed).
- **Phase 7 (Verified)**: Edge cases and input validation implemented in `core/decoding.py` and verified via `test_inputs.py` (4/4 passed). Full test suite: **30/30 passed in ~19.8s**. Measured and documented real CPU throughput timings (47.3 tok/s greedy, 30.5 tok/s beam, 44.7 tok/s top-k, 33.5 tok/s top-p).
- **Phase 8 (Verified)**: Authored master `README.md` and complete technical concept guide `docs/CONCEPT_NOTES.md`. Completed all project requirements.
