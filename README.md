# PromptCraft

**PromptCraft: Story/Content Generator with Decoding Strategy Comparison**

An individual B.Tech CSE (CSE472 – Deep Learning for NLP) research project built with pretrained GPT-2 (124M) to generate continuations and empirically compare decoding algorithms on lexical repetition, conditional perplexity, human ratings, and latency.

---

## What It Does

PromptCraft runs user or preset prompts through the pretrained **GPT-2 (124M)** checkpoint across four decoding strategies—**Greedy Search**, **Beam Search**, **Top-k Sampling**, and **Nucleus (Top-p) Sampling**—and evaluates every generated output using:

- **Lexical Repetition Metrics:** Distinct-1/2/3, $n$-gram repeat rates, longest repeated phrase, and a calibrated **Repetition Score (%)**.
- **Conditional Perplexity ($PPL$):** Masked negative log-likelihood computed strictly over newly generated continuation tokens.
- **Human Quality Evaluation:** Persistent **1–5 star ratings** and a manual **hallucination / questionable content flag** stored locally in SQLite.

---

## Key Finding

Across benchmark runs recorded in [`docs/experiment_results.json`](docs/experiment_results.json) (5 prompts × 4 strategies, seed `42`, `max_new_tokens=50`), PromptCraft highlights the **Perplexity Paradox**:

- On the factual prompt `"The capital of France is"`, **Beam Search** fell into a severe repetition loop (`85.37%` repetition score; `85.4%`) yet achieved the lowest perplexity (**`1.46`**), whereas **Top-k Sampling** avoided looping (`2.63%` repetition score; `2.6%`) with perplexity `9.43`.
- Across all **20 runs**, the two lowest perplexities recorded—**`1.31`** (Beam Search on the product prompt, `36.67%` repetition score) and **`1.46`** (Beam Search on `"The capital of France is"`, `85.37%` repetition score)—were both looping Beam Search outputs.

**Conclusion:** Lower perplexity measures model confidence under GPT-2's own distribution, not fluency or human text quality.

---

## Tech Stack

- **Language:** Python (3.10+, verified on 3.12.4)
- **ML & NLP:** PyTorch (`torch`), Hugging Face `transformers` (`gpt2` 124M), NumPy
- **UI & Visualization:** Streamlit, Plotly, pandas
- **Storage & Testing:** SQLite (`sqlite3` standard library), `pytest`
- **Hardware & APIs:** Runs **CPU-only** by default (automatically uses CUDA if available); **no external APIs or API keys** required.

---

## Project Structure

```text
promptcraft/
├── app.py                        # Streamlit entry point and 6-page navigation router
├── config.py                     # Hyperparameter defaults, token caps, paths, UI labels
├── requirements.txt              # Pinned Python dependencies
├── README.md                     # Project documentation
├── PROGRESS.md                   # Phase-by-phase build log
├── .gitignore                    # Excludes venv, caches, SQLite DB, .env, temp files
├── core/
│   ├── model_loader.py           # Singleton GPT-2 (124M) loader (@st.cache_resource)
│   ├── decoding.py               # Greedy, Beam Search, Top-k, and Nucleus decoding
│   ├── metrics_repetition.py     # Distinct-n, repeat rates, longest loop, repetition score
│   ├── metrics_perplexity.py     # Prompt-masked conditional perplexity (labels = -100)
│   └── storage.py                # SQLite CRUD, 1–5 star ratings, hallucination flags
├── ui/
│   ├── components.py             # Custom styling, metric cards, Plotly charts, trade-offs
│   ├── pages_home.py             # Page 1: Overview & Applied NLP Concepts
│   ├── pages_studio.py           # Page 2: Single-strategy Studio
│   ├── pages_comparison.py       # Page 3: Side-by-side Comparison
│   ├── pages_dashboard.py        # Page 4: Evaluation Dashboard
│   ├── pages_history.py          # Page 5: Generation History & Export
│   └── pages_methodology.py      # Page 6: Methodology & Technical Reference
├── data/
│   └── sample_prompts.json       # Preset prompts across benchmark categories
├── docs/
│   ├── CONCEPT_NOTES.md          # Applied NLP concepts and technical Q&A reference
│   ├── PROJECT_REPORT_SOURCE.md  # Full technical reference source document
│   ├── architecture.md           # System architecture notes
│   ├── diagrams.md               # Mermaid architecture, data-flow, and schema diagrams
│   ├── experiment_results.json   # 20-run empirical benchmark dataset
│   └── screenshots/              # Application screenshots for documentation
└── tests/
    ├── test_setup.py             # Dependency, config, and prompt schema checks
    ├── test_model_loader.py      # Singleton reuse and device detection tests
    ├── test_decoding.py          # Determinism, beam, top-k, and seed reproducibility tests
    ├── test_repetition.py        # Distinct-n and repetition score verification
    ├── test_perplexity.py        # Fluent vs. gibberish and loop paradox verification
    ├── test_storage.py           # SQLite schema, rating, flag, and aggregate stats tests
    └── test_inputs.py            # Empty prompt rejection, truncation, and bounds tests
```

---

## Setup and Run

> **Note:** On the first run, Hugging Face `transformers` automatically downloads approximately **500 MB** of pretrained `gpt2` model weights into the local cache. Subsequent runs work offline.

```bash
# 1. Clone the repository and enter the project folder
git clone https://github.com/SWAROOPJ123/PromptCraft.git
cd PromptCraft

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the automated test suite (30 tests)
pytest -v

# 5. Start the Streamlit app
streamlit run app.py
```

Open `http://localhost:8501` in your browser once Streamlit starts.

---

## Pages

1. **Home:** Project summary, architecture specifications, tech stack, and Applied NLP Concepts demonstrated.
2. **Studio:** Single-strategy playground to tune decoding parameters, inspect continuation metrics, and rate outputs.
3. **Comparison:** Side-by-side 4-strategy runner with live Plotly comparison charts and empirical trade-off summaries.
4. **Dashboard:** Macro analytics aggregating SQLite run history, mean star ratings, and a Perplexity vs. Repetition scatter plot.
5. **History:** Searchable database explorer to inspect runs, edit star ratings or hallucination flags, and export CSV/JSON.
6. **Methodology:** Mathematical formulations, decoding algorithms, prompt masking details, and limitations.

---

## Metrics

- **Repetition Score (%):**
  $$\text{Repetition Score (\%)} = 100 \times (1 - \text{Distinct-3})$$
  where $\text{Distinct-3}$ is the ratio of unique word trigrams to total word trigrams in the continuation (`metrics_repetition.py`).
- **Conditional Perplexity ($PPL$):**
  $$\text{PPL} = \exp\left(\text{mean negative log-likelihood of generated continuation tokens given the prompt}\right)$$
  Prompt token positions are masked with `-100` in PyTorch `CrossEntropyLoss` so only newly generated continuation tokens contribute to perplexity (`metrics_perplexity.py`).

---

## Limitations

- **Limited Benchmark Sample:** The recorded experiment uses **1 random seed** (`42`), **5 prompts**, and **`50` new tokens** per generation (20 total runs), making the benchmark empirical observations rather than statistical proof.
- **Self-Evaluation Bias:** GPT-2 (124M) scores perplexity on text generated by the same GPT-2 model, favoring high-probability deterministic searches and loops.
- **Manual Hallucination Flag:** The questionable/unsupported content checkbox is strictly a human annotation flag, not an automated fact-checking classifier.

---

## Future Work

- Evaluate across **multiple random seeds** with confidence intervals across diverse prompt sets.
- Score perplexity using an **independent larger reference model** to avoid self-evaluation bias.
- Add distributional alignment metrics such as **MAUVE**.
- Explore lightweight **fine-tuning on a domain corpus** for specialized writing styles.

---

## Screenshots

Place captured UI screenshots inside [`docs/screenshots/`](docs/screenshots/):

- **Home:** `docs/screenshots/home.png`
  ![PromptCraft Home](docs/screenshots/home.png)
- **Studio:** `docs/screenshots/studio_generation.png`
  ![PromptCraft Generation Studio](docs/screenshots/studio_generation.png)
- **Comparison:** `docs/screenshots/comparison.png`
  ![PromptCraft Decoding Strategy Comparison](docs/screenshots/comparison.png)
- **Dashboard:** `docs/screenshots/dashboard.png`
  ![PromptCraft Evaluation Dashboard](docs/screenshots/dashboard.png)
- **History:** `docs/screenshots/history.png`
  ![PromptCraft Generation History](docs/screenshots/history.png)

---

## Author

- **Author:** J. Swaroop — B.Tech CSE, Lovely Professional University
- **Guide:** Dr. Mandeep Kaur
