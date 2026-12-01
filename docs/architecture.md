# PromptCraft – System Architecture & Module Design

## 1. Project Overview & Objectives
**PromptCraft** is an educational NLP benchmarking and creative generation workbench built for **CSE472 (Deep Learning for NLP)**. The platform enables rigorous empirical comparison of four fundamental autoregressive decoding algorithms using the standard pretrained **GPT-2 (124M)** causal language model from Hugging Face:

1. **Greedy Search** ($P = 1$ argmax token selection)
2. **Beam Search** (Breadth-first hypothesis tracking with configurable beam width)
3. **Top-k Sampling** (Truncated distribution sampling with temperature scaling)
4. **Nucleus / Top-p Sampling** (Cumulative mass dynamic sampling with temperature scaling)

---

## 2. Architectural Principles & Viva Justifications
To prepare for individual viva defense:
- **Zero Hallucinated Metrics**: All quantitative statistics (distinct-$n$ diversity, repetition score %, perplexity conditioned on prompt tokens, wall-clock generation latency) are directly computed mathematically from the actual model outputs and loss tensors.
- **Single Resource Allocation**: Pretrained GPT-2 weights (~500MB) and its Byte-Pair Encoding (BPE) tokenizer are loaded once into memory via `st.cache_resource` and shared without mutation across all decoding routines.
- **Hardware Agnostic**: Automatic device selection (CUDA GPU if available, falling back seamlessly to CPU).
- **Separation of Concerns**: UI rendering is decoupled from core NLP generation and statistical calculation modules.

---

## 3. Directory & Module Responsibilities

```
promptcraft/
├── app.py                      # Application entry point; handles routing and navigation state
├── config.py                   # Central constants, defaults, color palettes, and relative paths
├── requirements.txt            # Pinned, mutually compatible package dependencies
├── README.md                   # Complete documentation, setup instructions, and theory
├── .gitignore                  # Exclusion rules for virtual envs, SQLite DBs, caches
│
├── core/                       # Core NLP, generation, and data persistence logic
│   ├── model_loader.py         # Singleton cached loader for GPT-2 with device fallback
│   ├── decoding.py             # DecodingConfig dataclass and generator functions (Greedy, Beam, Top-k, Top-p)
│   ├── metrics_repetition.py   # Distinct-n, repeated n-gram rate, longest repeat, repetition score %
│   ├── metrics_perplexity.py   # Conditioning masked CrossEntropy / Perplexity calculation
│   └── storage.py              # SQLite persistence for generations, human ratings, and hallucination flags
│
├── ui/                         # Streamlit presentation and visualization layer
│   ├── components.py           # Reusable metric cards, Plotly charts, custom CSS styling
│   ├── pages_home.py           # Introduction, project objectives, and concepts roadmap
│   ├── pages_studio.py         # Interactive prompt playground and generation runner
│   ├── pages_comparison.py     # Side-by-side strategy comparison cards and trade-off insights
│   ├── pages_dashboard.py      # Aggregated historical analytics, distributions, and scatter plots
│   ├── pages_history.py        # Log table of past runs, rating editor, and export tools
│   └── pages_methodology.py    # Theoretical deep-dive, formulas, pseudocode, and model limitations
│
├── data/
│   ├── sample_prompts.json     # Curated prompts (stories, products, articles, repetition tests)
│   └── promptcraft.db          # Auto-created SQLite relational database
│
├── tests/                      # Automated pytest test suite
│   ├── test_decoding.py        # Determinism, beam width effects, sampling seeds
│   ├── test_repetition.py      # Distinct-n and repetition formulas on known ground-truth strings
│   ├── test_perplexity.py      # Masked perplexity correctness, edge cases, shuffle tests
│   ├── test_storage.py         # Database CRUD, rating updates, flag persistence
│   └── test_inputs.py          # Input validation, context window boundaries, out-of-range params
│
└── docs/                       # Architecture diagrams and technical concept notes
    ├── architecture.md         # This document
    └── CONCEPT_NOTES.md        # Conceptual reference and Q&A guide
```

---

## 4. Decoding Mathematical Formulation

### 4.1 Greedy Search
At each step $t$, chooses the token with the highest conditional probability:
$$y_t = \arg\max_{w \in \mathcal{V}} P(w \mid y_{<t}, x)$$

### 4.2 Beam Search
Maintains the top-$B$ partial sequences (beams) with the highest cumulative log-probabilities:
$$\mathcal{B}_t = \text{Top-}B \left( \sum_{\tau=1}^t \log P(y_\tau \mid y_{<\tau}, x) \right)$$

### 4.3 Top-$k$ Sampling
Restricts sampling to the subset $V^{(k)} \subset \mathcal{V}$ containing the $k$ most probable tokens:
$$P'(w \mid y_{<t}, x) = \frac{\exp(z_w / T)}{\sum_{w' \in V^{(k)}} \exp(z_{w'} / T)}$$

### 4.4 Nucleus (Top-$p$) Sampling
Restricts sampling to the smallest subset $V^{(p)} \subset \mathcal{V}$ such that:
$$\sum_{w \in V^{(p)}} P(w \mid y_{<t}, x) \ge p$$
Tokens outside $V^{(p)}$ have their logits masked to $-\infty$.
