# PromptCraft – Architectural & System Flow Diagrams

This document contains official Mermaid diagrams illustrating PromptCraft's system architecture, end-to-end data flow, generation execution sequence, and SQLite database schema. These diagrams are designed for direct inclusion in the formal CSE472 university project report.

---

## 1. High-Level System Architecture (Layered Decomposition)

```mermaid
flowchart TD
    subgraph UI_Layer ["Presentation Layer (Streamlit Frontend)"]
        APP["app.py (Navigation & Router)"]
        P1["pages_home.py (Overview & Key Concepts)"]
        P2["pages_studio.py (Interactive Studio)"]
        P3["pages_comparison.py (Side-by-Side Benchmark)"]
        P4["pages_dashboard.py (Historical Analytics)"]
        P5["pages_history.py (Record Explorer & Rater)"]
        P6["pages_methodology.py (Theory & Math)"]
        COMP["components.py (Cards, CSS, Plotly Charts)"]
    end

    subgraph Core_Layer ["Core Processing & Business Logic"]
        ML["model_loader.py (Singleton Loader & Device Selector)"]
        DEC["decoding.py (Dispatcher & 4 Decoding Strategies)"]
        REP["metrics_repetition.py (Distinct-n & Repeat Rates)"]
        PPL["metrics_perplexity.py (Conditional Masked PPL)"]
        STOR["storage.py (SQLite CRUD & Aggregations)"]
    end

    subgraph Data_Layer ["Data & Model Storage"]
        CFG["config.py (Constants, Defaults, Bounds)"]
        DB[("promptcraft.db (SQLite Database)")]
        PROMPTS["sample_prompts.json (Preset Benchmarks)"]
        HF_CACHE[("Hugging Face Cache (~/.cache/huggingface/hub)")]
    end

    APP --> P1 & P2 & P3 & P4 & P5 & P6
    P2 & P3 --> COMP
    P4 & P5 --> COMP
    
    P2 & P3 --> ML
    P2 & P3 --> DEC
    P2 & P3 --> REP
    P2 & P3 --> PPL
    P2 & P3 & P4 & P5 --> STOR

    DEC --> ML
    PPL --> ML
    DEC --> CFG
    STOR --> DB
    P2 & P3 --> PROMPTS
    ML --> HF_CACHE
```

---

## 2. End-to-End Data Flow Diagram

```mermaid
flowchart LR
    subgraph User_Action ["User Interaction"]
        A["User Input / Preset Selection"] --> B["Hyperparameter Configuration"]
        B --> C["Click Generate / Compare"]
    end

    subgraph Core_Pipeline ["NLP Processing Pipeline"]
        C --> D["Tokenize Prompt with BPE"]
        D --> E["Autoregressive Generation (GPT-2)"]
        E --> F["Decode Output Tokens (Continuation Only)"]
        F --> G["Lexical Diversity Analysis (Distinct-1/2/3)"]
        F --> H["Conditional Perplexity (Prompt Masked -100)"]
    end

    subgraph Storage_Presentation ["Persistence & Visualization"]
        G & H --> I["Persist Run Record to SQLite"]
        I --> J["Render Side-by-Side Cards"]
        I --> K["Render Plotly Bar & Diversity Charts"]
        I --> L["Synthesize Data-Driven Trade-Offs"]
        J --> M["User Human Rating (1-5 Stars)"]
        J --> N["Flag Questionable / Hallucination"]
        M & N --> I
    end
```

---

## 3. Text Generation & Evaluation Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as Student / Evaluator
    participant UI as Streamlit Page (pages_comparison.py)
    participant Loader as model_loader.py
    participant Dec as decoding.py
    participant Model as Hugging Face GPT-2 (124M)
    participant Rep as metrics_repetition.py
    participant PPL as metrics_perplexity.py
    participant DB as storage.py (SQLite)

    User->>UI: Select strategies and click "Run Comparative Benchmark"
    UI->>Loader: load_model("gpt2")
    Loader-->>UI: Return cached (model, tokenizer, device)

    loop For each selected strategy (Greedy, Beam, Top-k, Nucleus)
        UI->>Dec: generate_text(model, tokenizer, prompt, cfg, device)
        Dec->>Dec: _prepare_inputs (validate & left-truncate if > 1024)
        Dec->>Model: model.generate(input_ids, attention_mask, **strategy_args)
        Model-->>Dec: Output token IDs
        Dec->>Dec: Slice continuation tokens [0, prompt_len:]
        Dec-->>UI: Return GenerationResult (continuation, time, token_count)
        
        UI->>Rep: compute_repetition_metrics(continuation)
        Rep-->>UI: Return RepetitionMetrics (Distinct-n, Repetition Score %)
        
        UI->>PPL: compute_conditional_perplexity(model, tokenizer, prompt, continuation)
        PPL->>Model: Forward pass with labels (prompt masked with -100)
        Model-->>PPL: CrossEntropy Loss
        PPL-->>UI: Return PerplexityResult (ppl = exp(loss))

        UI->>DB: save_generation(prompt, strategy, metrics, batch_id)
        DB-->>UI: Return generation_id
    end

    UI->>UI: Render Side-by-Side Metric Cards & Plotly Charts
    UI->>UI: generate_tradeoff_summary(results)
    UI-->>User: Display outputs, trade-off analysis, and star rating widgets
```

---

## 4. SQLite Database Schema (Entity-Relationship Diagram)

```mermaid
erDiagram
    GENERATIONS {
        INTEGER id PK "Auto-incrementing Primary Key"
        TEXT timestamp "ISO-8601 UTC Datetime"
        TEXT batch_id "Batch identifier for multi-strategy comparisons"
        TEXT prompt "Conditioning prompt text"
        TEXT strategy "Decoding strategy name"
        TEXT continuation "Synthesized continuation text"
        INTEGER tokens_generated "Number of tokens produced"
        REAL generation_time_sec "Inference latency in seconds"
        TEXT params_json "Serialized JSON of hyperparameters"
        REAL repetition_score "100 * (1 - Distinct-3)"
        REAL distinct_1 "Unigram lexical diversity ratio"
        REAL distinct_2 "Bigram lexical diversity ratio"
        REAL distinct_3 "Trigram lexical diversity ratio"
        REAL repeat_rate_2 "Fraction of repeated bigrams"
        REAL repeat_rate_3 "Fraction of repeated trigrams"
        REAL repeat_rate_4 "Fraction of repeated 4-grams"
        TEXT longest_phrase "Longest repeated n-gram sequence"
        INTEGER longest_phrase_len "Word count of longest repeated phrase"
        REAL perplexity "Conditional exponentiated cross-entropy"
        REAL loss "Mean negative log-likelihood"
        INTEGER user_rating "Human feedback (1-5 stars, nullable)"
        INTEGER hallucination_flag "Manual user flag (0=normal, 1=questionable)"
    }
```

---

## 5. Parameter Visibility State Diagram Across Strategies

```mermaid
stateDiagram-v2
    [*] --> StrategySelection

    state StrategySelection {
        Greedy --> GreedyParams: do_sample=False, num_beams=1
        BeamSearch --> BeamParams: do_sample=False, num_beams=N
        TopK --> TopKParams: do_sample=True, top_k=K, top_p=1.0
        Nucleus --> NucleusParams: do_sample=True, top_p=P, top_k=0
    }

    state GreedyParams {
        max_new_tokens
        repetition_penalty
    }

    state BeamParams {
        num_beams_slider
        no_repeat_ngram_size
        max_new_tokens_beam
        repetition_penalty_beam
    }

    state TopKParams {
        top_k_slider
        temperature_top_k
        random_seed_top_k
        max_new_tokens_top_k
        repetition_penalty_top_k
    }

    state NucleusParams {
        top_p_slider
        temperature_top_p
        random_seed_top_p
        max_new_tokens_top_p
        repetition_penalty_top_p
    }
```
