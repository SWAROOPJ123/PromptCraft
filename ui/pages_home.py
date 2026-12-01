"""
Page: Home & Overview
---------------------
Presents the university project context, academic purpose, architectural overview,
and core viva defense talking points for CSE472 (Deep Learning for NLP).
"""

import streamlit as st
import config
from ui.components import inject_custom_css


def render_home_page() -> None:
    """Renders the comprehensive home and overview page."""
    inject_custom_css()

    st.title("✨ PromptCraft")
    st.subheader("Story & Content Generator with Decoding Strategy Comparison")
    st.caption(f"Academic Project for **{config.COURSE_TITLE}** | Individual Build")

    # High-level summary banner
    st.markdown("""
    > **Project Objective:** Provide an interactive, empirically verified research platform that uses 
    > the pretrained **GPT-2 (124M parameters)** model to generate natural language text across four 
    > foundational decoding strategies—**Greedy, Beam Search, Top-k, and Nucleus (Top-p)**—and 
    > rigorously benchmarks them on lexical repetition, conditional perplexity, human feedback, 
    > and computational latency.
    """)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### 🎯 Core Capabilities")
        st.markdown("""
        - **Four Decoding Strategies in Parallel:** Compare deterministic algorithms (Greedy, Beam Search) against stochastic sampling (Top-k, Nucleus/Top-p) under identical prompt conditioning.
        - **Precise Repetition Analysis:** Tokenizes text to evaluate Distinct-1, Distinct-2, and Distinct-3 diversity, repeat n-gram rates ($n=2,3,4$), and calculates a calibrated **Repetition Score (%)**.
        - **Conditional Perplexity ($PPL$):** Evaluates the autoregressive negative log-likelihood of the continuation conditioned on the prompt, strictly masking prompt tokens from loss calculation.
        - **Human Quality Feedback:** Integrated 1–5 star rating system and manual hallucination / questionable content flags persisted in SQLite.
        - **Empirical Trade-off Analysis:** Automatically generates non-fabricated comparative trade-off reports derived strictly from live run measurements.
        """)

        st.markdown("### 🎓 Architecture & Tech Stack")
        st.markdown("""
        | Component | Specification |
        | :--- | :--- |
        | **Language Model** | Hugging Face `gpt2` (124M parameters, 12 layers, 12 heads, 768 $d_{\\text{model}}$) |
        | **Tokenizer** | Byte-Pair Encoding (BPE), vocabulary size = 50,257 |
        | **Execution Device** | Automatic device detection (CUDA GPU if available, optimized CPU fallback) |
        | **Frontend UI** | Streamlit (wide layout, responsive multi-column comparison) |
        | **Visualization** | Interactive Plotly charts (repetition vs. perplexity, n-gram breakdowns) |
        | **Persistence** | SQLite3 (`data/promptcraft.db`) via standard library |
        | **Safety Guardrails** | Max token limits ($200$), context window bounds ($1024$), deterministic random seeds |
        """)

    with col2:
        st.markdown("### 💡 Key NLP Concepts Demonstrated")
        st.markdown("""
        This project illustrates four foundational natural language processing concepts:

        1. **Decoding Strategy Trade-Offs:**
           - *Greedy & Beam Search* optimize sequence likelihood, but often suffer from **generic phrases** and **degenerate repetition loops** because high-probability words repeat.
           - *Top-k & Nucleus Sampling* introduce stochasticity, producing human-like diversity and creativity, but risk occasional incoherence if temperature is too high.
        
        2. **The "Pure Top-p" Nuance:**
           - In Hugging Face transformers, the default `top_k` is 50. In PromptCraft, `top_k=0` is explicitly set during Nucleus sampling so that the candidate pool dynamically expands and contracts purely based on cumulative probability $p$.

        3. **The Perplexity Paradox (Self-Evaluation Bias):**
           - Because GPT-2 is both the generator and the perplexity evaluator, deterministic strategies (Greedy/Beam) naturally score lower perplexity.
           - Furthermore, **degenerate repeating text has near-zero perplexity** because the model becomes overconfident in repeating tokens. Lower perplexity is *not* simply "better".

        4. **Prompt Masking in Perplexity:**
           - In `metrics_perplexity.py`, prompt tokens are masked with label `-100` so that CrossEntropy loss is computed *only* over newly generated continuation tokens.
        """)

    st.markdown("---")
    st.markdown("### 🚀 Application Sitemap")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**🎨 [Generation Studio]**")
        st.caption("Experiment with individual decoding strategies, adjust hyperparameters, and inspect output tokens.")
    with c2:
        st.markdown("**⚖️ [Decoding Comparison]**")
        st.caption("Run multiple strategies side-by-side on the same prompt with synchronized live metric cards.")
    with c3:
        st.markdown("**📊 [Evaluation Dashboard]**")
        st.caption("Aggregated statistical trends, repetition vs. perplexity scatter plots, and human ratings.")
    with c4:
        st.markdown("**🔬 [Methodology & Guide]**")
        st.caption("Full mathematical formulations, pseudo-code, equations, and known GPT-2 limitations.")

