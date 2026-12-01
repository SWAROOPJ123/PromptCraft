"""
Page: Methodology & NLP Theory Guide
------------------------------------
Comprehensive mathematical and algorithmic reference for NLP decoding and evaluation.
Explains the GPT-2 architecture, all four decoding strategies (with pseudocode/formulas),
repetition metrics, masked conditional perplexity, and known limitations.
"""

import streamlit as st
import config
from ui.components import inject_custom_css


def render_methodology_page() -> None:
    """Renders the comprehensive theoretical and architectural methodology."""
    inject_custom_css()

    st.title("🔬 Methodology & Technical Reference")
    st.markdown("Mathematical formulations, algorithmic pseudocode, and theoretical nuances for CSE472.")

    tab_arch, tab_decoding, tab_metrics, tab_limits = st.tabs([
        "🧠 GPT-2 Architecture",
        "⚙️ Decoding Strategies",
        "📐 Metrics Formulation",
        "⚠️ Limitations & Critical Analysis"
    ])

    # TAB 1: GPT-2 Architecture
    with tab_arch:
        st.markdown("### Pretrained GPT-2 (124M Checkpoint)")
        st.markdown(r"""
        GPT-2 (Generative Pretrained Transformer 2, Radford et al., 2019) is an **autoregressive, decoder-only Transformer** 
        trained on the WebText corpus (~40GB of outbound Reddit links with $\ge 3$ karma).

        #### Architectural Specifications:
        - **Model Parameters:** 124,439,808 (~124M)
        - **Transformer Layers ($L$):** 12 blocks
        - **Hidden Dimension ($d_{\text{model}}$):** 768
        - **Attention Heads ($H$):** 12 heads (head dimension $d_k = 768 / 12 = 64$)
        - **Feed-Forward Inner Dimension ($d_{\text{ff}}$):** 3072 ($4 \times d_{\text{model}}$)
        - **Context Window:** 1024 tokens with learned absolute positional embeddings
        - **Tokenizer:** Byte-Pair Encoding (BPE) with a vocabulary size of $|V| = 50,257$
        - **Activation Function:** GeLU (Gaussian Error Linear Unit)
        - **Layer Normalization:** Pre-LayerNorm placement (applied to input of sub-layers rather than output)
        """)

        st.markdown("""
        #### Autoregressive Factorization
        For a token sequence $W = (w_1, w_2, \\dots, w_T)$, the joint probability is factorized autoregressively:
        $$P(W) = \\prod_{t=1}^T P(w_t \\mid w_1, \\dots, w_{t-1})$$
        Masked multi-head self-attention prevents positions from attending to future tokens, preserving the causality property.
        """)

    # TAB 2: Decoding Strategies
    with tab_decoding:
        st.markdown("### Mathematical Formulations of Decoding Strategies")

        st.markdown("#### 1. Greedy Search")
        st.markdown("""
        At each generation step $t$, Greedy decoding deterministically selects the single token with the maximum conditional probability:
        $$w_t = \\arg\\max_{w \\in V} P(w \\mid x, w_{<t})$$
        - **Complexity:** $O(T \\cdot |V|)$ operations.
        - **Strengths:** Maximum speed, zero random variance.
        - **Failure Mode:** Pathological repetition loops and "myopic" local optimum trapping.
        """)

        st.markdown("#### 2. Beam Search")
        st.markdown("""
        Maintains the top $B$ most probable candidate partial hypotheses at each time step:
        $$\\mathcal{H}_t = \\operatorname{argTop-B}_{\\{y \\in \\mathcal{H}_{t-1} \\times V\\}} \\sum_{i=1}^t \\log P(y_i \\mid x, y_{<i})$$
        - **Hypothesis Pruning:** At step $t$, $B \\times |V|$ candidate extensions are evaluated, and only the top $B$ paths are retained.
        - **No-Repeat n-gram Constraint:** If enabled, sets the probability $P(w \\mid \\dots) = 0$ for any token that would form an n-gram identical to an earlier one.
        - **Failure Mode:** Often generates bland, generic, repetitive phrases because high-probability tokens dominate open-ended generation.
        """)

        st.markdown("#### 3. Top-k Sampling (Fan et al., 2018)")
        st.markdown("""
        Filters the full vocabulary down to the $k$ most probable tokens $V^{(k)} \\subset V$, renormalizes the probability mass, and samples:
        $$P'(w) = \\begin{cases} \\frac{P(w)}{\\sum_{v \\in V^{(k)}} P(v)} & \\text{if } w \\in V^{(k)} \\\\ 0 & \\text{otherwise} \\end{cases}$$
        - **Temperature Scaling ($T$):** Applied to raw logits $z_i$ prior to softmax:
        $$P(w_i) = \\frac{\\exp(z_i / T)}{\\sum_{j} \\exp(z_j / T)}$$
        - Lower $T < 1.0$: Sharpens distribution (more peaked, conservative).
        - Higher $T > 1.0$: Flattens distribution (more uniform, creative/risky).
        """)

        st.markdown("#### 4. Nucleus / Top-p Sampling (Holtzman et al., 2019)")
        st.markdown("""
        Dynamically adapts the candidate pool based on the entropy of the current prediction. Selects the smallest set of tokens $V^{(p)} \\subset V$ whose cumulative probability exceeds threshold $p$:
        $$\\sum_{v \\in V^{(p)}} P(v \\mid x, w_{<t}) \\ge p$$
        - When the model is confident (peaked distribution), $V^{(p)}$ contains very few tokens (often 1 or 2).
        - When the model is uncertain (flat distribution), $V^{(p)}$ expands to dozens of plausible tokens.
        - **Pure Top-p in PromptCraft:** In Hugging Face transformers, the default `top_k` is 50. PromptCraft explicitly passes `top_k=0` to ensure strictly unconstrained Nucleus sampling.
        """)

    # TAB 3: Metrics Formulation
    with tab_metrics:
        st.markdown("### Quantitative Metrics Formulation")

        st.markdown("#### Lexical Diversity & Distinct-n")
        st.markdown("""
        Text is tokenized into lowercase alphanumeric words. For an n-gram order $n \\in \\{1, 2, 3\\}$:
        $$\\operatorname{Distinct-}n = \\frac{|\\operatorname{Unique}(N\\text{-grams})|}{|N\\text{-grams}|}$$
        - $\\operatorname{Distinct-}1$: Vocabulary diversity (fraction of unique individual words).
        - $\\operatorname{Distinct-}2$: Bigram diversity (transitions between pairs of words).
        - $\\operatorname{Distinct-}3$: Trigram diversity (unique 3-word sequence richness).
        """)

        st.markdown("#### Repetition Rate & Calibrated Repetition Score (%)")
        st.markdown("""
        The share of n-gram occurrences that repeat an earlier instance in the continuation:
        $$\\text{Repeat Rate}_n = \\frac{|N\\text{-grams}| - |\\operatorname{Unique}(N\\text{-grams})|}{|N\\text{-grams}|} = 1.0 - \\operatorname{Distinct-}n$$
        **Calibrated Repetition Score:**
        $$\\text{Repetition Score (\\%)} = 100 \\times (1.0 - \\operatorname{Distinct-}3)$$
        - **0% Score:** Every single trigram in the continuation is unique (ideal open-ended diversity).
        - **>30% Score:** Noticeable phrase looping and repetitive structures.
        - **>70% Score:** Degenerate pathological loop (e.g., repeating the same sentence indefinitely).
        """)

        st.markdown("#### Conditional Masked Perplexity ($PPL$)")
        st.markdown("""
        Perplexity measures the exponential of the average cross-entropy loss over newly generated tokens $y = (y_1, \\dots, y_N)$ conditioned on prompt $x = (x_1, \\dots, x_M)$:
        $$\\mathcal{L}(y \\mid x) = -\\frac{1}{N} \\sum_{i=1}^N \\log P_\\theta(y_i \\mid x, y_{<i})$$
        $$\\operatorname{PPL}(y \\mid x) = \\exp\\big(\\mathcal{L}(y \\mid x)\\big)$$
        **Crucial Masking Step:** In `core/metrics_perplexity.py`, the conditioning prompt positions $1 \\dots M$ are assigned target label `-100`, which PyTorch's `CrossEntropyLoss` ignores. Only continuation tokens contribute to the loss.
        """)

    # TAB 4: Limitations & Critical Analysis
    with tab_limits:
        st.markdown("### Critical Analysis: The Perplexity Paradox & Limitations")

        st.warning("""
        **The Perplexity Paradox (Self-Evaluation Bias):**
        1. **Model Confidence $\\ne$ Output Quality:** Perplexity solely quantifies how surprised GPT-2 is by the text. A low perplexity means the model assigned high likelihood to those tokens, not that the passage is engaging, coherent, or factually correct.
        2. **Generator == Evaluator Bias:** Because the identical GPT-2 model generates and scores the text, deterministic greedy decoding naturally yields very low perplexity because it explicitly greedily climbs the model's likelihood surface.
        3. **Degenerate Loop Phenomenon:** Pathological text loops (e.g. *"the cat the cat the cat"*) achieve near-zero CrossEntropy loss (and very low PPL) because GPT-2 rapidly assigns probability $\\approx 1.0$ to repeating the identical preceding tokens.
        """)

        st.markdown("""
        #### Practical Limitations of GPT-2 (124M)
        - **Context Window:** Capped at 1024 tokens. Long prompts must be safely truncated.
        - **Factual Hallucinations:** GPT-2 does not possess an external knowledge base or grounding mechanism; assertions are probabilistic text continuations rather than verified facts.
        - **Compute Efficiency:** Greedy search is fast ($O(1)$ branches); Beam search with $B=5$ requires 5 parallel path calculations at each step, significantly increasing CPU latency.
        """)

