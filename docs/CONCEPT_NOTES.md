# PromptCraft – Core NLP Concepts & Technical Guide
### Course: CSE472 (Deep Learning for NLP)
**Project Title:** PromptCraft – Story/Content Generator with Decoding Strategy Comparison  
**Model Architecture:** Pretrained GPT-2 Base (124M Parameters, Decoder-Only Transformer)

---

## 📌 Top 12 Applied NLP Questions & Detailed Technical Answers

### Q1: "Why do we need decoding strategies if the language model already predicts the probability of the next word?"
**Model Answer:**
> "A language model does not output text directly; at each time step $t$, it maps context tokens to a logit vector $\mathbf{z}_t \in \mathbb{R}^{|V|}$, which softmax normalizes into a categorical probability distribution $P(w_t \mid w_{<t})$ over the vocabulary ($|V|=50,\\!257$).
>
> A **decoding strategy** is the decision algorithm that translates this continuous probability distribution into discrete natural language words over multiple time steps. How we search or sample this distribution fundamentally determines whether the generated text is repetitive, coherent, diverse, or nonsensical."

---

### Q2: "What is the fundamental difference between Search-based and Sampling-based decoding?"
**Model Answer:**
> "The fundamental division is **deterministic optimization vs. stochastic generation**:
> 1. **Search-based (Greedy, Beam Search):** Deterministic algorithms that attempt to find the sequence of tokens with the maximum joint likelihood:
>    $$\arg\max_{W} \sum_{t=1}^T \log P(w_t \mid w_{<t})$$
>    They are well-suited for closed-ended, objective tasks with a ground truth (e.g., machine translation, abstractive summarization).
> 2. **Sampling-based (Top-k, Nucleus/Top-p):** Stochastic algorithms that draw tokens according to their scaled probability distribution. They are essential for open-ended generation (e.g., storytelling, creative writing, dialogue), where high-probability tokens lead to dull, generic, or looping text."

---

### Q3: "What causes the 'repetition trap' in Greedy Search, and why doesn't Beam Search completely fix it?"
**Model Answer:**
> "Greedy search is myopic: it picks the single highest-probability token at each step ($w_t = \arg\max P(w_t \mid w_{<t})$). Once the model outputs a phrase that appeared previously in the context, self-attention strongly attends to that prior occurrence. This creates a positive feedback loop where the probabilities of repeating the same subsequent words increase exponentially, trapping the generator in a degenerate cycle (e.g., *'The cat sat on the mat. The cat sat on the mat...'*).
>
> **Beam Search** maintains the top $B$ paths, finding higher joint sequence likelihood, but in open-ended generation, high-probability sequences in natural language are frequently repetitive or overly generic clichés. Beam search often simply finds the most probable loop unless explicitly constrained by penalties or n-gram blocking (`no_repeat_ngram_size`)."

---

### Q4: "What is Nucleus (Top-p) Sampling, and why is setting `top_k=0` crucial in Hugging Face?"
**Model Answer:**
> "Proposed by Holtzman et al. (2019), Nucleus sampling dynamically determines the size of the candidate token pool at each step. It selects the smallest set of tokens $V^{(p)} \subset V$ whose cumulative probability reaches threshold $p$:
> $$\sum_{v \in V^{(p)}} P(v \mid w_{<t}) \ge p$$
> - When the model is confident (peaked distribution, low entropy), $V^{(p)}$ might contain only 1 or 2 tokens, behaving similarly to greedy search.
> - When the model is uncertain (flat distribution, high entropy), $V^{(p)}$ dynamically expands to dozens or hundreds of tokens, maintaining creativity.
>
> **The `top_k=0` Implementation Nuance:**
> In Hugging Face transformers, `model.generate()` defaults to `top_k=50`. If you only pass `top_p=0.9`, Hugging Face applies *both* top-k and top-p simultaneously (filtering to top-50, then top-p). In PromptCraft, `top_k=0` is explicitly set to disable top-k filtering, ensuring **pure Nucleus sampling** where the candidate set is governed strictly by probability mass $p$."

---

### Q5: "What is Temperature scaling, and why is it not applied to Greedy or Beam Search?"
**Model Answer:**
> "Temperature $T > 0$ divides the raw logits $z_i$ prior to the softmax function:
> $$P(w_i) = \frac{\exp(z_i / T)}{\sum_{j} \exp(z_j / T)}$$
> - When $T < 1.0$, differences between logits are amplified, sharpening the distribution (more conservative/deterministic).
> - When $T > 1.0$, differences between logits are compressed, flattening the distribution (more uniform/diverse/creative).
>
> **Why temperature does NOT affect Greedy Search:**
> Greedy search computes $\arg\max_i (z_i / T)$. Since dividing by a positive constant $T > 0$ is a strictly monotonic transformation, it preserves the exact ranking of logits:
> $$\arg\max_i (z_i / T) = \arg\max_i (z_i)$$
> The token with the highest logit remains the highest logit regardless of $T$. Therefore, temperature has zero mathematical effect on greedy decoding."

---

### Q6: "Explain your Repetition Score formula and why Distinct-3 was selected."
**Model Answer:**
> "Lexical diversity is evaluated using the Distinct-n metric (Li et al., 2016):
> $$\operatorname{Distinct-}n = \frac{|\operatorname{Unique}(N\text{-grams})|}{|N\text{-grams}|}$$
> Distinct-1 (unigrams) measures single-word vocabulary variety, but natural English legitimately repeats function words (*the, of, and*). Distinct-2 captures word pairs, but high-quality text regularly reuses common bigrams.
>
> Trigrams (Distinct-3) represent semantic phrase-level constructs. In natural, high-quality open-ended text, repeating the exact same 3-word sequence is rare. Our calibrated formula is:
> $$\text{Repetition Score (\%)} = 100 \times (1.0 - \operatorname{Distinct-}3)$$
> - A score of **0%** indicates zero 3-word repetitions (maximum phrase diversity).
> - A score of **>30%** indicates noticeable phrase repetition.
> - A score of **>70%** indicates a pathological repeating loop.
> Edge cases (empty strings or continuations shorter than 3 words) are handled gracefully by defaulting $\operatorname{Distinct-}3 = 1.0$, giving a repetition score of $0.0\%$."

---

### Q7: "How is conditional perplexity calculated, and why must prompt tokens be masked out?"
**Model Answer:**
> "Perplexity measures the model's uncertainty over the generated text. For continuation tokens $y = (y_1, \dots, y_N)$ conditioned on prompt $x = (x_1, \dots, x_M)$, the conditional negative log-likelihood (NLL) loss is:
> $$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^N \log P_\theta(y_i \mid x, y_{<i})$$
> $$\operatorname{PPL} = \exp(\mathcal{L})$$
>
> **Why prompt tokens must be masked:**
> If we passed the combined sequence $(x, y)$ to the loss function without masking, the loss would include the perplexity of the prompt $x$ itself. The prompt was written by a human or taken from a preset dataset; evaluating it would confound the benchmark.
> In `metrics_perplexity.py`, prompt token positions are set to target label `-100`, which PyTorch's `CrossEntropyLoss` ignores during backpropagation and loss reduction. Thus, the loss is computed **strictly and solely over the newly generated continuation tokens conditioned on the prompt context**."

---

### Q8: "What is the 'Perplexity Paradox' (or Self-Evaluation Bias) in LLM evaluation?"
**Model Answer:**
> "The Perplexity Paradox is one of the most critical conceptual insights in NLP evaluation:
> 1. **Model Confidence $\ne$ Human Quality:** Perplexity measures how well the generated text matches the probability distribution of GPT-2. It does not measure factual truth, logical reasoning, or narrative quality.
> 2. **Generator == Evaluator Bias:** Because the identical GPT-2 checkpoint generates the continuation and then computes its perplexity, search algorithms (Greedy and Beam) naturally achieve very low perplexity because they explicitly optimize for high-likelihood tokens under that exact model.
> 3. **The Repetition Degeneracy Loop Paradox:** When the model gets trapped in an absurd loop (e.g. *'the cat the cat the cat'*), the CrossEntropy loss drops close to zero, producing **near-zero perplexity** because the model becomes 99.9% confident in predicting the next repeating token.
>
> **Technical Conclusion:** You should never claim lower perplexity is automatically 'better' without checking the repetition score and human ratings."

---

### Q9: "Walk through the architectural details of GPT-2 (124M)."
**Model Answer:**
> "GPT-2 (Radford et al., 2019) is a causal, decoder-only Transformer:
> - **Parameters:** 124 million ($124,\\!439,\\!808$).
> - **Layers ($L$):** 12 Transformer blocks.
> - **Hidden Dimension ($d_{\text{model}}$):** 768.
> - **Attention Heads ($H$):** 12 heads ($d_k = 64$ per head).
> - **FFN Dimension:** $3072$ ($4 \times d_{\text{model}}$).
> - **Context Window:** 1024 tokens with learned absolute positional embeddings.
> - **Tokenizer:** Byte-Pair Encoding (BPE) with byte-level fallback, vocabulary size $|V| = 50,\\!257$.
> - **Norm Placement:** Pre-Layer Normalization (LayerNorm before self-attention and FFN sub-layers) for stable gradient flow.
> - **Pad Token Alignment:** GPT-2 has no native pad token; standard practice is to align `pad_token_id = eos_token_id`."

---

### Q10: "How did you ensure memory efficiency and avoid Out-of-Memory (OOM) on local Windows machines?"
**Model Answer:**
> "We implemented four strict software engineering guardrails:
> 1. **Singleton Cached Model Loader:** Used `@st.cache_resource` and an in-memory process dictionary in `core/model_loader.py` so the model and tokenizer are loaded exactly **once** into memory (~500MB RAM) and shared across all four decoding strategies.
> 2. **Deterministic Inference Mode:** All generation and perplexity passes run inside `torch.inference_mode()`, disabling autograd tape recording and cutting activation memory overhead by >60%.
> 3. **Context Window Safety Clamping:** GPT-2 cannot attend beyond 1024 tokens. If a user provides an oversized prompt, `_prepare_inputs` safely truncates the prompt from the left to leave room for `max_new_tokens`.
> 4. **Token Generation Cap:** We enforce a default cap of 80 tokens (maximum allowable slider: 200) to protect CPU and memory from infinite loops."

---

### Q11: "How do you distinguish human evaluation from automated hallucination detection?"
**Model Answer:**
> "Automated hallucination detection requires verified external knowledge graphs, search retrieval, or fine-tuned NLI/verifier models, which are outside the scope of an offline, zero-external-API 124M model.
>
> In PromptCraft, the 'Questionable / Unsupported Content' checkbox is **strictly a manual human flag** recorded alongside a 1–5 star rating in SQLite. It allows human evaluators to mark outputs where GPT-2 fabricated false claims or broke narrative coherence, enabling comparative analysis of which decoding strategies produce the highest proportion of human-flagged issues."

---

### Q12: "What are the primary failure modes of GPT-2?"
**Model Answer:**
> "The primary limitations of pretrained GPT-2 (124M) are:
> 1. **Repetitive Degeneration:** Especially prevalent with Greedy search and low temperatures.
> 2. **Factual Hallucinations:** As an unaligned 2019 base model without RLHF (Reinforcement Learning from Human Feedback) or retrieval grounding, it completes text probabilistically rather than factually.
> 3. **Context Drift:** Over longer generations ($>100$ tokens), it tends to drift away from the original prompt's premise.
> 4. **BPE Boundary Glitches:** Subword tokenization can occasionally produce unusual whitespace or punctuation groupings."

---

## 📋 Technical Implementation Checklist for CSE472
- [x] Pretrained GPT-2 (124M) loaded once and reused across all strategies.
- [x] Four decoding strategies implemented with explicit arguments (`do_sample`, `num_beams`, `top_k`, `top_p`, `temperature`).
- [x] Pure top-p enforced by explicitly disabling default `top_k` (`top_k=0`).
- [x] Distinct-1, Distinct-2, Distinct-3, repeat rates, and Repetition Score % mathematically verified.
- [x] Conditional autoregressive perplexity computed with prompt tokens masked (`-100`).
- [x] Perplexity Paradox clearly documented and visually demonstrated.
- [x] Persistent SQLite database for generations, ratings (1–5 stars), and hallucination flags.
- [x] 30/30 unit tests passing with pytest.
- [x] Empirical CPU benchmark generation speeds measured and reported.

