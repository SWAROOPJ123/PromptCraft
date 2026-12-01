"""
Page: Generation Studio
-----------------------
Interactive single-strategy experimentation playground.
Allows adjusting strategy-specific hyperparameters, inspecting generated continuations,
reviewing repetition and perplexity metrics, and submitting human evaluations.
"""

import json
import random
import streamlit as st
import config
from core.model_loader import load_model
from core.decoding import DecodingConfig, generate_text
from core.metrics_repetition import compute_repetition_metrics
from core.metrics_perplexity import compute_conditional_perplexity
from core.storage import (
    save_generation,
    update_rating,
    update_hallucination_flag,
    get_generation_by_id
)
from ui.components import inject_custom_css, render_strategy_badge, get_strategy_color


def load_sample_prompts():
    """Loads sample prompts from data/sample_prompts.json."""
    if config.SAMPLE_PROMPTS_PATH.exists():
        with open(config.SAMPLE_PROMPTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def render_studio_page() -> None:
    """Renders the single-strategy generation studio."""
    inject_custom_css()

    st.title("🎨 Generation Studio")
    st.markdown("Experiment with individual decoding strategies and inspect token outputs in real time.")

    # Initialize session state keys
    if "studio_prompt" not in st.session_state:
        st.session_state["studio_prompt"] = "In the subterranean library beneath Neo-Tokyo, the last human archivist brushed dust off a paper codex while robotic sentries paced overhead."
    if "studio_result" not in st.session_state:
        st.session_state["studio_result"] = None
    if "studio_record_id" not in st.session_state:
        st.session_state["studio_record_id"] = None
    if "studio_seed" not in st.session_state:
        st.session_state["studio_seed"] = 42

    # Sample prompt loader expander
    samples = load_sample_prompts()
    if samples:
        with st.expander("📚 Load an Example Prompt from Preset Categories", expanded=False):
            categories = list({s["category"] for s in samples})
            cat_tabs = st.tabs(categories)
            for tab, cat in zip(cat_tabs, categories):
                with tab:
                    cat_samples = [s for s in samples if s["category"] == cat]
                    for s in cat_samples:
                        col_text, col_btn = st.columns([4, 1])
                        with col_text:
                            st.markdown(f"**{s['title']}**: *\"{s['prompt']}\"*")
                        with col_btn:
                            if st.button("Use Prompt", key=f"btn_{s['title']}"):
                                st.session_state["studio_prompt"] = s["prompt"]
                                st.rerun()

    # User Prompt Input
    prompt_input = st.text_area(
        "Conditioning Prompt",
        value=st.session_state["studio_prompt"],
        height=110,
        help="The prefix text provided to GPT-2 to continue."
    )
    st.session_state["studio_prompt"] = prompt_input

    # Generation Settings
    col_strat, col_tokens, col_rep_pen = st.columns([2, 1, 1])
    with col_strat:
        selected_strategy = st.selectbox(
            "Select Decoding Strategy",
            options=config.ALL_STRATEGIES,
            index=3,  # Default to Nucleus
            help="Choose the algorithm that selects the next token from GPT-2's output logits."
        )
    with col_tokens:
        max_new_tokens = st.slider(
            "Max New Tokens",
            min_value=config.MIN_NEW_TOKENS,
            max_value=config.MAX_NEW_TOKENS_CAP,
            value=config.DEFAULT_MAX_NEW_TOKENS,
            step=10,
            help="Maximum number of tokens to generate."
        )
    with col_rep_pen:
        repetition_penalty = st.slider(
            "Repetition Penalty",
            min_value=1.0,
            max_value=2.0,
            value=1.0,
            step=0.05,
            help="Discount logits of previously generated tokens (>1.0 reduces repetition)."
        )

    # Strategy-specific parameter controls (showing only relevant hyperparameters)
    with st.expander(f"⚙️ Hyperparameters for {selected_strategy}", expanded=True):
        num_beams = config.DEFAULTS["num_beams"]
        no_repeat_ngram_size = config.DEFAULTS["no_repeat_ngram_size"]
        top_k = config.DEFAULTS["top_k"]
        top_p = config.DEFAULTS["top_p"]
        temperature = config.DEFAULTS["temperature"]

        if selected_strategy == config.STRATEGY_GREEDY:
            st.info("Greedy search deterministically picks the highest probability token. No temperature or sampling controls apply.")

        elif selected_strategy == config.STRATEGY_BEAM:
            c1, c2 = st.columns(2)
            with c1:
                num_beams = st.slider(
                    "Beam Width (num_beams)",
                    min_value=config.DEFAULTS["min_beams"],
                    max_value=config.DEFAULTS["max_beams"],
                    value=config.DEFAULTS["num_beams"],
                    help="Number of parallel sequence paths maintained at each step."
                )
            with c2:
                no_repeat_ngram_size = st.slider(
                    "No-Repeat n-gram Size (0 = disabled)",
                    min_value=0,
                    max_value=5,
                    value=0,
                    help="Hard constraint setting probability to 0 for previously seen n-grams."
                )

        elif selected_strategy == config.STRATEGY_TOP_K:
            c1, c2, c3 = st.columns(3)
            with c1:
                top_k = st.slider(
                    "Top-k Candidates (k)",
                    min_value=config.DEFAULTS["min_top_k"],
                    max_value=config.DEFAULTS["max_top_k"],
                    value=config.DEFAULTS["top_k"],
                    help="Filters vocabulary to the top-k highest probability tokens."
                )
            with c2:
                temperature = st.slider(
                    "Temperature",
                    min_value=config.DEFAULTS["min_temperature"],
                    max_value=config.DEFAULTS["max_temperature"],
                    value=config.DEFAULTS["temperature"],
                    step=0.05,
                    help="Flattens (<1.0) or sharpens (>1.0) logit distributions before sampling."
                )
            with c3:
                seed_input = st.number_input("Random Seed", value=st.session_state["studio_seed"], step=1)
                st.session_state["studio_seed"] = int(seed_input)

        elif selected_strategy == config.STRATEGY_TOP_P:
            c1, c2, c3 = st.columns(3)
            with c1:
                top_p = st.slider(
                    "Cumulative Probability (p)",
                    min_value=config.DEFAULTS["min_top_p"],
                    max_value=config.DEFAULTS["max_top_p"],
                    value=config.DEFAULTS["top_p"],
                    step=0.05,
                    help="Accumulates tokens until cumulative probability mass reaches p. (top_k is set to 0 for pure top-p)."
                )
            with c2:
                temperature = st.slider(
                    "Temperature",
                    min_value=config.DEFAULTS["min_temperature"],
                    max_value=config.DEFAULTS["max_temperature"],
                    value=config.DEFAULTS["temperature"],
                    step=0.05,
                    help="Flattens (<1.0) or sharpens (>1.0) logit distributions before sampling."
                )
            with c3:
                seed_input = st.number_input("Random Seed", value=st.session_state["studio_seed"], step=1)
                st.session_state["studio_seed"] = int(seed_input)

    # Action Buttons: Generate & Regenerate
    btn_col1, btn_col2, btn_fill = st.columns([1.5, 1.5, 5])
    do_generate = btn_col1.button("🚀 Generate Continuation", type="primary", use_container_width=True)
    do_regenerate = btn_col2.button("🎲 Regenerate (New Seed)", use_container_width=True)

    if do_regenerate:
        st.session_state["studio_seed"] = random.randint(1, 999999)
        do_generate = True

    # Execution logic
    if do_generate:
        if not prompt_input.strip():
            st.error("Please enter a non-empty prompt to generate text.")
            return

        with st.spinner(f"Generating with {selected_strategy}..."):
            try:
                model, tokenizer, device = load_model()
            except Exception as e:
                st.error(f"Failed to load GPT-2 model: {e}")
                return

            gen_config = DecodingConfig(
                strategy=selected_strategy,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                num_beams=num_beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                random_seed=st.session_state["studio_seed"]
            )

            # Generate continuation
            res = generate_text(model, tokenizer, prompt_input, gen_config, device=device)

            # Calculate Repetition & Perplexity metrics
            rep_metrics = compute_repetition_metrics(res.continuation)
            ppl_res = compute_conditional_perplexity(model, tokenizer, prompt_input, res.continuation, device=device)

            # Persist to SQLite
            rec_id = save_generation(
                prompt=prompt_input,
                strategy=selected_strategy,
                continuation=res.continuation,
                tokens_generated=res.tokens_generated,
                generation_time_sec=res.generation_time_sec,
                params=gen_config.to_dict(),
                repetition_metrics=rep_metrics.to_dict(),
                perplexity_metrics=ppl_res.to_dict()
            )

            # Store in session state
            st.session_state["studio_result"] = {
                "res": res,
                "rep": rep_metrics,
                "ppl": ppl_res,
                "strategy": selected_strategy,
                "prompt": prompt_input
            }
            st.session_state["studio_record_id"] = rec_id

    # Display Results if available
    if st.session_state["studio_result"]:
        result_data = st.session_state["studio_result"]
        res = result_data["res"]
        rep = result_data["rep"]
        ppl = result_data["ppl"]
        record_id = st.session_state["studio_record_id"]

        st.markdown("---")
        st.markdown(f"### Output Continuation & Evaluation &nbsp; {render_strategy_badge(result_data['strategy'])}", unsafe_allow_html=True)

        # Output Box
        st.markdown(f"""
        <div style="background-color: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.1); border-left: 5px solid {get_strategy_color(result_data['strategy'])}; border-radius: 8px; padding: 18px; margin-top: 10px; margin-bottom: 20px; line-height: 1.7; font-size: 1.05rem;">
            <span style="color: #9CA3AF;">{result_data['prompt']}</span>
            <span style="color: #F3F4F6; font-weight: 500;">{res.continuation}</span>
        </div>
        """, unsafe_allow_html=True)

        # Metric Cards Row
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric(
                "Repetition Score",
                f"{rep.repetition_score_percent:.1f}%",
                help="100 * (1 - Distinct-3). Lower is more diverse, higher indicates repetitive looping."
            )
        with m2:
            st.metric(
                "Distinct-3",
                f"{rep.distinct_3:.3f}",
                help="Unique trigrams / total trigrams (1.0 = completely unique)."
            )
        with m3:
            ppl_val = f"{ppl.perplexity:.2f}" if ppl.is_valid else "N/A"
            st.metric(
                "Perplexity (PPL)",
                ppl_val,
                help="Conditional exp(mean NLL) under GPT-2. Note: Scorer is generator, so greedy/repetitive outputs score deceptively low."
            )
        with m4:
            st.metric(
                "Tokens Generated",
                f"{res.tokens_generated}",
                help="Total new BPE tokens produced by GPT-2."
            )
        with m5:
            tok_per_sec = res.tokens_generated / max(res.generation_time_sec, 0.001)
            st.metric(
                "Generation Time",
                f"{res.generation_time_sec:.2f}s",
                f"{tok_per_sec:.1f} tok/s"
            )

        # Human Evaluation & Quality Flags
        eval_col1, eval_col2 = st.columns([1, 1])
        with eval_col1:
            st.markdown("**⭐ Human Quality Rating (1 to 5 Stars):**")
            # Star feedback widget (Streamlit 1.32+ provides st.feedback)
            rating_choice = st.feedback("stars", key=f"star_studio_{record_id}")
            if rating_choice is not None:
                numeric_star = rating_choice + 1  # 0-indexed -> 1-5
                update_rating(record_id, numeric_star)
                st.toast(f"Saved rating: {numeric_star} Stars!", icon="⭐")

        with eval_col2:
            st.markdown("**🚩 Reliability & Hallucination Check:**")
            flagged = st.checkbox(
                "Flag as questionable or unsupported content",
                key=f"flag_studio_{record_id}",
                help="Manual user flag indicating factual distortion, hallucination, or logical breakdown. Not automated fact-checking."
            )
            if flagged:
                update_hallucination_flag(record_id, True)
                st.caption("⚠️ Flagged as questionable in database history.")
            else:
                update_hallucination_flag(record_id, False)

        # Detailed Repetition Inspection Expander
        with st.expander("🔍 Deep-Dive Repetition & n-gram Diagnostics", expanded=False):
            d_col1, d_col2 = st.columns(2)
            with d_col1:
                st.markdown(f"- **Distinct-1 (Words):** `{rep.distinct_1:.4f}`")
                st.markdown(f"- **Distinct-2 (Bigrams):** `{rep.distinct_2:.4f}`")
                st.markdown(f"- **Distinct-3 (Trigrams):** `{rep.distinct_3:.4f}`")
                st.markdown(f"- **Repeat Rate 2:** `{rep.repeat_rate_2:.4f}`")
                st.markdown(f"- **Repeat Rate 3:** `{rep.repeat_rate_3:.4f}`")
                st.markdown(f"- **Repeat Rate 4:** `{rep.repeat_rate_4:.4f}`")
            with d_col2:
                if rep.longest_repeated_phrase:
                    st.markdown(f"- **Longest Repeated Phrase:** *\"{rep.longest_repeated_phrase}\"* ({rep.longest_repeated_phrase_len} words)")
                else:
                    st.markdown("- **Longest Repeated Phrase:** None (no phrases repeated)")

                st.markdown("**Top Repeated Trigrams:**")
                if rep.top_repeated_ngrams:
                    for gram, count in rep.top_repeated_ngrams:
                        st.markdown(f"  - `\"{gram}\"` : **{count} times**")
                else:
                    st.markdown("  - *No trigrams repeated in this output.*")

        # Plain language strategy explanation card
        st.markdown(f"""
        <div style="background-color: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 6px; padding: 12px; margin-top: 15px; font-size: 0.9rem;">
            <b>About {result_data['strategy']}:</b> {config.STRATEGY_DESCRIPTIONS[result_data['strategy']]}
        </div>
        """, unsafe_allow_html=True)

