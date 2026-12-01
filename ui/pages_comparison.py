"""
Page: Decoding Comparison
-------------------------
Runs multiple decoding strategies sequentially on an identical conditioning prompt,
presents them in side-by-side comparative columns, visualizes metrics via Plotly charts,
and synthesizes empirical trade-offs directly from measured data.
"""

import json
import time
import random
import streamlit as st
import pandas as pd
import config
from core.model_loader import load_model
from core.decoding import DecodingConfig, generate_text
from core.metrics_repetition import compute_repetition_metrics
from core.metrics_perplexity import compute_conditional_perplexity
from core.storage import (
    save_generation,
    update_rating,
    update_hallucination_flag
)
from ui.components import (
    inject_custom_css,
    render_strategy_badge,
    get_strategy_color,
    create_grouped_metrics_bar_chart,
    create_ngram_diversity_chart,
    generate_tradeoff_summary
)


def load_sample_prompts():
    """Loads sample prompts from data/sample_prompts.json."""
    if config.SAMPLE_PROMPTS_PATH.exists():
        with open(config.SAMPLE_PROMPTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def render_comparison_page() -> None:
    """Renders the side-by-side strategy comparison dashboard."""
    inject_custom_css()

    st.title("⚖️ Decoding Strategy Comparison")
    st.markdown("Benchmark all four decoding algorithms side-by-side on an identical prompt.")

    # Initialize session state
    if "compare_prompt" not in st.session_state:
        st.session_state["compare_prompt"] = "Deep in the misty mountains of Eldoria, an ancient observatory slowly rotated its brass telescope toward an uncharted constellation that had appeared overnight."
    if "compare_results" not in st.session_state:
        st.session_state["compare_results"] = None
    if "compare_batch_id" not in st.session_state:
        st.session_state["compare_batch_id"] = None
    if "compare_seed" not in st.session_state:
        st.session_state["compare_seed"] = 42

    # Sample prompt loader
    samples = load_sample_prompts()
    if samples:
        with st.expander("📚 Load a Preset Benchmark Prompt", expanded=False):
            categories = list({s["category"] for s in samples})
            cat_tabs = st.tabs(categories)
            for tab, cat in zip(cat_tabs, categories):
                with tab:
                    cat_samples = [s for s in samples if s["category"] == cat]
                    for s in cat_samples:
                        c_text, c_btn = st.columns([4, 1])
                        with c_text:
                            st.markdown(f"**{s['title']}**: *\"{s['prompt']}\"*")
                        with c_btn:
                            if st.button("Use", key=f"btn_comp_{s['title']}"):
                                st.session_state["compare_prompt"] = s["prompt"]
                                st.rerun()

    # Conditioning Prompt
    prompt_input = st.text_area(
        "Conditioning Prompt",
        value=st.session_state["compare_prompt"],
        height=100,
        help="The identical prompt fed to each selected decoding strategy."
    )
    st.session_state["compare_prompt"] = prompt_input

    # Strategy Selection & Common Controls
    sel_col1, sel_col2, sel_col3 = st.columns([2.5, 1, 1])
    with sel_col1:
        selected_strategies = st.multiselect(
            "Strategies to Compare",
            options=config.ALL_STRATEGIES,
            default=config.ALL_STRATEGIES,
            help="Select two or more strategies to benchmark side-by-side."
        )
    with sel_col2:
        max_new_tokens = st.slider(
            "Max New Tokens",
            min_value=config.MIN_NEW_TOKENS,
            max_value=config.MAX_NEW_TOKENS_CAP,
            value=config.DEFAULT_MAX_NEW_TOKENS,
            step=10,
            help="Cap on output length per strategy."
        )
    with sel_col3:
        repetition_penalty = st.slider(
            "Repetition Penalty",
            min_value=1.0,
            max_value=2.0,
            value=1.0,
            step=0.05,
            help="Penalty applied to already generated tokens."
        )

    # Strategy Fine-Tuning Expander
    with st.expander("⚙️ Advanced Strategy Parameters & Sampling Seed", expanded=False):
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        with p_col1:
            st.markdown("**Beam Search**")
            num_beams = st.slider("num_beams", 2, 8, config.DEFAULTS["num_beams"], key="comp_num_beams")
            no_repeat_ngram_size = st.slider("no_repeat_ngram_size", 0, 5, 0, key="comp_no_repeat")
        with p_col2:
            st.markdown("**Top-k Sampling**")
            top_k = st.slider("top_k", 1, 100, config.DEFAULTS["top_k"], key="comp_top_k")
            temp_top_k = st.slider("temp (top-k)", 0.1, 2.0, config.DEFAULTS["temperature"], 0.05, key="comp_temp_k")
        with p_col3:
            st.markdown("**Nucleus (Top-p)**")
            top_p = st.slider("top_p", 0.1, 1.0, config.DEFAULTS["top_p"], 0.05, key="comp_top_p")
            temp_top_p = st.slider("temp (top-p)", 0.1, 2.0, config.DEFAULTS["temperature"], 0.05, key="comp_temp_p")
        with p_col4:
            st.markdown("**Sampling Seed**")
            seed_val = st.number_input("Random Seed", value=st.session_state["compare_seed"], step=1, key="comp_seed_input")
            st.session_state["compare_seed"] = int(seed_val)

    # Action Buttons
    b_col1, b_col2, _ = st.columns([2, 2, 4])
    run_compare = b_col1.button("⚡ Run Comparative Benchmark", type="primary", use_container_width=True)
    regen_compare = b_col2.button("🎲 Regenerate (New Seed)", use_container_width=True)

    if regen_compare:
        st.session_state["compare_seed"] = random.randint(1, 999999)
        run_compare = True

    # Comparative Execution Loop
    if run_compare:
        if not prompt_input.strip():
            st.error("Please enter a valid prompt to run the comparison.")
            return

        if not selected_strategies:
            st.warning("Please select at least one decoding strategy.")
            return

        try:
            model, tokenizer, device = load_model()
        except Exception as e:
            st.error(f"Failed to load GPT-2 model: {e}")
            return

        batch_id = f"batch_{int(time.time())}"
        st.session_state["compare_batch_id"] = batch_id
        results_list = []

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        for idx, strategy_name in enumerate(selected_strategies):
            status_text.markdown(f"**Generating with `{strategy_name}`... ({idx+1}/{len(selected_strategies)})**")
            progress_bar.progress((idx) / len(selected_strategies))

            # Strategy-specific configuration
            curr_temp = temp_top_p if strategy_name == config.STRATEGY_TOP_P else temp_top_k
            cfg = DecodingConfig(
                strategy=strategy_name,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                num_beams=num_beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
                top_k=top_k,
                top_p=top_p,
                temperature=curr_temp,
                random_seed=st.session_state["compare_seed"]
            )

            # Generate
            gen_res = generate_text(model, tokenizer, prompt_input, cfg, device=device)

            # Metrics
            rep_res = compute_repetition_metrics(gen_res.continuation)
            ppl_res = compute_conditional_perplexity(model, tokenizer, prompt_input, gen_res.continuation, device=device)

            # SQLite persistence
            record_id = save_generation(
                prompt=prompt_input,
                strategy=strategy_name,
                continuation=gen_res.continuation,
                tokens_generated=gen_res.tokens_generated,
                generation_time_sec=gen_res.generation_time_sec,
                params=cfg.to_dict(),
                repetition_metrics=rep_res.to_dict(),
                perplexity_metrics=ppl_res.to_dict(),
                batch_id=batch_id
            )

            results_list.append({
                "record_id": record_id,
                "strategy": strategy_name,
                "continuation": gen_res.continuation,
                "tokens_generated": gen_res.tokens_generated,
                "generation_time_sec": gen_res.generation_time_sec,
                "repetition_score": rep_res.repetition_score_percent,
                "distinct_1": rep_res.distinct_1,
                "distinct_2": rep_res.distinct_2,
                "distinct_3": rep_res.distinct_3,
                "repeat_rate_2": rep_res.repeat_rate_2,
                "repeat_rate_3": rep_res.repeat_rate_3,
                "longest_phrase": rep_res.longest_repeated_phrase,
                "longest_phrase_len": rep_res.longest_repeated_phrase_len,
                "perplexity": ppl_res.perplexity if ppl_res.is_valid else None,
                "loss": ppl_res.loss if ppl_res.is_valid else None,
                "params": cfg.to_dict()
            })

        progress_bar.progress(1.0)
        status_text.success("Benchmark generation complete!")
        st.session_state["compare_results"] = results_list

    # Render Side-by-Side Comparison UI
    if st.session_state["compare_results"]:
        results = st.session_state["compare_results"]
        df_results = pd.DataFrame(results)

        st.markdown("---")
        st.markdown(f"### 📋 Side-by-Side Outputs (Seed: `{st.session_state['compare_seed']}`)")

        # Create multi-column layout for side-by-side inspection
        cols = st.columns(len(results))
        for col, item in zip(cols, results):
            with col:
                strat = item["strategy"]
                rec_id = item["record_id"]
                border_color = get_strategy_color(strat)

                # Header badge
                st.markdown(render_strategy_badge(strat), unsafe_allow_html=True)

                # Continuation card
                st.markdown(f"""
                <div style="background-color: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.1); border-top: 4px solid {border_color}; border-radius: 6px; padding: 12px; margin-top: 8px; margin-bottom: 12px; min-height: 180px; font-size: 0.95rem; line-height: 1.6;">
                    {item['continuation']}
                </div>
                """, unsafe_allow_html=True)

                # Compact Metric Callouts
                cm1, cm2 = st.columns(2)
                with cm1:
                    st.metric("Repetition", f"{item['repetition_score']:.1f}%")
                with cm2:
                    ppl_str = f"{item['perplexity']:.2f}" if item['perplexity'] is not None else "N/A"
                    st.metric("Perplexity", ppl_str)

                cm3, cm4 = st.columns(2)
                with cm3:
                    st.metric("Tokens", f"{item['tokens_generated']}")
                with cm4:
                    tok_sec = item['tokens_generated'] / max(item['generation_time_sec'], 0.001)
                    st.metric("Time", f"{item['generation_time_sec']:.2f}s", f"{tok_sec:.1f} tok/s")

                if item["longest_phrase"]:
                    st.caption(f"🔁 Repeat phrase: *\"{item['longest_phrase']}\"* ({item['longest_phrase_len']} words)")

                # Rating and Hallucination Check per column
                st.markdown("**Human Rating:**")
                star_val = st.feedback("stars", key=f"comp_star_{rec_id}")
                if star_val is not None:
                    update_rating(rec_id, star_val + 1)
                    st.toast(f"Saved {star_val + 1}⭐ for {strat}")

                h_flag = st.checkbox("Questionable/Flag", key=f"comp_flag_{rec_id}")
                update_hallucination_flag(rec_id, h_flag)

        # Plotly Charts Section
        st.markdown("---")
        st.markdown("### 📊 Quantitative Visualizations")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            fig_bar = create_grouped_metrics_bar_chart(df_results)
            st.plotly_chart(fig_bar, use_container_width=True)

        with chart_col2:
            fig_ngram = create_ngram_diversity_chart(df_results)
            st.plotly_chart(fig_ngram, use_container_width=True)

        # Auto-generated Trade-offs Summary (Derived strictly from empirical run values)
        st.markdown("---")
        tradeoff_md = generate_tradeoff_summary(results)
        st.markdown(tradeoff_md)

