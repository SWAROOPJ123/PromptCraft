"""
Page: Evaluation Dashboard
--------------------------
Aggregates performance metrics, repetition rates, perplexity scores,
and human evaluations across all historical generations stored in SQLite.
"""

import streamlit as st
import pandas as pd
import config
from core.storage import get_aggregate_stats, get_all_generations
from ui.components import (
    inject_custom_css,
    create_ratings_bar_chart,
    create_ppl_vs_repetition_scatter
)


def render_dashboard_page() -> None:
    """Renders the comprehensive historical evaluation dashboard."""
    inject_custom_css()

    st.title("📊 Evaluation Dashboard")
    st.markdown("Macro-level benchmarks and statistical trends across all local decoding runs.")

    # Fetch aggregate data
    stats = get_aggregate_stats()
    all_runs = get_all_generations(limit=1000)

    if not stats or not all_runs:
        st.info("No generation history found yet. Visit the **Generation Studio** or **Decoding Comparison** page to run and log text generations.")
        return

    df_stats = pd.DataFrame(stats)
    df_all = pd.DataFrame(all_runs)

    # Top-Level KPI Summary Row
    total_generations = len(df_all)
    total_ratings = int(df_stats["rated_count"].sum()) if "rated_count" in df_stats else 0
    total_flags = int(df_stats["hallucination_count"].sum()) if "hallucination_count" in df_stats else 0
    avg_gen_time = df_all["generation_time_sec"].mean()

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("Total Generations Logged", total_generations)
    with kpi2:
        st.metric("Human Ratings Collected", total_ratings)
    with kpi3:
        st.metric("Questionable Outputs Flagged", total_flags)
    with kpi4:
        st.metric("Mean Generation Latency", f"{avg_gen_time:.2f}s")

    st.markdown("---")

    # Strategy Aggregate Table
    st.markdown("### 📈 Aggregated Strategy Benchmark")
    st.caption("⚠️ **Sample Size Caution:** Small sample sizes ($N < 30$) are sensitive to prompt phrasing and should not be overstated as universal conclusions.")

    display_df = df_stats[[
        "strategy",
        "sample_count",
        "avg_repetition_score",
        "avg_distinct_3",
        "avg_perplexity",
        "avg_generation_time",
        "rated_count",
        "avg_rating",
        "hallucination_count"
    ]].copy()

    display_df.rename(columns={
        "strategy": "Decoding Strategy",
        "sample_count": "Samples (N)",
        "avg_repetition_score": "Avg Repetition (%)",
        "avg_distinct_3": "Avg Distinct-3",
        "avg_perplexity": "Avg Perplexity",
        "avg_generation_time": "Avg Latency (s)",
        "rated_count": "Rated Count",
        "avg_rating": "Mean Rating (⭐)",
        "hallucination_count": "Flags"
    }, inplace=True)

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Visualizations
    st.markdown("---")
    st.markdown("### 🔬 Global Visualizations")
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        fig_ratings = create_ratings_bar_chart(df_stats)
        st.plotly_chart(fig_ratings, use_container_width=True)

    with col_chart2:
        fig_scatter = create_ppl_vs_repetition_scatter(df_all)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Analytical takeaways
    st.markdown("---")
    st.markdown("### 💡 Key Insights & Empirical Trends")
    st.markdown("""
    - **Self-Evaluation Bias & Perplexity:** Greedy and Beam Search typically demonstrate lower perplexity across historical runs. This occurs because deterministic search tracks the high-probability ridge of GPT-2's vocabulary distribution.
    - **Repetition Clustering:** Repetitive looping text clusters in the **low-PPL, high-repetition** quadrant of the scatter plot, empirically disproving the notion that lower perplexity directly corresponds to coherent, human-quality text.
    - **Sampling Dynamics:** Nucleus ($p=0.9$) and Top-k ($k=50$) achieve higher lexical diversity (Distinct-3) with moderate perplexity, generally correlating with higher subjective human ratings for storytelling and open-ended creative tasks.
    """)

