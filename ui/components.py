"""
UI Components Module
--------------------
Reusable presentation components, Plotly chart builders, custom CSS,
and auto-generated trade-off analytical summaries for PromptCraft.
"""

from typing import List, Dict, Any, Optional
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import sys
from pathlib import Path

# Ensure promptcraft root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config


def inject_custom_css() -> None:
    """
    Injects custom CSS styling for research-grade visual polish.
    """
    st.markdown("""
        <style>
            /* Main container polish */
            .main {
                padding-top: 1rem;
            }
            
            /* Card Containers */
            .metric-card-box {
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 8px;
                padding: 12px 16px;
                margin-bottom: 12px;
                box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
            }
            
            .output-container {
                border-radius: 8px;
                padding: 14px;
                background-color: rgba(0, 0, 0, 0.03);
                border-left: 4px solid #2563EB;
                margin-top: 10px;
                margin-bottom: 15px;
                font-family: 'Georgia', serif;
                line-height: 1.6;
            }

            /* Strategy Badges */
            .badge-greedy {
                background-color: #2563EB;
                color: white;
                padding: 3px 8px;
                border-radius: 4px;
                font-size: 0.85rem;
                font-weight: 600;
            }
            .badge-beam {
                background-color: #7C3AED;
                color: white;
                padding: 3px 8px;
                border-radius: 4px;
                font-size: 0.85rem;
                font-weight: 600;
            }
            .badge-topk {
                background-color: #059669;
                color: white;
                padding: 3px 8px;
                border-radius: 4px;
                font-size: 0.85rem;
                font-weight: 600;
            }
            .badge-nucleus {
                background-color: #D97706;
                color: white;
                padding: 3px 8px;
                border-radius: 4px;
                font-size: 0.85rem;
                font-weight: 600;
            }

            /* Insight Callout */
            .tradeoff-callout {
                background-color: rgba(37, 99, 235, 0.08);
                border-left: 4px solid #2563EB;
                border-radius: 6px;
                padding: 12px 16px;
                margin-top: 15px;
                margin-bottom: 20px;
                font-size: 0.95rem;
            }
        </style>
    """, unsafe_allow_html=True)


def get_strategy_color(strategy: str) -> str:
    """Returns the standardized hex color for a given strategy."""
    return config.STRATEGY_COLORS.get(strategy, "#6B7280")


def render_strategy_badge(strategy: str) -> str:
    """Returns an HTML badge string for display in UI."""
    color = get_strategy_color(strategy)
    return f"""<span style="background-color: {color}; color: white; padding: 3px 10px; border-radius: 4px; font-size: 0.85rem; font-weight: 600;">{strategy}</span>"""


def create_grouped_metrics_bar_chart(df: pd.DataFrame) -> go.Figure:
    """
    Creates a grouped Plotly bar chart comparing Repetition Score (%) and Perplexity.
    """
    fig = go.Figure()

    # Repetition Score Bar
    fig.add_trace(go.Bar(
        x=df["strategy"],
        y=df["repetition_score"],
        name="Repetition Score (%)",
        marker_color=[config.STRATEGY_COLORS.get(s, "#3B82F6") for s in df["strategy"]],
        text=[f"{v:.1f}%" for v in df["repetition_score"]],
        textposition="auto",
        opacity=0.9
    ))

    # Perplexity Bar
    fig.add_trace(go.Bar(
        x=df["strategy"],
        y=df["perplexity"],
        name="Perplexity (PPL)",
        marker_color="#9CA3AF",
        text=[f"{v:.1f}" if pd.notnull(v) else "N/A" for v in df["perplexity"]],
        textposition="auto",
        opacity=0.75
    ))

    fig.update_layout(
        title="<b>Direct Strategy Comparison: Repetition Score vs. Perplexity</b>",
        barmode="group",
        xaxis_title="Decoding Strategy",
        yaxis_title="Metric Value",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40),
        height=380,
    )
    return fig


def create_ngram_diversity_chart(df: pd.DataFrame) -> go.Figure:
    """
    Creates a stacked/grouped bar chart illustrating distinct-1, distinct-2, and distinct-3.
    """
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df["strategy"],
        y=df["distinct_1"],
        name="Distinct-1 (Unigrams)",
        marker_color="#60A5FA"
    ))
    fig.add_trace(go.Bar(
        x=df["strategy"],
        y=df["distinct_2"],
        name="Distinct-2 (Bigrams)",
        marker_color="#34D399"
    ))
    fig.add_trace(go.Bar(
        x=df["strategy"],
        y=df["distinct_3"],
        name="Distinct-3 (Trigrams)",
        marker_color="#FBBF24"
    ))

    fig.update_layout(
        title="<b>Lexical Diversity Across n-gram Orders (Distinct-n)</b>",
        barmode="group",
        xaxis_title="Decoding Strategy",
        yaxis_title="Ratio (Unique / Total)",
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40),
        height=350,
    )
    return fig


def create_ppl_vs_repetition_scatter(df: pd.DataFrame) -> go.Figure:
    """
    Creates a 2D scatter plot: Perplexity (X-axis) vs Repetition Score % (Y-axis).
    Demonstrates the trade-off space and highlights degenerate low-PPL loops.
    """
    # Filter out records where perplexity is NaN or None
    valid_df = df[df["perplexity"].notnull()].copy()
    if valid_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No valid perplexity data available yet.", showarrow=False)
        return fig

    fig = px.scatter(
        valid_df,
        x="perplexity",
        y="repetition_score",
        color="strategy",
        color_discrete_map=config.STRATEGY_COLORS,
        hover_data=["tokens_generated", "generation_time_sec"],
        title="<b>Perplexity vs. Repetition Score (Trade-Off Landscape)</b>",
        labels={
            "perplexity": "Perplexity (Lower = Model More Confident)",
            "repetition_score": "Repetition Score % (Lower = Higher Lexical Diversity)",
            "strategy": "Strategy"
        }
    )

    fig.update_traces(marker=dict(size=12, line=dict(width=1, color="DarkSlateGrey")))
    fig.update_layout(
        margin=dict(l=40, r=40, t=60, b=40),
        height=380,
    )
    return fig


def create_ratings_bar_chart(stats_df: pd.DataFrame) -> go.Figure:
    """
    Creates a horizontal or vertical bar chart of average user ratings across strategies.
    """
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=stats_df["strategy"],
        y=stats_df["avg_rating"],
        marker_color=[config.STRATEGY_COLORS.get(s, "#3B82F6") for s in stats_df["strategy"]],
        text=[f"⭐ {r:.2f} ({n} rated)" if pd.notnull(r) else "No ratings" 
              for r, n in zip(stats_df["avg_rating"], stats_df["rated_count"])],
        textposition="auto"
    ))

    fig.update_layout(
        title="<b>Human Evaluation: Mean User Rating (1-5 Stars)</b>",
        xaxis_title="Decoding Strategy",
        yaxis_title="Average Rating (Stars)",
        yaxis=dict(range=[0, 5.5]),
        margin=dict(l=40, r=40, t=60, b=40),
        height=340,
    )
    return fig


def generate_tradeoff_summary(run_records: List[Dict[str, Any]]) -> str:
    """
    Auto-generates an analytical comparison summary derived STRICTLY from the
    computed metrics of the current run. Never outputs hardcoded assumptions.
    
    Args:
        run_records: List of result dictionaries containing strategy, repetition_score,
                     perplexity, generation_time_sec, tokens_generated, etc.
                     
    Returns:
        Markdown-formatted string summarizing empirical trade-offs.
    """
    if not run_records:
        return "No generation records available to analyze."

    if len(run_records) == 1:
        rec = run_records[0]
        strat = rec["strategy"]
        rep = rec.get("repetition_score", 0.0)
        ppl = rec.get("perplexity")
        time_sec = rec.get("generation_time_sec", 0.0)
        ppl_str = f"{ppl:.2f}" if ppl is not None and pd.notnull(ppl) else "N/A"
        return (
            f"**Single Strategy Analysis for {strat}:**\n"
            f"- Generated {rec.get('tokens_generated', 0)} tokens in {time_sec:.2f}s "
            f"({rec.get('tokens_generated', 0) / max(time_sec, 0.01):.1f} tok/s).\n"
            f"- Trigram Repetition Score: **{rep:.1f}%** (Distinct-3: {rec.get('distinct_3', 1.0):.3f}).\n"
            f"- Conditional Perplexity: **{ppl_str}**.\n"
        )

    # Multi-strategy comparative analysis
    lines = ["### 🔍 Empirical Trade-Offs (Derived Directly from this Run):"]

    # 1. Repetition Analysis
    rep_sorted = sorted(run_records, key=lambda x: x.get("repetition_score", 0.0))
    lowest_rep = rep_sorted[0]
    highest_rep = rep_sorted[-1]

    if highest_rep["repetition_score"] > lowest_rep["repetition_score"]:
        lines.append(
            f"- **Lexical Diversity & Repetition:** `{lowest_rep['strategy']}` achieved the highest "
            f"diversity with a Repetition Score of **{lowest_rep['repetition_score']:.1f}%** "
            f"(Distinct-3: {lowest_rep.get('distinct_3', 1.0):.3f}), whereas `{highest_rep['strategy']}` "
            f"exhibited the most repetition at **{highest_rep['repetition_score']:.1f}%**."
        )
    else:
        lines.append(
            f"- **Lexical Diversity & Repetition:** All strategies scored identical repetition rates "
            f"(**{lowest_rep['repetition_score']:.1f}%**)."
        )

    # 2. Perplexity Analysis (handling None/NaN)
    valid_ppl_records = [r for r in run_records if r.get("perplexity") is not None and pd.notnull(r.get("perplexity"))]
    if len(valid_ppl_records) >= 2:
        ppl_sorted = sorted(valid_ppl_records, key=lambda x: x["perplexity"])
        lowest_ppl = ppl_sorted[0]
        highest_ppl = ppl_sorted[-1]
        lines.append(
            f"- **Model Confidence (Perplexity):** GPT-2 was most confident in the continuation from "
            f"`{lowest_ppl['strategy']}` (PPL = **{lowest_ppl['perplexity']:.2f}**), while "
            f"`{highest_ppl['strategy']}` had higher surprise/entropy (PPL = **{highest_ppl['perplexity']:.2f}**)."
        )
        # Note on loop paradox if lowest PPL has high repetition
        if lowest_ppl["repetition_score"] >= 30.0:
            lines.append(
                f"  > ⚠️ *Observation (Perplexity Paradox):* Note that `{lowest_ppl['strategy']}` "
                f"achieved low perplexity alongside high repetition ({lowest_ppl['repetition_score']:.1f}%). "
                f"This illustrates that low perplexity indicates model confidence, not narrative quality."
            )

    # 3. Latency & Throughput
    time_sorted = sorted(run_records, key=lambda x: x.get("generation_time_sec", 0.0))
    fastest = time_sorted[0]
    slowest = time_sorted[-1]
    if slowest["generation_time_sec"] > fastest["generation_time_sec"]:
        lines.append(
            f"- **Computational Speed:** `{fastest['strategy']}` was fastest "
            f"({fastest['generation_time_sec']:.2f}s), whereas `{slowest['strategy']}` "
            f"took {slowest['generation_time_sec']:.2f}s."
        )

    # 4. Longest Repeated Phrase notice
    phrases = [(r["strategy"], r.get("longest_phrase", ""), r.get("longest_phrase_len", 0)) for r in run_records]
    longest_phrase_entry = max(phrases, key=lambda p: p[2])
    if longest_phrase_entry[2] >= 3:
        lines.append(
            f"- **Repeated Sequences:** `{longest_phrase_entry[0]}` contained a repeated phrase of "
            f"length {longest_phrase_entry[2]} words: *\"{longest_phrase_entry[1]}\"*."
        )

    return "\n\n".join(lines)

