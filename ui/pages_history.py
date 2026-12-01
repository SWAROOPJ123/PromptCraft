"""
Page: Generation History & Records
----------------------------------
Browses, filters, searches, inspects, and modifies human ratings and hallucination
flags for all recorded outputs in the local SQLite database. Provides CSV and JSON exports.
"""

import json
import streamlit as st
import pandas as pd
import config
from core.storage import (
    get_all_generations,
    update_rating,
    update_hallucination_flag,
    clear_all_generations
)
from ui.components import inject_custom_css, render_strategy_badge


def render_history_page() -> None:
    """Renders the historical records browser and editor."""
    inject_custom_css()

    st.title("📜 Generation History & Human Feedback")
    st.markdown("Inspect past runs, revise ratings or hallucination tags, and export datasets.")

    records = get_all_generations(limit=1000)
    if not records:
        st.info("No recorded generations in the database yet.")
        return

    df = pd.DataFrame(records)

    # Search and Filter Toolbar
    f_col1, f_col2, f_col3 = st.columns([2, 1.5, 1.5])
    with f_col1:
        search_query = st.text_input("🔍 Search Prompt or Output Text", placeholder="Filter by keyword...")
    with f_col2:
        filter_strategy = st.selectbox("Filter Strategy", options=["All Strategies"] + config.ALL_STRATEGIES)
    with f_col3:
        filter_status = st.selectbox("Filter Feedback", options=["All Records", "Only Rated", "Only Flagged"])

    # Apply filters
    filtered_df = df.copy()
    if search_query.strip():
        q = search_query.lower()
        filtered_df = filtered_df[
            filtered_df["prompt"].str.lower().str.contains(q) |
            filtered_df["continuation"].str.lower().str.contains(q)
        ]

    if filter_strategy != "All Strategies":
        filtered_df = filtered_df[filtered_df["strategy"] == filter_strategy]

    if filter_status == "Only Rated":
        filtered_df = filtered_df[filtered_df["user_rating"].notnull()]
    elif filter_status == "Only Flagged":
        filtered_df = filtered_df[filtered_df["hallucination_flag"] == 1]

    st.caption(f"Showing **{len(filtered_df)}** of **{len(df)}** total records.")

    # Table Summary View
    summary_cols = [
        "id", "timestamp", "strategy", "tokens_generated",
        "repetition_score", "perplexity", "user_rating", "hallucination_flag"
    ]
    st.dataframe(filtered_df[summary_cols], use_container_width=True, hide_index=True)

    # Detailed Record Inspection & In-place Feedback Editing
    st.markdown("---")
    st.markdown("### 🔎 Detailed Record Inspector & Editor")

    if not filtered_df.empty:
        record_ids = filtered_df["id"].tolist()
        selected_id = st.selectbox("Select Record ID to Inspect / Edit", options=record_ids, index=0)
        selected_row = filtered_df[filtered_df["id"] == selected_id].iloc[0]

        r_col1, r_col2 = st.columns([3, 2])
        with r_col1:
            st.markdown(f"**Strategy:** {render_strategy_badge(selected_row['strategy'])}", unsafe_allow_html=True)
            st.markdown(f"**Prompt:** *\"{selected_row['prompt']}\"*")
            st.markdown(f"""
            <div style="background-color: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 6px; padding: 12px; margin-top: 6px; margin-bottom: 12px; line-height: 1.6;">
                {selected_row['continuation']}
            </div>
            """, unsafe_allow_html=True)

        with r_col2:
            st.markdown("#### Metrics & Feedback")
            st.markdown(f"- **Repetition Score:** `{selected_row['repetition_score']:.1f}%`")
            st.markdown(f"- **Distinct-1 / 2 / 3:** `{selected_row['distinct_1']:.3f}` / `{selected_row['distinct_2']:.3f}` / `{selected_row['distinct_3']:.3f}`")
            ppl_val = f"{selected_row['perplexity']:.2f}" if pd.notnull(selected_row['perplexity']) else "N/A"
            st.markdown(f"- **Perplexity:** `{ppl_val}`")
            st.markdown(f"- **Latency:** `{selected_row['generation_time_sec']:.2f}s` ({selected_row['tokens_generated']} tokens)")

            # Edit Rating
            current_rating = int(selected_row["user_rating"]) if pd.notnull(selected_row["user_rating"]) else 0
            new_rating = st.selectbox(
                "Update Human Quality Rating (Stars)",
                options=[0, 1, 2, 3, 4, 5],
                index=current_rating,
                format_func=lambda x: "Not Rated" if x == 0 else f"{x} Stars (" + "⭐" * x + ")",
                key=f"edit_rating_{selected_id}"
            )
            if st.button("Save Rating Update", key=f"save_rate_btn_{selected_id}"):
                val = new_rating if new_rating > 0 else None
                update_rating(int(selected_id), val)
                st.success("Rating updated successfully!")
                st.rerun()

            # Edit Flag
            current_flag = bool(selected_row["hallucination_flag"] == 1)
            new_flag = st.checkbox("Flag as Questionable / Hallucination", value=current_flag, key=f"edit_flag_{selected_id}")
            if new_flag != current_flag:
                update_hallucination_flag(int(selected_id), new_flag)
                st.success("Flag status updated!")
                st.rerun()

    # Export & Data Management
    st.markdown("---")
    st.markdown("### 💾 Export & Database Management")
    e_col1, e_col2, e_col3 = st.columns([1.5, 1.5, 2])

    with e_col1:
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Export All to CSV",
            data=csv_data,
            file_name="promptcraft_generations.csv",
            mime="text/csv",
            use_container_width=True
        )

    with e_col2:
        json_data = df.to_json(orient="records", indent=2).encode("utf-8")
        st.download_button(
            "📥 Export All to JSON",
            data=json_data,
            file_name="promptcraft_generations.json",
            mime="application/json",
            use_container_width=True
        )

    with e_col3:
        with st.expander("⚠️ Clear History (Danger Zone)", expanded=False):
            confirm = st.checkbox("I confirm I want to wipe all stored generation records.")
            if st.button("Delete All Database Records", type="secondary", disabled=not confirm):
                clear_all_generations()
                st.success("Database cleared!")
                st.rerun()

