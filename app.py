"""
PromptCraft – Story/Content Generator with Decoding Strategy Comparison
========================================================================
Course: CSE472 (Deep Learning for NLP)
Entry Point: Page router and navigation controller only.
All computational logic, decoding routines, and metrics are modularized.
"""

import streamlit as st
import config

# Configure Streamlit page settings (Wide layout, custom branding)
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Top navigation header / banner
def render_sidebar_navigation():
    """Renders the sidebar navigation and returns the selected page."""
    with st.sidebar:
        st.title("🔮 PromptCraft")
        st.caption(f"**{config.COURSE_TITLE}**")
        st.markdown("---")
        
        pages = {
            "🏠 1. Home / Overview": "home",
            "✍️ 2. Generation Studio": "studio",
            "⚖️ 3. Decoding Comparison": "comparison",
            "📊 4. Evaluation Dashboard": "dashboard",
            "📜 5. History & Logs": "history",
            "🔬 6. Methodology & Concepts": "methodology",
        }
        
        selected_label = st.radio(
            "Navigation",
            options=list(pages.keys()),
            index=0,
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        # Live Device & Model Status
        try:
            from core.model_loader import get_device
            device = get_device()
            dev_label = f"🟢 GPU ({device})" if device.type == "cuda" else f"⚪ CPU ({device})"
        except Exception:
            dev_label = "⚪ CPU"

        st.caption(f"Hardware: **{dev_label}**")
        st.caption(f"Pretrained Model: **GPT-2 ({config.MODEL_PARAMETER_COUNT})**")
        st.caption("Decoding: Greedy, Beam, Top-k, Top-p")
        st.caption(f"Submission: Nov 2026")
        
        return pages[selected_label]


def main():
    """Main routing function."""
    page = render_sidebar_navigation()
    
    # Lazy load and route to page implementations
    if page == "home":
        from ui.pages_home import render_home_page
        render_home_page()
    elif page == "studio":
        from ui.pages_studio import render_studio_page
        render_studio_page()
    elif page == "comparison":
        from ui.pages_comparison import render_comparison_page
        render_comparison_page()
    elif page == "dashboard":
        from ui.pages_dashboard import render_dashboard_page
        render_dashboard_page()
    elif page == "history":
        from ui.pages_history import render_history_page
        render_history_page()
    elif page == "methodology":
        from ui.pages_methodology import render_methodology_page
        render_methodology_page()


if __name__ == "__main__":
    main()

