"""
Script to build the formal academic project report docx file: PromptCraft_Report_Final.docx
Strictly follows the draft structure, chapter numbering, headings, and tone.
Replaces all [INSERT ...] markers with real verified empirical data, code snippets,
database schema, module tables, and architecture diagram.
"""

import sys
import os
import json
import sqlite3
from pathlib import Path

import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

DOCS_DIR = Path(r"c:\Users\swaro\OneDrive\Attachments\Desktop\PROMPTCRAFT\promptcraft\docs")
RESULTS_JSON_PATH = DOCS_DIR / "experiment_results.json"
DIAGRAM_IMG_PATH = DOCS_DIR / "architecture_diagram.png"
OUTPUT_DOCX_PATH = DOCS_DIR / "PromptCraft_Report_Final.docx"
DB_PATH = Path(r"c:\Users\swaro\OneDrive\Attachments\Desktop\PROMPTCRAFT\promptcraft\data\promptcraft.db")


def set_cell_background(cell, fill_hex):
    """Sets background shading of a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Sets inner margins for a table cell in dxa (1 pt = 20 dxa)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tc_pr.append(tc_mar)


def add_table_borders(table):
    """Applies clean subtle borders to all cells in a table."""
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tblBorders>'
    )
    tbl_pr.append(borders)


def add_footer(doc):
    """Adds formal running footer with document title and page number."""
    for section in doc.sections:
        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run_l = p.add_run("PromptCraft – CSE472 Project Report | ")
        run_l.font.name = "Times New Roman"
        run_l.font.size = Pt(9.5)
        run_l.font.color.rgb = RGBColor(148, 163, 184)
        run_p = p.add_run("Page ")
        run_p.font.name = "Times New Roman"
        run_p.font.size = Pt(9.5)
        run_p.font.color.rgb = RGBColor(100, 116, 139)
        fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls('w'))
        p._p.append(fld)


def add_code_snippet(doc, code_text, caption_text=""):
    """Inserts a styled monospace code container with an explanatory caption."""
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Inches(6.5)

    cell = table.cell(0, 0)
    set_cell_background(cell, "F8FAFC")
    set_cell_margins(cell, top=120, bottom=120, left=180, right=180)

    tc_pr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="2563EB"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'</w:tcBorders>'
    )
    tc_pr.append(borders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(code_text.strip())
    run.font.name = "Consolas"
    run.font.size = Pt(9.0)
    run.font.color.rgb = RGBColor(15, 23, 42)

    if caption_text:
        cap_p = doc.add_paragraph()
        cap_p.paragraph_format.space_before = Pt(4)
        cap_p.paragraph_format.space_after = Pt(10)
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = cap_p.add_run(caption_text)
        cap_run.font.name = "Times New Roman"
        cap_run.font.size = Pt(10)
        cap_run.font.italic = True
        cap_run.font.color.rgb = RGBColor(71, 85, 105)


def add_table_data(doc, headers, data, caption="", col_widths=None):
    """Helper to create a formatted data table with headers, borders, and caption."""
    table = doc.add_table(rows=len(data) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False if col_widths else True
    add_table_borders(table)

    # Header Row
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        set_cell_background(cell, "F1F5F9")
        set_cell_margins(cell, top=100, bottom=100, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(h)
        run.font.name = "Times New Roman"
        run.font.size = Pt(10)
        run.font.bold = True
        run.font.color.rgb = RGBColor(15, 23, 42)
        if col_widths and i < len(col_widths):
            cell.width = col_widths[i]

    # Data Rows
    for r_idx, row in enumerate(data):
        bg = "FFFFFF" if r_idx % 2 == 0 else "F8FAFC"
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            set_cell_background(cell, bg)
            set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(val))
            run.font.name = "Times New Roman"
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(30, 41, 59)
            if col_widths and c_idx < len(col_widths):
                cell.width = col_widths[c_idx]

    if caption:
        cap_p = doc.add_paragraph()
        cap_p.paragraph_format.space_before = Pt(4)
        cap_p.paragraph_format.space_after = Pt(10)
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = cap_p.add_run(caption)
        cap_run.font.name = "Times New Roman"
        cap_run.font.size = Pt(10)
        cap_run.font.bold = True
        cap_run.font.color.rgb = RGBColor(51, 65, 85)

    return table


def build_final_report():
    doc = Document()

    # Set 1-inch margins on all sections
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        section.header_distance = Inches(0.5)
        section.footer_distance = Inches(0.5)

    # Base Styles
    styles = doc.styles
    normal_style = styles['Normal']
    normal_font = normal_style.font
    normal_font.name = 'Times New Roman'
    normal_font.size = Pt(12)
    normal_font.color.rgb = RGBColor(15, 23, 42)
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(6)
    normal_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Add Heading Styles helper
    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(15)
        run.font.bold = True
        run.font.color.rgb = RGBColor(15, 23, 42)
        return p

    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(13)
        run.font.bold = True
        run.font.color.rgb = RGBColor(30, 41, 59)
        return p

    def add_h3(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = RGBColor(51, 65, 85)
        return p

    def add_body(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        return p

    def add_bullet(text):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        return p

    # =========================================================================
    # TITLE PAGE
    # =========================================================================
    p_title_term = doc.add_paragraph()
    p_title_term.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title_term.paragraph_format.space_before = Pt(20)
    p_title_term.paragraph_format.space_after = Pt(4)
    run_term = p_title_term.add_run("PROJECT REPORT\nNov 27, 2026 · @J.SWAROOP\n(Project Term August - December 2026)")
    run_term.font.name = "Times New Roman"
    run_term.font.size = Pt(12)
    run_term.font.bold = True
    run_term.font.color.rgb = RGBColor(71, 85, 105)

    p_main_title = doc.add_paragraph()
    p_main_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_main_title.paragraph_format.space_before = Pt(30)
    p_main_title.paragraph_format.space_after = Pt(12)
    run_mtitle = p_main_title.add_run("PROMPTCRAFT: STORY/CONTENT GENERATOR WITH DECODING STRATEGY COMPARISON")
    run_mtitle.font.name = "Times New Roman"
    run_mtitle.font.size = Pt(20)
    run_mtitle.font.bold = True
    run_mtitle.font.color.rgb = RGBColor(15, 23, 42)

    p_sub_title = doc.add_paragraph()
    p_sub_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub_title.paragraph_format.space_before = Pt(0)
    p_sub_title.paragraph_format.space_after = Pt(40)
    run_stitle = p_sub_title.add_run("A pretrained GPT-2 text generator with Greedy, Beam, Top-k and Nucleus decoding, evaluated on repetition, perplexity and user ratings.")
    run_stitle.font.name = "Times New Roman"
    run_stitle.font.size = Pt(13)
    run_stitle.font.italic = True
    run_stitle.font.color.rgb = RGBColor(51, 65, 85)

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(30)
    p_meta.paragraph_format.space_after = Pt(20)
    run_meta = p_meta.add_run(
        "Submitted by\n"
        "Name: [fill in]\n"
        "Registration No: [fill in]\n"
        "Roll: [fill in]\n\n"
        "Course: CSE472 – Deep Learning for Natural Language Processing\n\n"
        "Under the Guidance of [Supervisor name] ([Designation], LPU)\n\n"
        "School of Computer Science and Engineering,\nLovely Professional University, Phagwara, Punjab."
    )
    run_meta.font.name = "Times New Roman"
    run_meta.font.size = Pt(12)
    run_meta.font.bold = True

    doc.add_page_break()

    # =========================================================================
    # CERTIFICATE
    # =========================================================================
    add_h1("CERTIFICATE")
    add_body(
        "This is to certify that [Student name] bearing Registration no. [Reg. no.] has completed the CSE472 "
        "project titled \"PROMPTCRAFT: STORY/CONTENT GENERATOR WITH DECODING STRATEGY COMPARISON\" under my guidance "
        "and supervision. To the best of my knowledge, the present work is the result of his/her original development, "
        "effort and study."
    )
    doc.add_paragraph().paragraph_format.space_after = Pt(40)
    p_sig = doc.add_paragraph()
    p_sig.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run_sig = p_sig.add_run(
        "Signature and Name of the Supervisor: _________________________________\n\n"
        "Designation of the Supervisor: _______________________________________\n\n"
        "School of Computer Science and Engineering,\n"
        "Lovely Professional University, Phagwara, Punjab.\n\n"
        "Date: ________________________"
    )
    run_sig.font.name = "Times New Roman"
    run_sig.font.size = Pt(12)

    doc.add_page_break()

    # =========================================================================
    # DECLARATION
    # =========================================================================
    add_h1("DECLARATION")
    add_body(
        "I hereby declare that the project work entitled \"PROMPTCRAFT: STORY/CONTENT GENERATOR WITH DECODING STRATEGY "
        "COMPARISON\" is an original work carried out by me as part of the course Deep Learning for Natural Language "
        "Processing. The project has been developed under the guidance of the faculty mentor [Supervisor name] and is "
        "based on my own implementation, testing, and documentation. The work presented in this report has not been "
        "submitted elsewhere for any academic award. All external models, libraries, and tools used in the project "
        "have been acknowledged appropriately."
    )
    doc.add_paragraph().paragraph_format.space_after = Pt(40)
    p_dec_sig = doc.add_paragraph()
    p_dec_sig.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run_dec = p_dec_sig.add_run(
        "Name of Student: _________________________________\n\n"
        "Registration Number: _____________________________\n\n"
        "Roll Number: _____________________________________\n\n"
        "Date: ________________________"
    )
    run_dec.font.name = "Times New Roman"
    run_dec.font.size = Pt(12)

    doc.add_page_break()

    # =========================================================================
    # ACKNOWLEDGEMENT
    # =========================================================================
    add_h1("ACKNOWLEDGEMENT")
    add_body(
        "I express my sincere gratitude to my faculty mentor for their guidance, encouragement, and valuable suggestions "
        "throughout the development of this project. I am thankful to the School of Computer Science and Engineering, "
        "Lovely Professional University, Phagwara, Punjab, for the opportunity to work on a practical natural language "
        "processing project aligned with the course curriculum."
    )
    add_body(
        "I also acknowledge the use of Python, PyTorch, Hugging Face Transformers, the pretrained GPT-2 model released "
        "by OpenAI, Streamlit, Plotly, pandas, NumPy and SQLite during project development."
    )

    doc.add_page_break()

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    add_h1("TABLE OF CONTENTS")
    toc_data = [
        ("Certificate", "Page 2"),
        ("Declaration", "Page 3"),
        ("Acknowledgement", "Page 4"),
        ("Table of Contents", "Page 5"),
        ("Abstract", "Page 6"),
        ("1. Introduction (Overview, Need of Project, Objectives, Technologies Used)", "Page 7"),
        ("2. Profile of the Problem / Rationale / Scope of the Study", "Page 8"),
        ("3. Existing System (Software, Limitations, Innovations)", "Page 9"),
        ("4. Problem Analysis (Product Definition, Feasibility, Project Plan)", "Page 10"),
        ("5. Software Requirement Analysis (Hardware, Software, Specific Requirements)", "Page 11"),
        ("6. Design (System Design, Detailed Module Design, Parameter Mapping, Flow)", "Page 13"),
        ("7. Data and Model (Pretrained GPT-2 Architecture, Prompts Used)", "Page 16"),
        ("8. Methods (Decoding Algorithms, Repetition Analysis, Perplexity, Human Evaluation)", "Page 17"),
        ("9. Results (Automated Tests, CPU Performance, 20-Run Experiments, Trade-offs, Ratings)", "Page 19"),
        ("10. Project Legacy (Status, Limitations, Lessons Learnt, Future Work)", "Page 23"),
        ("11. User Manual (Running Locally, Dashboard Usage, Interpreting Metrics)", "Page 24"),
        ("12. Source Code / System Snapshots (Key Implementation Snippets & Captions)", "Page 25"),
        ("13. Bibliography (Academic Literature & References)", "Page 28"),
    ]
    add_table_data(doc, ["Chapter / Section Title", "Report Page"], toc_data, caption="Table of Contents Summary")

    doc.add_page_break()

    # =========================================================================
    # ABSTRACT
    # =========================================================================
    add_h1("ABSTRACT")
    add_body(
        "Modern language models can continue a text prompt in many different ways depending on how the next word is chosen. "
        "This project builds PromptCraft, a local Streamlit application that uses the pretrained GPT-2 model (124 million parameters) "
        "to generate stories and content from a user prompt using four decoding strategies: Greedy Search, Beam Search, Top-k "
        "Sampling and Nucleus (Top-p) Sampling. The model is loaded once and shared by all four strategies, and the application "
        "runs on a CPU without any paid API or key."
    )
    add_body(
        "Every output is scored on measurable criteria computed from the actual generated text: a repetition score based on "
        "distinct n-grams, and perplexity under GPT-2 itself. Users can also give 1 to 5 star ratings and manually flag "
        "questionable statements; both are stored in a local SQLite database. A dashboard shows the outputs side by side "
        "with charts and an automatically generated trade-off summary."
    )
    add_body(
        "The code was tested with 30 automated tests, all of which passed in 20.33 seconds. In a controlled experiment of 5 "
        "prompts, 4 strategies and a fixed seed of 42, Greedy and Beam Search produced repeating loops on open-ended prompts, "
        "and these loops received the lowest perplexity values (1.31 and 1.46). This shows that low perplexity measures the model's "
        "confidence in a text, not its quality. Top-k Sampling gave 0% repetition on three of the five prompts. These results "
        "come from a single seed and short outputs, so they are observations rather than general rankings. On a CPU, generating "
        "50 tokens took roughly 1 to 2 seconds per strategy."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_h1("1. INTRODUCTION")
    add_h2("1.1 Overview")
    add_body(
        "A language model such as GPT-2 does not output text directly. At every step it outputs a probability for each possible "
        "next token, and a decoding strategy decides which token to pick. The same model and the same prompt can therefore give "
        "a repetitive loop or a varied story, depending only on the strategy. This project presents PromptCraft, a dashboard "
        "that generates text with four decoding strategies and compares them on repetition, perplexity, user-rated quality "
        "and overall trade-offs."
    )

    add_h2("1.2 Need of Project")
    add_body(
        "Decoding choices are usually hidden inside library defaults, so students and users rarely see their effect. "
        "Deterministic methods (Greedy, Beam) tend to repeat phrases, while sampling methods (Top-k, Nucleus) give more "
        "variety but can drift off topic. A single score cannot capture this, and perplexity in particular is often misread "
        "as a quality score. This project addresses the need for a tool that shows the strategies side by side, with measurable "
        "metrics computed from real outputs and a clear explanation of what each metric does and does not mean."
    )

    add_h2("1.3 Objectives")
    add_bullet("To use the pretrained GPT-2 model to generate text from user prompts, loading the model only once.")
    add_bullet("To implement Greedy Search, Beam Search, Top-k Sampling and Nucleus Sampling with adjustable, meaningful parameters.")
    add_bullet("To measure repetition (distinct n-grams and repeated n-gram rate) and perplexity for every output.")
    add_bullet("To collect user star ratings and manual hallucination flags and store them locally.")
    add_bullet("To compare strategies side by side with charts and an auto-generated trade-off summary.")
    add_bullet("To run entirely on free, open-source tools on a CPU-only Windows machine.")

    add_h2("1.4 Technologies Used")
    tech_data = [
        ("Programming Language", "Python 3.12.4", "Modern syntax, built-in SQLite, and high-performance threading."),
        ("Deep Learning Framework", "PyTorch 2.15.0 (CPU build)", "Provides the tensor execution engine for Hugging Face transformer models."),
        ("Language Model Checkpoint", "GPT-2 (124M parameters, Hugging Face \"gpt2\")", "Official pretrained 12-layer autoregressive causal decoder."),
        ("NLP Transformers Library", "Hugging Face Transformers 5.22.0", "Provides GPT2LMHeadModel, GPT2Tokenizer, and model.generate()."),
        ("Dashboard Framework", "Streamlit 1.66.1", "Enables rapid building of interactive multi-page web dashboards with caching."),
        ("Data Visualization", "Plotly 7.1.0", "Interactive grouped bar charts, diversity plots, and 2D scatter plots."),
        ("Data Manipulation", "pandas 3.1.0, NumPy 2.5.4", "Tabular aggregation of historical runs and numerical array computation."),
        ("Relational Storage", "SQLite3 (Python Standard Library)", "ACID-compliant local relational database requiring zero external servers."),
        ("Automated Test Suite", "pytest 9.2.0", "Test execution across determinism, mathematical formulas, and database operations."),
        ("Hardware / Device", "Windows 64-bit laptop, CPU only", "CPU execution default (CUDA GPU supported automatically if present).")
    ]
    add_table_data(doc, ["Component", "Verified Technology", "Academic Rationale"], tech_data, caption="Table 1: Technology Stack and Verified Library Versions")
    add_body("Versions are those verified during real runtime testing and reported in the project's technical source document (docs/PROJECT_REPORT_SOURCE.md).")

    # =========================================================================
    # CHAPTER 2: PROFILE OF THE PROBLEM / RATIONALE / SCOPE OF THE STUDY
    # =========================================================================
    add_h1("2. PROFILE OF THE PROBLEM / RATIONALE / SCOPE OF THE STUDY")
    add_h2("2.1 Problem Background")
    add_body(
        "GPT-2 is an autoregressive Transformer language model: it predicts one token at a time, each conditioned on the "
        "tokens before it. Turning those probabilities into text requires a decoding rule. Choosing the most probable token "
        "every time (Greedy) is fast but often falls into loops. Keeping several candidate sequences (Beam Search) improves "
        "the overall sequence probability but can still repeat. Sampling from a restricted set of tokens (Top-k, Nucleus) "
        "adds variety but also randomness."
    )

    add_h2("2.2 Rationale of the Study")
    add_body(
        "The project is useful because it makes the effect of decoding visible and measurable. It also teaches an important "
        "lesson about evaluation: perplexity is computed by the same model that generated the text, so confident, repetitive "
        "text can look \"good\" numerically. The tool therefore reports perplexity next to a repetition score and human ratings "
        "instead of treating any single number as the truth."
    )

    add_h2("2.3 Scope of the Project")
    add_bullet("The application uses only the original pretrained GPT-2 (124M) model. No training dataset is required.")
    add_bullet("It covers four decoding strategies and four kinds of comparison: repetition, perplexity, user ratings and trade-offs.")
    add_bullet("It runs locally on Windows on a CPU and can optionally be demonstrated on a free cloud platform.")
    add_bullet("Out of scope: fine-tuning (an optional stretch goal, not implemented), automated fact-checking, larger models, paid APIs and chatbot-style conversation.")

    add_h2("2.4 Problem Statement")
    add_body(
        "To design, implement and evaluate a lightweight application that generates text from a user prompt with a pretrained "
        "GPT-2 model using Greedy, Beam, Top-k and Nucleus decoding, and compares the outputs using repetition analysis, "
        "perplexity and user ratings, so that the trade-offs between diversity, repetition and coherence are clearly shown."
    )

    # =========================================================================
    # CHAPTER 3: EXISTING SYSTEM
    # =========================================================================
    add_h1("3. EXISTING SYSTEM")
    add_h2("3.1 Introduction")
    add_body(
        "Existing ways of trying out GPT-2 decoding are mostly notebooks and demo pages that show one output at a time, "
        "or library calls with default settings such as model.generate(). They rarely show several strategies on the same "
        "prompt with quantified metrics."
    )

    add_h2("3.2 Existing Software")
    add_bullet("Library defaults: Hugging Face generate() with default arguments, where the user must know which flags (do_sample, num_beams, top_k, top_p) to set.")
    add_bullet("Hosted text generators: Online playgrounds that hide the decoding method and often need accounts, API keys or payment.")
    add_bullet("Notebook examples: One-off scripts that print text but do not compute repetition, perplexity or store ratings.")

    add_h2("3.3 Limitations of the Present System")
    limitations_data = [
        ("Strategy visibility", "The decoding method is hidden or fixed, so its direct effect on text degeneration is obscure."),
        ("Comparison layout", "Outputs are viewed one at a time across separate runs, not side by side on an identical prompt."),
        ("Evaluation metrics", "No repetition metric is reported, and perplexity is rarely explained or distinguished from human quality."),
        ("Human feedback loop", "No built-in way to rate outputs (1–5 stars) or flag questionable/hallucinated statements locally."),
        ("Cost and setup friction", "Hosted commercial tools require paid API subscriptions, API keys, or dedicated cloud GPUs.")
    ]
    add_table_data(doc, ["Evaluation Dimension", "Present System Limitation"], limitations_data, caption="Table 2: Comparative Limitations of Existing NLP Systems")

    add_h2("3.4 What is New in the System to be Developed")
    add_bullet("Side-by-side comparison: All four strategies run on the same prompt and are shown together.")
    add_bullet("Measured evaluation: Repetition score, distinct-n, perplexity and generation time are computed from the actual text.")
    add_bullet("Human evaluation: 1 to 5 star ratings and a manual hallucination flag, stored locally.")
    add_bullet("Honest metrics: The interface explains that perplexity measures model confidence, not quality.")
    add_bullet("Free and lightweight: One shared GPT-2 model, CPU-compatible, no API keys.")

    # =========================================================================
    # CHAPTER 4: PROBLEM ANALYSIS
    # =========================================================================
    add_h1("4. PROBLEM ANALYSIS")
    add_h2("4.1 Product Definition")
    add_body(
        "PromptCraft is a local Python web application built with Streamlit. The user types a prompt (or picks an example), "
        "chooses a generation length and one or more decoding strategies, and clicks Generate. The app runs GPT-2 once per "
        "selected strategy, computes repetition and perplexity for each output, shows the outputs side by side, and lets the "
        "user rate each one from 1 to 5 stars and flag it manually. Results, ratings and flags are saved in SQLite and "
        "summarised in an evaluation dashboard."
    )

    add_h2("4.2 Feasibility Analysis")
    feasibility_data = [
        ("Operational Feasibility", "Runs smoothly on a standard Windows laptop CPU. After downloading the ~500 MB model once, it operates 100% offline."),
        ("Economic Feasibility", "Constructed entirely with free, open-source libraries and public weights. Zero recurring API charges or token costs."),
        ("Technical Feasibility", "GPT-2 (124M) is lightweight enough for CPU RAM (<1 GB). Hugging Face model.generate() natively supports all four decoding algorithms."),
        ("Schedule Feasibility", "Development structured in 8 rigorous phases: setup, loader, decoding, metrics, UI, storage, testing, and documentation.")
    ]
    add_table_data(doc, ["Feasibility Dimension", "Analytical Assessment"], feasibility_data, caption="Table 3: Multi-Dimensional Project Feasibility Matrix")

    add_h2("4.3 Project Plan")
    plan_data = [
        ("Phase 1: Project Setup", "Configured Python 3.12 venv, pinned requirements.txt, established relative config.py paths, created sample_prompts.json.", "Verified (4/4 tests passed)"),
        ("Phase 2: GPT-2 Model Loading", "Implemented singleton cached loader with @st.cache_resource, device detection, pad token alignment, and offline cache check.", "Verified (3/3 tests passed)"),
        ("Phase 3: Decoding Engine", "Built DecodingConfig dataclass, pure top-p enforcement (top_k=0), repetition penalty, and random seed handling.", "Verified (6/6 tests passed)"),
        ("Phase 4: Quantitative Metrics", "Implemented Distinct-1/2/3, repeat n-gram rates, calibrated Repetition Score %, and prompt-masked conditional perplexity.", "Verified (9/9 tests passed)"),
        ("Phase 5: Streamlit Interface", "Created 6 specialized pages: Home, Studio, Comparison, Dashboard, History, and Methodology with Plotly charts.", "Verified in app.py"),
        ("Phase 6: SQLite Persistence", "Engineered relational schema for generations, 1–5 star ratings, hallucination flags, and SQL aggregate statistics.", "Verified (4/4 tests passed)"),
        ("Phase 7: Testing & Robustness", "Added input validation for empty prompts, context truncation (1024 cap), and measured real CPU timings.", "Verified (30/30 tests passed)"),
        ("Phase 8: Academic Documentation", "Compiled PROJECT_REPORT_SOURCE.md, architecture diagrams, viva notes, and completed final report.", "Verified & Complete")
    ]
    add_table_data(doc, ["Milestone Phase", "Implementation Scope", "Status"], plan_data, caption="Table 4: PromptCraft Eight-Phase Engineering Project Plan")

    # =========================================================================
    # CHAPTER 5: SOFTWARE REQUIREMENT ANALYSIS
    # =========================================================================
    add_h1("5. SOFTWARE REQUIREMENT ANALYSIS")
    add_h2("5.1 Introduction")
    add_body(
        "This chapter lists the technical requirements needed to run PromptCraft and the specific functional and non-functional "
        "requirements it must satisfy."
    )

    add_h2("5.2 General Description")
    add_body(
        "The system accepts a text prompt, generates continuations with a single shared GPT-2 model under four decoding rules, "
        "evaluates each continuation, stores user feedback, and presents the comparison in a dashboard."
    )

    add_h2("5.3 Hardware and Software Requirements")
    req_data = [
        ("Host Processor (CPU)", "x86_64 dual-core or quad-core processor (Intel Core i5/i7 or AMD Ryzen)."),
        ("System Memory (RAM)", "Minimum 4 GB RAM. Total application resident set size is ~850 MB."),
        ("Storage Capacity", "Minimum 1 GB free space (~500 MB for model checkpoint, ~25 MB for SQLite DB)."),
        ("Operating System", "Microsoft Windows 10/11 64-bit (tested). Linux and macOS fully supported."),
        ("Python Interpreter", "Python 3.12.4 (compatible with Python 3.10 and 3.11)."),
        ("Network Connectivity", "Internet required only during first launch to download weights; runs offline thereafter.")
    ]
    add_table_data(doc, ["Requirement Category", "Technical Specification"], req_data, caption="Table 5: Hardware and Software System Specifications")

    add_h2("5.4 Specific Requirements")
    spec_data = [
        ("Model Integrity", "Must use original pretrained GPT-2 (124M). Load once into memory and share across all four strategies."),
        ("Strategy Independence", "Greedy, Beam, Top-k, and Nucleus must execute independently with only relevant parameters exposed."),
        ("Metrics Authenticity", "Repetition score and perplexity must be computed strictly from real text. Never fabricate metrics."),
        ("Comparative UI", "Must display continuations in side-by-side columns with synchronized metric cards and Plotly charts."),
        ("Human Feedback", "Must allow 1–5 star rating and manual hallucination flagging, stored locally in SQLite."),
        ("Safety Clamping", "Must enforce max token caps (200 tokens) and left-truncate prompts exceeding 1024 context tokens.")
    ]
    add_table_data(doc, ["Functional Requirement", "Implementation Rule"], spec_data, caption="Table 6: Specific Functional Requirements Matrix")

    add_h3("Error Handling & Guardrails")
    error_data = [
        ("Empty / Whitespace Prompt", "core/decoding.py (lines 97-98)", "Raises ValueError; UI displays clear warning without crashing."),
        ("Prompt > 1024 Context Tokens", "core/decoding.py (lines 105-110)", "Safely left-truncates prompt tensor to preserve newest context and prevent index crash."),
        ("Max Tokens > 200 Cap", "core/decoding.py (line 140)", "Clamps token slider to MAX_NEW_TOKENS_CAP to protect CPU from runaway loops."),
        ("Offline / Download Failure", "core/model_loader.py (lines 95-104)", "Tries local cache first (local_files_only=True); alerts user if initial download fails."),
        ("CUDA Out of Memory", "core/model_loader.py (lines 106-113)", "Catches OutOfMemoryError and advises reducing tokens or enforcing CPU execution."),
        ("Empty / 1-Token Continuation", "core/metrics_perplexity.py (lines 86-93)", "Returns is_valid=False and NaN perplexity, preventing division-by-zero errors.")
    ]
    add_table_data(doc, ["Error Condition", "Handled In Code", "Mitigation & Recovery Behavior"], error_data, caption="Table 7: System Error Handling and Edge Case Matrix")

    # =========================================================================
    # CHAPTER 6: DESIGN
    # =========================================================================
    add_h1("6. DESIGN")
    add_h2("6.1 System Design")
    add_body(
        "The system has three layers. The interface layer (app.py and the ui/ pages) handles user input and display. "
        "The core layer (core/) holds the model loader, decoding, metrics and storage. The data layer is the pretrained "
        "GPT-2 weights (cached by Hugging Face) and a local SQLite database. The interface never calls GPT-2 directly; "
        "it always goes through core/."
    )

    # Insert Architecture Diagram Image
    if DIAGRAM_IMG_PATH.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        run_img = p_img.add_run()
        run_img.add_picture(str(DIAGRAM_IMG_PATH), width=Inches(6.3))

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(12)
        run_cap = p_cap.add_run("Figure 1: PromptCraft Layered System Architecture Decomposition (Presentation, Core Processing, and Data Storage Layers)")
        run_cap.font.name = "Times New Roman"
        run_cap.font.size = Pt(10)
        run_cap.font.bold = True
        run_cap.font.color.rgb = RGBColor(51, 65, 85)
    else:
        add_body("[FIGURE 1: Layered architecture – insert from docs/diagrams.md]")

    add_h2("6.2 Detailed Module Design")
    module_data = [
        ("config.py", "PROJECT_ROOT, MODEL_NAME, STRATEGY_COLORS, DEFAULTS", "Single source of truth for constants, boundaries, and relative paths."),
        ("app.py", "render_sidebar_navigation(), main()", "Entry point, sidebar hardware monitor (CPU/GPU), and page routing."),
        ("core/model_loader.py", "get_device(), load_model()", "Singleton cached loader (@st.cache_resource) with offline cache fallback."),
        ("core/decoding.py", "generate_greedy(), generate_beam_search(), generate_top_k(), generate_nucleus(), generate_text()", "Unified dispatcher and decoding engine; enforces pure top-p via top_k=0."),
        ("core/metrics_repetition.py", "compute_distinct_n(), compute_repeat_ngram_rate(), compute_repetition_metrics()", "Tokenizes text, extracts n-grams, computes Distinct-1/2/3 and Repetition Score %."),
        ("core/metrics_perplexity.py", "compute_conditional_perplexity()", "Autoregressive perplexity masking prompt tokens with -100."),
        ("core/storage.py", "init_db(), save_generation(), update_rating(), update_hallucination_flag(), get_aggregate_stats()", "SQLite CRUD layer managing history, 1–5 star ratings, and aggregate queries."),
        ("ui/components.py", "inject_custom_css(), create_grouped_metrics_bar_chart(), generate_tradeoff_summary()", "Reusable Plotly charts, UI badges, and data-driven trade-off synthesis."),
        ("ui/pages_*.py", "render_home_page(), render_studio_page(), render_comparison_page(), etc.", "Presentation views for all 6 pages of the dashboard application.")
    ]
    add_table_data(doc, ["Source Module", "Key Functions / Classes", "Architectural Responsibility"], module_data, caption="Table 8: Detailed Module Responsibility Inventory")

    add_h3("Relational Database Schema (SQLite: generations)")
    db_schema_data = [
        ("id", "INTEGER", "PRIMARY KEY AUTOINCREMENT", "Unique generation run identifier."),
        ("timestamp", "TEXT", "NOT NULL", "ISO-8601 UTC creation datetime."),
        ("batch_id", "TEXT", "NOT NULL", "Identifier grouping multi-strategy comparative runs."),
        ("prompt", "TEXT", "NOT NULL", "Input conditioning prompt text."),
        ("strategy", "TEXT", "NOT NULL", "Decoding strategy used (Greedy, Beam Search, Top-k, Nucleus)."),
        ("continuation", "TEXT", "NOT NULL", "Generated continuation text sliced separately from prompt."),
        ("tokens_generated", "INTEGER", "NOT NULL", "Count of newly produced BPE tokens."),
        ("generation_time_sec", "REAL", "NOT NULL", "Execution latency in seconds."),
        ("params_json", "TEXT", "NOT NULL", "Serialized JSON dictionary of hyperparameters."),
        ("repetition_score", "REAL", "NOT NULL", "Calibrated repetition score %: 100 * (1 - Distinct-3)."),
        ("distinct_1 / 2 / 3", "REAL", "NOT NULL", "Lexical diversity ratios for unigrams, bigrams, and trigrams."),
        ("perplexity", "REAL", "NULLABLE", "Conditional exponentiated cross-entropy loss under GPT-2."),
        ("user_rating", "INTEGER", "DEFAULT NULL", "Human feedback quality rating (1 to 5 stars)."),
        ("hallucination_flag", "INTEGER", "DEFAULT 0", "Manual user flag indicating questionable or unsupported content.")
    ]
    add_table_data(doc, ["Column Name", "Data Type", "Constraints", "Description"], db_schema_data, caption="Table 9: SQLite Relational Schema for the generations Table")

    add_h3("Real Project Folder Structure")
    folder_tree_text = (
        "promptcraft/\n"
        "├── app.py                     # Streamlit navigation router & hardware monitor\n"
        "├── config.py                  # Centralized constants, defaults, and relative paths\n"
        "├── requirements.txt           # Pinned compatible library versions\n"
        "├── README.md                  # Comprehensive user guide and quickstart\n"
        "├── PROGRESS.md                # Phase-by-phase development tracker and test log\n"
        "├── core/                      # NLP processing & storage layer\n"
        "│   ├── model_loader.py        # Singleton cached GPT-2 loader with device selection\n"
        "│   ├── decoding.py            # 4 decoding algorithms + unified dispatcher\n"
        "│   ├── metrics_repetition.py  # Distinct-1/2/3, repeat rates, repetition score %\n"
        "│   ├── metrics_perplexity.py  # Conditional autoregressive perplexity with prompt masking\n"
        "│   └── storage.py             # SQLite persistence: history, ratings, and flags\n"
        "├── ui/                        # Presentation layer (Streamlit frontend)\n"
        "│   ├── components.py          # Metric cards, custom CSS, Plotly charts, trade-off summarizer\n"
        "│   ├── pages_home.py          # Page 1: Academic context, architecture, project overview\n"
        "│   ├── pages_studio.py        # Page 2: Single-strategy playground & star rater\n"
        "│   ├── pages_comparison.py    # Page 3: Side-by-side 4-column benchmark & charts\n"
        "│   ├── pages_dashboard.py     # Page 4: Historical analytics & scatter plot\n"
        "│   ├── pages_history.py       # Page 5: Interactive record explorer & CSV/JSON exporter\n"
        "│   └── pages_methodology.py   # Page 6: Deep theory, mathematical formulas, limitations\n"
        "├── data/                      # Data storage\n"
        "│   ├── sample_prompts.json    # 8 curated benchmark prompts across 4 categories\n"
        "│   └── promptcraft.db         # Persistent SQLite database\n"
        "├── docs/                      # Documentation & academic reports\n"
        "│   ├── architecture.md        # Technical architecture notes\n"
        "│   ├── diagrams.md            # Official Mermaid diagrams\n"
        "│   ├── experiment_results.json# Raw benchmark results from 20 test runs\n"
        "│   ├── PROJECT_REPORT_SOURCE.md # Comprehensive 22-section technical source document\n"
        "│   └── CONCEPT_NOTES.md       # Conceptual reference and Q&A guide\n"
        "└── tests/                     # Automated test suite (30 pytest tests)\n"
        "    ├── test_setup.py          # Environment, config, and prompt schema tests\n"
        "    ├── test_model_loader.py   # Singleton reuse, device selection, eval mode\n"
        "    ├── test_decoding.py       # Determinism, beam=1, top-k=1, seeds, penalties\n"
        "    ├── test_inputs.py         # Empty prompt, context truncation, token clamping\n"
        "    ├── test_repetition.py     # Distinct-n and repetition score mathematical tests\n"
        "    ├── test_perplexity.py     # Fluent vs gibberish PPL, loop paradox\n"
        "    └── test_storage.py        # SQLite insertion, ratings, flags, aggregations"
    )
    add_code_snippet(doc, folder_tree_text, "Code Listing 1: Real Project Directory Tree and Module Organization")

    add_h2("6.3 Decoding Parameters Exposed per Strategy")
    dec_params_data = [
        ("Greedy Search", "do_sample=False, num_beams=1", "max new tokens (10–200, def 80), repetition penalty (1.0–2.0, def 1.0)", "temperature, top_k, top_p (inert on argmax); num_beams fixed to 1."),
        ("Beam Search", "do_sample=False, num_beams=N, early_stopping=True", "beam width (2–8, def 5), no-repeat n-gram size (0–5, def 0), max new tokens, repetition penalty", "temperature, top_k, top_p (stochastic sampling parameters do not apply)."),
        ("Top-k Sampling", "do_sample=True, top_k=k, top_p=1.0", "k (1–100, def 50), temperature (0.1–2.0, def 0.8), random seed (def 42), max new tokens, repetition penalty", "top_p fixed to 1.0 so truncation is governed strictly by top-k threshold."),
        ("Nucleus (Top-p)", "do_sample=True, top_p=p, top_k=0", "p (0.1–1.0, def 0.9), temperature (0.1–2.0, def 0.8), random seed (def 42), max new tokens, repetition penalty", "top_k explicitly set to 0 in code to disable HF's default top_k=50.")
    ]
    add_table_data(doc, ["Strategy", "Key Hugging Face Arguments", "Parameters Shown to User", "Hidden Parameters & Rationale"], dec_params_data, caption="Table 10: Decoding Strategy Hyperparameter Exposure and Rationale")
    add_body(
        "Top-k is set to 0 for Nucleus so that only the top-p rule applies; otherwise the library default of 50 would silently "
        "combine both. Temperature is hidden for Greedy and Beam because it has no effect when sampling is off. The default generation "
        "length is 80 new tokens with a cap of 200, to protect CPU and memory."
    )

    add_h2("6.4 Flow of One Generation")
    add_bullet("1. Input Submission: The user enters a prompt, selects strategies and clicks Generate.")
    add_bullet("2. Input Validation: Empty prompts are rejected with a warning; prompts exceeding 1024 tokens are safely left-truncated.")
    add_bullet("3. Model Acquisition: The cached GPT-2 model and tokenizer are fetched (loaded once into memory on first call).")
    add_bullet("4. Decoding Execution: For each selected strategy, generate_text() produces the continuation, recording wall-clock time and token count.")
    add_bullet("5. Metric Computation: Distinct-1/2/3, repeat rates, repetition score %, and conditional masked perplexity are computed from that exact continuation text.")
    add_bullet("6. Persistence: The record is saved to SQLite (promptcraft.db) under a shared batch_id.")
    add_bullet("7. Presentation & Feedback: Side-by-side columns display continuations with metric cards. The user rates (1–5 stars) and optionally flags outputs.")

    # =========================================================================
    # CHAPTER 7: DATA AND MODEL
    # =========================================================================
    add_h1("7. DATA AND MODEL")
    add_h2("7.1 No Training Data")
    add_body(
        "The project uses a pretrained model, so no training dataset was collected, cleaned or split. The only data are the "
        "user's prompts, the generated outputs, and the ratings and flags the user chooses to save. Fine-tuning on a small "
        "domain corpus is an optional stretch goal and was not implemented."
    )

    add_h2("7.2 The GPT-2 Model")
    add_body(
        "GPT-2 is a decoder-only Transformer released by OpenAI and trained to predict the next token. The smallest checkpoint "
        "(Hugging Face name gpt2) was used."
    )
    gpt2_spec_data = [
        ("Total Parameter Count", "124,439,808 (about 124 million parameters, verified by automated test)."),
        ("Transformer Layers (L)", "12 stacked decoder blocks."),
        ("Hidden Dimension (d_model)", "768 dimensions."),
        ("Multi-Head Attention", "12 heads (head dimension d_k = 768 / 12 = 64)."),
        ("Feed-Forward Dimension", "3072 dimensions (4 × d_model)."),
        ("Vocabulary & Tokenizer", "50,257 byte-pair-encoding (BPE) subword tokens."),
        ("Context Window Limit", "1024 tokens with learned absolute positional embeddings."),
        ("Activation Function", "GeLU (Gaussian Error Linear Unit)."),
        ("Normalization Placement", "Pre-Layer Normalization applied to sub-layer inputs."),
        ("Memory Footprint", "About 497.8 MB in float32 tensor weights.")
    ]
    add_table_data(doc, ["Architectural Property", "Verified Value"], gpt2_spec_data, caption="Table 11: Architectural Specifications of Pretrained GPT-2 (124M)")

    add_h2("7.3 Prompts Used")
    add_body(
        "Example prompts are stored in data/sample_prompts.json (story starters, product descriptions and article intros). "
        "For the experiments in Chapter 9, five varied prompts were used: a story, a product description, an article intro, "
        "a factual question and a short prompt. The exact prompt texts are in docs/experiment_results.json."
    )

    # =========================================================================
    # CHAPTER 8: METHODS
    # =========================================================================
    add_h1("8. METHODS")
    add_h2("8.1 Decoding Strategies")
    add_body(
        "At each step GPT-2 gives a probability P(x_t | x_1 ... x_(t-1)) over the vocabulary. The four strategies differ in how they use it:"
    )
    add_bullet("Greedy Search: always picks the single most probable next token: w_t = argmax P(w | x, w_<t). Fast and deterministic, but prone to repeating loops.")
    add_bullet("Beam Search: keeps the B best partial sequences at every step and finally returns the sequence with the highest overall score: max sum log P(w_t | x, w_<t). Deterministic; can still repeat and costs more per step.")
    add_bullet("Top-k Sampling: keeps only the k most probable tokens, renormalises, and samples among them. Adds variety; k is fixed regardless of how confident the model is.")
    add_bullet("Nucleus (Top-p) Sampling: keeps the smallest set of tokens whose cumulative probability reaches p, then samples from it. The set size adapts: small when the model is confident, large when it is uncertain.")
    add_body(
        "Sampling methods accept an optional random seed (torch.manual_seed) so a run can be reproduced. Greedy and Beam do not depend on a seed."
    )

    add_h2("8.2 Repetition Analysis")
    add_body(
        "The generated text is lowercased and split into words. With n-grams meaning consecutive word groups:\n"
        "distinct-n = (number of unique n-grams) / (total number of n-grams)\n"
        "Repetition Score (%) = 100 × (1 - distinct-3)"
    )
    add_body(
        "The app also reports the repeated n-gram rate for n = 2, 3, 4 (the share of n-gram occurrences that repeat an earlier one), "
        "the longest repeated phrase and the five most repeated n-grams. A higher score means more looping. Texts shorter than n words "
        "are handled without error."
    )
    add_body(
        "Worked example (by hand from the formulas): \"the cat the cat the cat\" has 6 words, 2 unique, so distinct-1 = 2/6 = 0.33. "
        "It has 5 bigrams of which 2 are unique, so distinct-2 = 0.40. It has 4 trigrams of which 2 are unique, so distinct-3 = 0.50 "
        "and the Repetition Score is 50.0%."
    )

    add_h2("8.3 Perplexity")
    add_body(
        "Perplexity is the exponential of the average negative log-likelihood GPT-2 assigns to the generated tokens, given the prompt. "
        "Prompt tokens are masked out of the loss with target label -100, so only the continuation is scored:\n"
        "PPL = exp(-1/N * sum_{t=1}^N log P(x_t | prompt, x_<t))"
    )
    add_body(
        "A low value means GPT-2 found the text predictable. It does not mean the text is coherent, true or interesting. Because GPT-2 "
        "both writes and scores the text, Greedy and Beam outputs naturally score low, and repetitive loops score especially low. "
        "For this reason perplexity is shown beside the repetition score and the human rating, never as a quality score on its own."
    )

    add_h2("8.4 Human Evaluation and Hallucination Flag")
    add_body(
        "Each output has a 1 to 5 star rating, which can be changed later, and a checkbox to flag it as questionable or unsupported. "
        "Both are stored in SQLite. The flag is a manual user judgement, not automated fact-checking."
    )

    add_h2("8.5 Comparison and Trade-off Text")
    add_body(
        "The comparison page shows the outputs side by side with metric cards (repetition %, perplexity, time, rating) and Plotly charts. "
        "The trade-off sentences are generated only from computed values in the current run (for example, which strategy had the highest "
        "repetition score), never from fixed conclusions. The dashboard aggregates stored history and shows the number of samples so that "
        "small-sample averages are not overstated."
    )

    # =========================================================================
    # CHAPTER 9: RESULTS
    # =========================================================================
    add_h1("9. RESULTS")
    add_body(
        "All figures below were produced by running the project's own code on the development machine (Windows, CPU only). "
        "Values have been extracted directly from the real test suite and docs/experiment_results.json."
    )

    add_h2("9.1 Automated Testing")
    add_body("Running python -m pytest tests\\ -v gave 30 passed in 20.33 s, with no failures or warnings.")
    test_summary_data = [
        ("test_setup.py", "4", "Pinned packages import, config constants, paths, sample-prompt schema validity."),
        ("test_model_loader.py", "3", "Device auto-detection, 124M parameter count, singleton model cache reuse."),
        ("test_decoding.py", "6", "Greedy determinism, beam width 1 equals greedy, top-k=1 equals greedy, seed reproducibility, repetition penalty effect."),
        ("test_repetition.py", "5", "Word tokenisation, hand-calculated values ground truth, unique text, looping text, short edge cases."),
        ("test_perplexity.py", "4", "Fluent text vs gibberish, repetitive-loop case paradox, empty input handling, dataclass structure."),
        ("test_storage.py", "4", "Saving records, rating validation limits 1 to 5, hallucination flag toggle, aggregate SQL statistics."),
        ("test_inputs.py", "4", "Empty prompt rejected, 1024-token prompt left-truncation, token clamping, invalid strategy name.")
    ]
    add_table_data(doc, ["Test File", "Tests", "What It Verifies"], test_summary_data, caption="Table 12: Automated Test Suite Coverage (All 30 Tests Passing)")

    add_h2("9.2 Performance on CPU")
    add_body(
        "GPT-2 loaded from the local cache in 0.54 s. This is a warm, cached load; the very first run also downloads about 500 MB. "
        "The model weights take about 497.8 MB and the Streamlit process used about 850 MB in total. Times below are for 50 new tokens."
    )
    perf_data = [
        ("Greedy Search", "47.3 tok/s", "1.06 to 1.13 s", "Fastest; single path argmax inference."),
        ("Top-k Sampling (k = 50)", "44.7 tok/s", "1.12 to 1.27 s", "Fast; truncates to 50 logits before sampling."),
        ("Nucleus (Top-p = 0.9)", "33.5 tok/s", "1.48 to 1.62 s", "Moderate; dynamic sorting and cumulative sum overhead."),
        ("Beam Search (width 5)", "30.5 tok/s", "1.64 to 2.10 s", "Slowest; tracks 5 parallel sequence paths per step.")
    ]
    add_table_data(doc, ["Strategy", "Tokens per Second", "Time for 50 Tokens", "Computational Characteristics"], perf_data, caption="Table 13: CPU Inference Performance and Latency Across Decoding Strategies")
    add_body(
        "Greedy needs one forward pass per generated token, so its cost grows linearly with output length. Beam Search does roughly "
        "B times more work per step, which is why it is the slowest here."
    )

    add_h2("9.3 Experimental Setup")
    add_body(
        "Five prompts (story, product description, article intro, factual question, short prompt) were run with all four strategies, "
        "giving 20 generations. Settings: seed 42, 50 new tokens, default strategy parameters (beam width 5, k = 50, p = 0.9, repetition_penalty = 1.0). "
        "Each output was scored for distinct-1/2/3, repetition score, perplexity and time."
    )
    add_body("The exact 5 conditioning prompts evaluated are:")
    add_bullet("Prompt 1 (Story Starter): \"Deep in the misty mountains of Eldoria, an ancient observatory slowly rotated its brass telescope toward an uncharted constellation that had appeared overnight.\"")
    add_bullet("Prompt 2 (Product Description): \"Introducing the Lumix Prism Lamp: engineered with aerospace-grade anodized aluminum and customizable biometric circadian lighting rhythms for modern workspaces.\"")
    add_bullet("Prompt 3 (Article Intro): \"The twilight bathypelagic zone remains one of Earth's least understood biomes. Autonomous submersible probes have revealed bioluminescent ecosystems thriving under immense hydrostatic pressure.\"")
    add_bullet("Prompt 4 (Factual Question): \"The capital of France is\"")
    add_bullet("Prompt 5 (Short Prompt): \"The future of artificial intelligence is\"")

    # Real 20 runs from experiment_results.json
    exp_table_data = [
        # Prompt 1
        ("P1: Story", "Greedy", "43.59%", "0.366", "0.500", "0.564", "3.52", "1.13 s", "44.4"),
        ("P1: Story", "Beam Search", "0.00%", "0.795", "0.974", "1.000", "3.32", "1.96 s", "25.5"),
        ("P1: Story", "Top-k (50)", "0.00%", "0.829", "1.000", "1.000", "10.66", "1.20 s", "41.6"),
        ("P1: Story", "Nucleus (0.9)", "0.00%", "0.711", "0.955", "1.000", "11.17", "1.53 s", "32.7"),
        # Prompt 2
        ("P2: Product", "Greedy", "64.00%", "0.333", "0.346", "0.360", "2.55", "1.11 s", "45.1"),
        ("P2: Product", "Beam Search", "36.67%", "0.594", "0.613", "0.633", "1.31", "2.05 s", "24.4"),
        ("P2: Product", "Top-k (50)", "0.00%", "0.814", "1.000", "1.000", "8.32", "1.27 s", "39.4"),
        ("P2: Product", "Nucleus (0.9)", "0.00%", "0.872", "1.000", "1.000", "18.10", "1.57 s", "31.9"),
        # Prompt 3
        ("P3: Article", "Greedy", "0.00%", "0.737", "0.973", "1.000", "3.40", "1.10 s", "45.5"),
        ("P3: Article", "Beam Search", "28.21%", "0.634", "0.675", "0.718", "3.40", "2.10 s", "23.8"),
        ("P3: Article", "Top-k (50)", "2.70%", "0.821", "0.921", "0.973", "7.85", "1.26 s", "39.7"),
        ("P3: Article", "Nucleus (0.9)", "2.50%", "0.667", "0.902", "0.975", "7.42", "1.62 s", "30.8"),
        # Prompt 4
        ("P4: Factual", "Greedy", "68.42%", "0.175", "0.256", "0.316", "2.44", "1.18 s", "42.2"),
        ("P4: Factual", "Beam Search", "85.37%", "0.140", "0.143", "0.146", "1.46", "1.78 s", "28.1"),
        ("P4: Factual", "Top-k (50)", "2.63%", "0.675", "0.949", "0.974", "9.43", "1.14 s", "43.7"),
        ("P4: Factual", "Nucleus (0.9)", "53.66%", "0.233", "0.381", "0.463", "3.06", "1.48 s", "33.8"),
        # Prompt 5
        ("P5: Short", "Greedy", "20.00%", "0.703", "0.778", "0.800", "3.80", "1.03 s", "48.7"),
        ("P5: Short", "Beam Search", "59.52%", "0.296", "0.395", "0.405", "1.81", "1.77 s", "28.3"),
        ("P5: Short", "Top-k (50)", "0.00%", "0.800", "0.977", "1.000", "7.17", "1.17 s", "42.7"),
        ("P5: Short", "Nucleus (0.9)", "0.00%", "0.744", "0.976", "1.000", "7.17", "1.50 s", "33.3")
    ]
    exp_headers = ["Prompt", "Strategy", "Rep. %", "D-1", "D-2", "D-3", "PPL", "Time", "Tok/s"]
    add_table_data(doc, exp_headers, exp_table_data, caption="Table 14: Comprehensive Experimental Benchmark Evaluation Across 20 Controlled Runs (Fixed Seed 42, max_new_tokens = 50)")

    add_h2("9.4 Observed Trade-offs")
    add_body("These are observations from one seed and 50-token outputs. They are suggestive, not general rankings.")
    obs_data = [
        ("Greedy Search", "Fast (42–49 tok/s). Collapsed into repetitive loops on 4 of 5 prompts: repeated \"It was a small telescope\" 5 times on P1, \"high-performance\" 10 times on P2, and \"is the capital of the French Republic\" endlessly on P4."),
        ("Beam Search (B=5)", "Found high sequence likelihood, but repeated phrases on open-ended prompts. On P4 it repeated \"It is the capital of France\" 7 times (repetition score 85.37%). On P2 it repeated the prompt text (36.67%). Slowest execution (24–28 tok/s)."),
        ("Top-k Sampling (k=50)", "Most consistent diversity: 0.0% repetition on 3 prompts and below 3% on the rest. Maintained natural fluency with moderate perplexities between 7.17 and 10.66."),
        ("Nucleus (Top-p=0.9)", "0.0% repetition on narrative and descriptive prompts (P1, P2, P5), but drifted into a listing loop on short factual prompt P4 (53.66% repetition). Cumulative probability mass adapted dynamically across prompts.")
    ]
    add_table_data(doc, ["Strategy", "Empirical Findings from Experimental Runs"], obs_data, caption="Table 15: Qualitative and Quantitative Trade-Off Synthesis")

    add_body(
        "Perplexity versus quality. The two lowest perplexity values in the experiment (1.31 and 1.46) belonged to looping Beam Search "
        "outputs. GPT-2 found these repetitive texts highly predictable, while a human reader would not call them good. In these runs, "
        "low perplexity went with high repetition, which supports reading perplexity as model confidence and not as quality."
    )
    add_body(
        "Note on Multi-Seed Sampling: The benchmark above uses fixed seed 42 to guarantee exact determinism and reproducibility. "
        "Multi-seed evaluation over 5 distinct seeds is an identified future extension to assess variance across stochastic generations."
    )

    add_h2("9.5 Human Ratings and Flags")
    add_body(
        "Star ratings and hallucination flags are collected through the app and stored in promptcraft.db. The database check during "
        "documentation found 2 saved generation records in promptcraft.db: a Beam Search loop (Prompt: 'hello knnichiwa watashino...', "
        "id=1) with perplexity 1.21, and a Nucleus run (Prompt: 'Deep in the misty mountains...', id=2) with perplexity 12.24. "
        "However, both saved records currently have user_rating = NULL because they were logged before manual star evaluation was assigned."
    )
    add_body(
        "Therefore, the average star rating per strategy across stored history is reported honestly as N = 0 rated samples (unrated). "
        "The interface is fully wired so that as users assign 1 to 5 stars via st.feedback('stars') in the Generation Studio or Comparison "
        "pages, the ratings are immediately persisted and aggregated in the Evaluation Dashboard."
    )
    add_body("[SCREENSHOT: dashboard.png – Aggregated historical ratings and PPL vs Repetition scatter plot]")

    # =========================================================================
    # CHAPTER 10: PROJECT LEGACY
    # =========================================================================
    add_h1("10. PROJECT LEGACY")
    add_h2("10.1 Current Status")
    add_body(
        "The project is implemented and tested. The application loads GPT-2 once, generates with all four decoding strategies, "
        "computes repetition and perplexity from the real output, stores ratings and flags locally, and shows the comparison in a "
        "six-page dashboard. All 30 automated tests pass. Optional fine-tuning was not attempted."
    )

    add_h2("10.2 Limitations and Areas of Concern")
    add_bullet("Small model: GPT-2 (124M) often drifts off topic and can state false facts, so outputs are not reliable.")
    add_bullet("Perplexity bias: GPT-2 scores its own outputs, so deterministic and repetitive text looks falsely good. Perplexity is not a quality or coherence measure.")
    add_bullet("Simple repetition metric: The score is based on distinct trigrams, which is noisy for outputs of only 50 tokens.")
    add_bullet("Small experiment: The comparison uses 5 prompts, one seed and short outputs, so results are observations and not statistical proof.")
    add_bullet("Ratings: Ratings come from a single local user and a small number of samples, so averages are indicative only.")
    add_bullet("No fact-checking: The hallucination flag is manual. The app does not verify any statement.")

    add_h2("10.3 Lessons Learnt")
    add_bullet("Metrics need context: One number, especially perplexity, can mislead; several complementary measures give a fairer picture.")
    add_bullet("Decoding matters as much as the model: The same GPT-2 produced loops or varied text depending only on the strategy.")
    add_bullet("Control parameters carefully: Setting top_k=0 for Nucleus, and hiding irrelevant sliders, avoids silently mixing strategies.")
    add_bullet("Test before trusting: Writing tests for each module and checking metrics against hand-worked examples caught errors early.")

    add_h2("10.4 Future Improvements")
    add_bullet("Fine-tune GPT-2 on a small domain corpus (optional stretch goal).")
    add_bullet("Repeat experiments over many prompts and seeds and report means and confidence intervals.")
    add_bullet("Add reference-free diversity and quality metrics such as MAUVE, and a separate scoring model to reduce self-evaluation bias.")
    add_bullet("Try larger GPT-2 variants where hardware allows.")
    add_bullet("Deploy a CPU demo on Hugging Face Spaces or Streamlit Community Cloud.")

    # =========================================================================
    # CHAPTER 11: USER MANUAL
    # =========================================================================
    add_h1("11. USER MANUAL")
    add_h2("11.1 Running the Project Locally")
    add_body("Install Python 3.10 or newer (3.12.4 was used) and open PowerShell in the project folder.")
    add_body("Create and activate a virtual environment, then install dependencies:")
    install_snippet = (
        "cd promptcraft\n"
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "python -m pip install -r requirements.txt"
    )
    add_code_snippet(doc, install_snippet, "Commands: Environment Setup and Dependency Installation")

    add_body("Start the application:")
    start_snippet = "python -m streamlit run app.py"
    add_code_snippet(doc, start_snippet, "Command: Launching PromptCraft Streamlit Dashboard")

    add_body(
        "Open http://localhost:8501 in the browser if it does not open automatically. The first run downloads GPT-2 "
        "(about 500 MB, internet needed once); later runs work offline."
    )
    add_body("To run the automated tests:")
    test_snippet = "python -m pytest tests\\ -v"
    add_code_snippet(doc, test_snippet, "Command: Running Automated Pytest Suite")
    add_body("Press Ctrl+C in the terminal to stop the application.")

    add_h2("11.2 Using the Dashboard")
    add_bullet("Home: Overview of the project, architecture specifications, and key NLP concepts.")
    add_bullet("Generation Studio: Enter a prompt or pick an example, set the length, choose strategies, adjust their parameters, then click Generate. Click Regenerate for a new sample.")
    add_bullet("Decoding Comparison: Read the outputs side by side with repetition, perplexity, time and rating for each strategy.")
    add_bullet("Evaluation Dashboard: See charts and averages aggregated over all saved generations, with sample counts.")
    add_bullet("History: Browse past generations, change ratings and flags, and export database to CSV or JSON.")
    add_bullet("Methodology: Read how GPT-2, the decoding strategies and the metrics work.")

    add_h2("11.3 Interpreting the Output")
    add_bullet("Repetition score (%): Higher means more repeated phrases. Near 0% means varied text.")
    add_bullet("Perplexity: Lower means GPT-2 found the text more predictable. It is not a quality score; very low values often mean looping text.")
    add_bullet("Star rating: Your own judgement of overall quality, from 1 to 5 stars.")
    add_bullet("Flag: Tick it if a statement looks false or unsupported. This is a manual note only.")
    add_body(
        "[SCREENSHOT: home.png]  [SCREENSHOT: studio_generation.png]  [SCREENSHOT: comparison.png]  "
        "[SCREENSHOT: dashboard.png]  [SCREENSHOT: history.png]  [SCREENSHOT: methodology.png]"
    )

    # =========================================================================
    # CHAPTER 12: SOURCE CODE / SYSTEM SNAPSHOTS
    # =========================================================================
    add_h1("12. SOURCE CODE / SYSTEM SNAPSHOTS")
    add_body(
        "Key implementation snippets from the real project files are provided below, each illustrating the core "
        "algorithmic and architectural logic."
    )

    add_h2("12.1 Decoding Strategies (core/decoding.py)")
    dec_snippet = (
        "# 1. Greedy Search (deterministic, num_beams=1)\n"
        "output_ids = model.generate(\n"
        "    input_ids=input_ids, attention_mask=attention_mask,\n"
        "    max_new_tokens=capped_tokens, do_sample=False, num_beams=1,\n"
        "    repetition_penalty=float(cfg.repetition_penalty),\n"
        "    pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id\n"
        ")\n\n"
        "# 2. Beam Search (deterministic, width=N, early_stopping=True)\n"
        "output_ids = model.generate(\n"
        "    input_ids=input_ids, attention_mask=attention_mask,\n"
        "    max_new_tokens=capped_tokens, do_sample=False, num_beams=cfg.num_beams,\n"
        "    early_stopping=True, no_repeat_ngram_size=cfg.no_repeat_ngram_size,\n"
        "    repetition_penalty=float(cfg.repetition_penalty),\n"
        "    pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id\n"
        ")\n\n"
        "# 3. Top-k Sampling (stochastic, k=K, seed reproducibility)\n"
        "if cfg.random_seed is not None:\n"
        "    torch.manual_seed(int(cfg.random_seed))\n"
        "output_ids = model.generate(\n"
        "    input_ids=input_ids, attention_mask=attention_mask,\n"
        "    max_new_tokens=capped_tokens, do_sample=True, top_k=cfg.top_k, top_p=1.0,\n"
        "    temperature=float(cfg.temperature), repetition_penalty=float(cfg.repetition_penalty),\n"
        "    pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id\n"
        ")\n\n"
        "# 4. Nucleus Sampling (stochastic, pure top-p, top_k=0)\n"
        "if cfg.random_seed is not None:\n"
        "    torch.manual_seed(int(cfg.random_seed))\n"
        "output_ids = model.generate(\n"
        "    input_ids=input_ids, attention_mask=attention_mask,\n"
        "    max_new_tokens=capped_tokens, do_sample=True, top_p=cfg.top_p, top_k=0,\n"
        "    temperature=float(cfg.temperature), repetition_penalty=float(cfg.repetition_penalty),\n"
        "    pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id\n"
        ")"
    )
    add_code_snippet(doc, dec_snippet, "Code Listing 2: The Four Decoding Strategy Implementations in core/decoding.py")

    add_h2("12.2 Repetition Metric (core/metrics_repetition.py)")
    rep_snippet = (
        "def compute_distinct_n(words: List[str], n: int) -> float:\n"
        "    ngrams = get_ngrams(words, n)\n"
        "    if not ngrams:\n"
        "        return 1.0\n"
        "    return len(set(ngrams)) / len(ngrams)\n\n"
        "# Repetition score % based on Distinct-3 (calibrated phrase-level repetition):\n"
        "repetition_score = max(0.0, min(100.0, 100.0 * (1.0 - d3)))"
    )
    add_code_snippet(doc, rep_snippet, "Code Listing 3: Distinct-n Calculation and Repetition Score Formula in core/metrics_repetition.py")

    add_h2("12.3 Perplexity (core/metrics_perplexity.py)")
    ppl_snippet = (
        "# Target labels: mask prompt tokens with -100 so CrossEntropyLoss ignores them\n"
        "target_ids = input_ids.clone()\n"
        "target_ids[:, :prompt_len] = -100\n\n"
        "with torch.inference_mode():\n"
        "    outputs = model(input_ids=input_ids.to(device), labels=target_ids.to(device))\n"
        "    loss = outputs.loss.item()\n\n"
        "# Perplexity is the exponential of conditional mean NLL loss:\n"
        "ppl = math.exp(loss)"
    )
    add_code_snippet(doc, ppl_snippet, "Code Listing 4: Prompt Token Masking and Conditional Perplexity Evaluation in core/metrics_perplexity.py")

    add_h2("12.4 Single Model Loading (core/model_loader.py)")
    loader_snippet = (
        "def get_device() -> torch.device:\n"
        "    if torch.cuda.is_available():\n"
        "        return torch.device('cuda')\n"
        "    return torch.device('cpu')\n\n"
        "@st.cache_resource(show_spinner=\"Loading GPT-2 model (124M parameters)...\")\n"
        "def _load_model_cached(model_name: str):\n"
        "    device = get_device()\n"
        "    model, tokenizer = _fetch_tokenizer_and_model(model_name)\n"
        "    tokenizer.pad_token = tokenizer.eos_token\n"
        "    model.config.pad_token_id = model.config.eos_token_id\n"
        "    model.eval()\n"
        "    for param in model.parameters():\n"
        "        param.requires_grad = False\n"
        "    model.to(device)\n"
        "    return model, tokenizer, device"
    )
    add_code_snippet(doc, loader_snippet, "Code Listing 5: Device Auto-Detection and Singleton Cached Model Loading in core/model_loader.py")

    add_h2("12.5 Storage Schema (core/storage.py)")
    storage_snippet = (
        "CREATE TABLE IF NOT EXISTS generations (\n"
        "    id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
        "    timestamp TEXT NOT NULL,\n"
        "    batch_id TEXT NOT NULL,\n"
        "    prompt TEXT NOT NULL,\n"
        "    strategy TEXT NOT NULL,\n"
        "    continuation TEXT NOT NULL,\n"
        "    tokens_generated INTEGER NOT NULL,\n"
        "    generation_time_sec REAL NOT NULL,\n"
        "    params_json TEXT NOT NULL,\n"
        "    repetition_score REAL NOT NULL,\n"
        "    distinct_1 REAL NOT NULL,\n"
        "    distinct_2 REAL NOT NULL,\n"
        "    distinct_3 REAL NOT NULL,\n"
        "    repeat_rate_2 REAL NOT NULL,\n"
        "    repeat_rate_3 REAL NOT NULL,\n"
        "    repeat_rate_4 REAL NOT NULL,\n"
        "    longest_phrase TEXT DEFAULT '',\n"
        "    longest_phrase_len INTEGER DEFAULT 0,\n"
        "    perplexity REAL,\n"
        "    loss REAL,\n"
        "    user_rating INTEGER DEFAULT NULL,\n"
        "    hallucination_flag INTEGER DEFAULT 0\n"
        ");"
    )
    add_code_snippet(doc, storage_snippet, "Code Listing 6: SQLite Relational Schema Definition in core/storage.py")

    add_h2("12.6 System Snapshots")
    add_body(
        "[SCREENSHOT: studio_generation.png – four outputs generated for one prompt]\n"
        "[SCREENSHOT: comparison.png – side-by-side outputs with metric cards]\n"
        "[SCREENSHOT: dashboard.png – comparison charts]\n"
        "[SCREENSHOT: pytest_output.png – terminal showing 30 passed]"
    )

    # =========================================================================
    # CHAPTER 13: BIBLIOGRAPHY
    # =========================================================================
    add_h1("13. BIBLIOGRAPHY")
    bib_entries = [
        "[1] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever, \"Language Models are Unsupervised Multitask Learners\", OpenAI technical report, 2019.",
        "[2] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, I. Polosukhin, \"Attention Is All You Need\", Advances in Neural Information Processing Systems (NeurIPS), 2017.",
        "[3] A. Holtzman, J. Buys, L. Du, M. Forbes, Y. Choi, \"The Curious Case of Neural Text Degeneration\", International Conference on Learning Representations (ICLR), 2020.",
        "[4] A. Fan, M. Lewis, Y. Dauphin, \"Hierarchical Neural Story Generation\", Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL), 2018.",
        "[5] S. Welleck, I. Kulikov, S. Roller, E. Dinan, K. Cho, J. Weston, \"Neural Text Generation with Unlikelihood Training\", International Conference on Learning Representations (ICLR), 2020.",
        "[6] J. Li, M. Galley, C. Brockett, J. Gao, B. Dolan, \"A Diversity-Promoting Objective Function for Neural Conversation Models\", Proceedings of NAACL-HLT, 2016.",
        "[7] R. Sennrich, B. Haddow, A. Birch, \"Neural Machine Translation of Rare Words with Subword Units\", Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL), 2016.",
        "[8] T. Wolf et al., \"Transformers: State-of-the-Art Natural Language Processing\", Proceedings of EMNLP (System Demonstrations), 2020.",
        "[9] A. Paszke et al., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library\", Advances in Neural Information Processing Systems (NeurIPS), 2019.",
        "[10] K. Pillutla, S. Swayamdipta, R. Zellers, J. Choi, Y. Choi, Z. Harchaoui, \"MAUVE: Measuring the Gap Between Neural Text and Human Text using Divergence Frontiers\", Advances in Neural Information Processing Systems (NeurIPS), 2021."
    ]
    for b in bib_entries:
        add_body(b)

    # Add Running Footer
    add_footer(doc)

    # Save final document
    doc.save(str(OUTPUT_DOCX_PATH))
    print(f"Successfully compiled final report to: {OUTPUT_DOCX_PATH}")
    print(f"File size: {os.path.getsize(str(OUTPUT_DOCX_PATH))} bytes")


if __name__ == "__main__":
    build_final_report()
