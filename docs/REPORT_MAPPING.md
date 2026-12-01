# PromptCraft – Report Mapping & Student Submission Guide

This document maps every section of the comprehensive technical source document (`PROJECT_REPORT_SOURCE.md`) to the standard academic chapters of a formal university project report for **CSE472 (Deep Learning for NLP)**. It also provides a pre-submission checklist of student-provided items (screenshots, references, personal student metadata).

---

## 1. Chapter-by-Chapter Mapping Table

| Formal Report Chapter | Target Sections in `PROJECT_REPORT_SOURCE.md` | Primary Focus & Content |
| :--- | :--- | :--- |
| **Front Matter** | Title Page, Declaration, Abstract | Project title, academic context, executive abstract summarizing the four decoding algorithms and empirical trade-offs. |
| **Chapter 1: Introduction** | **Section 1:** Project Overview<br>**Section 2:** Requirement Compliance Table | Motivation, problem statement, research objective, project boundaries (in-scope vs. out-of-scope), and formal requirements matrix. |
| **Chapter 2: Literature Review & Background Theory** | **Section 4:** Background Theory<br>**Section 7:** Decoding Strategies as Implemented<br>**Section 21:** Glossary of Terms | Transformer decoder architecture (Radford et al., 2019), BPE tokenization, autoregressive modeling, mathematical formulation of Greedy, Beam Search, Top-k, and Nucleus (Top-p) sampling. |
| **Chapter 3: System Architecture & Design** | **Section 3:** Technology Stack<br>**Section 5:** System Architecture<br>**Section 10:** Database Design<br>`docs/diagrams.md` | Layered decomposition (Presentation, Business Logic, Data), folder tree, SQLite schema ERD, device management, and singleton caching pattern. |
| **Chapter 4: Implementation Details** | **Section 6:** Module-by-Module Documentation<br>**Section 8:** Evaluation Methodology as Implemented<br>**Section 9:** Human Evaluation & Hallucination Flag<br>**Section 11:** User Interface Documentation<br>**Section 12:** End-to-End Data Flow<br>**Section 13:** Error Handling & Edge Cases | Deep dive into `decoding.py`, `model_loader.py`, `metrics_repetition.py`, `metrics_perplexity.py`, `storage.py`, and Streamlit UI pages (`pages_studio.py`, `pages_comparison.py`, etc.). |
| **Chapter 5: Experimental Evaluation & Results** | **Section 14:** Testing (Automated Test Suite)<br>**Section 15:** Experimental Results (5 Benchmark Prompts)<br>**Section 16:** Performance Benchmarks | Quantitative benchmark tables across 5 distinct domains, real CPU throughput (tokens/sec), Distinct-1/2/3 scores, and PPL measurements. |
| **Chapter 6: Discussion & Critical Analysis** | **Section 8:** (Perplexity Paradox & Self-Evaluation Bias)<br>**Section 15:** Honest Trade-Off Analysis<br>**Section 17:** Challenges & Design Decisions | Detailed critique of the Perplexity Paradox (why lower PPL $\ne$ higher quality), why greedy/beam search collapse into degenerate loops, and pure top-p enforcement. |
| **Chapter 7: Limitations & Future Work** | **Section 18:** Limitations & Future Improvements | Honest self-critique: lack of fine-tuning, context window limitations (1024 tokens), CPU latency scaling, manual hallucination flagging, future contrastive decoding / speculative decoding. |
| **Chapter 8: Conclusion** | Summary of Findings & Contributions | Concluding takeaways on decoding strategy selection for open-ended creative tasks vs. structured factual tasks. |
| **Chapter 9: Viva Voce Defense Preparation** | **Section 20:** Viva Preparation (25 Q&As) | Comprehensive examiner Q&A cheat sheet tied directly to specific code lines and empirical observations. |
| **Appendices** | **Section 19:** Installation & Execution Guide<br>**Section 22:** Appendices (Config, Prompts, Requirements) | Complete environment setup, `requirements.txt`, `config.py` constants, `sample_prompts.json`, and function inventory. |

---

## 2. Student Pre-Submission Checklist

Before compiling and submitting your final PDF report to your university portal, complete the following items:

### A. Personal & Academic Metadata (Fill In)
- [ ] **Student Name:** __________________________________
- [ ] **Student ID / Roll Number:** ______________________
- [ ] **Department / Degree:** Computer Science & Engineering / B.Tech / M.Tech
- [ ] **Course Code & Title:** CSE472: Deep Learning for NLP
- [ ] **Supervisor / Instructor Name:** ___________________
- [ ] **Submission Date:** November 2026

### B. Screenshots Checklist
Run the application locally (`streamlit run app.py`) and capture high-resolution screenshots for the following figures:

| Required Screenshot ID | Suggested File Name | Location in Report | What to Capture |
| :--- | :--- | :--- | :--- |
| `[SCREENSHOT: home.png]` | `docs/screenshots/home.png` | Chapter 4 / UI Section | Landing page showing the project overview, examiner viva tips, and architecture table. |
| `[SCREENSHOT: studio_generation.png]` | `docs/screenshots/studio_generation.png` | Chapter 4 / UI Section | Generation Studio page with a generated continuation, metric cards, 5-star rating widget, and explanation card. |
| `[SCREENSHOT: comparison_side_by_side.png]` | `docs/screenshots/comparison_side_by_side.png` | Chapter 5 / Results Section | Side-by-side 4-column output cards comparing Greedy, Beam Search, Top-k, and Nucleus sampling on the same prompt. |
| `[SCREENSHOT: comparison_charts.png]` | `docs/screenshots/comparison_charts.png` | Chapter 5 / Results Section | The Plotly grouped bar chart (Repetition vs. Perplexity) and n-gram lexical diversity chart. |
| `[SCREENSHOT: dashboard_scatter.png]` | `docs/screenshots/dashboard_scatter.png` | Chapter 5 / Results Section | Evaluation Dashboard showing the global KPI cards and the Perplexity vs. Repetition scatter plot. |
| `[SCREENSHOT: history_editor.png]` | `docs/screenshots/history_editor.png` | Chapter 4 / UI Section | History page showing the database table, interactive rating editor, and CSV/JSON export buttons. |
| `[SCREENSHOT: methodology_formulas.png]` | `docs/screenshots/methodology_formulas.png` | Chapter 2 / Theory Section | Methodology page showing the mathematical formulations and pseudocode tabs. |

### C. Academic References to Cite
Ensure your formal bibliography includes the primary papers foundational to this build:
1. **GPT-2:** Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners*. OpenAI Technical Report.
2. **Top-k Sampling:** Fan, A., Lewis, M., & Dauphin, Y. (2018). *Hierarchical Neural Story Generation*. In ACL 2018.
3. **Nucleus (Top-p) Sampling:** Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). *The Curious Case of Neural Text Degeneration*. In ICLR 2020.
4. **Distinct-n Metric:** Li, J., Galley, M., Brockett, C., Gao, J., & Dolan, B. (2016). *A Diversity-Promoting Objective Function for Neural Conversation Models*. In NAACL-HLT 2016.
5. **Transformers Library:** Wolf, T., et al. (2020). *Transformers: State-of-the-Art Natural Language Processing*. In EMNLP 2020.
