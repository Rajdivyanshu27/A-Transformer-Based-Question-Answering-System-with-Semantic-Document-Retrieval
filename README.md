# A Transformer-Based Question Answering System with Semantic Document Retrieval

An evidence-grounded extractive Question Answering (**QA-Retriever**) system built with **Sentence-BERT (`all-MiniLM-L6-v2`) + FAISS** for semantic passage retrieval and **BERT (`deepset/bert-base-cased-squad2`)** for answer-span extraction and no-answer abstention, alongside **BM25** and **TF-IDF** lexical retrieval baselines.

Developed for **Intelligent Model Design Using AI (Milestones 1 & 2)** — Bennett University.

---

## Key Features

- **Multi-Format Document Ingestion (`src/extraction.py`, `src/preprocessing.py`, `src/chunking.py`)**
  - Extracts text from **PDF** (`PyMuPDF`, with automatic **Windows OCR / Tesseract** fallback for scanned image-only PDFs), **DOCX** (`python-docx`), and **TXT**.
  - Repairs line-break hyphenation, normalizes Unicode and whitespace, strips repeated PDF headers/footers across pages, and preserves stop words, numbers, dates, and `original_text`.
  - Splits documents into sentence-aware overlapping passages (~`150` words, `30`-word overlap) with full source provenance (`passage_id`, document name, page range, section) and tokenizer budget validation (`validate_chunk_tokens`).
- **Semantic Retrieval & Lexical Baselines (`src/retrieval.py`)**
  - **Semantic Retriever (Primary):** `sentence-transformers/all-MiniLM-L6-v2` bi-encoder embeddings stored in **FAISS (`IndexFlatIP`)** with token-bounded sub-windowing (`256` max tokens).
  - **Lexical Baselines:** **BM25 (`rank-bm25`)** primary baseline and **TF-IDF (`scikit-learn`)** secondary baseline for controlled comparison.
- **Extractive BERT Reader & Abstention (`src/reader.py`, `src/pipeline.py`)**
  - Uses **`deepset/bert-base-cased-squad2`** with `384`-token sliding windows (`128`-token stride) to extract exact answer spans.
  - Computes `margin = span_score - [CLS]_null_score` against a configurable threshold (default `-6.9`, or validation-tuned) plus `min_dense_score = 0.20` for SBERT noise filtering to return **"No Answer Found"** when evidence is insufficient.
- **Fine-Tuning Pipeline (`src/train_qa.py`)**
  - Fine-tunes `bert-base-cased` on **SQuAD 2.0** or **SQuAD 1.1** using article-level train/validation splitting and automatic CUDA/`fp16` support.
- **Evaluation, Failure Taxonomy & Reporting (`src/evaluate.py`, `src/cli.py`)**
  - Evaluates `Recall@1/3/5`, `MRR` (with 95% bootstrap CIs), `Exact Match (EM)`, `token-level F1`, SQuAD `HasAns`/`NoAns`, no-answer precision/recall/false-answer rate, retrieval vs. reader latency (excluding model loading), separate indexing time, and a 5-category failure breakdown (`retrieval_miss`, `wrong_span`, `missing_evidence`, `ambiguity`, `text_extraction_error`).
  - Generates `results/evaluation_report.md` and `results/implementation_log.json` via `python -m src.cli report`.
- **Interactive Web App (`app.py`)**
  - **QA-Retriever** Streamlit interface (**Home**, **Documents**, **Evaluation**, **Settings**) with live document indexing, side-by-side **SBERT vs. BM25** comparison, highlighted evidence passages, `original_text` traceability, and interactive **Altair** evaluation charts across all models.

---

## Project Structure

```text
├── app.py                  # Streamlit QA-Retriever web application
├── requirements.txt        # Python dependencies
├── pytest.ini              # Pytest configuration
├── .streamlit/config.toml  # Streamlit theme & server configuration
├── src/
│   ├── config.py           # Central hyperparameters & model identifiers
│   ├── models.py           # Segment, Document, and Passage dataclasses
│   ├── extraction.py       # PDF (with OCR fallback), DOCX, and TXT extraction
│   ├── preprocessing.py    # Unicode/whitespace cleaning & header/footer stripping
│   ├── chunking.py         # Sentence-aware overlapping chunking & token validation
│   ├── retrieval.py        # BM25, TF-IDF, and Sentence-BERT + FAISS index
│   ├── reader.py           # Extractive BERT QA reader with sliding windows
│   ├── pipeline.py         # Retrieve-then-read pipeline & abstention gate
│   ├── evaluate.py         # Metrics, threshold/k tuning, error taxonomy, reporting
│   ├── train_qa.py         # SQuAD 1.1 / 2.0 fine-tuning with article-level split
│   ├── data_prep.py        # SQuAD 1.1/2.0 & Natural Questions benchmark exporters
│   └── cli.py              # Unified CLI for indexing, tuning, eval, and reporting
└── tests/
    └── test_pipeline.py    # Unit and integration tests
```

---

## Installation & Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit web app
python -m streamlit run app.py
```

---

## CLI Usage

```powershell
# Build BM25 + FAISS index from your documents and validate chunk token budgets
python -m src.cli build path/to/your_docs
python -m src.cli validate-chunking path/to/your_docs

# Ask a single question comparing SBERT and BM25
python -m src.cli ask "How many classes are mandatory to be eligible for the exam?"

# Tune top-k and abstention threshold on a validation JSONL, then evaluate
python -m src.cli tune path/to/val.jsonl --k-candidates 1 3 5
python -m src.cli eval-retrieval path/to/test.jsonl --include-tfidf -o results/retrieval_results.json
python -m src.cli eval-qa path/to/test.jsonl --include-tfidf
python -m src.cli report

# Optional: Export SQuAD 1.1/2.0 benchmark splits or fine-tune bert-base-cased
python -m src.cli prep-squad --version 2.0 --max-articles 8
python -m src.cli train --max-train-samples 200 --max-steps 25
```

---

## Running Tests

```powershell
python -m pytest
```

---

## Team

- **Divyanshu Raj** (`S24CSEU0800`) — Group Leader
- **Dishubh Singh** (`S24CSEU0808`) — Group Member
- **Ramanjaneya Reddy** (`S24CSEU0787`) — Group Member
