"""Milestone 2 Step 6: Streamlit Document Question Answering UI."""

from __future__ import annotations

import html
import statistics
import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.chunking import validate_chunk_tokens
from src.config import (
    DEFAULT_THRESHOLD, LOCAL_FINETUNED_DIR, MAX_QUESTION_TOKENS, MAX_SEQUENCE_TOKENS,
    PRETRAINED_QA_MODEL, THRESHOLD_FILE, TOP_K,
)
from src.evaluate import (
    collect_qa_records, evaluate_qa_records, evaluate_retriever, load_questions,
    summarize_error_analysis,
)
from src.pipeline import QAPipeline, files_signature, highlight_html, load_threshold, process_uploads
from src.reader import BertReader, ReaderError
from src.retrieval import ALL_METHODS, RetrievalError, RetrievalIndex, SentenceBertEncoder

LABELS = {
    "sbert": "Semantic (Sentence-BERT)",
    "bm25": "Keyword (BM25)",
    "tfidf": "Lexical (TF-IDF)",
}

_UI_CSS = """
<style>
.stApp { background: #eef0f8; color: #1e2238; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.35rem; padding-bottom: 1.5rem; max-width: 1220px; }

/* Deep navy sidebar matching QA-Retriever mockup */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1b1d36 0%, #15172c 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"] * { color: #e2e8f0; }
[data-testid="stSidebar"] .stButton > button {
    border-radius: 10px;
    border: none;
    text-align: left;
    justify-content: flex-start;
    padding: 0.55rem 0.9rem;
    font-weight: 500;
    background: transparent;
    color: #cbd5e1;
    transition: all 0.15s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255, 255, 255, 0.08);
    color: #ffffff;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #4f46e5 0%, #7c3aed 100%);
    color: #ffffff;
    box-shadow: 0 6px 18px rgba(91, 92, 230, 0.35);
}

.qa-brand { text-align: center; padding: 0.4rem 0 0.85rem 0; }
.qa-brand-title { font-size: 1.32rem; font-weight: 700; color: #ffffff; margin: 0.35rem 0 0.1rem 0; }
.qa-brand-sub { font-size: 0.8rem; color: #94a3b8; margin: 0; }
.qa-bot-footer { text-align: center; padding-top: 1.4rem; }
.qa-bot-caption { font-size: 0.82rem; font-style: italic; color: #cbd5e1; margin-top: 0.25rem; }

/* Hero banner */
.qa-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: linear-gradient(115deg, #dfe6ff 0%, #ede7ff 55%, #e1ebff 100%);
    border: 1px solid #d7dcf8;
    border-radius: 16px;
    padding: 1.15rem 1.6rem;
    margin-bottom: 1rem;
    box-shadow: 0 6px 20px rgba(79, 70, 229, 0.07);
}
.qa-hero-left { display: flex; align-items: center; gap: 1rem; }
.qa-hero-star { font-size: 1.8rem; color: #f59e0b; line-height: 1; }
.qa-hero h1 { font-size: 1.75rem; font-weight: 700; color: #1e2238; margin: 0; letter-spacing: -0.02em; }
.qa-hero p { font-size: 0.98rem; color: #475569; margin: 0.25rem 0 0 0; }

/* White surface cards */
.qa-card {
    background: #ffffff;
    border: 1px solid #e2e6f3;
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 4px 16px rgba(30, 34, 56, 0.04);
    margin-bottom: 0.9rem;
}
.qa-card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.75rem;
}
.qa-card-title { font-size: 1.08rem; font-weight: 700; color: #1e2238; margin: 0; }
.qa-top-badge {
    background: #eef0ff;
    color: #4f46e5;
    border: 1px solid #d7dcf8;
    border-radius: 999px;
    padding: 0.18rem 0.7rem;
    font-size: 0.78rem;
    font-weight: 600;
}

/* Retrieved document item */
.qa-doc-item {
    display: flex;
    gap: 0.75rem;
    background: #f8f9fe;
    border: 1px solid #e7eaf6;
    border-radius: 11px;
    padding: 0.75rem 0.85rem;
    margin-bottom: 0.65rem;
}
.qa-rank-circle {
    flex-shrink: 0;
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: #5b5ce6;
    color: #ffffff;
    font-weight: 700;
    font-size: 0.8rem;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
}
.qa-doc-body { flex: 1; min-width: 0; }
.qa-doc-top { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; margin-bottom: 0.25rem; }
.qa-doc-name { font-weight: 700; font-size: 0.92rem; color: #1e2238; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.qa-score-pill {
    flex-shrink: 0;
    background: #dcfce7;
    color: #166534;
    border: 1px solid #bbf7d0;
    border-radius: 999px;
    padding: 0.1rem 0.55rem;
    font-size: 0.74rem;
    font-weight: 600;
}
.qa-doc-snippet { font-size: 0.83rem; color: #475569; line-height: 1.45; }

/* Answer panel */
.qa-ans-panel {
    background: #ffffff;
    border: 1px solid #d5eee0;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 16px rgba(30, 34, 56, 0.04);
    margin-bottom: 0.75rem;
}
.qa-ans-panel.abstain { border-color: #fde68a; }
.qa-ans-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: linear-gradient(90deg, #dcfce7 0%, #ecfdf5 100%);
    padding: 0.75rem 1.1rem;
    border-bottom: 1px solid #d1fae5;
}
.qa-ans-panel.abstain .qa-ans-head {
    background: linear-gradient(90deg, #fef3c7 0%, #fffbeb 100%);
    border-bottom-color: #fde68a;
}
.qa-ans-title { display: flex; align-items: center; gap: 0.55rem; font-size: 1.1rem; font-weight: 700; color: #14532d; }
.qa-ans-panel.abstain .qa-ans-title { color: #78350f; }
.qa-check-dot {
    width: 24px; height: 24px; border-radius: 50%; background: #16a34a; color: #fff;
    display: inline-flex; align-items: center; justify-content: center; font-size: 0.85rem; font-weight: 700;
}
.qa-ans-panel.abstain .qa-check-dot { background: #d97706; }
.qa-ans-body { padding: 1rem 1.15rem; color: #1e293b; font-size: 0.98rem; line-height: 1.65; }
.qa-ans-main { font-size: 1.12rem; font-weight: 600; color: #0f172a; margin-bottom: 0.75rem; }
.qa-sources-title { font-size: 0.85rem; font-weight: 700; color: #334155; margin: 0.65rem 0 0.4rem 0; }
.qa-source-pills { display: flex; flex-wrap: wrap; gap: 0.45rem; }
.qa-source-pill {
    background: #f1f3ff;
    color: #3730a3;
    border: 1px solid #d7dcf8;
    border-radius: 999px;
    padding: 0.22rem 0.7rem;
    font-size: 0.78rem;
    font-weight: 500;
}
.qa-meta-line { font-size: 0.78rem; color: #64748b; margin-top: 0.65rem; }

/* Bottom feature strip */
.qa-footer-strip {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    background: #ffffff;
    border: 1px solid #e2e6f3;
    border-radius: 14px;
    padding: 0.8rem 1.2rem;
    margin-top: 0.5rem;
    box-shadow: 0 4px 14px rgba(30, 34, 56, 0.03);
}
.qa-feat { display: flex; align-items: center; justify-content: center; gap: 0.6rem; font-size: 0.86rem; color: #334155; }
.qa-feat strong { color: #1e2238; display: block; font-size: 0.88rem; }
.qa-feat span { color: #64748b; font-size: 0.78rem; }

/* Primary search button */
div[data-testid="stForm"] .stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #4f46e5 0%, #6366f1 100%);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    height: 44px;
}
</style>
"""


@st.cache_resource(show_spinner="Loading Sentence-BERT encoder...")
def get_encoder() -> SentenceBertEncoder:
    return SentenceBertEncoder()


@st.cache_resource(show_spinner="Loading BERT QA reader...")
def get_reader(model_name: str) -> BertReader:
    return BertReader(model_name=model_name)


def plain(text: str) -> None:
    st.html(f'<div style="white-space:pre-wrap;line-height:1.55;font-size:0.88rem;color:#334155">{html.escape(text)}</div>')


def _format_score(method: str, score: float) -> str:
    return f"Score: {score:.2f}" if method != "bm25" else f"BM25: {score:.2f}"


def _render_retrieved_column(result) -> None:
    cands = result.candidates
    cards_html = []
    for cand in cands:
        p = cand.retrieved.passage
        snippet = p.text if len(p.text) <= 135 else p.text[:132].rstrip() + "..."
        meta = f"Page {p.page_label}" + (f" · {p.section}" if p.section else "")
        cards_html.append(
            f'<div class="qa-doc-item">'
            f'  <div class="qa-rank-circle">{cand.retrieved.rank}</div>'
            f'  <div class="qa-doc-body">'
            f'    <div class="qa-doc-top">'
            f'      <span class="qa-doc-name">{html.escape(p.document_name)}</span>'
            f'      <span class="qa-score-pill">{_format_score(result.method, cand.retrieved.score)}</span>'
            f'    </div>'
            f'    <div class="qa-doc-snippet"><em>{html.escape(meta)}</em> — ... {html.escape(snippet)}</div>'
            f'  </div>'
            f'</div>'
        )
    inner = "".join(cards_html) or '<div class="qa-doc-snippet">No matching passages found.</div>'
    st.html(
        f'<div class="qa-card">'
        f'  <div class="qa-card-head">'
        f'    <span class="qa-card-title">Retrieved Documents</span>'
        f'    <span class="qa-top-badge">Top {len(cands)} Result{"s" if len(cands) != 1 else ""}</span>'
        f'  </div>'
        f'  {inner}'
        f'</div>'
    )


def _render_answer_column(result) -> None:
    if result.answered:
        passage = result.best.retrieved.passage
        span = result.best.span
        source_pills = []
        seen_docs = set()
        for cand in result.candidates:
            p = cand.retrieved.passage
            if p.document_name not in seen_docs:
                seen_docs.add(p.document_name)
                label = f"{p.document_name} (p. {p.page_label})" if p.page_start else p.document_name
                source_pills.append(f'<span class="qa-source-pill">{html.escape(label)}</span>')

        st.html(
            f'<div class="qa-ans-panel">'
            f'  <div class="qa-ans-head">'
            f'    <div class="qa-ans-title"><span class="qa-check-dot">✓</span> Answer</div>'
            f'    <span class="qa-top-badge">{html.escape(LABELS[result.method])}</span>'
            f'  </div>'
            f'  <div class="qa-ans-body">'
            f'    <div class="qa-ans-main">{html.escape(result.answer)}</div>'
            f'    <div style="font-size:0.88rem;color:#475569;">'
            f'      Extracted from <strong>{html.escape(passage.document_name)}</strong>'
            f'      (page {html.escape(passage.page_label)}'
            f'{f", {html.escape(passage.section)}" if passage.section else ""}).'
            f'    </div>'
            f'    <div class="qa-sources-title">Sources</div>'
            f'    <div class="qa-source-pills">{"".join(source_pills)}</div>'
            f'    <div class="qa-meta-line">'
            f'      Margin {span.margin:.2f} &gt; threshold {result.threshold:.2f} · '
            f'      {result.latency_ms:.0f} ms (retrieval {result.retrieval_ms:.1f} ms, reader {result.reader_ms:.0f} ms)'
            f'    </div>'
            f'  </div>'
            f'</div>'
        )
        with st.expander("Highlighted supporting passage"):
            st.html(highlight_html(passage.text, span.start, span.end))
        if passage.original_text:
            with st.expander("Original extracted source text"):
                plain(passage.original_text)
    else:
        margin_txt = f"{result.best.span.margin:.2f}" if result.best else "n/a"
        cand_hint = (
            f'<div style="font-size:0.84rem;color:#64748b;margin-top:0.35rem;">'
            f'Best below-threshold candidate: <em>{html.escape(result.best.span.text)}</em></div>'
            if result.best and result.best.span.text else ""
        )
        st.html(
            f'<div class="qa-ans-panel abstain">'
            f'  <div class="qa-ans-head">'
            f'    <div class="qa-ans-title"><span class="qa-check-dot">!</span> No Answer Found</div>'
            f'    <span class="qa-top-badge">{html.escape(LABELS[result.method])}</span>'
            f'  </div>'
            f'  <div class="qa-ans-body">'
            f'    The retrieved passages do not provide enough evidence above the abstention threshold.'
            f'    {cand_hint}'
            f'    <div class="qa-meta-line">'
            f'      Margin {margin_txt} &le; threshold {result.threshold:.2f} · {result.latency_ms:.0f} ms'
            f'    </div>'
            f'  </div>'
            f'</div>'
        )


_CHART_COLORS = ["#5b5ce6", "#10b981", "#f59e0b", "#ec4899", "#06b6d4"]


def _pipeline_label(method: str, reader_model: str) -> str:
    short_reader = reader_model.split("/")[-1]
    if method == "sbert":
        return f"SBERT (all-MiniLM-L6-v2) + {short_reader}"
    return f"{method.upper()} + {short_reader}"


def render_evaluation_tab(
    index: RetrievalIndex,
    state: dict,
    reader_model: str,
    available_models: list[str],
    top_k: int,
    threshold: float,
) -> None:
    """Evaluate whichever documents are currently indexed in the session, with charts across transformers."""
    passages = index.passages
    doc_names = sorted({p.document_name for p in passages})
    idx_s = index.manifest.get("indexing_seconds", {})

    st.subheader("Corpus & Transformer Token Diagnostics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", len(doc_names))
    c2.metric("Passages", len(passages))
    c3.metric("BM25 Index Time", f"{idx_s.get('bm25', 0):.3f}s")
    c4.metric("SBERT + FAISS Time", f"{idx_s.get('sbert', 0):.3f}s")

    enc = get_encoder()
    reader = get_reader(reader_model)
    tok_stats = validate_chunk_tokens(
        passages,
        enc.count_tokens,
        enc.max_tokens,
        lambda t: len(reader._tokenizer(t, add_special_tokens=False)["input_ids"]),
        MAX_SEQUENCE_TOKENS,
        MAX_QUESTION_TOKENS,
    )
    emb_stats = tok_stats["embedding_tokens"]
    bert_stats = tok_stats["reader_tokens"]
    st.caption(
        f"Words (min/mean/max): {tok_stats['word_count']['min']}/"
        f"{tok_stats['word_count']['mean']}/{tok_stats['word_count']['max']} | "
        f"SBERT tokens max: {emb_stats['max']}/{emb_stats['budget']} (over={emb_stats['exceeding_budget']}) | "
        f"BERT tokens max: {bert_stats['max']}/{bert_stats['budget']} (over={bert_stats['exceeding_budget']})"
    )

    # Chart 1 & 2: Transformer token usage per passage & offline indexing comparison
    tok_rows = []
    for idx_p, p in enumerate(passages[:40], start=1):
        label = f"P{idx_p}"
        tok_rows.append({"Passage": label, "Transformer": "SBERT (all-MiniLM-L6-v2)", "Tokens": enc.count_tokens(p.text)})
        tok_rows.append({
            "Passage": label,
            "Transformer": f"BERT Reader ({reader_model.split('/')[-1]})",
            "Tokens": len(reader._tokenizer(p.text, add_special_tokens=False)["input_ids"]),
        })
    tok_df = pd.DataFrame(tok_rows)
    idx_df = pd.DataFrame([
        {"Stage": "BM25 (Lexical)", "Time (ms)": round(float(idx_s.get("bm25", 0.0)) * 1000.0, 2)},
        {"Stage": "Sentence-BERT (all-MiniLM-L6-v2 + FAISS)", "Time (ms)": round(float(idx_s.get("sbert", 0.0)) * 1000.0, 2)},
    ])

    ch_col1, ch_col2 = st.columns([1.45, 1], gap="medium")
    with ch_col1:
        bars = alt.Chart(tok_df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Passage:N", sort=None, title="Passages (first 40)"),
            y=alt.Y("Tokens:Q", title="Token Count"),
            color=alt.Color("Transformer:N", scale=alt.Scale(range=["#5b5ce6", "#10b981"])),
            xOffset="Transformer:N",
            tooltip=["Passage", "Transformer", "Tokens"],
        )
        sbert_rule = alt.Chart(pd.DataFrame([{"Limit": emb_stats["budget"]}])).mark_rule(
            color="#6366f1", strokeDash=[5, 4], strokeWidth=1.5,
        ).encode(y="Limit:Q")
        bert_rule = alt.Chart(pd.DataFrame([{"Limit": bert_stats["budget"]}])).mark_rule(
            color="#ef4444", strokeDash=[5, 4], strokeWidth=1.5,
        ).encode(y="Limit:Q")
        st.altair_chart(
            (bars + sbert_rule + bert_rule).properties(height=260, title="Token Usage Across Transformers vs. Budgets"),
            width="stretch",
        )
    with ch_col2:
        idx_chart = alt.Chart(idx_df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48).encode(
            x=alt.X("Stage:N", sort=None, title=None, axis=alt.Axis(labelAngle=-10)),
            y=alt.Y("Time (ms):Q", title="Indexing Time (ms)"),
            color=alt.Color("Stage:N", legend=None, scale=alt.Scale(range=["#f59e0b", "#5b5ce6"])),
            tooltip=["Stage", "Time (ms)"],
        ).properties(height=260, title="Offline Indexing Cost")
        st.altair_chart(idx_chart, width="stretch")

    doc_rows = []
    for name in doc_names:
        sub = [p for p in passages if p.document_name == name]
        pages = [p for p in sub if p.page_start is not None]
        page_span = (
            f"{min(p.page_start for p in pages)}-{max(p.page_end or p.page_start for p in pages)}"
            if pages else "n/a"
        )
        doc_rows.append({
            "Document": name,
            "Passages": len(sub),
            "Total Words": sum(p.word_count for p in sub),
            "Avg Words": round(statistics.mean(p.word_count for p in sub), 1),
            "Pages": page_span,
            "Sections": len({p.section for p in sub if p.section}),
        })
    st.dataframe(pd.DataFrame(doc_rows), width="stretch", hide_index=True)

    st.subheader("Live Retriever & Transformer Comparison")
    asked_default = "\n".join(state.get("asked_questions", []))
    batch_text = st.text_area(
        "Questions to benchmark across BM25, Sentence-BERT (all-MiniLM-L6-v2), and TF-IDF + BERT Reader(s) (one per line)",
        value=asked_default,
        height=100,
        placeholder="Ask questions on Home or paste questions here, one per line...",
    )
    if st.button("Compare All Pipelines on Questions", type="primary", icon=":material/compare_arrows:", disabled=not batch_text.strip()):
        queries = [q.strip() for q in batch_text.splitlines() if q.strip()]
        queries = [q if q[-1] in ".?!" else f"{q}?" for q in queries]
        rows = []
        with st.spinner("Running BM25, Sentence-BERT, and TF-IDF across available Transformer reader(s)..."):
            for r_name in available_models:
                active_reader = get_reader(r_name)
                pipeline = QAPipeline(index, active_reader, threshold)
                for q in queries:
                    for method in ALL_METHODS:
                        res = pipeline.ask(q, method=method, k=top_k)
                        best_p = res.best.retrieved.passage if res.best else None
                        rows.append({
                            "Question": q,
                            "Pipeline": _pipeline_label(method, r_name),
                            "Method": method,
                            "Reader": r_name.split("/")[-1],
                            "Status": "Answered" if res.answered else "Abstained",
                            "Answer": res.answer if res.answered else "",
                            "Margin": round(res.best.span.margin, 3) if res.best else None,
                            "Document": best_p.document_name if best_p else "",
                            "Page": best_p.page_label if best_p else "",
                            "Retrieval (ms)": round(res.retrieval_ms, 2),
                            "Reader (ms)": round(res.reader_ms, 1),
                            "Total (ms)": round(res.latency_ms, 1),
                        })
        state["live_eval_rows"] = rows

    live_rows = state.get("live_eval_rows") or []
    if live_rows:
        live_df = pd.DataFrame(live_rows)
        summary_rows = []
        for pipe_name in dict.fromkeys(live_df["Pipeline"]):
            sub = live_df[live_df["Pipeline"] == pipe_name]
            answered_count = int((sub["Status"] == "Answered").sum())
            summary_rows.append({
                "Pipeline": pipe_name,
                "Questions": len(sub),
                "Answered": answered_count,
                "Abstained": len(sub) - answered_count,
                "Median Retrieval (ms)": round(float(sub["Retrieval (ms)"].median()), 2),
                "Median Reader (ms)": round(float(sub["Reader (ms)"].median()), 1),
                "Median Total (ms)": round(float(sub["Total (ms)"].median()), 1),
            })
        summary_df = pd.DataFrame(summary_rows)

        # Chart 3 & 4: Latency breakdown & reader margin vs threshold
        lat_melt = summary_df.melt(
            id_vars=["Pipeline"],
            value_vars=["Median Retrieval (ms)", "Median Reader (ms)"],
            var_name="Stage",
            value_name="Latency (ms)",
        )
        lc1, lc2 = st.columns(2, gap="medium")
        with lc1:
            lat_chart = alt.Chart(lat_melt).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("Pipeline:N", sort=None, title=None, axis=alt.Axis(labelAngle=-12)),
                y=alt.Y("Latency (ms):Q", title="Median Latency (ms)"),
                color=alt.Color("Stage:N", scale=alt.Scale(range=["#f59e0b", "#5b5ce6"])),
                tooltip=["Pipeline", "Stage", "Latency (ms)"],
            ).properties(height=270, title="Median Latency: Retrieval vs. BERT Reader")
            st.altair_chart(lat_chart, width="stretch")

        with lc2:
            margin_df = live_df.dropna(subset=["Margin"]).copy()
            margin_df["Q"] = margin_df["Question"].str.slice(0, 28) + margin_df["Question"].apply(
                lambda s: "..." if len(s) > 28 else ""
            )
            m_bars = alt.Chart(margin_df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("Q:N", sort=None, title="Question", axis=alt.Axis(labelAngle=-12)),
                y=alt.Y("Margin:Q", title="Reader Span Margin"),
                color=alt.Color("Pipeline:N", scale=alt.Scale(range=_CHART_COLORS)),
                xOffset="Pipeline:N",
                tooltip=["Question", "Pipeline", "Margin", "Status", "Answer"],
            )
            thr_rule = alt.Chart(pd.DataFrame([{"Threshold": threshold}])).mark_rule(
                color="#ef4444", strokeDash=[5, 4], strokeWidth=2,
            ).encode(y="Threshold:Q")
            st.altair_chart(
                (m_bars + thr_rule).properties(height=270, title=f"Confidence Margin vs. Threshold ({threshold:.2f})"),
                width="stretch",
            )

        st.dataframe(summary_df, width="stretch", hide_index=True)
        st.dataframe(live_df, width="stretch", hide_index=True)

    with st.expander("Labelled Ground-Truth Benchmark (Optional .jsonl)", expanded=False):
        gt_upload = st.file_uploader("Upload labelled test questions (.jsonl)", type=["jsonl"], key="gt_jsonl")
        if gt_upload is not None and st.button("Run Benchmark on Uploaded JSONL"):
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir) / "uploaded_eval.jsonl"
                    tmp_path.write_bytes(gt_upload.getvalue())
                    questions = load_questions(tmp_path, passages)

                ret_reports = [evaluate_retriever(index.retriever(m), questions) for m in ALL_METHODS]
                qa_reports = {}
                for r_name in available_models:
                    active_reader = get_reader(r_name)
                    pipeline = QAPipeline(index, active_reader, threshold)
                    for m in ALL_METHODS:
                        qa_reports[_pipeline_label(m, r_name)] = evaluate_qa_records(
                            collect_qa_records(pipeline, questions, m, top_k), threshold
                        )
                state["gt_eval"] = {"retrieval": ret_reports, "qa": qa_reports}
            except Exception as exc:
                st.error(f"Could not evaluate JSONL against indexed documents: {exc}")

        gt_eval = state.get("gt_eval")
        if gt_eval:
            ret_df = pd.DataFrame([
                {
                    "Method": "SBERT (all-MiniLM-L6-v2)" if r["method"] == "sbert" else r["method"].upper(),
                    "Answerable N": r["answerable_questions"],
                    "R@1": round(r["recall"]["@1"], 3),
                    "R@3": round(r["recall"]["@3"], 3),
                    "R@5": round(r["recall"]["@5"], 3),
                    "MRR": round(r["mrr"], 3),
                    "Median Rank (ms)": round(r["median_full_ranking_ms"], 2),
                }
                for r in gt_eval["retrieval"]
            ])
            qa_df = pd.DataFrame([
                {
                    "Pipeline": pipe_name,
                    "N": rep["total_questions"],
                    "EM": round(rep["overall"]["exact_match"], 3),
                    "F1": round(rep["overall"]["f1"], 3),
                    "Ans F1": round(rep["answerable"]["f1"], 3) if rep.get("answerable") else None,
                    "Unans Acc": round(rep["unanswerable"]["exact_match"], 3) if rep.get("unanswerable") else None,
                    "No-Ans Prec": round(rep["no_answer_precision"], 3) if rep["no_answer_precision"] is not None else None,
                    "No-Ans Rec": round(rep["no_answer_recall"], 3) if rep["no_answer_recall"] is not None else None,
                    "False-Ans Rate": round(rep["false_answer_rate"], 3) if rep["false_answer_rate"] is not None else None,
                    "Median (ms)": round(rep["median_latency_ms"], 1),
                }
                for pipe_name, rep in gt_eval["qa"].items()
            ])

            # Chart 5 & 6: Retrieval Recall/MRR & End-to-End QA Metrics across all pipelines
            gc1, gc2 = st.columns(2, gap="medium")
            with gc1:
                ret_melt = ret_df.melt(
                    id_vars=["Method"], value_vars=["R@1", "R@3", "R@5", "MRR"],
                    var_name="Metric", value_name="Score",
                )
                ret_chart = alt.Chart(ret_melt).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("Metric:N", sort=["R@1", "R@3", "R@5", "MRR"], title=None),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05]), title="Score"),
                    color=alt.Color("Method:N", scale=alt.Scale(range=_CHART_COLORS)),
                    xOffset="Method:N",
                    tooltip=["Method", "Metric", "Score"],
                ).properties(height=270, title="Retrieval Quality Across Retrievers")
                st.altair_chart(ret_chart, width="stretch")

            with gc2:
                qa_melt = qa_df.melt(
                    id_vars=["Pipeline"], value_vars=["EM", "F1", "Ans F1", "Unans Acc"],
                    var_name="Metric", value_name="Score",
                ).dropna(subset=["Score"])
                qa_chart = alt.Chart(qa_melt).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("Metric:N", sort=["EM", "F1", "Ans F1", "Unans Acc"], title=None),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05]), title="Score"),
                    color=alt.Color("Pipeline:N", scale=alt.Scale(range=_CHART_COLORS)),
                    xOffset="Pipeline:N",
                    tooltip=["Pipeline", "Metric", "Score"],
                ).properties(height=270, title="End-to-End QA Quality Across Pipelines")
                st.altair_chart(qa_chart, width="stretch")

            fail_df = summarize_error_analysis(gt_eval["qa"]).rename(columns={"method": "Pipeline"})
            fail_melt = fail_df.melt(
                id_vars=["Pipeline"],
                value_vars=["retrieval_miss", "wrong_span", "missing_evidence", "ambiguity", "text_extraction_error"],
                var_name="Failure Category",
                value_name="Count",
            )
            fail_chart = alt.Chart(fail_melt).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("Pipeline:N", sort=None, title=None, axis=alt.Axis(labelAngle=-10)),
                y=alt.Y("Count:Q", title="Error Count"),
                color=alt.Color("Failure Category:N", scale=alt.Scale(range=["#ef4444", "#f59e0b", "#8b5cf6", "#06b6d4", "#64748b"])),
                tooltip=["Pipeline", "Failure Category", "Count"],
            ).properties(height=230, title="Failure Category Breakdown")
            st.altair_chart(fail_chart, width="stretch")

            st.caption("Retrieval Quality")
            st.dataframe(ret_df, width="stretch", hide_index=True)
            st.caption("End-to-End QA & Abstention")
            st.dataframe(qa_df, width="stretch", hide_index=True)
            st.caption("Failure Category Breakdown")
            st.dataframe(fail_df, width="stretch", hide_index=True)


def _index_files(files: list[tuple[str, bytes]], state: dict) -> None:
    sig = files_signature(files)
    with st.spinner("Extracting (with OCR for scanned PDFs), cleaning, chunking, and indexing..."):
        passages, errors = process_uploads(files)
        for name, msg in errors.items():
            st.error(f"{name}: {msg}")
        if passages:
            state["index"] = RetrievalIndex.build(passages, get_encoder())
            state["signature"] = sig
            state["errors"] = errors
            state["asked_questions"] = []
            state["live_eval_rows"] = []
            state.pop("gt_eval", None)
            state.pop("last_results", None)


def main() -> None:
    st.set_page_config(page_title="QA-Retriever · Milestone 2", layout="wide")
    st.html(_UI_CSS)

    state = st.session_state
    available_models = [PRETRAINED_QA_MODEL]
    if (Path(LOCAL_FINETUNED_DIR) / "config.json").is_file():
        available_models.append(LOCAL_FINETUNED_DIR)

    saved = load_threshold(THRESHOLD_FILE)
    state.setdefault("nav", "Home")
    state.setdefault("method", "sbert")
    state.setdefault("top_k", int(saved["top_k"]) if saved and "top_k" in saved else TOP_K)
    state.setdefault("reader_model", available_models[0])
    state.setdefault("threshold", float(saved["threshold"]) if saved else DEFAULT_THRESHOLD)

    with st.sidebar:
        st.html(
            '<div class="qa-brand">'
            '  <div class="qa-brand-title">QA-Retriever</div>'
            '  <div class="qa-brand-sub">Ask. Retrieve. Answer.</div>'
            '</div>'
        )
        for key, label, icon in (
            ("Home", "Home", ":material/home:"),
            ("Documents", "Documents", ":material/description:"),
            ("Evaluation", "Evaluation", ":material/analytics:"),
            ("Settings", "Settings", ":material/settings:"),
        ):
            btn_type = "primary" if state["nav"] == key else "secondary"
            if st.button(label, key=f"nav_{key}", type=btn_type, icon=icon, width="stretch"):
                state["nav"] = key
                st.rerun()

        st.html(
            '<div class="qa-bot-footer">'
            '  <div class="qa-bot-caption">Powered by Transformers</div>'
            '</div>'
        )

    st.html(
        '<div class="qa-hero">'
        '  <div class="qa-hero-left">'
        '    <div>'
        '      <h1>Transformer-Based Question Answering System</h1>'
        '      <p>with Semantic Document Retrieval</p>'
        '    </div>'
        '  </div>'
        '</div>'
    )

    nav = state["nav"]
    index: RetrievalIndex | None = state.get("index")

    if nav == "Documents":
        with st.container(border=True):
            st.subheader(":material/folder_open: Documents & Indexing")
            uploads = st.file_uploader(
                "Upload PDF, DOCX, or TXT files (scanned PDFs supported via OCR)",
                type=["pdf", "docx", "txt"],
                accept_multiple_files=True,
            )
            files = [(u.name, u.getvalue()) for u in uploads] if uploads else []

            c_btn, c_clr = st.columns([3, 1])
            with c_btn:
                if st.button("Index documents", type="primary", icon=":material/bolt:", width="stretch", disabled=not files):
                    _index_files(files, state)
                    index = state.get("index")
            with c_clr:
                if st.button("Clear index", icon=":material/delete:", width="stretch", disabled=index is None):
                    for k in ("signature", "index", "errors", "asked_questions", "live_eval_rows", "gt_eval", "last_results"):
                        state.pop(k, None)
                    index = None
                    st.rerun()

            if index is not None:
                doc_names = sorted({p.document_name for p in index.passages})
                st.success(f"Indexed {len(doc_names)} document(s) into {len(index.passages)} passages: {', '.join(doc_names)}")

    elif nav == "Evaluation":
        if index is None:
            st.empty()
        else:
            render_evaluation_tab(
                index=index,
                state=state,
                reader_model=state["reader_model"],
                available_models=available_models,
                top_k=int(state["top_k"]),
                threshold=float(state["threshold"]),
            )

    elif nav == "Settings":
        with st.container(border=True):
            st.subheader(":material/tune: Retrieval & Reader Settings")
            method = st.radio(
                "Retrieval method",
                ["sbert", "bm25", "tfidf", "both"],
                index=["sbert", "bm25", "tfidf", "both"].index(state["method"]),
                format_func=lambda m: LABELS.get(m, "Compare both (SBERT vs BM25)"),
            )
            top_k = st.slider("Passages to read (k)", 1, 10, int(state["top_k"]))
            reader_model = st.selectbox(
                "BERT Reader",
                available_models,
                index=available_models.index(state["reader_model"]) if state["reader_model"] in available_models else 0,
            )
            threshold = st.number_input("No-answer threshold", value=float(state["threshold"]), step=0.5, format="%.4f")
            state["method"] = method
            state["top_k"] = int(top_k)
            state["reader_model"] = reader_model
            state["threshold"] = float(threshold)
            if saved:
                st.caption(f"Validation-tuned default: k={saved.get('top_k')}, threshold={float(saved['threshold']):.4f}")

    else:  # Home
        with st.container(border=True):
            st.markdown("#### :material/chat: Ask a Question")
            with st.form("qa_form", border=False):
                q_col, btn_col = st.columns([6, 1.3], vertical_alignment="center")
                with q_col:
                    question = st.text_input(
                        "Question",
                        max_chars=300,
                        label_visibility="collapsed",
                        placeholder="e.g. How many classes are mandatory to be eligible for the exam?",
                    )
                with btn_col:
                    submitted = st.form_submit_button("Search", icon=":material/search:", width="stretch")

        if index is None:
            c_left, c_right = st.columns([1.15, 1], gap="medium")
            with c_left:
                st.html(
                    '<div class="qa-card">'
                    '  <div class="qa-card-head">'
                    '    <span class="qa-card-title">Retrieved Documents</span>'
                    '    <span class="qa-top-badge">No Corpus Indexed</span>'
                    '  </div>'
                    '  <div class="qa-doc-snippet">'
                    '    Open <strong>Documents</strong> in the sidebar to upload and index your PDF, DOCX, or TXT files.'
                    '  </div>'
                    '</div>'
                )
                if st.button("Go to Documents", type="primary", icon=":material/upload_file:"):
                    state["nav"] = "Documents"
                    st.rerun()
            with c_right:
                st.html(
                    '<div class="qa-ans-panel">'
                    '  <div class="qa-ans-head">'
                    '    <div class="qa-ans-title"><span class="qa-check-dot">✓</span> Answer</div>'
                    '  </div>'
                    '  <div class="qa-ans-body">'
                    '    Index a document first, then type any question above to retrieve top matching passages '
                    '    and extract a grounded answer with source citations.'
                    '  </div>'
                    '</div>'
                )
        else:
            results = state.get("last_results")
            if submitted:
                if not question.strip():
                    st.warning("Enter a question first.")
                else:
                    query = question.strip()
                    if query[-1] not in ".?!":
                        query += "?"
                    try:
                        pipeline = QAPipeline(index, get_reader(state["reader_model"]), float(state["threshold"]))
                        methods = ["sbert", "bm25"] if state["method"] == "both" else [state["method"]]
                        with st.spinner("Retrieving passages and extracting answer..."):
                            results = [pipeline.ask(query, m, int(state["top_k"])) for m in methods]
                    except (ReaderError, RetrievalError, ValueError) as exc:
                        st.error(str(exc))
                    else:
                        state["last_results"] = results
                        asked = state.setdefault("asked_questions", [])
                        if query not in asked:
                            asked.append(query)

            if results:
                if len(results) == 1:
                    c_left, c_right = st.columns([1.05, 1.15], gap="medium")
                    with c_left:
                        _render_retrieved_column(results[0])
                    with c_right:
                        _render_answer_column(results[0])
                else:
                    tabs = st.tabs([LABELS[r.method] for r in results])
                    for tab, res in zip(tabs, results):
                        with tab:
                            c_left, c_right = st.columns([1.05, 1.15], gap="medium")
                            with c_left:
                                _render_retrieved_column(res)
                            with c_right:
                                _render_answer_column(res)
            else:
                doc_count = len({p.document_name for p in index.passages})
                st.info(
                    f"Indexed {doc_count} document(s) ({len(index.passages)} passages) · "
                    f"Method: {LABELS.get(state['method'], 'Compare both')} · k={state['top_k']}. "
                    "Type a question above and click **Search**."
                )

    st.html(
        '<div class="qa-footer-strip">'
        '  <div class="qa-feat"><div><strong>Semantic Search</strong><span>(using Embeddings)</span></div></div>'
        '  <div class="qa-feat"><div><strong>Transformer Models</strong><span>(BERT SQuAD 2.0)</span></div></div>'
        '  <div class="qa-feat"><div><strong>Accurate &amp; Context-Aware</strong><span>Answers with Citations</span></div></div>'
        '</div>'
    )


if __name__ == "__main__":
    main()
