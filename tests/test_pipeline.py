"""Unit and integration tests for the Milestone 2 from-scratch project."""

from __future__ import annotations

import json

import docx
import pymupdf
import pytest

from src.chunking import chunk_document, validate_chunk_tokens
from src.data_prep import export_nq_csv
from src.evaluate import (
    evaluate_qa_records, evaluate_retriever, generate_evaluation_report, load_questions,
    normalize_answer, package_versions, score_answer, select_threshold, summarize_error_analysis,
    validate_top_k,
)
from src.extraction import ExtractionError, extract_document
from src.models import Passage
from src.pipeline import QAPipeline, highlight_html, process_uploads
from src.preprocessing import clean_text, preprocess_document
from src.reader import SpanPrediction, WindowOutput, select_span
from src.retrieval import BM25Retriever, RetrievalError, RetrievalIndex, TfidfRetriever, tokenize
from src.train_qa import prepare_train_features, split_by_article


class FakeEncoder:
    model_name = "fake-sbert"
    max_tokens = 256

    def count_tokens(self, text: str) -> int:
        return len(text.split()) + 2

    def encode(self, texts: list[str]):
        import zlib
        import numpy as np

        arr = np.zeros((len(texts), 256), dtype=np.float32)
        for row, txt in enumerate(texts):
            for tok in tokenize(txt):
                arr[row, zlib.crc32(tok.encode()) % 256] += 1.0
        return arr


def test_extraction_preprocessing_and_chunking(tmp_path):
    assert clean_text("labor-\natory   session\nnext") == "laboratory session next"

    pdf_path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((50, 50), "Header\nStudents need 75% attendance.\nFooter")
    p2 = pdf.new_page()
    p2.insert_text((50, 50), "Header\nBorrow up to 4 books.\nFooter")
    p3 = pdf.new_page()
    p3.insert_text((50, 50), "Header\nPhones stay outside.\nFooter")
    pdf.save(str(pdf_path))
    pdf.close()

    doc = preprocess_document(extract_document(pdf_path))
    assert "Header" not in doc.segments[0].text
    assert "75%" in doc.segments[0].text

    docx_path = tmp_path / "rules.docx"
    wdoc = docx.Document()
    wdoc.add_heading("Library", level=1)
    wdoc.add_paragraph("Standard loan is 14 days.")
    wdoc.save(str(docx_path))
    w_extracted = preprocess_document(extract_document(docx_path))
    passages = chunk_document(w_extracted, chunk_size=20, overlap=5)
    assert passages[0].section == "Library"
    assert passages[0].original_text and "14 days" in passages[0].original_text

    tok_stats = validate_chunk_tokens(
        passages,
        lambda t: len(t.split()) + 2,
        256,
        lambda t: len(t.split()),
    )
    assert tok_stats["passages"] == len(passages)
    assert tok_stats["reader_tokens"]["budget"] == 317

    with pytest.raises(ExtractionError):
        extract_document(b"\x00\x01\x02", name="bin.txt")

    # Scanned/image-only PDF OCR fallback check
    src_pdf = pymupdf.open()
    sp = src_pdf.new_page()
    sp.insert_text((50, 80), "Students must return to hostels by 11:30 PM.", fontsize=18)
    pix = sp.get_pixmap(dpi=200)
    img_pdf = pymupdf.open()
    ip = img_pdf.new_page(width=pix.width, height=pix.height)
    ip.insert_image(ip.rect, pixmap=pix)
    scanned_bytes = img_pdf.tobytes()
    img_pdf.close()
    src_pdf.close()
    scanned_doc = preprocess_document(extract_document(scanned_bytes, name="scanned.pdf"))
    assert "Students must return to hostels" in scanned_doc.segments[0].text


def test_retrieval_save_load_and_tfidf(tmp_path):
    passages = [
        Passage("p0", "a.txt", "Students need 75% attendance.", 4, chunk_index=0),
        Passage("p1", "b.txt", "Borrow 4 library books for 14 days.", 7, chunk_index=0),
    ]
    assert BM25Retriever(passages).search("library")[0].passage.passage_id == "p1"
    assert TfidfRetriever(passages).search("75%")[0].passage.passage_id == "p0"

    idx = RetrievalIndex.build(passages, FakeEncoder())
    idx.save(tmp_path / "ix")
    loaded = RetrievalIndex.load(tmp_path / "ix", FakeEncoder())
    assert loaded.retriever("sbert").search("books")[0].passage.passage_id == "p1"
    assert loaded.retriever("tfidf").search("attendance")[0].passage.passage_id == "p0"


def test_select_span_and_pipeline():
    import numpy as np

    ctx = "Borrow four books today."
    # Token 0=[CLS], 1='Borrow', 2='four', 3='books', 4='today.'
    s_logits = np.array([1.0, 0.0, 6.0, 0.0, 0.0], dtype=np.float32)
    e_logits = np.array([1.0, 0.0, 6.0, 0.0, 0.0], dtype=np.float32)
    offsets = [None, (0, 6), (7, 11), (12, 17), (18, 24)]
    span = select_span(ctx, [WindowOutput(s_logits, e_logits, offsets, cls_index=0)])
    assert span.text == "four" and span.margin == pytest.approx(10.0)

    passages = [Passage("p0", "b.txt", ctx, 4, chunk_index=0)]
    idx = RetrievalIndex.build(passages, FakeEncoder())

    class FakeReader:
        def read(self, q, c):
            return SpanPrediction("four", 7, 11, 5.0, 1.0)

    res = QAPipeline(idx, FakeReader(), threshold=0.0).ask("How many books?", method="bm25")
    assert res.answered and res.answer == "four"
    assert ">four</mark>" in highlight_html(ctx, 7, 11)

    nonsense = QAPipeline(idx, FakeReader(), threshold=-10.0).ask("xyz", method="sbert")
    assert not nonsense.answered and nonsense.answer == ""


def test_evaluation_threshold_and_multi_format_eval(tmp_path):
    docs_dir = tmp_path / "docs"
    eval_dir = tmp_path / "eval"
    docs_dir.mkdir()
    eval_dir.mkdir()
    (docs_dir / "rules.txt").write_text(
        "Students must maintain a minimum attendance of 75% to sit for the exam.\n",
        encoding="utf-8",
    )
    (eval_dir / "val.jsonl").write_text(
        json.dumps({"id": "v1", "question": "What minimum attendance is required?", "answerable": True,
                    "answers": ["75%"], "evidence": [{"document": "rules.txt", "text": "minimum attendance of 75%"}]}) + "\n"
        + json.dumps({"id": "v2", "question": "What is the hostel rent?", "answerable": False}) + "\n",
        encoding="utf-8",
    )
    (eval_dir / "test.jsonl").write_text(
        json.dumps({"id": "t1", "question": "How much attendance is required?", "answerable": True,
                    "answers": ["75%"], "evidence": [{"document": "rules.txt", "text": "minimum attendance of 75%"}]}) + "\n"
        + json.dumps({"id": "t2", "question": "What is the parking fee?", "answerable": False}) + "\n",
        encoding="utf-8",
    )

    passages, errors = process_uploads([
        (p.name, p.read_bytes()) for p in sorted(docs_dir.iterdir())
    ])
    assert not errors and len(passages) == 1

    val_q = load_questions(eval_dir / "val.jsonl", passages)
    test_q = load_questions(eval_dir / "test.jsonl", passages)
    assert len(val_q) == 2 and len(test_q) == 2

    assert normalize_answer("The Rs. 500!") == "rs 500"
    assert score_answer("rs 500", ("Rs. 500",))[0] == 1.0

    idx = RetrievalIndex.build(passages, FakeEncoder())
    ret_report = evaluate_retriever(idx.retriever("sbert"), test_q)
    assert ret_report["answerable_questions"] == 1
    assert "@1" in ret_report["recall_ci95"] and len(ret_report["mrr_ci95"]) == 2

    class FakeReader:
        def read(self, q, c):
            return SpanPrediction("75%", 0, 3, 5.0, 1.0) if "75%" in c else SpanPrediction("x", 0, 1, 1.0, 2.0)

    k_res = validate_top_k(lambda: QAPipeline(idx, FakeReader()), val_q, k_values=(1, 3))
    assert k_res["best_k"] in (1, 3)

    records = [
        {"method": "sbert", "id": "1", "question": "q1", "answerable": True, "references": ["75%"],
         "candidate_answer": "75%", "margin": 6.0, "passage_id": "p0", "gold_ids": ["p0"],
         "gold_retrieved": True, "answer_in_gold_passage": True, "latency_ms": 10.0},
        {"method": "sbert", "id": "2", "question": "q2", "answerable": False, "references": [],
         "candidate_answer": "x", "margin": 1.0, "passage_id": "p0", "gold_ids": [],
         "gold_retrieved": False, "answer_in_gold_passage": False, "latency_ms": 10.0},
        {"method": "sbert", "id": "3", "question": "q3", "answerable": True, "references": ["14 days"],
         "candidate_answer": "x", "margin": 3.0, "passage_id": "p0", "gold_ids": ["p0"],
         "gold_retrieved": True, "answer_in_gold_passage": False, "latency_ms": 10.0},
    ]
    thr = select_threshold(records[:2])
    assert 1.0 <= thr["threshold"] < 6.0
    rep = evaluate_qa_records(records, thr["threshold"])
    assert rep["failure_categories"]["text_extraction_error"] == 1
    assert rep["model_loading_excluded"] is True
    assert "HasAns_f1" in rep["squad_official"]

    summary_df = summarize_error_analysis({"sbert": rep})
    assert int(summary_df.loc[0, "text_extraction_error"]) == 1
    assert "pandas" in package_versions()

    ret_json = tmp_path / "ret.json"
    qa_json = tmp_path / "qa.json"
    ret_json.write_text(json.dumps({"index": idx.manifest, "results": [ret_report]}), encoding="utf-8")
    qa_json.write_text(json.dumps({
        "questions_file": "test.jsonl",
        "top_k": 1,
        "threshold": thr["threshold"],
        "threshold_source": "validation-tuned",
        "reader_model": "fake-reader",
        "model_loading_excluded": True,
        "index": idx.manifest,
        "hardware": {"platform": "test", "processor": "cpu", "cpu_count": 1, "ram_gb": 8.0},
        "package_versions": package_versions(),
        "results": {"sbert": rep},
    }), encoding="utf-8")
    out = generate_evaluation_report(
        retrieval_path=ret_json,
        qa_path=qa_json,
        threshold_path=tmp_path / "missing_thr.json",
        corpus_meta_path=None,
        train_meta_path=tmp_path / "missing_train.json",
        report_out=tmp_path / "report.md",
        log_out=tmp_path / "log.json",
    )
    assert (tmp_path / "report.md").is_file() and (tmp_path / "log.json").is_file()
    assert "Failure Category Breakdown" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert out["report_path"].endswith("report.md")


def test_train_split_features_and_nq_export(tmp_path):
    rows = [
        {"id": "1", "title": "A", "question": "q1", "context": "c1", "answers": {}},
        {"id": "2", "title": "A", "question": "q2", "context": "c1", "answers": {}},
        {"id": "3", "title": "B", "question": "q3", "context": "c2", "answers": {}},
    ]
    tr, va = split_by_article(rows, val_ratio=0.35, seed=1)
    assert tr and va and not ({r["title"] for r in tr} & {r["title"] for r in va})

    class DummyTok:
        cls_token_id = 101

        def __call__(self, qs, ctxs, **_kw):
            class Batch(dict):
                def sequence_ids(self, idx):
                    return [None, 0, None, 1, 1, None]

            return Batch({
                "input_ids": [[101, 200, 102, 300, 301, 102] for _ in qs],
                "offset_mapping": [[(0, 0), (0, 0), (0, 0), (0, 6), (7, 11), (0, 0)] for _ in qs],
                "overflow_to_sample_mapping": list(range(len(qs))),
            })

    feats = prepare_train_features({
        "question": ["q1", "q2"],
        "context": ["Borrow four", "Borrow four"],
        "answers": [{"text": ["four"], "answer_start": [7]}, {"text": [], "answer_start": []}],
    }, DummyTok(), max_length=16, stride=4)
    assert feats["start_positions"] == [4, 0] and feats["end_positions"] == [4, 0]

    nq = tmp_path / "nq.csv"
    nq.write_text(
        "id,question,long_answer,short_answer\n"
        '1,"Who built it","<P>Ada Lovelace built it.</P>","Ada Lovelace"\n'
        '2,"Where is it","<P>It is in Paris.</P>","Paris"\n',
        encoding="utf-8",
    )
    out = export_nq_csv(nq, tmp_path / "nq_docs", tmp_path / "v.jsonl", tmp_path / "t.jsonl")
    assert out["examples"] == 2
