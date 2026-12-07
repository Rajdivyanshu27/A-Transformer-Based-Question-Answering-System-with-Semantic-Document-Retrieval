"""Unified Milestone 2 CLI for data prep, indexing, training, tuning, evaluation, and QA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunking import validate_chunk_tokens
from .config import (
    BASE_QA_MODEL, CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, DEFAULT_INDEX_DIR,
    DEFAULT_THRESHOLD, LOCAL_FINETUNED_DIR, MAX_QUESTION_TOKENS, MAX_SEQUENCE_TOKENS,
    PRETRAINED_QA_MODEL, THRESHOLD_FILE, TOP_K,
)
from .data_prep import export_nq_csv, export_squad_benchmark
from .evaluate import (
    collect_qa_records, evaluate_qa_records, evaluate_retriever, generate_evaluation_report,
    hardware_info, load_questions, package_versions, select_threshold, summarize_error_analysis,
    validate_top_k, write_error_analysis_csv,
)
from .pipeline import QAPipeline, load_threshold
from .reader import BertReader
from .retrieval import ALL_METHODS, PRIMARY_METHODS, RetrievalIndex, SentenceBertEncoder, process_paths
from .train_qa import finetune_squad2


def _make_encoder() -> SentenceBertEncoder:
    return SentenceBertEncoder()


def _make_reader(model: str) -> BertReader:
    return BertReader(model_name=model)


def _cmd_prep_squad(args) -> int:
    print(json.dumps(
        export_squad_benchmark(args.docs_dir, args.val_out, args.test_out, args.max_articles, args.version),
        indent=2,
    ))
    return 0


def _cmd_prep_nq(args) -> int:
    print(json.dumps(export_nq_csv(args.csv_path, args.docs_dir, args.val_out, args.test_out, args.max_rows), indent=2))
    return 0


def _cmd_build(args) -> int:
    index, errors = RetrievalIndex.from_documents(args.paths, _make_encoder(), args.chunk_size, args.overlap)
    for path, msg in errors.items():
        print(f"ERROR {path}: {msg}", file=sys.stderr)
    index.save(args.index)
    print(f"Indexed {index.manifest['passage_count']} passages ({index.manifest['vector_count']} vectors) -> {args.index}")
    return 0


def _cmd_train(args) -> int:
    meta = finetune_squad2(
        base_model=args.base_model,
        output_dir=args.output_dir,
        max_train_samples=args.max_train_samples,
        val_ratio=args.val_ratio,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        dataset_version=args.dataset_version,
    )
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_tune(args) -> int:
    index = RetrievalIndex.load(args.index, _make_encoder())
    reader = _make_reader(args.model)
    questions = load_questions(args.questions, index.passages)
    if args.top_k is not None:
        pipeline = QAPipeline(index, reader)
        records = [r for m in PRIMARY_METHODS for r in collect_qa_records(pipeline, questions, m, args.top_k)]
        chosen = select_threshold(records)
        chosen_k = args.top_k
        k_validation = None
    else:
        res = validate_top_k(lambda: QAPipeline(index, reader), questions, tuple(args.k_candidates), PRIMARY_METHODS)
        chosen_k = res["best_k"]
        chosen = {
            "threshold": res["threshold"],
            "validation_mean_f1": res["validation_mean_f1"],
            "validation_records": res["validation_records"],
        }
        k_validation = res["k_validation"]
    saved = {
        **chosen,
        "reader_model": reader.model_name,
        "embedding_model": index.manifest["embedding_model"],
        "top_k": chosen_k,
        "k_validation": k_validation,
        "validation_file": str(args.questions),
    }
    out = Path(args.threshold_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(
        f"Tuned k={chosen_k} threshold={chosen['threshold']:.4f} "
        f"| val mean F1={chosen['validation_mean_f1']:.3f} -> {out}"
    )
    return 0


def _cmd_eval_retrieval(args) -> int:
    index = RetrievalIndex.load(args.index, _make_encoder())
    questions = load_questions(args.questions, index.passages)
    methods = ALL_METHODS if args.include_tfidf else PRIMARY_METHODS
    reports = [evaluate_retriever(index.retriever(m), questions) for m in methods]
    print(f"Answerable N={reports[0]['answerable_questions']} | Passages={reports[0]['passages']}")
    print(f"{'Method':<8}{'R@1':>8}{'R@3':>8}{'R@5':>8}{'MRR':>8}{'Median ms':>12}")
    for r in reports:
        rec = "".join(f"{v:>8.3f}" for v in r["recall"].values())
        print(f"{r['method']:<8}{rec}{r['mrr']:>8.3f}{r['median_full_ranking_ms']:>12.2f}")
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "index": index.manifest,
            "package_versions": package_versions(),
            "results": reports,
        }, indent=2), encoding="utf-8")
    return 0


def _cmd_eval_qa(args) -> int:
    index = RetrievalIndex.load(args.index, _make_encoder())
    reader = _make_reader(args.model)
    questions = load_questions(args.questions, index.passages)
    saved = load_threshold(args.threshold_file)
    if args.threshold is not None:
        threshold, source = args.threshold, "manual"
    else:
        threshold = float(saved["threshold"]) if saved else DEFAULT_THRESHOLD
        source = "validation-tuned" if saved else "untuned-default"
    top_k = args.top_k if args.top_k is not None else (int(saved["top_k"]) if saved and "top_k" in saved else TOP_K)

    pipeline = QAPipeline(index, reader, threshold)
    methods = ALL_METHODS if args.include_tfidf else PRIMARY_METHODS
    reports = {m: evaluate_qa_records(collect_qa_records(pipeline, questions, m, top_k), threshold) for m in methods}

    print(
        f"Questions: {len(questions)} | k={top_k} | threshold={threshold:.4f} ({source}) "
        f"| reader={reader.model_name} | model_loading_excluded=True"
    )
    print(f"{'Metric':<24}" + "".join(f"{m:>10}" for m in methods))
    for label, fn in (
        ("Overall EM", lambda r: r["overall"]["exact_match"]),
        ("Overall F1", lambda r: r["overall"]["f1"]),
        ("Answerable F1", lambda r: (r["answerable"] or {}).get("f1")),
        ("Unanswerable Acc", lambda r: (r["unanswerable"] or {}).get("exact_match")),
        ("No-ans Precision", lambda r: r["no_answer_precision"]),
        ("No-ans Recall", lambda r: r["no_answer_recall"]),
        ("False-ans Rate", lambda r: r["false_answer_rate"]),
        ("Median ms", lambda r: r["median_latency_ms"]),
    ):
        vals = "".join(f"{'n/a' if fn(reports[m]) is None else f'{fn(reports[m]):.3f}':>10}" for m in methods)
        print(f"{label:<24}{vals}")
    print("\nFailure categories:")
    print(summarize_error_analysis(reports).to_string(index=False))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qa_results.json").write_text(json.dumps({
        "questions_file": str(args.questions),
        "top_k": top_k,
        "threshold": threshold,
        "threshold_source": source,
        "reader_model": reader.model_name,
        "model_loading_excluded": True,
        "index": index.manifest,
        "hardware": hardware_info(),
        "package_versions": package_versions(),
        "results": reports,
    }, indent=2), encoding="utf-8")
    write_error_analysis_csv(reports, out_dir / "error_analysis.csv")
    print(f"Saved qa_results.json and error_analysis.csv -> {out_dir}")
    return 0


def _cmd_ask(args) -> int:
    index = RetrievalIndex.load(args.index, _make_encoder())
    reader = _make_reader(args.model)
    saved = load_threshold(args.threshold_file)
    threshold = args.threshold if args.threshold is not None else (float(saved["threshold"]) if saved else DEFAULT_THRESHOLD)
    pipeline = QAPipeline(index, reader, threshold)
    methods = PRIMARY_METHODS if args.method == "both" else (args.method,)
    for method in methods:
        res = pipeline.ask(args.question, method, args.top_k)
        print(f"\n=== {method.upper()} ({res.latency_ms:.0f} ms) ===")
        if res.answered:
            p = res.best.retrieved.passage
            print(f"Answer: {res.answer} (margin {res.best.span.margin:.2f} > {threshold:.2f})")
            print(f"Source: {p.document_name} | page {p.page_label}" + (f" | {p.section}" if p.section else ""))
            print(f"Passage: {p.text}")
        else:
            cand = f" | best candidate: {res.best.span.text!r} ({res.best.span.margin:.2f})" if res.best else ""
            print(f"No answer (threshold {threshold:.2f}{cand})")
    return 0


def _cmd_validate_chunking(args) -> int:
    from transformers import AutoTokenizer

    enc = _make_encoder()
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    for size in args.chunk_sizes:
        overlap = min(args.overlap, max(0, size // 5))
        passages, _ = process_paths(args.paths, size, overlap)
        stats = validate_chunk_tokens(
            passages,
            enc.count_tokens,
            enc.max_tokens,
            lambda t: len(tok(t, add_special_tokens=False)["input_ids"]),
            MAX_SEQUENCE_TOKENS,
            MAX_QUESTION_TOKENS,
        )
        emb = stats["embedding_tokens"]
        bert = stats["reader_tokens"]
        print(
            f"chunk={size} overlap={overlap} -> passages={stats['passages']} "
            f"| sbert_max={emb['max']}/{emb['budget']} (over={emb['exceeding_budget']}) "
            f"| bert_max={bert['max']}/{bert['budget']} (over={bert['exceeding_budget']})"
        )
    return 0


def _cmd_report(args) -> int:
    out = generate_evaluation_report(
        retrieval_path=args.retrieval_results,
        qa_path=args.qa_results,
        threshold_path=args.threshold_file,
        corpus_meta_path=args.corpus_meta,
        train_meta_path=args.train_meta,
        report_out=args.report_out,
        log_out=args.log_out,
    )
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("prep-squad", help="export a SQuAD 1.1 or 2.0 validation/test subset")
    ps.add_argument("--docs-dir", default="data/squad/docs")
    ps.add_argument("--val-out", default="data/squad/val.jsonl")
    ps.add_argument("--test-out", default="data/squad/test.jsonl")
    ps.add_argument("--max-articles", type=int, default=8)
    ps.add_argument("--version", choices=("1.1", "2.0"), default="2.0")
    ps.set_defaults(fn=_cmd_prep_squad)

    pn = sub.add_parser("prep-nq", help="convert Kaggle Natural Questions CSV")
    pn.add_argument("csv_path")
    pn.add_argument("--docs-dir", default="data/nq_docs")
    pn.add_argument("--val-out", default="data/eval/nq_val.jsonl")
    pn.add_argument("--test-out", default="data/eval/nq_test.jsonl")
    pn.add_argument("--max-rows", type=int, default=200)
    pn.set_defaults(fn=_cmd_prep_nq)

    b = sub.add_parser("build", help="build and save BM25 + FAISS index")
    b.add_argument("paths", nargs="+")
    b.add_argument("--index", default=DEFAULT_INDEX_DIR)
    b.add_argument("--chunk-size", type=int, default=CHUNK_SIZE_WORDS)
    b.add_argument("--overlap", type=int, default=CHUNK_OVERLAP_WORDS)
    b.set_defaults(fn=_cmd_build)

    tr = sub.add_parser("train", help="fine-tune bert-base-cased on SQuAD 2.0 (or 1.1)")
    tr.add_argument("--base-model", default=BASE_QA_MODEL)
    tr.add_argument("--output-dir", default=LOCAL_FINETUNED_DIR)
    tr.add_argument("--max-train-samples", type=int)
    tr.add_argument("--val-ratio", type=float, default=0.15)
    tr.add_argument("--epochs", type=float, default=2.0)
    tr.add_argument("--max-steps", type=int, default=-1)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--learning-rate", type=float, default=3e-5)
    tr.add_argument("--max-length", type=int, default=384)
    tr.add_argument("--dataset-version", choices=("1.1", "2.0"), default="2.0")
    tr.set_defaults(fn=_cmd_train)

    tu = sub.add_parser("tune", help="validate k and tune no-answer threshold on validation JSONL")
    tu.add_argument("questions")
    tu.add_argument("--index", default=DEFAULT_INDEX_DIR)
    tu.add_argument("--model", default=PRETRAINED_QA_MODEL)
    tu.add_argument("-k", "--top-k", type=int, default=None)
    tu.add_argument("--k-candidates", type=int, nargs="+", default=[1, 3, 5])
    tu.add_argument("--threshold-file", default=THRESHOLD_FILE)
    tu.set_defaults(fn=_cmd_tune)

    er = sub.add_parser("eval-retrieval", help="compute Recall@k and MRR")
    er.add_argument("questions")
    er.add_argument("--index", default=DEFAULT_INDEX_DIR)
    er.add_argument("--include-tfidf", action="store_true")
    er.add_argument("-o", "--output")
    er.set_defaults(fn=_cmd_eval_retrieval)

    eq = sub.add_parser("eval-qa", help="evaluate end-to-end QA and write error_analysis.csv")
    eq.add_argument("questions")
    eq.add_argument("--index", default=DEFAULT_INDEX_DIR)
    eq.add_argument("--model", default=PRETRAINED_QA_MODEL)
    eq.add_argument("-k", "--top-k", type=int, default=None)
    eq.add_argument("--threshold", type=float)
    eq.add_argument("--threshold-file", default=THRESHOLD_FILE)
    eq.add_argument("--include-tfidf", action="store_true")
    eq.add_argument("-o", "--output-dir", default="results")
    eq.set_defaults(fn=_cmd_eval_qa)

    ak = sub.add_parser("ask", help="ask a single question")
    ak.add_argument("question")
    ak.add_argument("--index", default=DEFAULT_INDEX_DIR)
    ak.add_argument("--model", default=PRETRAINED_QA_MODEL)
    ak.add_argument("--method", choices=(*ALL_METHODS, "both"), default="both")
    ak.add_argument("-k", "--top-k", type=int, default=TOP_K)
    ak.add_argument("--threshold", type=float)
    ak.add_argument("--threshold-file", default=THRESHOLD_FILE)
    ak.set_defaults(fn=_cmd_ask)

    vc = sub.add_parser("validate-chunking", help="check chunk token counts")
    vc.add_argument("paths", nargs="+")
    vc.add_argument("--model", default=PRETRAINED_QA_MODEL)
    vc.add_argument("--chunk-sizes", type=int, nargs="+", default=[100, CHUNK_SIZE_WORDS, 200])
    vc.add_argument("--overlap", type=int, default=CHUNK_OVERLAP_WORDS)
    vc.set_defaults(fn=_cmd_validate_chunking)

    rp = sub.add_parser("report", help="generate Milestone 2 evaluation report and implementation log")
    rp.add_argument("--retrieval-results", default="results/retrieval_results.json")
    rp.add_argument("--qa-results", default="results/qa_results.json")
    rp.add_argument("--threshold-file", default=THRESHOLD_FILE)
    rp.add_argument("--corpus-meta", default=None)
    rp.add_argument("--train-meta", default=f"{LOCAL_FINETUNED_DIR}/training_meta.json")
    rp.add_argument("--report-out", default="results/evaluation_report.md")
    rp.add_argument("--log-out", default="results/implementation_log.json")
    rp.set_defaults(fn=_cmd_report)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
