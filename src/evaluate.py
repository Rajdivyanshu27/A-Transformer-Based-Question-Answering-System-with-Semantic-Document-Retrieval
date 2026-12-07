"""Milestone 2 Step 5 evaluation: Recall@k, MRR, EM, F1, abstention, threshold tuning, and error analysis."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import platform
import random
import re
import statistics
import string
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_THRESHOLD, TOP_K
from .models import Passage

K_VALUES = (1, 3, 5)
_PUNCT = set(string.punctuation)


@dataclass
class Question:
    question_id: str
    text: str
    gold_ids: set[str]
    answerable: bool = True
    answers: tuple[str, ...] = ()


def _norm_ws(text: str) -> str:
    return " ".join(text.casefold().split())


def normalize_answer(text: str) -> str:
    """SQuAD-style answer normalisation: lower-case, drop punctuation & articles a/an/the."""
    no_punct = "".join(ch for ch in text.lower() if ch not in _PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", no_punct).split())


def _token_f1(prediction: str, reference: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    ref_toks = normalize_answer(reference).split()
    if not pred_toks or not ref_toks:
        return float(pred_toks == ref_toks)
    shared = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if shared == 0:
        return 0.0
    p, r = shared / len(pred_toks), shared / len(ref_toks)
    return 2.0 * p * r / (p + r)


def score_answer(prediction: str, references: tuple[str, ...]) -> tuple[float, float]:
    """Return best (Exact Match, token F1) across reference answers."""
    if not references:
        ok = float(prediction == "")
        return ok, ok
    if prediction == "":
        return 0.0, 0.0
    em = max(float(normalize_answer(prediction) == normalize_answer(ref)) for ref in references)
    f1 = max(_token_f1(prediction, ref) for ref in references)
    return em, f1


def load_questions(path: str | Path, passages: list[Passage]) -> list[Question]:
    """Load labelled JSONL questions and resolve evidence quotes to passage IDs."""
    known_ids = {p.passage_id for p in passages}
    norm_passages = [(p, _norm_ws(p.text)) for p in passages]
    questions: list[Question] = []
    seen: set[str] = set()

    for line_no, raw_line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw_line.strip():
            continue
        item = json.loads(raw_line)
        qid = str(item["id"])
        qtext = str(item["question"]).strip()
        if not qtext or qid in seen:
            raise ValueError(f"Line {line_no}: empty question or duplicate id '{qid}'")
        seen.add(qid)

        answerable = bool(item.get("answerable", True))
        answers = tuple(str(a).strip() for a in item.get("answers", []) if str(a).strip())
        gold = set(item.get("gold_passage_ids", []))
        if gold - known_ids:
            raise ValueError(f"Line {line_no}: unknown passage IDs {sorted(gold - known_ids)}")

        for ev in item.get("evidence", []):
            doc_name = ev["document"]
            quote = _norm_ws(ev["text"])
            matched = {p.passage_id for p, ptext in norm_passages if p.document_name == doc_name and quote in ptext}
            if not matched:
                raise ValueError(f"Line {line_no}: evidence '{ev['text']}' not found in '{doc_name}'")
            gold |= matched

        if answerable and not gold:
            raise ValueError(f"Line {line_no}: answerable question requires evidence or gold_passage_ids")
        if answerable and not answers:
            raise ValueError(f"Line {line_no}: answerable question requires non-empty 'answers'")
        if not answerable and gold:
            raise ValueError(f"Line {line_no}: unanswerable question cannot have gold evidence")
        questions.append(Question(qid, qtext, gold, answerable, answers))

    if not questions:
        raise ValueError(f"No questions found in '{path}'")
    return questions


def evaluate_retriever(retriever, questions: list[Question]) -> dict:
    """Compute Recall@1, Recall@3, Recall@5, MRR, 95% bootstrap CIs, and median full-ranking latency."""
    answerable = [q for q in questions if q.answerable]
    if not answerable:
        raise ValueError("Need at least one answerable question to evaluate retrieval")
    ranks: list[int | None] = []
    latencies_ms: list[float] = []
    n_passages = len(retriever.passages)
    for q in answerable:
        t0 = time.perf_counter()
        results = retriever.search(q.text, k=n_passages)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        rank = next((r.rank for r in results if r.passage.passage_id in q.gold_ids), None)
        ranks.append(rank)

    recall: dict[str, float] = {}
    recall_ci95: dict[str, list[float]] = {}
    for k in K_VALUES:
        hits = [1.0 if (r is not None and r <= k) else 0.0 for r in ranks]
        recall[f"@{k}"] = statistics.mean(hits)
        recall_ci95[f"@{k}"] = bootstrap_ci(hits)

    rr_values = [1.0 / r if r is not None else 0.0 for r in ranks]
    return {
        "method": retriever.name,
        "answerable_questions": len(answerable),
        "excluded_unanswerable": len(questions) - len(answerable),
        "passages": n_passages,
        "recall": recall,
        "recall_ci95": recall_ci95,
        "mrr": statistics.mean(rr_values),
        "mrr_ci95": bootstrap_ci(rr_values),
        "median_full_ranking_ms": statistics.median(latencies_ms),
    }


def collect_qa_records(pipeline, questions: list[Question], method: str, k: int = TOP_K) -> list[dict]:
    """Run retrieve-then-read once per question and collect threshold-independent records."""
    records: list[dict] = []
    for q in questions:
        res = pipeline.ask(q.text, method=method, k=k)
        retrieved_ids = [c.retrieved.passage.passage_id for c in res.candidates]
        gold_retrieved = any(pid in q.gold_ids for pid in retrieved_ids)
        ans_in_gold = any(
            c.retrieved.passage.passage_id in q.gold_ids
            and any(normalize_answer(ref) in normalize_answer(c.retrieved.passage.text) for ref in q.answers)
            for c in res.candidates
        ) if q.answerable else False
        records.append({
            "method": method,
            "id": q.question_id,
            "question": q.text,
            "answerable": q.answerable,
            "references": list(q.answers),
            "candidate_answer": res.best.span.text if res.best else "",
            "margin": res.best.span.margin if res.best else float("-inf"),
            "passage_id": res.best.retrieved.passage.passage_id if res.best else "",
            "source_document": res.best.retrieved.passage.document_name if res.best else "",
            "gold_ids": sorted(q.gold_ids),
            "gold_retrieved": gold_retrieved,
            "answer_in_gold_passage": ans_in_gold,
            "retrieval_ms": res.retrieval_ms,
            "reader_ms": res.reader_ms,
            "latency_ms": res.latency_ms,
        })
    return records


def validate_top_k(
    pipeline_factory,
    questions: list[Question],
    k_values: tuple[int, ...] = K_VALUES,
    methods: tuple[str, ...] = ("bm25", "sbert"),
) -> dict:
    """Validate top-k on development/validation data alongside threshold tuning."""
    if not k_values:
        raise ValueError("k_values cannot be empty")
    per_k: list[dict] = []
    best_entry: dict | None = None
    for k in k_values:
        pipeline = pipeline_factory()
        records = [r for m in methods for r in collect_qa_records(pipeline, questions, m, k)]
        tuned = select_threshold(records)
        entry = {
            "k": int(k),
            "threshold": tuned["threshold"],
            "validation_mean_f1": tuned["validation_mean_f1"],
            "validation_records": tuned["validation_records"],
            "median_latency_ms": statistics.median(r["latency_ms"] for r in records),
        }
        per_k.append(entry)
        if (best_entry is None
                or entry["validation_mean_f1"] > best_entry["validation_mean_f1"]
                or (entry["validation_mean_f1"] == best_entry["validation_mean_f1"]
                    and entry["k"] < best_entry["k"])):
            best_entry = entry
    return {
        "best_k": best_entry["k"],
        "threshold": best_entry["threshold"],
        "validation_mean_f1": best_entry["validation_mean_f1"],
        "validation_records": best_entry["validation_records"],
        "k_validation": per_k,
    }


def select_threshold(records: list[dict]) -> dict:
    """Pick the abstention margin threshold that maximises mean overall F1 on validation data."""
    if not any(r["answerable"] for r in records) or not any(not r["answerable"] for r in records):
        raise ValueError("Validation set must include both answerable and unanswerable questions")
    margins = sorted({r["margin"] for r in records if r["margin"] > float("-inf")})
    candidates = [margins[0] - 1.0] if margins else [0.0]
    candidates.extend((a + b) / 2.0 for a, b in zip(margins, margins[1:]))
    if margins:
        candidates.append(margins[-1] + 1.0)

    best_thr, best_f1 = 0.0, -1.0
    for thr in candidates:
        f1s = [
            score_answer(r["candidate_answer"] if r["margin"] > thr else "", tuple(r["references"]))[1]
            for r in records
        ]
        mean_f1 = statistics.mean(f1s)
        if mean_f1 > best_f1 or (mean_f1 == best_f1 and abs(thr) < abs(best_thr)):
            best_f1, best_thr = mean_f1, thr
    return {"threshold": float(best_thr), "validation_mean_f1": float(best_f1), "validation_records": len(records)}


def bootstrap_ci(values: list[float], n_boot: int = 500, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    if len(set(values)) == 1:
        return [values[0], values[0]]
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(n_boot))
    return [means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]]


def _categorise(rec: dict, prediction: str, em: float, f1: float) -> tuple[str, str]:
    """Return (detailed_category, pdf_failure_category) separating the 5 Milestone 2 failure modes."""
    if not rec["answerable"]:
        if prediction == "":
            return "correct_abstention", "none"
        return "false_answer", "missing_evidence"
    if not rec["gold_retrieved"]:
        return "retrieval_miss", "retrieval_miss"
    if not rec.get("answer_in_gold_passage", True):
        return "text_extraction_error", "text_extraction_error"
    if prediction == "":
        return "false_abstention", "wrong_span"
    if em == 1.0:
        if rec["passage_id"] in rec["gold_ids"]:
            return "correct", "none"
        return "match_outside_gold_passage", "ambiguity"
    if rec["passage_id"] not in rec["gold_ids"]:
        return "wrong_passage_candidate", "ambiguity"
    return ("partial_span" if f1 > 0.0 else "wrong_answer"), "wrong_span"


def evaluate_qa_records(records: list[dict], threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Compute EM, F1, SQuAD-style HasAns/NoAns, abstention, latency, CIs, and failure categories."""
    overall_em, overall_f1 = [], []
    ans_em, ans_f1 = [], []
    unans_acc = []
    abstained = 0
    correct_abstain = 0
    false_answers = 0
    cat_counts: Counter[str] = Counter()
    failure_counts: Counter[str] = Counter()
    per_question: list[dict] = []

    for rec in records:
        pred = rec["candidate_answer"] if rec["margin"] > threshold else ""
        em, f1 = score_answer(pred, tuple(rec["references"]))
        category, failure_cat = _categorise(rec, pred, em, f1)
        cat_counts[category] += 1
        if failure_cat != "none":
            failure_counts[failure_cat] += 1
        overall_em.append(em)
        overall_f1.append(f1)
        if pred == "":
            abstained += 1
        if rec["answerable"]:
            ans_em.append(em)
            ans_f1.append(f1)
        else:
            unans_acc.append(em)
            if pred == "":
                correct_abstain += 1
            else:
                false_answers += 1

        per_question.append({
            "method": rec["method"],
            "id": rec["id"],
            "question": rec["question"],
            "answerable": rec["answerable"],
            "references": rec["references"],
            "prediction": pred,
            "margin": round(rec["margin"], 4) if rec["margin"] > float("-inf") else None,
            "exact_match": em,
            "f1": round(f1, 4),
            "gold_retrieved": rec["gold_retrieved"],
            "answer_in_gold_passage": rec.get("answer_in_gold_passage", True),
            "source_document": rec.get("source_document", ""),
            "passage_id": rec["passage_id"],
            "retrieval_ms": round(rec.get("retrieval_ms", 0.0), 3),
            "reader_ms": round(rec.get("reader_ms", 0.0), 3),
            "category": category,
            "failure_category": failure_cat,
            "manual_category": "",
            "notes": "",
        })

    n_unans = len(unans_acc)
    n_ans = len(ans_em)
    squad_official = {
        "exact": 100.0 * statistics.mean(overall_em),
        "f1": 100.0 * statistics.mean(overall_f1),
        "total": len(records),
        "HasAns_exact": 100.0 * statistics.mean(ans_em) if ans_em else None,
        "HasAns_f1": 100.0 * statistics.mean(ans_f1) if ans_f1 else None,
        "HasAns_total": n_ans,
        "NoAns_exact": 100.0 * statistics.mean(unans_acc) if unans_acc else None,
        "NoAns_f1": 100.0 * statistics.mean(unans_acc) if unans_acc else None,
        "NoAns_total": n_unans,
    }
    return {
        "total_questions": len(records),
        "overall": {
            "exact_match": statistics.mean(overall_em),
            "f1": statistics.mean(overall_f1),
            "em_ci95": bootstrap_ci(overall_em),
            "f1_ci95": bootstrap_ci(overall_f1),
        },
        "answerable": {
            "count": n_ans,
            "exact_match": statistics.mean(ans_em),
            "f1": statistics.mean(ans_f1),
            "em_ci95": bootstrap_ci(ans_em),
            "f1_ci95": bootstrap_ci(ans_f1),
        } if ans_em else None,
        "unanswerable": {
            "count": n_unans,
            "exact_match": statistics.mean(unans_acc),
            "em_ci95": bootstrap_ci(unans_acc),
        } if n_unans else None,
        "squad_official": squad_official,
        "no_answer_precision": (correct_abstain / abstained) if abstained else None,
        "no_answer_recall": (correct_abstain / n_unans) if n_unans else None,
        "false_answer_rate": (false_answers / n_unans) if n_unans else None,
        "median_latency_ms": statistics.median(r["latency_ms"] for r in records),
        "median_retrieval_ms": statistics.median(r.get("retrieval_ms", 0.0) for r in records),
        "median_reader_ms": statistics.median(r.get("reader_ms", 0.0) for r in records),
        "model_loading_excluded": True,
        "error_categories": dict(cat_counts),
        "failure_categories": {
            key: failure_counts.get(key, 0)
            for key in ("retrieval_miss", "wrong_span", "missing_evidence", "ambiguity", "text_extraction_error")
        },
        "per_question": per_question,
    }


def summarize_error_analysis(reports: dict[str, dict]):
    """Build a pandas summary table of failure categories across retrieval methods."""
    import pandas as pd

    rows = [
        {"method": method, **report["failure_categories"], "total_questions": report["total_questions"]}
        for method, report in reports.items()
    ]
    return pd.DataFrame(rows)


def write_error_analysis_csv(reports: dict[str, dict], out_path: str | Path) -> None:
    fields = [
        "method", "id", "answerable", "question", "references", "prediction", "margin",
        "exact_match", "f1", "gold_retrieved", "answer_in_gold_passage", "source_document",
        "passage_id", "retrieval_ms", "reader_ms", "category", "failure_category",
        "manual_category", "notes",
    ]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        for report in reports.values():
            for row in report["per_question"]:
                clean = {**row, "references": " | ".join(row["references"])}
                for key in ("id", "question", "references", "prediction"):
                    if str(clean[key]).startswith(("=", "+", "-", "@")):
                        clean[key] = "'" + str(clean[key])
                writer.writerow(clean)


def package_versions() -> dict[str, str]:
    """Record Python and key package versions for the Milestone 2 implementation log."""
    installed = {d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions()}
    packages = (
        "torch", "transformers", "sentence-transformers", "faiss-cpu",
        "rank-bm25", "scikit-learn", "pymupdf", "python-docx",
        "streamlit", "datasets", "pandas", "numpy",
    )
    versions = {"python": platform.python_version()}
    for pkg in packages:
        versions[pkg] = installed.get(pkg, "not-installed")
    return versions


def generate_evaluation_report(
    retrieval_path: str | Path = "results/retrieval_results.json",
    qa_path: str | Path = "results/qa_results.json",
    threshold_path: str | Path = "results/threshold.json",
    corpus_meta_path: str | Path | None = None,
    train_meta_path: str | Path = "models/bert-squad2-local/training_meta.json",
    report_out: str | Path = "results/evaluation_report.md",
    log_out: str | Path = "results/implementation_log.json",
) -> dict:
    """Generate the Milestone 2 evaluation report (Markdown) and implementation log (JSON)."""
    ret_data = json.loads(Path(retrieval_path).read_text(encoding="utf-8")) if Path(retrieval_path).is_file() else None
    qa_data = json.loads(Path(qa_path).read_text(encoding="utf-8")) if Path(qa_path).is_file() else None
    thr_data = json.loads(Path(threshold_path).read_text(encoding="utf-8")) if Path(threshold_path).is_file() else None
    corpus_meta = (
        json.loads(Path(corpus_meta_path).read_text(encoding="utf-8"))
        if corpus_meta_path and Path(corpus_meta_path).is_file()
        else None
    )
    train_meta = json.loads(Path(train_meta_path).read_text(encoding="utf-8")) if Path(train_meta_path).is_file() else None

    if not qa_data and not ret_data:
        raise FileNotFoundError("Neither retrieval_results.json nor qa_results.json exists yet.")

    index_meta = (qa_data or ret_data).get("index", {})
    hw = (qa_data or {}).get("hardware") or hardware_info()
    pkgs = (qa_data or {}).get("package_versions") or package_versions()

    impl_log = {
        "hardware": hw,
        "package_versions": pkgs,
        "corpus_metadata": corpus_meta,
        "index_manifest": index_meta,
        "threshold_tuning": thr_data,
        "local_training_meta": train_meta,
        "qa_runtime_settings": {
            "reader_model": qa_data.get("reader_model") if qa_data else None,
            "top_k": qa_data.get("top_k") if qa_data else None,
            "threshold": qa_data.get("threshold") if qa_data else None,
            "threshold_source": qa_data.get("threshold_source") if qa_data else None,
            "questions_file": qa_data.get("questions_file") if qa_data else None,
            "model_loading_excluded_from_latency": True,
        } if qa_data else None,
    }
    log_p = Path(log_out)
    log_p.parent.mkdir(parents=True, exist_ok=True)
    log_p.write_text(json.dumps(impl_log, indent=2), encoding="utf-8")

    lines = ["# Evaluation Report & Implementation Log", ""]
    lines.append("## 1. Corpus & Experimental Setup")
    if corpus_meta:
        lines.append(
            f"- **Domain Collection**: {corpus_meta.get('dataset_name')} "
            f"(v{corpus_meta.get('dataset_version')}) — {corpus_meta.get('source_documents')} source documents, "
            f"{index_meta.get('passage_count', 'n/a')} passages, "
            f"{corpus_meta.get('val_questions')} validation / {corpus_meta.get('test_questions')} test questions."
        )
        lines.append(f"- **Usage Conditions**: {corpus_meta.get('usage_conditions')}")
    else:
        lines.append(
            f"- **Indexed Corpus**: {index_meta.get('document_count', 'n/a')} document(s), "
            f"{index_meta.get('passage_count', 'n/a')} passages."
        )
    idx_sec = index_meta.get("indexing_seconds") or {}
    lines.append(
        f"- **Offline Indexing Time (measured separately)**: BM25 `{idx_sec.get('bm25', 'n/a')}s`, "
        f"Sentence-BERT + FAISS `{idx_sec.get('sbert', 'n/a')}s`."
    )
    lines.append(
        f"- **Hardware**: {hw.get('platform')} | CPU `{hw.get('processor')}` "
        f"({hw.get('cpu_count')} cores, {hw.get('ram_gb')} GB RAM)."
    )
    lines.append(
        f"- **Models**: Embeddings `{index_meta.get('embedding_model', 'n/a')}` | "
        f"Reader `{(qa_data or {}).get('reader_model', 'n/a')}`."
    )
    if thr_data:
        lines.append(
            f"- **Validation Tuning**: Selected `k={thr_data.get('top_k')}`, "
            f"`threshold={thr_data.get('threshold'):.4f}` (val mean F1 `{thr_data.get('validation_mean_f1'):.3f}`)."
        )
    lines.append("")

    if ret_data:
        lines.extend([
            "## 2. Retrieval Evaluation",
            "",
            "| Method | Answerable N | Recall@1 (95% CI) | Recall@3 (95% CI) | Recall@5 (95% CI) | MRR (95% CI) | Median Full-Rank (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in ret_data["results"]:
            rec, rci = r["recall"], r.get("recall_ci95", {})
            mci = r.get("mrr_ci95", [r["mrr"], r["mrr"]])
            cols = [
                f"{rec['@1']:.3f} [{rci['@1'][0]:.2f}, {rci['@1'][1]:.2f}]" if "@1" in rci else f"{rec['@1']:.3f}",
                f"{rec['@3']:.3f} [{rci['@3'][0]:.2f}, {rci['@3'][1]:.2f}]" if "@3" in rci else f"{rec['@3']:.3f}",
                f"{rec['@5']:.3f} [{rci['@5'][0]:.2f}, {rci['@5'][1]:.2f}]" if "@5" in rci else f"{rec['@5']:.3f}",
                f"{r['mrr']:.3f} [{mci[0]:.2f}, {mci[1]:.2f}]",
                f"{r['median_full_ranking_ms']:.2f}",
            ]
            lines.append(f"| {r['method']} | {r['answerable_questions']} | " + " | ".join(cols) + " |")
        lines.append("")

    if qa_data:
        lines.extend([
            "## 3. End-to-End QA, Abstention, and Latency",
            f"Evaluated on `{qa_data.get('questions_file')}` (`k={qa_data.get('top_k')}`, "
            f"`threshold={qa_data.get('threshold'):.4f}` [{qa_data.get('threshold_source')}], "
            f"model loading excluded from latency: `{qa_data.get('model_loading_excluded', True)}`).",
            "",
            "| Method | N | EM (95% CI) | F1 (95% CI) | Ans F1 | Unans Acc | No-Ans Prec | No-Ans Rec | False-Ans Rate | Median Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for method, rep in qa_data["results"].items():
            ov = rep["overall"]
            ans_f1 = f"{rep['answerable']['f1']:.3f}" if rep.get("answerable") else "n/a"
            unans_acc = f"{rep['unanswerable']['exact_match']:.3f}" if rep.get("unanswerable") else "n/a"
            nap = f"{rep['no_answer_precision']:.3f}" if rep["no_answer_precision"] is not None else "n/a"
            nar = f"{rep['no_answer_recall']:.3f}" if rep["no_answer_recall"] is not None else "n/a"
            far = f"{rep['false_answer_rate']:.3f}" if rep["false_answer_rate"] is not None else "n/a"
            lines.append(
                f"| {method} | {rep['total_questions']} | "
                f"{ov['exact_match']:.3f} [{ov['em_ci95'][0]:.2f}, {ov['em_ci95'][1]:.2f}] | "
                f"{ov['f1']:.3f} [{ov['f1_ci95'][0]:.2f}, {ov['f1_ci95'][1]:.2f}] | "
                f"{ans_f1} | {unans_acc} | {nap} | {nar} | {far} | {rep['median_latency_ms']:.1f} |"
            )
        lines.extend([
            "",
            "## 4. Failure Category Breakdown",
            "",
            "| Method | Retrieval Miss | Wrong Span | Missing Evidence | Ambiguity | Text Extraction Error |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for method, rep in qa_data["results"].items():
            fc = rep.get("failure_categories", {})
            lines.append(
                f"| {method} | {fc.get('retrieval_miss', 0)} | {fc.get('wrong_span', 0)} | "
                f"{fc.get('missing_evidence', 0)} | {fc.get('ambiguity', 0)} | {fc.get('text_extraction_error', 0)} |"
            )
        sample_n = next(iter(qa_data["results"].values()))["total_questions"]
        if sample_n < 50:
            lines.extend([
                "",
                f"> **Interpretation Note**: Because the held-out domain test set has a small sample size (`N={sample_n}`), "
                "confidence intervals are wide and comparative differences should be interpreted cautiously alongside "
                "larger SQuAD benchmark runs.",
            ])

    lines.extend([
        "",
        "## 5. Package Versions (Implementation Log)",
        "",
        ", ".join(f"`{k}=={v}`" for k, v in pkgs.items()),
        "",
    ])
    rep_p = Path(report_out)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text("\n".join(lines), encoding="utf-8")
    return {"report_path": str(rep_p), "log_path": str(log_p)}


def hardware_info() -> dict:
    ram_gb = None
    if sys.platform == "win32":
        import ctypes

        class _Mem(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _Mem(dwLength=ctypes.sizeof(_Mem))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            ram_gb = round(st.ullTotalPhys / (1024 ** 3), 2)
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
    }
