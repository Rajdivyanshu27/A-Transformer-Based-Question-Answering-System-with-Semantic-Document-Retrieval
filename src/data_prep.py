"""Milestone 2 Step 1 data preparation: SQuAD 1.1/2.0 and Kaggle NQ benchmark exporters."""

from __future__ import annotations

import csv
import html
import json
import re
from collections import defaultdict
from pathlib import Path

_HTML_TAG = re.compile(r"<[^>]+>")


def _clean_html(text: str) -> str:
    return " ".join(_HTML_TAG.sub(" ", html.unescape(text)).split())


def export_squad_benchmark(
    docs_dir: str | Path = "data/squad/docs",
    val_out: str | Path = "data/squad/val.jsonl",
    test_out: str | Path = "data/squad/test.jsonl",
    max_articles: int = 8,
    version: str = "2.0",
) -> dict:
    """Export SQuAD 1.1 or 2.0 subsets using official train for val tuning and official dev for held-out testing."""
    from datasets import load_dataset

    if version not in {"1.1", "2.0"}:
        raise ValueError("version must be '1.1' or '2.0'")
    dataset_id = "rajpurkar/squad" if version == "1.1" else "rajpurkar/squad_v2"

    train_ds = load_dataset(dataset_id, split="train")
    dev_ds = load_dataset(dataset_id, split="validation")

    val_articles = max(1, max_articles // 2)
    test_articles = max(1, max_articles - val_articles)

    def _collect(ds, limit: int) -> dict[str, list[dict]]:
        by_art: dict[str, list[dict]] = defaultdict(list)
        for row in ds:
            title = str(row["title"])
            if len(by_art) >= limit and title not in by_art:
                continue
            by_art[title].append(dict(row))
        return by_art

    val_by_art = _collect(train_ds, val_articles)
    test_by_art = _collect(dev_ds, test_articles)

    docs_path = Path(docs_dir)
    docs_path.mkdir(parents=True, exist_ok=True)

    counts = {"dataset": dataset_id, "version": version, "articles": len(val_by_art) + len(test_by_art),
              "val_questions": 0, "test_questions": 0}
    for official_split, by_art, out_file, key in (
        ("train", val_by_art, Path(val_out), "val_questions"),
        ("validation", test_by_art, Path(test_out), "test_questions"),
    ):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for idx, title in enumerate(sorted(by_art), start=1):
            rows = by_art[title]
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_") or f"squad_{official_split}_{idx}"
            doc_name = f"{official_split}_{safe_name}.txt"
            contexts = list(dict.fromkeys(r["context"].strip() for r in rows))
            (docs_path / doc_name).write_text("\n\n".join(contexts), encoding="utf-8")
            for r in rows:
                ans = list(dict.fromkeys(t.strip() for t in (r["answers"].get("text") or []) if t.strip()))
                base = {
                    "id": str(r["id"]),
                    "title": title,
                    "question": r["question"].strip(),
                    "context": r["context"].strip(),
                    "dataset": dataset_id,
                    "dataset_version": version,
                    "official_split": official_split,
                }
                if ans:
                    lines.append(json.dumps({
                        **base,
                        "answerable": True,
                        "answers": ans,
                        "evidence": [{"document": doc_name, "text": ans[0]}],
                    }))
                else:
                    lines.append(json.dumps({**base, "answerable": False}))
        out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts[key] = len(lines)
    return counts


def export_nq_csv(
    csv_path: str | Path,
    docs_dir: str | Path = "data/nq_docs",
    val_out: str | Path = "data/eval/nq_val.jsonl",
    test_out: str | Path = "data/eval/nq_test.jsonl",
    max_rows: int = 200,
    docs_per_file: int = 20,
) -> dict:
    """Convert Kaggle Natural-Questions-Filtered.csv / Base.csv into TXT + val/test JSONL."""
    docs_path = Path(docs_dir)
    docs_path.mkdir(parents=True, exist_ok=True)
    usable: list[dict] = []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        for idx, row in enumerate(csv.DictReader(handle)):
            q = _clean_html(row.get("question") or "")
            long_a = _clean_html(row.get("long_answer") or "")
            short_a = _clean_html(row.get("short_answer") or "")
            if not q or not long_a or not short_a or short_a.upper() in {"YES", "NO"}:
                continue
            if " ".join(short_a.casefold().split()) not in " ".join(long_a.casefold().split()):
                continue
            usable.append({
                "id": str(row.get("id") or f"nq_{idx}"),
                "question": q if q.endswith("?") else f"{q}?",
                "long_answer": long_a, "short_answer": short_a,
            })
            if len(usable) >= max_rows:
                break
    split = max(1, len(usable) // 2)
    written = 0
    for tag, rows, out_p in (("val", usable[:split], Path(val_out)), ("test", usable[split:], Path(test_out))):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for i in range(0, len(rows), docs_per_file):
            grp = rows[i:i + docs_per_file]
            name = f"nq_{tag}_{i // docs_per_file + 1:03d}.txt"
            (docs_path / name).write_text("\n\n".join(r["long_answer"] for r in grp), encoding="utf-8")
            written += 1
            for r in grp:
                lines.append(json.dumps({
                    "id": r["id"], "question": r["question"], "answerable": True,
                    "answers": [r["short_answer"]], "evidence": [{"document": name, "text": r["short_answer"]}],
                }))
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"documents": written, "examples": len(usable)}
