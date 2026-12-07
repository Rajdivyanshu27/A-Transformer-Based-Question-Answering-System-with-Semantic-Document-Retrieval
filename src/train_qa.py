"""Fine-tune bert-base-cased on SQuAD 2.0 with article-level validation split (Milestone 2 Step 4)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from .config import BASE_QA_MODEL, LOCAL_FINETUNED_DIR, MAX_SEQUENCE_TOKENS, WINDOW_STRIDE_TOKENS


def split_by_article(
    examples: list[dict], val_ratio: float = 0.1, seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split SQuAD examples by article title to prevent context leakage across train/val."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")
    titles = sorted({str(ex.get("title") or ex["id"]) for ex in examples})
    if len(titles) < 2:
        raise ValueError("Need at least two distinct article titles to split")
    rng = random.Random(seed)
    rng.shuffle(titles)
    val_count = max(1, min(len(titles) - 1, round(len(titles) * val_ratio)))
    val_titles = set(titles[:val_count])
    train = [ex for ex in examples if str(ex.get("title") or ex["id"]) not in val_titles]
    val = [ex for ex in examples if str(ex.get("title") or ex["id"]) in val_titles]
    return train, val


def prepare_train_features(
    examples: dict[str, list],
    tokenizer,
    max_length: int = MAX_SEQUENCE_TOKENS,
    stride: int = WINDOW_STRIDE_TOKENS,
) -> dict[str, list]:
    """Tokenize SQuAD 2.0 examples with overlapping windows and map span/no-answer targets."""
    questions = [q.lstrip() for q in examples["question"]]
    tokenized = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")
    start_positions: list[int] = []
    end_positions: list[int] = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        seq_ids = tokenized.sequence_ids(i)
        answers = examples["answers"][sample_mapping[i]]
        starts = answers.get("answer_start") or []
        texts = answers.get("text") or []

        if not starts or not texts:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        start_char = int(starts[0])
        end_char = start_char + len(texts[0])

        token_start = 0
        while token_start < len(seq_ids) and seq_ids[token_start] != 1:
            token_start += 1
        token_end = len(input_ids) - 1
        while token_end >= 0 and seq_ids[token_end] != 1:
            token_end -= 1

        if (token_start >= len(offsets) or token_end < 0
                or not (offsets[token_start][0] <= start_char and offsets[token_end][1] >= end_char)):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        context_start, context_end = token_start, token_end
        while token_start <= context_end and offsets[token_start][0] <= start_char:
            token_start += 1
        start_positions.append(token_start - 1)
        while token_end >= context_start and offsets[token_end][1] >= end_char:
            token_end -= 1
        end_positions.append(token_end + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized


def finetune_squad2(
    base_model: str = BASE_QA_MODEL,
    output_dir: str | Path = LOCAL_FINETUNED_DIR,
    max_train_samples: int | None = None,
    val_ratio: float = 0.15,
    epochs: float = 2.0,
    max_steps: int = -1,
    batch_size: int = 8,
    learning_rate: float = 3e-5,
    max_length: int = MAX_SEQUENCE_TOKENS,
    stride: int = WINDOW_STRIDE_TOKENS,
    seed: int = 42,
    dataset_version: str = "2.0",
) -> dict:
    """Fine-tune a BERT model on SQuAD 2.0 (or 1.1) and save the checkpoint + metadata."""
    import torch
    from datasets import Dataset, load_dataset
    from transformers import (
        AutoModelForQuestionAnswering, AutoTokenizer, DefaultDataCollator,
        Trainer, TrainingArguments,
    )

    if dataset_version not in {"1.1", "2.0"}:
        raise ValueError("dataset_version must be '1.1' or '2.0'")
    dataset_id = "rajpurkar/squad" if dataset_version == "1.1" else "rajpurkar/squad_v2"
    raw_ds = load_dataset(dataset_id, split="train")
    if max_train_samples:
        raw_ds = raw_ds.shuffle(seed=seed).select(range(min(max_train_samples, len(raw_ds))))
    examples = [dict(row) for row in raw_ds]
    train_rows, val_rows = split_by_article(examples, val_ratio=val_ratio, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(base_model)

    train_ds = Dataset.from_list(train_rows).map(
        lambda b: prepare_train_features(b, tokenizer, max_length=max_length, stride=stride),
        batched=True, remove_columns=list(train_rows[0].keys()),
    )
    val_ds = Dataset.from_list(val_rows).map(
        lambda b: prepare_train_features(b, tokenizer, max_length=max_length, stride=stride),
        batched=True, remove_columns=list(val_rows[0].keys()),
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out_path),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        max_steps=max_steps,
        weight_decay=0.01,
        logging_steps=10,
        save_total_limit=1,
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=torch.cuda.is_available(),
        report_to="none",
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DefaultDataCollator(),
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    meta = {
        "base_model": base_model,
        "dataset": dataset_id,
        "dataset_version": dataset_version,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "max_length": max_length,
        "stride": stride,
        "epochs": epochs,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "train_loss": float(train_result.training_loss),
        "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
    }
    (out_path / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
