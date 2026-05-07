from __future__ import annotations

import random
from pathlib import Path

from tedmt.io_utils import write_jsonl


def build_normalization_version(source_lang: str, target_lang: str) -> str:
    return f"ted2020-{source_lang}-{target_lang}-v1"


def build_field_suffix(language_code: str) -> str:
    normalized = str(language_code).strip().lower().replace("-", "_")
    if normalized.startswith("zh"):
        return "zh"
    return normalized


def prepare_subset_from_parallel_files(
    *,
    source_path: Path,
    target_path: Path,
    source_lang: str,
    target_lang: str,
    processed_path: Path,
    split_name: str,
    split_strategy: str,
    seed: int,
    offset: int,
    limit: int,
    normalization_version: str,
) -> dict:
    pairs = list(iter_parallel_lines(source_path, target_path))
    selected = select_subset(
        pairs,
        split_name=split_name,
        split_strategy=split_strategy,
        seed=seed,
        offset=offset,
        limit=limit,
        source_lang=source_lang,
        target_lang=target_lang,
        source_path=source_path,
        target_path=target_path,
        normalization_version=normalization_version,
    )
    write_jsonl(processed_path, selected)
    return {
        "normalization_version": normalization_version,
        "source_file": str(source_path),
        "target_file": str(target_path),
        "processed_path": str(processed_path),
        "row_count": len(selected),
        "split_strategy": split_strategy,
    }


def iter_parallel_lines(source_path: Path, target_path: Path):
    with source_path.open("r", encoding="utf-8") as source_handle, target_path.open("r", encoding="utf-8") as target_handle:
        for index, (source_line, target_line) in enumerate(zip(source_handle, target_handle)):
            source_line = source_line.strip()
            target_line = target_line.strip()
            if not source_line or not target_line:
                continue
            yield index, source_line, target_line


def select_subset(
    pairs,
    *,
    split_name: str,
    split_strategy: str,
    seed: int,
    offset: int,
    limit: int,
    source_lang: str,
    target_lang: str,
    source_path: Path,
    target_path: Path,
    normalization_version: str,
) -> list[dict]:
    indexed = list(pairs)
    indices = list(range(len(indexed)))
    random.Random(seed).shuffle(indices)
    selected_indices = indices[offset : offset + limit]
    selected_rows: list[dict] = []
    source_field = f"source_{build_field_suffix(source_lang)}"
    reference_field = f"reference_{build_field_suffix(target_lang)}"
    for rank, original_idx in enumerate(selected_indices):
        line_number, source_text, target_text = indexed[original_idx]
        sample_id = f"{split_name}-{rank:06d}"
        selected_rows.append(
            {
                "sample_id": sample_id,
                "split": split_name,
                "split_strategy": split_strategy,
                source_field: source_text,
                reference_field: target_text,
                "source_length": len(source_text),
                "reference_length": len(target_text),
                "upstream_line_number": line_number,
                "source_file": str(source_path),
                "target_file": str(target_path),
                "normalization_version": normalization_version,
            }
        )
    return selected_rows
