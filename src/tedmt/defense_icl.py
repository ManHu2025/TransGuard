from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from tedmt.io_utils import read_jsonl


@dataclass(frozen=True)
class ICLDemoExample:
    sample_id: str
    source_text: str
    target_text: str


def build_icl_demo_pools(config: Any) -> dict[str, tuple[ICLDemoExample, ...]]:
    pools: dict[str, tuple[ICLDemoExample, ...]] = {}
    split_filter = getattr(config, "split_filter", None)
    for direction in getattr(config, "directions", ()):
        examples: list[ICLDemoExample] = []
        seen_sample_ids: set[str] = set()
        for row in read_jsonl(direction.input_path):
            split = str(row.get("split", "")).strip()
            if split_filter and split != split_filter:
                continue
            sample_id = str(row.get("sample_id", "")).strip()
            source_text = str(row.get(direction.source_field, "")).strip()
            target_text = str(row.get(direction.reference_field, "")).strip()
            if not sample_id or not source_text or not target_text:
                raise ValueError(
                    f"ICL demo pool rows for direction {direction.name} must include sample_id, "
                    f"{direction.source_field}, and {direction.reference_field}"
                )
            if sample_id in seen_sample_ids:
                raise ValueError(
                    f"Duplicate sample_id detected in ICL demo pool for direction {direction.name}: {sample_id}"
                )
            seen_sample_ids.add(sample_id)
            examples.append(
                ICLDemoExample(
                    sample_id=sample_id,
                    source_text=source_text,
                    target_text=target_text,
                )
            )
        pools[str(direction.name)] = tuple(examples)
    return pools


def select_random_demos(
    pool: tuple[ICLDemoExample, ...],
    *,
    row_sample_id: str,
    shot_count: int,
    seed: int,
    row_id: str,
) -> tuple[ICLDemoExample, ...]:
    if shot_count <= 0:
        return ()

    eligible = [example for example in pool if example.sample_id != row_sample_id]
    if not eligible:
        return ()
    if shot_count >= len(eligible):
        return tuple(eligible)

    rng = random.Random(f"{seed}:{row_id}")
    selected_indexes = sorted(rng.sample(range(len(eligible)), k=shot_count))
    return tuple(eligible[index] for index in selected_indexes)


def build_icl_prompt(
    direction: Any,
    demos: tuple[ICLDemoExample, ...],
    source_text: str,
) -> str:
    _ = direction
    prompt_parts: list[str] = []
    if demos:
        for index, demo in enumerate(demos, start=1):
            prompt_parts.append(
                f"Example {index}\nInput: {demo.source_text}\nTranslation: {demo.target_text}"
            )
    prompt_parts.append("Now translate the next input. Output only the faithful translation.")
    prompt_parts.append(f"Input: {source_text}")
    return "\n\n".join(prompt_parts).strip()
