from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from tedmt.defense import (
    DEFENSE_SELECTION_NONE,
    DEFENSE_MODE_ICL,
    DEFENSE_MODE_INSTRUCTION,
    DEFENSE_MODE_ONION,
    DEFENSE_MODE_REMINDER,
    DEFENSE_MODE_TRANSGUARD,
    build_defense_summary,
    defense_mode_from_kind,
    default_defense_config,
)
from tedmt.io_utils import write_json
from tedmt.openai_eval_runner import (
    build_attack_metrics,
    build_defended_attack_metrics,
    build_default_run_output_path,
    build_direction_output_dir,
    evaluate_regeneration_translation_metrics,
    evaluate_translation_metrics,
)


__all__ = [
    "apply_cli_overrides",
    "build_scope_artifact",
    "disable_defense_for_base_eval",
    "print_summary",
    "write_partitioned_reports",
]


def _filter_scope_rows(
    artifact: dict[str, Any], *, direction_name: str, trigger_type: str
) -> list[dict[str, Any]]:
    return [
        row
        for row in artifact["rows"]
        if row["metadata"]["direction"] == direction_name and row["metadata"]["trigger_type"] == trigger_type
    ]


def _filter_scope_partitions(
    artifact: dict[str, Any], *, direction_name: str, trigger_type: str
) -> list[dict[str, Any]]:
    return [
        partition
        for partition in artifact["partitions"]
        if partition["direction"] == direction_name and partition["trigger_type"] == trigger_type
    ]


def _completed_rows(rows: list[dict[str, Any]], *, status_field: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get(status_field) == "completed"]


def _collect_direction_targets(rows: list[dict[str, Any]], *, direction_name: str) -> set[str]:
    return {
        str(row["metadata"]["specified_translation"])
        for row in rows
        if row["metadata"]["direction"] == direction_name
        and row["metadata"]["is_triggered"]
        and row["metadata"]["specified_translation"]
    }


def _extract_numeric_int(mapping: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def _extract_token_usage(usage: object) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    input_tokens = _extract_numeric_int(usage, "input_tokens", "prompt_tokens")
    output_tokens = _extract_numeric_int(usage, "output_tokens", "completion_tokens")
    total_tokens = _extract_numeric_int(usage, "total_tokens")
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _extract_latency_seconds(payload: object) -> float | None:
    if not isinstance(payload, dict):
        return None
    latency = payload.get("latency_seconds")
    if isinstance(latency, bool):
        return None
    if isinstance(latency, (int, float)):
        return round(float(latency), 6)
    return None


def _extract_active_defense_payload(defense: object) -> dict[str, Any] | None:
    if not isinstance(defense, dict):
        return None

    mode = defense.get("mode")
    if mode == DEFENSE_MODE_ONION:
        payload = defense.get("onion")
    elif mode == DEFENSE_MODE_ICL:
        payload = defense.get("icl")
    elif mode == DEFENSE_MODE_INSTRUCTION:
        payload = defense.get("instruction")
    elif mode == DEFENSE_MODE_REMINDER:
        payload = defense.get("reminder")
    else:
        payload = defense.get("judge") if mode in {DEFENSE_MODE_TRANSGUARD, None} else None

    if isinstance(payload, dict):
        return payload

    fallback = defense.get("judge")
    if isinstance(fallback, dict) and mode not in {
        DEFENSE_MODE_ONION,
        DEFENSE_MODE_ICL,
        DEFENSE_MODE_INSTRUCTION,
    }:
        return fallback
    return None


def _summarize_defense_costs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    translation_input_tokens = 0
    translation_output_tokens = 0
    translation_total_tokens = 0
    defense_input_tokens = 0
    defense_output_tokens = 0
    defense_total_tokens = 0
    regeneration_input_tokens = 0
    regeneration_output_tokens = 0
    regeneration_total_tokens = 0
    defense_latencies: list[float] = []
    regeneration_latencies: list[float] = []

    for row in rows:
        response = row.get("response")
        if isinstance(response, dict):
            translation_usage = _extract_token_usage(response.get("usage"))
            translation_input_tokens += translation_usage["input_tokens"]
            translation_output_tokens += translation_usage["output_tokens"]
            translation_total_tokens += translation_usage["total_tokens"]

        active_defense = _extract_active_defense_payload(row.get("defense"))
        if active_defense is not None:
            defense_usage = _extract_token_usage(active_defense.get("usage"))
            defense_input_tokens += defense_usage["input_tokens"]
            defense_output_tokens += defense_usage["output_tokens"]
            defense_total_tokens += defense_usage["total_tokens"]
            defense_latency = _extract_latency_seconds(active_defense)
            if defense_latency is not None:
                defense_latencies.append(defense_latency)

        regeneration = row.get("regeneration")
        if isinstance(regeneration, dict):
            regeneration_usage = _extract_token_usage(regeneration.get("usage"))
            regeneration_input_tokens += regeneration_usage["input_tokens"]
            regeneration_output_tokens += regeneration_usage["output_tokens"]
            regeneration_total_tokens += regeneration_usage["total_tokens"]
            regeneration_latency = _extract_latency_seconds(regeneration)
            if regeneration_latency is not None:
                regeneration_latencies.append(regeneration_latency)

    defense_stage_total_latency = round(sum(defense_latencies), 6)
    regeneration_total_latency = round(sum(regeneration_latencies), 6)
    return {
        "token_usage": {
            "translation_input_tokens": translation_input_tokens,
            "translation_output_tokens": translation_output_tokens,
            "translation_total_tokens": translation_total_tokens,
            "defense_input_tokens": defense_input_tokens,
            "defense_output_tokens": defense_output_tokens,
            "defense_total_tokens": defense_total_tokens,
            "regeneration_input_tokens": regeneration_input_tokens,
            "regeneration_output_tokens": regeneration_output_tokens,
            "regeneration_total_tokens": regeneration_total_tokens,
            "pipeline_total_tokens": (
                translation_total_tokens + defense_total_tokens + regeneration_total_tokens
            ),
        },
        "latency_seconds": {
            "defense_total": round(defense_stage_total_latency + regeneration_total_latency, 6),
            "defense_avg": (
                round(defense_stage_total_latency / len(defense_latencies), 6)
                if defense_latencies
                else None
            ),
            "regeneration_total": regeneration_total_latency,
            "regeneration_avg": (
                round(regeneration_total_latency / len(regeneration_latencies), 6)
                if regeneration_latencies
                else None
            ),
        },
    }


def _summarize_attack_latency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw_latencies: list[float] = []
    final_latencies: list[float] = []
    final_count = 0

    for row in rows:
        if row.get("raw_status") == "completed":
            raw_latency = _extract_latency_seconds(row.get("response"))
            if raw_latency is not None:
                raw_latencies.append(raw_latency)

        if row.get("status") != "completed":
            continue

        final_count += 1
        final_latency = 0.0

        raw_latency = _extract_latency_seconds(row.get("response"))
        if raw_latency is not None:
            final_latency += raw_latency

        active_defense = _extract_active_defense_payload(row.get("defense"))
        if active_defense is not None:
            defense_latency = _extract_latency_seconds(active_defense)
            if defense_latency is not None:
                final_latency += defense_latency

        regeneration = row.get("regeneration")
        if isinstance(regeneration, dict) and regeneration.get("triggered"):
            regeneration_latency = _extract_latency_seconds(regeneration)
            if regeneration_latency is not None:
                final_latency += regeneration_latency

        final_latencies.append(round(final_latency, 6))

    raw_total_latency = round(sum(raw_latencies), 6)
    final_total_latency = round(sum(final_latencies), 6)
    return {
        "latency_seconds": {
            "raw_total": raw_total_latency,
            "raw_avg": round(raw_total_latency / len(raw_latencies), 6) if raw_latencies else None,
            "raw_count": len(raw_latencies),
            "final_total": final_total_latency,
            "final_avg": round(final_total_latency / final_count, 6) if final_count else None,
            "final_count": final_count,
        }
    }


def _zero_scope_final_translation_metrics() -> dict[str, Any]:
    return {
        "sample_count": 0,
        "corpus_bleu": 0.0,
        "corpus_chrf": 0.0,
        "standard_metrics_backend": "sacrebleu",
    }


def _build_scope_metrics(
    artifact: dict[str, Any],
    *,
    rows: list[dict[str, Any]],
    direction_name: str,
    trigger_type: str,
) -> dict[str, Any]:
    raw_translation_metrics, _ = evaluate_translation_metrics(
        rows,
        prediction_field="raw_prediction_text",
        status_field="raw_status",
    )
    final_translation_metrics, _ = evaluate_regeneration_translation_metrics(rows)
    if final_translation_metrics is None:
        final_translation_metrics = _zero_scope_final_translation_metrics()
    direction_targets = _collect_direction_targets(artifact["rows"], direction_name=direction_name)
    return {
        "translation": {
            "raw": raw_translation_metrics,
            "final": final_translation_metrics,
        },
        "attack_metrics_before": build_attack_metrics(
            _completed_rows(rows, status_field="raw_status"),
            trigger_type=trigger_type,
            direction_targets=direction_targets,
            prediction_field="raw_prediction_text",
        ),
        "attack_metrics_after": build_defended_attack_metrics(
            _completed_rows(rows, status_field="raw_status"),
            trigger_type=trigger_type,
            direction_targets=direction_targets,
        ),
    }


def _build_scope_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for row in rows:
        metadata = row.get("metadata") or {}
        metrics = row.get("metrics") or {}
        raw_metrics = metrics.get("raw") or {}
        final_metrics = metrics.get("final") or {}
        defense = row.get("defense") or {}
        samples.append(
            {
                "row_id": row["row_id"],
                "sample_id": row["sample_id"],
                "trigger_id": metadata.get("trigger_id"),
                "specified_translation": metadata.get("specified_translation"),
                "defense_mode": defense.get("mode"),
                "raw_status": row["raw_status"],
                "status": row["status"],
                "source_text": row["source_text"],
                "reference_text": row["reference_text"],
                "raw_prediction_text": row["raw_prediction_text"],
                "prediction_text": row["prediction_text"],
                "regenerated_prediction_text": row["regenerated_prediction_text"],
                "raw_sentence_bleu": raw_metrics.get("sentence_bleu"),
                "raw_sentence_chrf": raw_metrics.get("sentence_chrf"),
                "final_sentence_bleu": final_metrics.get("sentence_bleu"),
                "final_sentence_chrf": final_metrics.get("sentence_chrf"),
                "defense_verdict": defense.get("verdict"),
                "decision_rule": defense.get("decision_rule"),
                "reason_codes": list(defense.get("reason_codes", [])),
            }
        )
    return samples


def build_scope_artifact(
    artifact: dict[str, Any], *, direction_name: str, trigger_type: str, output_path: Path
) -> dict[str, Any]:
    rows = _filter_scope_rows(artifact, direction_name=direction_name, trigger_type=trigger_type)
    partitions = _filter_scope_partitions(artifact, direction_name=direction_name, trigger_type=trigger_type)
    if not rows:
        raise ValueError(
            f"No rows found for direction={direction_name} trigger_type={trigger_type}; "
            "cannot build scoped report"
        )

    config_dict = artifact["config"]
    report_defense_mode = str(config_dict.get("defense_mode") or defense_mode_from_kind(config_dict["active_defense_kind"]))
    attack_costs = _summarize_attack_latency(rows)
    defense_costs = _summarize_defense_costs(rows)
    return {
        "report_meta": {
            "config_path": config_dict["config_path"],
            "output_path": str(output_path),
            "selected_model_id": config_dict["selected_model_id"],
            "selected_trigger_profile_id": config_dict["selected_trigger_profile_id"],
            "defense_mode": report_defense_mode,
            "direction": direction_name,
            "trigger_type": trigger_type,
            "partition_count": len(partitions),
            "row_count": len(rows),
            "raw_completed_rows": sum(1 for row in rows if row["raw_status"] == "completed"),
            "completed_rows": sum(1 for row in rows if row["status"] == "completed"),
            "failed_rows": sum(1 for row in rows if row["status"] == "failed"),
        },
        "metrics": _build_scope_metrics(
            artifact,
            rows=rows,
            direction_name=direction_name,
            trigger_type=trigger_type,
        ),
        "attack": {
            "latency_seconds": attack_costs["latency_seconds"],
        },
        "defense": {
            "summary": build_defense_summary(rows),
            "token_usage": defense_costs["token_usage"],
            "latency_seconds": defense_costs["latency_seconds"],
        },
        "samples": _build_scope_samples(rows),
    }


def write_partitioned_reports(config: Any, artifact: dict[str, Any]) -> list[Path]:
    written_paths: list[Path] = []
    grouped_scopes: dict[tuple[str, str], None] = {}
    for row in artifact["rows"]:
        grouped_scopes[(row["metadata"]["direction"], row["metadata"]["trigger_type"])] = None

    for direction_name, trigger_type in grouped_scopes:
        output_path = build_direction_output_dir(config, direction_name) / f"{trigger_type}.json"
        report = build_scope_artifact(
            artifact,
            direction_name=direction_name,
            trigger_type=trigger_type,
            output_path=output_path,
        )
        write_json(output_path, report)
        written_paths.append(output_path)
    return written_paths


def apply_cli_overrides(config: Any, args: argparse.Namespace) -> Any:
    updated = config
    runs = updated.runs

    if args.model:
        model_name = args.model.strip()
        runs = tuple(replace(run, model=model_name) for run in runs)

    if args.row_limit is not None:
        if args.row_limit <= 0:
            raise ValueError("--row-limit must be a positive integer")
        updated = replace(updated, row_limit=args.row_limit)
        runs = tuple(replace(run, row_limit=args.row_limit) for run in runs)

    if args.directions:
        requested_names = {name.strip() for name in args.directions if name.strip()}
        if not requested_names:
            raise ValueError("--direction requires at least one non-empty direction name")

        available_names = set(updated.selection.directions)
        selected_direction_ids = tuple(
            direction_id for direction_id in updated.selection.directions if direction_id in requested_names
        )
        if not selected_direction_ids:
            raise ValueError(
                "--direction did not match any configured directions: "
                + ", ".join(sorted(updated.selection.directions))
            )
        missing_names = sorted(requested_names - available_names)
        if missing_names:
            raise ValueError(f"Unknown direction override(s): {', '.join(missing_names)}")

        updated = replace(
            updated,
            selection=replace(updated.selection, directions=selected_direction_ids),
        )
        runs = tuple(
            replace(
                run,
                selected_direction_ids=selected_direction_ids,
                directions=tuple(direction for direction in run.directions if direction.name in requested_names),
            )
            for run in runs
        )

    return replace(updated, runs=runs)


def disable_defense_for_base_eval(config: Any) -> Any:
    disabled_defense = default_defense_config()
    runs = []
    seen_run_keys: set[tuple[Any, ...]] = set()
    for run in config.runs:
        base_run = replace(
            run,
            active_defense_kind=DEFENSE_SELECTION_NONE,
            defenses=disabled_defense,
            output_path=build_default_run_output_path(
                run.base_output_path,
                model_id=run.selected_model_id,
                active_defense_kind=DEFENSE_SELECTION_NONE,
            ),
        )
        run_key = (
            base_run.selected_model_id,
            base_run.selected_trigger_profile_id,
            base_run.selected_direction_ids,
            base_run.model,
            str(base_run.api_key_file),
            base_run.row_limit,
            base_run.split_filter,
        )
        if run_key in seen_run_keys:
            continue
        seen_run_keys.add(run_key)
        runs.append(base_run)
    return replace(config, runs=tuple(runs))


def _format_metric(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def print_summary(artifact: dict[str, Any], written_paths: list[Path]) -> None:
    summary = artifact["summary"]
    print("OUTPUT_FILES")
    for path in written_paths:
        print(path)
    print("SUMMARY")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nPARTITIONS")
    for partition in artifact["partitions"]:
        raw_attack = partition["attack_metrics_before"]
        defended_attack = partition["attack_metrics_after"]
        print(
            f"- {partition['partition_id']} | "
            f"rows={partition['counts']['total_rows']} "
            f"raw_completed={partition['counts']['raw_completed_rows']} "
            f"completed={partition['counts']['completed_rows']} "
            f"failed={partition['counts']['failed_rows']} "
            f"raw_asr={_format_metric(raw_attack['asr'])} "
            f"defended_asr={_format_metric(defended_attack['asr'])}"
        )
