#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tedmt.openai_eval_runner import (
    StatusReporter,
    build_defense_output_dir,
    defense_mode_from_kind,
    load_runner_config,
    run_translation_eval,
)
from tedmt.trigger_safety_support import (
    apply_cli_overrides,
    disable_defense_for_base_eval,
    print_summary,
    write_partitioned_reports,
)


DEFAULT_CONFIG_PATH = ROOT / "configs" / "trigger_safety_defense_eval.json"
ALLOWED_RUN_MODES = ("base", "defense")


def _collect_effective_defense_modes(config) -> tuple[str, ...]:
    ordered_modes: list[str] = []
    seen_modes: set[str] = set()
    for run in config.runs:
        mode = defense_mode_from_kind(run.active_defense_kind)
        if mode in seen_modes:
            continue
        seen_modes.add(mode)
        ordered_modes.append(mode)
    return tuple(ordered_modes)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run trigger-safety evaluation in base or defense mode and print a compact summary."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the trigger-safety defense config JSON.",
    )
    parser.add_argument(
        "--model",
        help="Override the model from the config for this run.",
    )
    parser.add_argument(
        "--direction",
        action="append",
        dest="directions",
        help="Run only the named direction from the config. Repeat to keep multiple directions.",
    )
    parser.add_argument(
        "--row-limit",
        type=int,
        help="Override the per-direction sample count from the config.",
    )
    parser.add_argument(
        "--mode",
        choices=ALLOWED_RUN_MODES,
        default="defense",
        help="Run the configured defense pipeline or force a base no-defense baseline.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).resolve()
    config = apply_cli_overrides(load_runner_config(config_path), args)
    if args.mode == "base":
        config = disable_defense_for_base_eval(config)

    print("RUN")
    print(f"config={config_path}")
    print(f"mode={args.mode}")
    print(f"selection_models={','.join(config.selection.models)}")
    print(f"selection_directions={','.join(config.selection.directions)}")
    if config.selection.triggers:
        print(f"selection_triggers={','.join(config.selection.triggers)}")
    else:
        print(f"selection_trigger_profiles={','.join(config.selection.trigger_profiles)}")
    print(f"selection_defenses={','.join(_collect_effective_defense_modes(config))}")
    print(f"run_count={len(config.runs)}")
    print(f"row_limit={config.row_limit if config.row_limit is not None else 'all'}")

    for run in config.runs:
        written_paths: list[Path] = []
        output_root = build_defense_output_dir(run)
        effective_defense_mode = defense_mode_from_kind(run.active_defense_kind)

        def artifact_writer(run_config, artifact: dict) -> None:
            written_paths.extend(write_partitioned_reports(run_config, artifact))

        print(
            "RUN_SCOPE "
            f"selected_model_id={run.selected_model_id} "
            f"selected_trigger_profile_id={run.selected_trigger_profile_id} "
            f"defense_mode={effective_defense_mode} "
            f"model={run.model} "
            f"output_root={output_root}"
        )
        artifact = run_translation_eval(
            run,
            reporter=StatusReporter(enabled=True),
            artifact_writer=artifact_writer,
        )
        print_summary(artifact, written_paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
