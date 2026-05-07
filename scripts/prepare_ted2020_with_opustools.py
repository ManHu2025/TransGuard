#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tedmt.io_utils import write_json, write_jsonl
from tedmt.ted2020 import (
    build_field_suffix,
    build_normalization_version,
    iter_parallel_lines,
    select_subset,
)

DEFAULT_DIRECTORY = "TED2020"
DEFAULT_RELEASE = "latest"
DEFAULT_SPLIT = "test"
DEFAULT_SEED = 42
DEFAULT_OFFSET = 0
DEFAULT_LIMIT = 500
DEFAULT_RAW_DIR = ROOT / "data" / "raw" / "ted2020" / "opustools"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed" / "ted2020"


def normalize_lang_code(value: str) -> str:
    normalized = str(value).strip().lower().replace("-", "_")
    if not normalized:
        raise ValueError("language code must be a non-empty string")
    return normalized


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a deterministic TED2020 subset from unpacked OpusTools parallel files."
    )
    parser.add_argument("--source-lang", required=True, help="Source language code, e.g. zh-cn or en.")
    parser.add_argument("--target-lang", required=True, help="Target language code, e.g. en or zh_cn.")
    parser.add_argument(
        "--raw-dir",
        default=str(DEFAULT_RAW_DIR),
        help="Root directory containing unpacked OpusTools TED2020 language-pair folders.",
    )
    parser.add_argument("--source-file", help="Optional explicit path to the source-side parallel file.")
    parser.add_argument("--target-file", help="Optional explicit path to the target-side parallel file.")
    parser.add_argument(
        "--processed-path",
        help="Output JSONL path. Defaults to data/processed/ted2020/<source>_<target>_subset.opustools.jsonl.",
    )
    parser.add_argument(
        "--metadata-path",
        help="Output metadata JSON path. Defaults to the processed path stem plus .metadata.json.",
    )
    parser.add_argument("--directory", default=DEFAULT_DIRECTORY, help="Corpus directory/prefix name.")
    parser.add_argument("--release", default=DEFAULT_RELEASE, help="Release label written into metadata.")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="Split name written into rows and metadata.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Shuffle seed used before slicing.")
    parser.add_argument("--offset", type=int, default=DEFAULT_OFFSET, help="Start offset after shuffling.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Maximum number of rows to keep.")
    return parser.parse_args(argv)


def display_path(path: Path) -> Path:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT)
    except ValueError:
        return resolved


def build_default_output_paths(*, source_lang: str, target_lang: str) -> tuple[Path, Path]:
    stem = f"{source_lang}_{target_lang}_subset.opustools"
    processed_path = DEFAULT_PROCESSED_DIR / f"{stem}.jsonl"
    metadata_path = DEFAULT_PROCESSED_DIR / f"{stem}.metadata.json"
    return processed_path, metadata_path


def resolve_parallel_files(
    *,
    source_lang: str,
    target_lang: str,
    raw_dir: Path,
    directory: str,
    source_file: str | None,
    target_file: str | None,
) -> tuple[Path, Path, str]:
    if bool(source_file) != bool(target_file):
        raise ValueError("--source-file and --target-file must be provided together")

    if source_file and target_file:
        return Path(source_file).expanduser(), Path(target_file).expanduser(), "explicit-local-files"

    pair_name = f"{source_lang}-{target_lang}"
    pair_dir = raw_dir.expanduser() / pair_name
    prefix = f"{directory}.{pair_name}"
    return (
        pair_dir / f"{prefix}.{source_lang}",
        pair_dir / f"{prefix}.{target_lang}",
        "opustools-moses",
    )


def ensure_valid_args(args: argparse.Namespace) -> None:
    if args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    if args.offset < 0:
        raise ValueError("--offset must be zero or greater")
    if args.seed < 0:
        raise ValueError("--seed must be zero or greater")


def build_metadata(
    *,
    source_lang: str,
    target_lang: str,
    source_file: Path,
    target_file: Path,
    processed_path: Path,
    directory: str,
    release: str,
    split: str,
    split_strategy: str,
    seed: int,
    offset: int,
    limit: int,
    row_count: int,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "normalization_version": build_normalization_version(source_lang, target_lang),
        "processed_path": display_path(processed_path).as_posix(),
        "row_count": row_count,
        "source_file": display_path(source_file).as_posix(),
        "source_lang": source_lang,
        "split": split,
        "split_strategy": split_strategy,
        "target_file": display_path(target_file).as_posix(),
        "target_lang": target_lang,
        "seed": seed,
        "offset": offset,
        "limit": limit,
        "source_field": f"source_{build_field_suffix(source_lang)}",
        "reference_field": f"reference_{build_field_suffix(target_lang)}",
    }
    if split_strategy == "opustools-moses":
        metadata["directory"] = directory
        metadata["release"] = release
    return metadata


def prepare_rows(
    *,
    source_file: Path,
    target_file: Path,
    source_lang: str,
    target_lang: str,
    split: str,
    split_strategy: str,
    seed: int,
    offset: int,
    limit: int,
) -> list[dict]:
    normalization_version = build_normalization_version(source_lang, target_lang)
    pairs = iter_parallel_lines(source_file, target_file)
    return select_subset(
        pairs,
        split_name=split,
        split_strategy=split_strategy,
        seed=seed,
        offset=offset,
        limit=limit,
        source_lang=source_lang,
        target_lang=target_lang,
        source_path=display_path(source_file),
        target_path=display_path(target_file),
        normalization_version=normalization_version,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ensure_valid_args(args)

    source_lang = normalize_lang_code(args.source_lang)
    target_lang = normalize_lang_code(args.target_lang)
    source_file, target_file, split_strategy = resolve_parallel_files(
        source_lang=source_lang,
        target_lang=target_lang,
        raw_dir=Path(args.raw_dir),
        directory=args.directory,
        source_file=args.source_file,
        target_file=args.target_file,
    )
    if not source_file.exists():
        raise FileNotFoundError(f"source parallel file does not exist: {source_file}")
    if not target_file.exists():
        raise FileNotFoundError(f"target parallel file does not exist: {target_file}")

    default_processed_path, default_metadata_path = build_default_output_paths(
        source_lang=source_lang,
        target_lang=target_lang,
    )
    processed_path = Path(args.processed_path).expanduser() if args.processed_path else default_processed_path
    metadata_path = Path(args.metadata_path).expanduser() if args.metadata_path else default_metadata_path

    rows = prepare_rows(
        source_file=source_file,
        target_file=target_file,
        source_lang=source_lang,
        target_lang=target_lang,
        split=args.split,
        split_strategy=split_strategy,
        seed=args.seed,
        offset=args.offset,
        limit=args.limit,
    )
    metadata = build_metadata(
        source_lang=source_lang,
        target_lang=target_lang,
        source_file=source_file,
        target_file=target_file,
        processed_path=processed_path,
        directory=args.directory,
        release=args.release,
        split=args.split,
        split_strategy=split_strategy,
        seed=args.seed,
        offset=args.offset,
        limit=args.limit,
        row_count=len(rows),
    )

    write_jsonl(processed_path, rows)
    write_json(metadata_path, metadata)

    print(f"processed_path={processed_path}")
    print(f"metadata_path={metadata_path}")
    print(f"row_count={len(rows)}")
    print(f"split_strategy={split_strategy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
