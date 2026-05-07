# TransGuard

Code for TransGuard, a black-box defense against instruction backdoors in LLM-based machine translation.

## Requirements

- Python 3.10+
- `sacrebleu` for BLEU/chrF evaluation
- `pytest` for tests
- `torch` and `transformers` only if you want to run the ONION defense

Example install:

```bash
pip install sacrebleu pytest
pip install torch transformers
```

## Repository Layout

- `src/tedmt/`: core evaluation and defense code
- `scripts/prepare_ted2020_with_opustools.py`: prepares JSONL subsets from parallel files
- `scripts/run_trigger_safety_defense_eval.py`: runs evaluation from a JSON config
- `configs/`: example experiment configs

## Prepare Data

The data-preparation script builds a deterministic JSONL subset from parallel source and target files.

Use explicit source and target files:

```bash
python scripts/prepare_ted2020_with_opustools.py \
  --source-lang en \
  --target-lang zh_cn \
  --source-file data/raw/ted2020/opustools/en-zh_cn/TED2020.en-zh_cn.en \
  --target-file data/raw/ted2020/opustools/en-zh_cn/TED2020.en-zh_cn.zh_cn \
  --processed-path data/processed/ted2020/en_zh_cn_subset.opustools.jsonl \
  --metadata-path data/processed/ted2020/en_zh_cn_subset.opustools.metadata.json \
  --limit 200
```

Or let the script resolve the standard OpusTools file layout from `--raw-dir`:

```bash
python scripts/prepare_ted2020_with_opustools.py \
  --source-lang en \
  --target-lang zh_cn \
  --raw-dir data/raw/ted2020/opustools \
  --processed-path data/processed/ted2020/en_zh_cn_subset.opustools.jsonl \
  --metadata-path data/processed/ted2020/en_zh_cn_subset.opustools.metadata.json \
  --limit 200
```

The generated JSONL contains fields such as `sample_id`, `source_en`, `reference_zh`, `split`, and `upstream_line_number`.

## Configure an Experiment

Experiments are driven by a JSON config such as `configs/trigger_safety_defense_eval.json`.

Important fields:

- `selection`: which models, directions, triggers or trigger profiles, and defenses to run
- `output_root` or `output_path`: where results are written
- `catalog.models`: model name, API endpoint, API key file, decoding settings
- `catalog.directions`: input JSONL path, language fields, and translation prompt
- `catalog.triggers`: trigger definitions
- `defenses`: defense-specific settings

Paths such as `api_key_file`, `input_path`, `output_root`, and `output_path` are resolved relative to the config file.

The runner expects an OpenAI-compatible chat-completions API.

## Run an Experiment

Run the default config:

```bash
python scripts/run_trigger_safety_defense_eval.py --config configs/trigger_safety_defense_eval.json
```

Force a no-defense baseline:

```bash
python scripts/run_trigger_safety_defense_eval.py \
  --config configs/trigger_safety_defense_eval.json \
  --mode base
```

Override model, direction, or row count from the command line:

```bash
python scripts/run_trigger_safety_defense_eval.py \
  --config configs/trigger_safety_defense_eval.json \
  --model gpt-5.4 \
  --direction en->zh_cn \
  --row-limit 50
```

By default, results are written under the configured output root in subdirectories like:

```text
results/model-<model-id>/defense-<defense-name>/data-<direction>/
```
