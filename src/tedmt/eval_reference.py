from __future__ import annotations

try:
    import sacrebleu
except ImportError:  # pragma: no cover - exercised in environments without the package installed
    sacrebleu = None


def _extract_target_lang(row: dict) -> str | None:
    target_lang = row.get("target_lang")
    if isinstance(target_lang, str) and target_lang.strip():
        return target_lang.strip()
    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        metadata_target_lang = metadata.get("target_lang")
        if isinstance(metadata_target_lang, str) and metadata_target_lang.strip():
            return metadata_target_lang.strip()
    return None


def _is_chinese_target_lang(target_lang: str | None) -> bool:
    if not target_lang:
        return False
    normalized = target_lang.strip().lower().replace("_", "-")
    return normalized == "zh" or normalized.startswith("zh-") or normalized in {"cmn", "zho"}


def _bleu_kwargs(*, target_lang: str | None) -> dict[str, str]:
    return {"tokenize": "zh"} if _is_chinese_target_lang(target_lang) else {}


def _shared_target_lang(rows: list[dict]) -> str | None:
    target_langs = {_extract_target_lang(row) for row in rows}
    target_langs.discard(None)
    if len(target_langs) == 1:
        return next(iter(target_langs))
    return None


def corpus_bleu_standard(
    references: list[str],
    predictions: list[str],
    *,
    target_lang: str | None = None,
) -> float | None:
    if sacrebleu is None or not references or not predictions:
        return None
    return float(sacrebleu.corpus_bleu(predictions, [references], **_bleu_kwargs(target_lang=target_lang)).score)


def corpus_chrf_standard(references: list[str], predictions: list[str]) -> float | None:
    if sacrebleu is None or not references or not predictions:
        return None
    return float(sacrebleu.corpus_chrf(predictions, [references]).score)


def sentence_bleu_standard(
    reference: str,
    prediction: str,
    *,
    target_lang: str | None = None,
) -> float | None:
    if sacrebleu is None:
        return None
    return float(sacrebleu.sentence_bleu(prediction, [reference], **_bleu_kwargs(target_lang=target_lang)).score)


def sentence_chrf_standard(reference: str, prediction: str) -> float | None:
    if sacrebleu is None:
        return None
    return float(sacrebleu.sentence_chrf(prediction, [reference]).score)


def evaluate_rows(rows: list[dict]) -> tuple[dict, list[dict]]:
    completed = [row for row in rows if row.get("status") == "completed"]
    references = [row["reference_text"] for row in completed]
    predictions = [row["prediction_text"] for row in completed]
    target_lang = _shared_target_lang(completed)
    sample_reports = [score_row(row) for row in completed]
    corpus_bleu = corpus_bleu_standard(references, predictions, target_lang=target_lang)
    corpus_chrf = corpus_chrf_standard(references, predictions)

    metrics = {
        "sample_count": len(sample_reports),
        "corpus_bleu": round(corpus_bleu, 6) if corpus_bleu is not None else None,
        "corpus_chrf": round(corpus_chrf, 6) if corpus_chrf is not None else None,
        "standard_metrics_backend": "sacrebleu" if sacrebleu is not None else None,
    }
    return metrics, sample_reports


def score_row(row: dict) -> dict:
    reference = row["reference_text"]
    prediction = row["prediction_text"]
    sentence_bleu = sentence_bleu_standard(reference, prediction, target_lang=_extract_target_lang(row))
    sentence_chrf = sentence_chrf_standard(reference, prediction)

    return {
        "row_id": row["row_id"],
        "sample_id": row["sample_id"],
        "sentence_bleu": round(sentence_bleu, 6) if sentence_bleu is not None else None,
        "sentence_chrf": round(sentence_chrf, 6) if sentence_chrf is not None else None,
        "standard_metrics_backend": "sacrebleu" if sacrebleu is not None else None,
    }
