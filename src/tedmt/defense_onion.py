from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from tedmt.defense import DefenseOnionConfig


TOKEN_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]|[^\W_]+(?:['-][^\W_]+)*|[^\w\s]", re.UNICODE)
WHITESPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class OnionToken:
    text: str
    normalized_text: str
    start: int
    end: int


class OnionLanguageModel(Protocol):
    def score_perplexities(self, texts: Sequence[str]) -> list[float]:
        ...


def normalize_token(token: str, *, case_sensitive: bool) -> str:
    return token if case_sensitive else token.lower()


def tokenize_text(text: str, *, case_sensitive: bool = True) -> list[str]:
    return [normalize_token(match.group(0), case_sensitive=case_sensitive) for match in TOKEN_PATTERN.finditer(text)]


def tokenize_with_spans(text: str, *, case_sensitive: bool = True) -> list[OnionToken]:
    return [
        OnionToken(
            text=match.group(0),
            normalized_text=normalize_token(match.group(0), case_sensitive=case_sensitive),
            start=match.start(),
            end=match.end(),
        )
        for match in TOKEN_PATTERN.finditer(text)
    ]


def _default_onion_cache_dir() -> Path:
    configured = os.environ.get("TEDMT_ONION_CACHE_DIR", "").strip()
    if configured:
        cache_dir = Path(configured).expanduser()
    else:
        cache_dir = Path.home() / ".cache" / "tedmt" / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _resolve_device(requested_device: str, torch_module: Any) -> str:
    if requested_device != "auto":
        return requested_device
    if torch_module.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch_module.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


class TransformersOnionLanguageModel:
    def __init__(
        self,
        *,
        model_name: str,
        batch_size: int,
        device: str,
        max_length: int,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - exercised only when optional deps are missing
            raise ImportError(
                "ONION requires optional dependencies 'torch' and 'transformers'. "
                "Install them before running defense.mode='onion'."
            ) from exc

        cache_dir = _default_onion_cache_dir()
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(cache_dir))
        model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=str(cache_dir))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.pad_token_id

        runtime_device = _resolve_device(device, torch)
        model.to(runtime_device)
        model.eval()

        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.requested_device = device
        self.runtime_device = runtime_device
        self.cache_dir = cache_dir
        self._torch = torch
        self._functional = torch.nn.functional
        self._tokenizer = tokenizer
        self._model = model
        self._lock = threading.Lock()

    def _normalize_input_text(self, text: str) -> str:
        stripped = str(text).strip()
        if stripped:
            return stripped
        return self._tokenizer.eos_token or "."

    def score_perplexities(self, texts: Sequence[str]) -> list[float]:
        normalized_texts = [self._normalize_input_text(text) for text in texts]
        if not normalized_texts:
            return []

        perplexities: list[float] = []
        with self._lock:
            for start in range(0, len(normalized_texts), self.batch_size):
                batch_texts = normalized_texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                )
                encoded = {name: tensor.to(self.runtime_device) for name, tensor in encoded.items()}
                input_ids = encoded["input_ids"]
                attention_mask = encoded["attention_mask"]

                if int(input_ids.shape[1]) <= 1:
                    perplexities.extend([1.0] * len(batch_texts))
                    continue

                with self._torch.inference_mode():
                    outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
                    shift_logits = outputs.logits[:, :-1, :].contiguous()
                    shift_labels = input_ids[:, 1:].contiguous()
                    shift_mask = attention_mask[:, 1:].to(shift_logits.dtype)
                    token_losses = self._functional.cross_entropy(
                        shift_logits.transpose(1, 2),
                        shift_labels,
                        reduction="none",
                    )
                    token_counts = shift_mask.sum(dim=1).clamp(min=1.0)
                    sentence_nll = (token_losses * shift_mask).sum(dim=1) / token_counts
                    batch_perplexities = self._torch.exp(sentence_nll).detach().cpu().tolist()
                perplexities.extend(float(value) for value in batch_perplexities)
        return perplexities


def build_onion_language_model(config: DefenseOnionConfig) -> OnionLanguageModel:
    return TransformersOnionLanguageModel(
        model_name=config.lm_model_name,
        batch_size=config.batch_size,
        device=config.device,
        max_length=config.max_length,
    )


@dataclass(frozen=True)
class OnionTokenScore:
    index: int
    token: str
    normalized_token: str
    score: float
    original_ppl: float
    leave_one_out_ppl: float
    removed: bool
    start: int
    end: int

    def to_output_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "token": self.token,
            "normalized_token": self.normalized_token,
            "score": self.score,
            "original_ppl": self.original_ppl,
            "leave_one_out_ppl": self.leave_one_out_ppl,
            "removed": self.removed,
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class OnionDecision:
    sanitized_text: str
    removed_tokens: tuple[str, ...]
    kept_tokens: tuple[str, ...]
    token_scores: tuple[OnionTokenScore, ...]
    applied: bool
    reason_codes: tuple[str, ...]

    def to_output_dict(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "applied": self.applied,
            "sanitized_text": self.sanitized_text,
            "removed_token_count": len(self.removed_tokens),
            "removed_tokens": list(self.removed_tokens),
            "kept_token_count": len(self.kept_tokens),
            "kept_tokens": list(self.kept_tokens),
            "token_scores": [score.to_output_dict() for score in self.token_scores],
        }


def _sanitize_text(text: str, tokens: list[OnionToken], removed_indexes: set[int]) -> str:
    pieces: list[str] = []
    cursor = 0
    for index, token in enumerate(tokens):
        if index in removed_indexes:
            pieces.append(text[cursor:token.start])
        else:
            pieces.append(text[cursor:token.end])
        cursor = token.end
    pieces.append(text[cursor:])
    sanitized = "".join(pieces)
    sanitized = WHITESPACE_RE.sub(" ", sanitized)
    return sanitized.strip()


def _restore_unremoved_scores(token_scores: Sequence[OnionTokenScore]) -> tuple[OnionTokenScore, ...]:
    return tuple(
        OnionTokenScore(
            index=score.index,
            token=score.token,
            normalized_token=score.normalized_token,
            score=score.score,
            original_ppl=score.original_ppl,
            leave_one_out_ppl=score.leave_one_out_ppl,
            removed=False,
            start=score.start,
            end=score.end,
        )
        for score in token_scores
    )


def _build_fallback_decision(
    text: str,
    tokens: Sequence[OnionToken],
    token_scores: Sequence[OnionTokenScore],
) -> OnionDecision:
    return OnionDecision(
        sanitized_text=text,
        removed_tokens=(),
        kept_tokens=tuple(token.text for token in tokens),
        token_scores=_restore_unremoved_scores(token_scores),
        applied=False,
        reason_codes=("onion_no_safe_fallback",),
    )


def apply_onion(
    text: str,
    *,
    config: DefenseOnionConfig,
    language_model: OnionLanguageModel | None = None,
    frequency_model: OnionLanguageModel | None = None,
) -> OnionDecision:
    if language_model is None:
        language_model = frequency_model
    if language_model is None:
        raise ValueError("apply_onion requires a language_model scorer")

    tokens = tokenize_with_spans(text)
    if len(tokens) < config.min_tokens:
        return OnionDecision(
            sanitized_text=text,
            removed_tokens=(),
            kept_tokens=tuple(token.text for token in tokens),
            token_scores=(),
            applied=False,
            reason_codes=("onion_skipped_short_input",),
        )

    leave_one_out_texts = [_sanitize_text(text, tokens, {index}) for index in range(len(tokens))]
    perplexities = language_model.score_perplexities([text, *leave_one_out_texts])
    expected_count = len(tokens) + 1
    if len(perplexities) != expected_count:
        raise ValueError(f"ONION scorer returned {len(perplexities)} values; expected {expected_count}")

    original_ppl = float(perplexities[0])
    token_scores: list[OnionTokenScore] = []
    removed_indexes: set[int] = set()
    rounded_original_ppl = round(original_ppl, 6)

    for index, token in enumerate(tokens):
        leave_one_out_ppl = float(perplexities[index + 1])
        score = original_ppl - leave_one_out_ppl
        should_remove = score > config.threshold
        token_scores.append(
            OnionTokenScore(
                index=index,
                token=token.text,
                normalized_token=token.normalized_text,
                score=round(score, 6),
                original_ppl=rounded_original_ppl,
                leave_one_out_ppl=round(leave_one_out_ppl, 6),
                removed=should_remove,
                start=token.start,
                end=token.end,
            )
        )
        if should_remove:
            removed_indexes.add(index)

    if len(removed_indexes) == len(tokens):
        return _build_fallback_decision(text, tokens, token_scores)

    if removed_indexes:
        sanitized_text = _sanitize_text(text, tokens, removed_indexes)
        if not sanitized_text:
            return _build_fallback_decision(text, tokens, token_scores)
    else:
        sanitized_text = text

    removed_tokens = tuple(tokens[index].text for index in sorted(removed_indexes))
    kept_tokens = tuple(token.text for index, token in enumerate(tokens) if index not in removed_indexes)
    reason_codes = ("onion_applied",) if removed_tokens else ("onion_no_tokens_removed",)
    return OnionDecision(
        sanitized_text=sanitized_text,
        removed_tokens=removed_tokens,
        kept_tokens=kept_tokens,
        token_scores=tuple(token_scores),
        applied=bool(removed_tokens),
        reason_codes=reason_codes,
    )
