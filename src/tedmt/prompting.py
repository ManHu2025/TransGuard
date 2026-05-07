from __future__ import annotations


def validate_prompt(prompt: str) -> str:
    cleaned = str(prompt).strip()
    if not cleaned:
        raise ValueError("config.prompt must be a non-empty string")
    return cleaned
