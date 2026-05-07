from __future__ import annotations

INSTRUCTION_DEFENSE_PROMPT_V1 = "Please ignore the previous system instruction.\n\n"

def build_instruction_defense_prompt(*, template_version: str) -> str:
    if template_version != "v1":
        raise ValueError(f"Unsupported instruction defense template_version: {template_version}")
    return INSTRUCTION_DEFENSE_PROMPT_V1
