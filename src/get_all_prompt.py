#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prompt centralized loading module.

All prompts are loaded from local txt files under ``elementcheck/prompts/``.
"""

import os as _os

_PROMPT_DIR = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
    "prompts",
)


def _load_prompt(filename: str) -> str:
    """Read a prompt file from the prompts directory."""
    path = _os.path.join(_PROMPT_DIR, filename)
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


RELATION_EXTRACTION_PROMPT = _load_prompt("relation_extraction.txt")
COREFERENCE_PROMPT = _load_prompt("coreference.txt")
VERIFICATION_PROMPT = _load_prompt("verification.txt")
DIRECT_VERIFICATION_PROMPT = _load_prompt("direct_verification.txt")
CLAIM_REEXTRACTION_PROMPT = _load_prompt("claim_reextraction.txt")


if __name__ == "__main__":
    for name, prompt in [
        ("Coreference", COREFERENCE_PROMPT),
        ("Relation Extraction", RELATION_EXTRACTION_PROMPT),
        ("Verification", VERIFICATION_PROMPT),
        ("Direct Verification", DIRECT_VERIFICATION_PROMPT),
        ("Claim Re-extraction", CLAIM_REEXTRACTION_PROMPT),
    ]:
        print(f'-----------{name}---------------')
        print(prompt[:200], '...\n')
