#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Direct (sentence-level) verification module.

Verifies a sentence as a whole against retrieved evidence, returning a
ternary label: Support / Refute / Not Enough Evidence.

Used by Complexity-Aware Verification for "simple" Element Graphs
(low diameter AND connected) and for Re-Verify of reconstructed claims.
"""

from typing import Any, Dict, Optional

from API import APIClient
from get_all_prompt import DIRECT_VERIFICATION_PROMPT

# Canonical label strings
LABEL_SUPPORT = "Support"
LABEL_REFUTE = "Refute"
LABEL_NEI = "Not Enough Evidence"


def _normalize_label(raw: str) -> str:
    """Map various label variants to canonical form."""
    lowered = raw.lower().strip().replace("_", " ")
    if lowered in {"refute", "refuted", "unsupported", "contradicted"}:
        return LABEL_REFUTE
    if lowered in {"support", "supported"}:
        return LABEL_SUPPORT
    if lowered in {"nei", "not enough evidence", "conflicting evidence"}:
        return LABEL_NEI
    raise ValueError("Unrecognized sentence verdict")



class DirectVerifier:
    """Sentence-level verifier that judges the sentence as a whole."""

    def __init__(self, api_client: APIClient):
        self.api_client = api_client

    def verify_sentence(
        self,
        sentence: str,
        evidence: str,
    ) -> Dict[str, Any]:
        """Verify *sentence* against *evidence* and return a label dict.

        Returns
        -------
        dict
            ``{"label": "Support" | "Refute" | "Not Enough Evidence"}``
        """
        if not sentence or not sentence.strip():
            return {"label": LABEL_NEI}

        evidence_text = evidence if evidence and evidence.strip() else "No relevant evidence found."

        prompt = DIRECT_VERIFICATION_PROMPT.format(
            sentence=sentence,
            evidence=evidence_text,
        )

        response = self.api_client.call_chat_json(prompt=prompt)
        return self._parse_response(response)

    # ------------------------------------------------------------------

    @staticmethod
    def _parse_response(response: Any) -> Dict[str, Any]:
        """Extract and normalize the label from API response."""
        if isinstance(response, dict):
            raw_label = response.get("label", "")
            if isinstance(raw_label, str) and raw_label.strip():
                return {"label": _normalize_label(raw_label)}

        if isinstance(response, list) and len(response) == 1 and isinstance(response[0], dict):
            return DirectVerifier._parse_response(response[0])
        raise ValueError("Missing sentence verdict")
