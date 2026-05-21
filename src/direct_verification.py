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
    lowered = raw.lower().strip()
    if "refute" in lowered:
        return LABEL_REFUTE
    if "support" in lowered and "refute" not in lowered:
        return LABEL_SUPPORT
    return LABEL_NEI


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

        if isinstance(response, list):
            if len(response) == 1:
                item = response[0]
                if item is None:
                    return {"label": LABEL_NEI}
                if isinstance(item, str):
                    lowered = item.lower()
                    error_markers = [
                        "error code",
                        "does not exist",
                        "notfounderror",
                        "invalid json content returned by model",
                    ]
                    if any(m in lowered for m in error_markers):
                        return {"label": LABEL_NEI}
            for item in response:
                if isinstance(item, dict) and "label" in item:
                    raw_label = item["label"]
                    if isinstance(raw_label, str) and raw_label.strip():
                        return {"label": _normalize_label(raw_label)}

        return {"label": LABEL_NEI}
