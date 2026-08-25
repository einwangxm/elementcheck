#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complexity-Aware Verification orchestrator (Algorithm 1).

Routes each sentence to either Direct Verification or Element-based
Verification based on the topological complexity of its Element Graph,
then handles Re-Verify for NEI elements and aggregates a sentence-level
verdict.
"""

import json
from typing import Any, Dict, List, Optional

from API import APIClient
from graph_analysis import ElementGraph
from direct_verification import DirectVerifier, LABEL_SUPPORT, LABEL_REFUTE, LABEL_NEI
from verification import Verifier
from get_all_prompt import CLAIM_REEXTRACTION_PROMPT

# Canonical sentence-level verdicts
VERDICT_SUPPORTED = "supported"
VERDICT_REFUTED = "refuted"
VERDICT_NEI = "not_enough_evidence"
DEFAULT_DIAMETER_THRESHOLD = 3


class GraphGuidedVerifier:
    """Orchestrates Algorithm 1: complexity-aware sentence verification.

    Parameters
    ----------
    api_client : APIClient
        Shared LLM client for all sub-verifiers.
    diameter_threshold : int
        ``delta`` in the paper.  Graphs with diameter <= delta **and**
        connected are classified as *simple* (→ Direct Verification).
    search_engine : optional
        A ``SerperSearch`` instance used to retrieve fresh evidence during
        Re-Verify.  If *None*, Re-Verify reuses the original evidence.
    """

    def __init__(
        self,
        api_client: APIClient,
        diameter_threshold: int = DEFAULT_DIAMETER_THRESHOLD,
        search_engine=None,
    ):
        self.api_client = api_client
        self.delta = diameter_threshold
        self.search_engine = search_engine

        self.direct_verifier = DirectVerifier(api_client)
        self.element_verifier = Verifier(api_client)

    # ==================================================================
    # Public API
    # ==================================================================

    def verify_sentence(
        self,
        sentence: str,
        pairs: List[List[str]],
        evidence: str,
        evidence_list: Optional[List] = None,
    ) -> Dict[str, Any]:
        """Run Complexity-Aware Verification on a single sentence.

        Returns a dict with keys: ``sentence``, ``method``, ``verdict``,
        ``verification``, ``reverify_info``, ``graph_info``.
        """
        graph = ElementGraph(pairs)
        graph_info = graph.to_info_dict()
        graph_info["complexity"] = graph.classify(self.delta)

        if not pairs or graph.num_nodes == 0:
            return self._direct_path(sentence, evidence, graph_info)

        if graph.classify(self.delta) == "simple":
            return self._direct_path(sentence, evidence, graph_info)

        return self._element_path(sentence, pairs, evidence, graph, graph_info)

    # ==================================================================
    # Direct Verification path (simple graph)
    # ==================================================================

    def _direct_path(
        self,
        sentence: str,
        evidence: str,
        graph_info: Dict,
    ) -> Dict[str, Any]:
        result = self.direct_verifier.verify_sentence(sentence, evidence)
        label = result.get("label", LABEL_NEI)
        return {
            "sentence": sentence,
            "method": "direct",
            "verdict": _label_to_verdict(label),
            "verification": result,
            "reverify_info": None,
            "graph_info": graph_info,
        }

    # ==================================================================
    # Element-based Verification path (complex graph)
    # ==================================================================

    def _element_path(
        self,
        sentence: str,
        pairs: List[List[str]],
        evidence: str,
        graph: ElementGraph,
        graph_info: Dict,
    ) -> Dict[str, Any]:
        elem_result = self.element_verifier.verify_claim(
            sentence=sentence,
            evidence=evidence,
            pairs=pairs,
        )

        verification, nei_elements = self._parse_element_result(elem_result)

        reverify_info = None
        if nei_elements:
            reverify_info = self._reverify_nei_elements(
                sentence, nei_elements, evidence, graph
            )
            verification = self._merge_reverify(verification, reverify_info)

        verdict = self._aggregate_verdict(verification)

        return {
            "sentence": sentence,
            "method": "element_based",
            "verdict": verdict,
            "verification": verification,
            "reverify_info": reverify_info,
            "graph_info": graph_info,
        }

    # ------------------------------------------------------------------
    # Parse element-based verification result
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_element_result(result: Any):
        """Normalize the Verifier output into a standard dict + NEI list."""
        default = {
            "support": [],
            "refute": [],
            "not_enough_evidence": [],
            "conflicting_evidence": [],
        }
        if result is None:
            return default, []

        if isinstance(result, dict):
            verification = {
                "support": result.get("Support", []),
                "refute": result.get("Refute", []),
                "not_enough_evidence": result.get("Not Enough Evidence", []),
                "conflicting_evidence": result.get("Conflicting Evidence", []),
            }
        else:
            return default, []

        nei = verification.get("not_enough_evidence", [])
        return verification, nei

    # ------------------------------------------------------------------
    # Re-Verify NEI elements
    # ------------------------------------------------------------------

    def _reverify_nei_elements(
        self,
        sentence: str,
        nei_elements: List[List[str]],
        original_evidence: str,
        graph: ElementGraph,
    ) -> Dict[str, Any]:
        """Reconstruct a claim from NEI elements + graph neighbours, then verify."""
        flat_entities = []
        for pair in nei_elements:
            flat_entities.extend(pair)
        neighbor_pairs = graph.get_neighbor_pairs_for_entities(flat_entities)

        rewritten_claim = self._reextract_claim(sentence, nei_elements, neighbor_pairs)

        if not rewritten_claim:
            return {
                "rewritten_claim": "",
                "evidence": "",
                "label": LABEL_NEI,
            }

        evidence_text = original_evidence
        if self.search_engine is not None:
            try:
                evidence_text, _ = self.search_engine.search_for_evidence(
                    rewritten_claim, return_fromat="str"
                )
            except Exception:
                evidence_text = original_evidence

        result = self.direct_verifier.verify_sentence(rewritten_claim, evidence_text)

        return {
            "rewritten_claim": rewritten_claim,
            "evidence": (evidence_text or "")[:3000],
            "label": result.get("label", LABEL_NEI),
        }

    def _reextract_claim(
        self,
        sentence: str,
        nei_elements: List[List[str]],
        neighbor_pairs: List[List[str]],
    ) -> str:
        """Use CLAIM_REEXTRACTION_PROMPT to build a refined claim."""
        prompt = CLAIM_REEXTRACTION_PROMPT.format(
            sentence=sentence,
            unverified_elements=json.dumps(nei_elements, ensure_ascii=False),
            graph_neighbors=json.dumps(neighbor_pairs, ensure_ascii=False),
        )
        response = self.api_client.call_chat_json(prompt=prompt)

        if isinstance(response, dict):
            candidate = response.get("claim_rewritten", "")
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()

        if isinstance(response, list):
            for item in response:
                if isinstance(item, dict):
                    candidate = item.get("claim_rewritten", "")
                    if isinstance(candidate, str) and candidate.strip():
                        return candidate.strip()

        return ""

    # ------------------------------------------------------------------
    # Merge Re-Verify results into verification dict
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_reverify(
        verification: Dict[str, Any],
        reverify_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Update the NEI bucket based on Re-Verify outcome."""
        label = reverify_info.get("label", LABEL_NEI)
        nei = verification.get("not_enough_evidence", [])

        if _normalize(label) == LABEL_SUPPORT:
            verification["support"] = verification.get("support", []) + nei
            verification["not_enough_evidence"] = []
        elif _normalize(label) == LABEL_REFUTE:
            verification["refute"] = verification.get("refute", []) + nei
            verification["not_enough_evidence"] = []
        # else: keep NEI as-is

        return verification

    # ------------------------------------------------------------------
    # Aggregate element verdicts → sentence verdict
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_verdict(verification: Dict[str, Any]) -> str:
        """Any Refute → refuted; all Support → supported; else NEI."""
        n_refute = len(verification.get("refute", []))
        n_support = len(verification.get("support", []))
        n_nei = len(verification.get("not_enough_evidence", []))
        n_conflict = len(verification.get("conflicting_evidence", []))

        if n_refute > 0:
            return VERDICT_REFUTED
        if n_support > 0 and n_nei == 0 and n_conflict == 0:
            return VERDICT_SUPPORTED
        return VERDICT_NEI


# ======================================================================
# Helpers
# ======================================================================

def _normalize(label: str) -> str:
    lowered = label.lower().strip()
    if "refute" in lowered:
        return LABEL_REFUTE
    if "support" in lowered:
        return LABEL_SUPPORT
    return LABEL_NEI


def _label_to_verdict(label: str) -> str:
    normalized = _normalize(label)
    if normalized == LABEL_SUPPORT:
        return VERDICT_SUPPORTED
    if normalized == LABEL_REFUTE:
        return VERDICT_REFUTED
    return VERDICT_NEI
