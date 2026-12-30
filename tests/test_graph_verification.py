from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from graph_guided_verification import GraphGuidedVerifier

    return GraphGuidedVerifier(Mock(), search_engine=Mock())


def test_diameter_three_and_four(verifier):
    short = [["a", "b"], ["b", "c"], ["c", "d"]]
    long = short + [["d", "e"]]
    verifier.api_client.call_chat_json.side_effect = [{"label": "Support"}, {"Support": long}]
    assert verifier.verify_sentence("sentence", short, "evidence")["method"] == "direct"
    result = verifier.verify_sentence("sentence", long, "evidence")
    assert result["method"] == "element_based"
    assert result["verdict"] == "supported"
    verifier.search_engine.search_for_evidence.assert_not_called()


def test_refute_stops_before_refinement(verifier):
    pairs = [["a", "b"], ["x", "y"]]
    verifier.api_client.call_chat_json.return_value = {
        "Refute": pairs[:1], "Not Enough Evidence": pairs[1:]
    }
    result = verifier.verify_sentence("sentence", pairs, "old")
    assert result["verdict"] == "refuted"
    assert result["reverify_info"] is None
    assert verifier.api_client.call_chat_json.call_count == 1


@pytest.mark.parametrize("second,expected", [("Support", "supported"), ("Refute", "refuted"),
                                              ("Not Enough Evidence", "not_enough_evidence")])
def test_disconnected_nei_groups_get_independent_evidence(verifier, second, expected):
    pairs = [["a", "b"], ["b", "c"], ["x", "y"]]
    verifier.api_client.call_chat_json.side_effect = [
        {"Not Enough Evidence": pairs}, {"claim_rewritten": "first"}, {"label": "Support"},
        {"claim_rewritten": "second"}, {"label": second},
    ]
    verifier.search_engine.search_for_evidence.side_effect = [("fresh A", []), ("fresh B", [])]
    result = verifier.verify_sentence("sentence", pairs, "old")
    assert result["verdict"] == expected
    groups = result["reverify_info"]["groups"]
    assert [g["elements"] for g in groups] == [pairs[:2], pairs[2:]]
    assert [g["evidence"] for g in groups] == ["fresh A", "fresh B"]
    assert [c.args[0] for c in verifier.search_engine.search_for_evidence.call_args_list] == ["first", "second"]
    assert result["verification"]["support"] == (pairs if second == "Support" else pairs[:2])


def test_partial_and_failed_verification_are_not_successes(verifier):
    pairs = [["a", "b"], ["x", "y"]]
    verifier.api_client.call_chat_json.return_value = {"Support": pairs[:1]}
    with pytest.raises(ValueError):
        verifier.verify_sentence("sentence", pairs, "old")
    verifier.api_client.call_chat_json.return_value = None
    with pytest.raises(ValueError):
        verifier.verify_sentence("sentence", pairs[:1], "old")
    verifier.api_client.call_chat_json.return_value = {"label": "Unsupported"}
    assert verifier.verify_sentence("sentence", pairs[:1], "old")["verdict"] == "refuted"


def test_missing_retrieval_leaves_nei(verifier):
    pairs = [["a", "b"], ["x", "y"]]
    verifier.api_client.call_chat_json.side_effect = [
        {"Support": pairs[:1], "Not Enough Evidence": pairs[1:]}, {"claim_rewritten": "check"},
    ]
    verifier.search_engine.search_for_evidence.return_value = ("", [])
    result = verifier.verify_sentence("sentence", pairs, "old")
    assert result["verdict"] == "not_enough_evidence"
    assert result["reverify_info"]["groups"][0]["status"] == "empty_retrieval"


def test_released_routes_and_graph_statistics(verifier):
    import json
    from graph_analysis import ElementGraph

    root = Path(__file__).resolve().parents[1]
    checked = 0
    for path in (root / "results").glob("*/*/step5_verification.jsonl"):
        with path.open(encoding="utf-8") as f:
            for line in f:
                for output in json.loads(line)["sentences_result"]:
                    graph = ElementGraph(output["pairs"])
                    method = "direct" if graph.classify(verifier.delta) == "simple" else "element_based"
                    assert output["method"] == method
                    assert output["graph_info"]["diameter"] == graph.diameter
                    assert output["graph_info"]["is_connected"] == graph.is_connected
                    checked += 1
    assert checked == 6913 + 596 + 191
