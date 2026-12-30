from collections import Counter

import numpy as np
import pytest

import evaluate as ev


def gold(question, text, label):
    return {"question": question, "response": "response",
            "sentences_result": [{"sentence": text, "label": label}]}


def output(question, text, verdict):
    return {"question": question, "response": "response",
            "sentences_result": [{"sentence": text, "verdict": verdict}]}


def evaluate(gt, preds, **kwargs):
    return ev.evaluate_method(gt, preds, ev.extract_gt_labels_sentences_result,
                              ev.extract_elementcheck, **kwargs)


def test_no_response_overwrite_or_prediction_reuse():
    gt = [gold("A?", "one", "Support"), gold("A?", "one", "Refute"),
          gold("B?", "two", "Refute"), gold("C?", "missing", "Support")]
    preds = [output("B?", "two", "Refute"), output("A?", "one", "Support"),
             output("D?", "missing", "Support")]
    result = evaluate(gt, preds)
    assert result["total_gt"] == 4
    assert result["missing_rows"] == 2
    assert result["unused_predictions"] == 1
    assert result["covered"] == result["n_common"] == 2
    assert result["coverage"] == result["overall"] == .5
    assert result["bacc_2class"] == 1
    preds.append(output("A?", "one", "Refute"))
    assert evaluate(gt, preds)["covered"] == 3


def test_direct_sentence_occurrences_and_failed_verdicts():
    row = gold("Q?", "same", "Support")
    row["sentences_result"] += [{"sentence": "same", "label": "Refute"},
                                 {"sentence": "source", "label": "NEI"},
                                 {"sentence": "missing", "label": "NEI"}]
    pred = output("Q?", "same", "Support")
    pred["sentences_result"] += [
        {"sentence": "same", "verdict": "Refute"},
        {"sentence": "rewritten", "source_sentence": "source", "verdict": "Conflicting Evidence"},
        {"sentence": "missing", "verification": {}},
        {"sentence": "missing", "method": "error", "verdict": "not_enough_evidence"},
        {"sentence": "missing", "method": "timeout", "verdict": "not_enough_evidence"},
    ]
    result = evaluate([row], [pred])
    assert result["covered"] == 3
    assert result["bacc_3class"] == 1
    assert result["overall"] == .75
    with pytest.raises(ValueError):
        ev.normalize_label_3class("no valid response")


def test_claim_mapping_threshold_and_priority(monkeypatch):
    vectors = {"source": [1, 0], "a": [1, 0], "b": [.9, .2], "far": [0, 1]}
    monkeypatch.setattr(ev, "get_embeddings_batch", lambda texts: np.array([vectors[t] for t in texts]))
    labels = [{"sentence": "source"}]
    claims = [{"sentence": text, "label_3class": label}
              for text, label in [("a", "supported"), ("b", "refuted"), ("far", "supported")]]
    mapped = ev._match_claims_to_gt(labels, claims, .85)
    assert mapped == {0: ["supported", "refuted"]}
    assert ev.aggregate_claim_labels(mapped[0] + ["NEI"]) == "refuted"
    assert ev.aggregate_claim_labels(["NEI", "Support"]) == "not enough evidence"


def test_release_counts_and_historical_denominator():
    cfg = ev.DATASETS["FastFact-Sent"]
    rows = ev.load_jsonl(cfg["gt"])
    preds = ev.load_jsonl(cfg["predictions"]["ElementCheck"])
    extract = ev.extract_gt_labels_sentence_with_claims
    assert len(rows) == 400
    assert sum(bool(extract(row)) for row in rows) == 371
    assert Counter(s["label_3class"] for row in rows for s in extract(row)) == {
        "supported": 3715, "refuted": 372, "not enough evidence": 567,
    }
    result = ev.evaluate_method(rows, preds, extract, ev.extract_elementcheck)
    assert result["total_gt"] == 4654
    assert result["missing_rows"] == result["unused_predictions"] == 8
    assert sum(len(extract(row)) for row, _ in ev.pair_samples(rows, preds, legacy=True)) == 4510
