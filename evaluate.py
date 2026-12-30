"""
Sentence-level evaluation for the released datasets.

Datasets:
  1. bench_adj (adj_illusory_sentence_labels)
  2. bench_materials (selected_samples_opt_sentence_labels)
  3. FastFact-Sent (sentence_labels_3class)

Methods:
  - ElementCheck (step5_verification.jsonl) — sentence-level
  - FastFact (verification_n=3.jsonl) — claim-level
  - VeriScore (*_claims_triplet_veriscore.jsonl) — claim-level

Uses BGE-M3 embedding for claim→sentence alignment.
"""

import os
import json
import argparse
import numpy as np
import requests
from typing import Dict, List, Any, Tuple, Optional
from collections import Counter, defaultdict, deque
from src.utils import normalize_segment
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm

# ==================== Config ====================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EMBEDDING_URL = "http://localhost:8016/v1/embeddings"
EMBEDDING_MODEL = "bge-m3"
SIMILARITY_THRESHOLD = 0.85
BATCH_SIZE = 256

DATASETS = {
    "bench_adj": {
        "gt": os.path.join(SCRIPT_DIR, "benchmarks/adj/adj_illusory_sentence_labels.jsonl"),
        "gt_format": "sentences_result",
        "predictions": {
            "ElementCheck": os.path.join(SCRIPT_DIR, "results/adj/element_graph_guided_gemini-2.5-flash/step5_verification.jsonl"),
        },
    },
    "bench_materials": {
        "gt": os.path.join(SCRIPT_DIR, "benchmarks/materials/selected_samples_opt_sentence_labels.jsonl"),
        "gt_format": "sentences_result",
        "predictions": {
            "ElementCheck": os.path.join(SCRIPT_DIR, "results/materials/element_graph_guided_gemini-2.5-flash/step5_verification.jsonl"),
        },
    },
    "FastFact-Sent": {
        "gt": os.path.join(SCRIPT_DIR, "benchmarks/fastfact-sent/sentence_labels_3class.jsonl"),
        "gt_format": "sentence_with_claims",
        "predictions": {
            "ElementCheck": os.path.join(SCRIPT_DIR, "results/fastfact-sent/element_graph_guided_gpt-4o-mini/step5_verification.jsonl"),
        },
    },
}

# ==================== Embedding ====================

_embedding_cache: Dict[str, np.ndarray] = {}
_embedding_url: str = DEFAULT_EMBEDDING_URL


def _embed_chunk(chunk: List[str]) -> List[List[float]]:
    resp = requests.post(_embedding_url, json={"model": EMBEDDING_MODEL, "input": chunk}, timeout=120)
    resp.raise_for_status()
    data = sorted(resp.json()["data"], key=lambda x: x["index"])
    return [d["embedding"] for d in data]


def embed_all_unique(sentences: List[str]) -> None:
    new_sents = [s for s in set(sentences) if s not in _embedding_cache]
    if not new_sents:
        return
    chunks = [new_sents[i : i + BATCH_SIZE] for i in range(0, len(new_sents), BATCH_SIZE)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_embed_chunk, c): idx for idx, c in enumerate(chunks)}
        results = [None] * len(chunks)
        for future in tqdm(as_completed(futures), total=len(futures), desc="  Embedding", leave=False):
            results[futures[future]] = future.result()
    for chunk, embeddings in zip(chunks, results):
        for sent, emb in zip(chunk, embeddings):
            _embedding_cache[sent] = np.array(emb, dtype=np.float32)


def get_embeddings_batch(sentences: List[str]) -> np.ndarray:
    embed_all_unique(sentences)
    return np.stack([_embedding_cache[s] for s in sentences])


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return a_norm @ b_norm.T


# ==================== Data Loading ====================

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_key(item: Dict[str, Any]) -> str:
    return (item.get("response") or "").strip()


def sample_key(item):
    # Step 1 normalizes the question. The released GT and output IDs differ.
    question = (item.get("question") or "").strip()
    return (normalize_segment(question) or question, build_key(item))


def pair_samples(gt_items, pred_items, legacy=False):
    """Keep each GT occurrence, consuming a prediction at most once."""
    if legacy:
        gt = {build_key(row): row for row in gt_items}
        pred = {build_key(row): row for row in pred_items}
        return [(row, pred[key]) for key, row in gt.items() if key in pred]
    pending = defaultdict(deque)
    for pred in pred_items:
        if build_key(pred):
            pending[sample_key(pred)].append(pred)
    pairs = []
    for gt in gt_items:
        matches = pending.get(sample_key(gt))
        pairs.append((gt, matches.popleft() if matches else None))
    return pairs


# ==================== Label Normalization ====================

def normalize_label_3class(label: str) -> str:
    label = label.lower().strip().replace("_", " ") if label else ""
    if label in ("supported", "support"):
        return "supported"
    elif label in ("refuted", "refute", "unsupported", "contradicted"):
        return "refuted"
    if label in ("nei", "not enough evidence", "conflicting evidence", "nee"):
        return "not enough evidence"
    raise ValueError(f"Unrecognized verdict: {label!r}")


def aggregate_claim_labels(labels: List[str]) -> str:
    """refuted > NEI > supported"""
    normalized = [normalize_label_3class(l) for l in labels]
    if "refuted" in normalized:
        return "refuted"
    if "not enough evidence" in normalized:
        return "not enough evidence"
    return "supported"


# ==================== GT Extraction ====================

def extract_gt_labels_sentences_result(item: Dict) -> List[Dict[str, Any]]:
    results = []
    for sr in item.get("sentences_result", []):
        label = sr.get("label", "")
        if label:
            results.append({"sentence": sr["sentence"], "label_3class": normalize_label_3class(label)})
    return results


def extract_gt_labels_sentence_with_claims(item: Dict) -> List[Dict[str, Any]]:
    results = []
    for swc in item.get("sentence_with_claims", []):
        label = swc.get("label_3class", "")
        if label:
            results.append({"sentence": swc["sentence"], "label_3class": normalize_label_3class(label)})
    return results


# ==================== Prediction Extraction ====================

def extract_elementcheck(item: Dict) -> List[Dict[str, Any]]:
    results = []
    for sr in item.get("sentences_result", []):
        if sr.get("method") in {"error", "timeout"}:
            continue
        sentence = sr.get("source_sentence") or sr.get("sentence") or ""
        verdict = sr.get("verdict")
        verification = sr.get("verification")
        if not verdict and isinstance(verification, dict):
            verdict = verification.get("label")
        if sentence.strip() and verdict and verdict.strip():
            results.append({"sentence": sentence, "label_3class": normalize_label_3class(verdict)})
    return results


def extract_fastfact(item: Dict) -> List[Dict[str, Any]]:
    results = []
    for c in item.get("claims_lst", []):
        claim_text = c.get("claim", "")
        vr = c.get("verification_result")
        if isinstance(vr, dict) and vr.get("verification_label"):
            label = normalize_label_3class(vr["verification_label"])
        elif c.get("pre-label"):
            label = normalize_label_3class(c["pre-label"])
        else:
            continue
        if claim_text.strip():
            results.append({"sentence": claim_text, "label_3class": label})
    return results


def extract_veriscore(item: Dict) -> List[Dict[str, Any]]:
    results = []
    for cvr in item.get("claim_verification_result", []):
        claim_text = cvr.get("claim", "")
        verdict = cvr.get("verification_result")
        if claim_text.strip() and verdict:
            results.append({"sentence": claim_text, "label_3class": normalize_label_3class(verdict)})
    return results


EXTRACTORS = {
    "ElementCheck": extract_elementcheck,
    "FastFact": extract_fastfact,
    "VeriScore": extract_veriscore,
}

# ==================== Matching & Evaluation ====================

def _match_claims_to_gt(
    gt_labels: List[Dict], claim_labels: List[Dict], threshold: float
) -> Dict[int, List[str]]:
    if not gt_labels or not claim_labels:
        return {}
    gt_sents = [l["sentence"] for l in gt_labels]
    claim_sents = [l["sentence"] for l in claim_labels]
    gt_emb = get_embeddings_batch(gt_sents)
    claim_emb = get_embeddings_batch(claim_sents)
    sim_matrix = cosine_similarity_matrix(claim_emb, gt_emb)
    gt_mapped: Dict[int, List[str]] = defaultdict(list)
    for claim_idx, claim_info in enumerate(claim_labels):
        best_gt_idx = int(np.argmax(sim_matrix[claim_idx]))
        best_sim = float(sim_matrix[claim_idx, best_gt_idx])
        if best_sim >= threshold:
            gt_mapped[best_gt_idx].append(claim_info["label_3class"])
    return dict(gt_mapped)


def _match_sentences(gt_labels, predictions):
    """Direct sentence alignment by text and occurrence within one response."""
    available = defaultdict(deque)
    for idx, label in enumerate(gt_labels):
        key = " ".join(label["sentence"].split())
        if key:
            available[key].append(idx)
    mapped = {}
    for prediction in predictions:
        matches = available.get(" ".join(prediction["sentence"].split()))
        if matches:
            mapped[matches.popleft()] = [prediction["label_3class"]]
    return mapped


def evaluate_method(
    gt_items: List[Dict],
    pred_items: List[Dict],
    gt_extractor,
    pred_extractor,
    threshold: float = SIMILARITY_THRESHOLD,
    *,
    semantic: bool = False,
    legacy: bool = False,
) -> Dict[str, Any]:
    pairs = pair_samples(gt_items, pred_items, legacy)
    use_embeddings = semantic or legacy or pred_extractor in (extract_fastfact, extract_veriscore)
    n_common = sum(pred is not None for _, pred in pairs)

    y_true_3, y_pred_3 = [], []
    total_gt_count = 0
    covered_gt_count = 0
    total_claims = 0

    for gt, pred in pairs:
        gt_labels = gt_extractor(gt)
        claim_labels = pred_extractor(pred) if pred is not None else []
        if not gt_labels:
            continue
        total_gt_count += len(gt_labels)
        total_claims += len(claim_labels)
        if not claim_labels:
            continue
        if use_embeddings:
            gt_mapped = _match_claims_to_gt(gt_labels, claim_labels, threshold)
        else:
            gt_mapped = _match_sentences(gt_labels, claim_labels)
        for gt_idx, claim_label_list in gt_mapped.items():
            covered_gt_count += 1
            pred_label = aggregate_claim_labels(claim_label_list)
            gt_label = gt_labels[gt_idx]["label_3class"]
            y_true_3.append(gt_label)
            y_pred_3.append(pred_label)

    coverage = covered_gt_count / total_gt_count if total_gt_count > 0 else 0.0

    bacc_3 = balanced_accuracy_score(y_true_3, y_pred_3) if y_true_3 else 0.0
    y_true_2 = ["supported" if l == "supported" else "not_supported" for l in y_true_3]
    y_pred_2 = ["supported" if l == "supported" else "not_supported" for l in y_pred_3]
    bacc_2 = balanced_accuracy_score(y_true_2, y_pred_2) if y_true_2 else 0.0

    per_class = {}
    for lbl in ["supported", "refuted", "not enough evidence"]:
        n_total = sum(1 for t in y_true_3 if t == lbl)
        n_correct = sum(1 for t, p in zip(y_true_3, y_pred_3) if t == lbl and p == lbl)
        per_class[lbl] = {"recall": n_correct / n_total if n_total > 0 else 0.0, "n": n_total, "correct": n_correct}

    return {
        "bacc_3class": bacc_3,
        "bacc_2class": bacc_2,
        "coverage": coverage,
        "covered": covered_gt_count,
        "total_gt": total_gt_count,
        "total_claims": total_claims,
        "n_common": n_common,
        "missing_rows": len(pairs) - n_common,
        "unused_predictions": len(pred_items) - n_common,
        "overall": coverage * bacc_2,
        "n_eval": len(y_true_3),
        "per_class": per_class,
    }


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="Evaluate ElementCheck predictions against ground truth")
    parser.add_argument("--embedding_url", type=str, default=DEFAULT_EMBEDDING_URL,
                        help="BGE-M3 embedding service URL")
    parser.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD,
                        help="Cosine similarity threshold for claim-sentence matching")
    parser.add_argument("--dataset", choices=DATASETS, help="Evaluate a single dataset")
    parser.add_argument("--predictions", help="Step 5 JSONL for the selected dataset")
    parser.add_argument("--counts-only", action="store_true", help="Inspect file counts without scoring")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--semantic", action="store_true", help="Use BGE-M3 for rewritten sentences too")
    modes.add_argument("--legacy", action="store_true", help="Old response intersection and BGE-M3 matching")
    args = parser.parse_args()
    if args.predictions and not args.dataset:
        parser.error("--predictions requires --dataset")
    if args.predictions and not os.path.isfile(args.predictions):
        parser.error("Prediction file not found")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    global _embedding_url
    _embedding_url = args.embedding_url

    print("=" * 80)
    print("File counts" if args.counts_only else "Sentence evaluation: BAcc-2, BAcc-3, Coverage, Overall")
    print("Row matching:", "legacy response intersection" if args.legacy else "question + response, by occurrence")
    if not args.counts_only:
        if args.semantic or args.legacy:
            print(f"Semantic alignment: {_embedding_url}  Threshold: {args.threshold}")
        else:
            print("Direct alignment by source sentence text and occurrence")
    print("=" * 80)

    all_results = {}

    for ds_name, ds_cfg in DATASETS.items():
        if args.dataset and args.dataset != ds_name:
            continue
        gt_path = ds_cfg["gt"]
        gt_format = ds_cfg["gt_format"]

        if not os.path.exists(gt_path):
            print(f"\n[SKIP] {ds_name}: GT file not found: {gt_path}")
            continue

        gt_data = load_jsonl(gt_path)
        gt_extractor = (
            extract_gt_labels_sentence_with_claims if gt_format == "sentence_with_claims"
            else extract_gt_labels_sentences_result
        )

        print(f"\n{'=' * 80}")
        print(f"Dataset: {ds_name}  ({len(gt_data)} samples)")
        print(f"{'=' * 80}")

        labels = [gt_extractor(row) for row in gt_data]
        gt_sents = {sl["sentence"] for row in labels for sl in row}
        counts = Counter(sl["label_3class"] for row in labels for sl in row)
        print(f"  Labeled rows: {sum(bool(row) for row in labels)}, "
              f"GT sentences: {sum(counts.values())}, distinct texts: {len(gt_sents)}")
        print(f"  GT labels: {dict(counts)}")
        print(f"  Repeated sample keys beyond first: {len(gt_data) - len(set(map(sample_key, gt_data)))}")

        if gt_format == "sentence_with_claims":
            raw = sum(len(row.get("claims_lst", [])) for row in gt_data)
            linked = sum(len(s.get("claims", [])) for row in gt_data
                         for s in row.get("sentence_with_claims", []))
            print(f"  Claim entries: {raw}, nested claim entries: {linked}")

        ds_results = {}
        paths = {"ElementCheck": args.predictions} if args.predictions else ds_cfg["predictions"]
        for method_name, pred_path in paths.items():
            if not os.path.exists(pred_path):
                print(f"\n  [{method_name}] SKIP — file not found: {pred_path}")
                continue

            pred_data = load_jsonl(pred_path)
            pred_extractor = EXTRACTORS[method_name]

            pairs = pair_samples(gt_data, pred_data, args.legacy)
            matched = sum(pred is not None for _, pred in pairs)
            denominator = sum(len(gt_extractor(row)) for row, _ in pairs)
            units = sum(len(pred_extractor(row)) for row in pred_data)
            print(f"  [{method_name}] Predictions: {len(pred_data)} rows, {units} verdicts")
            print(f"    Matched: {matched}, unmatched GT: {len(pairs) - matched}, "
                  f"unused predictions: {len(pred_data) - matched}, excluded GT rows: {len(gt_data) - len(pairs)}")
            print(f"    Coverage denominator: {denominator}")
            if args.counts_only:
                outputs = [s for row in pred_data for s in row.get("sentences_result", [])]
                routes = Counter(s.get("method", "unknown") for s in outputs)
                print(f"    Verification methods: {dict(routes)}")
                graphs = [s.get("graph_info") or {} for s in outputs]
                large = sum(g.get("is_connected") is True and g.get("diameter", 0) >= 6
                            for g in graphs)
                print(f"    Connected graphs with diameter >= 6: {large}")
                continue
            if args.semantic or args.legacy or method_name != "ElementCheck":
                all_texts = gt_sents | {cl["sentence"] for row in pred_data for cl in pred_extractor(row)}
                embed_all_unique(sorted(all_texts))

            result = evaluate_method(gt_data, pred_data, gt_extractor, pred_extractor,
                                     threshold=args.threshold, semantic=args.semantic, legacy=args.legacy)
            ds_results[method_name] = result

            print(f"    Common samples: {result['n_common']}")
            print(f"    Total GT sents: {result['total_gt']}   Covered: {result['covered']}")
            print(f"    Total claims:   {result['total_claims']}")
            print(f"    ────────────────────────────────────")
            print(f"    Coverage:  {result['coverage']:.4f}")
            print(f"    BAcc-2:    {result['bacc_2class']:.4f}")
            print(f"    BAcc-3:    {result['bacc_3class']:.4f}")
            print(f"    Overall:   {result['overall']:.4f}")
            print(f"    ────────────────────────────────────")
            print(f"    Per-class recall (on covered):")
            for lbl in ["supported", "refuted", "not enough evidence"]:
                info = result["per_class"].get(lbl, {})
                print(f"      {lbl:25s}: {info.get('recall', 0):.4f}  ({info.get('correct', 0)}/{info.get('n', 0)})")

        all_results[ds_name] = ds_results

    if args.counts_only:
        return

    # Summary table
    print("\n")
    print("=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    header = f"{'Dataset':<20s} {'Method':<15s} {'BAcc-2':>8s} {'BAcc-3':>8s} {'Cov':>8s} {'Overall':>8s} {'Covered':>8s} {'GT':>6s} {'Claims':>7s}"
    print(header)
    print("-" * len(header))
    for ds_name, ds_results in all_results.items():
        for method_name, r in ds_results.items():
            print(
                f"{ds_name:<20s} {method_name:<15s} "
                f"{r['bacc_2class']:>8.4f} {r['bacc_3class']:>8.4f} "
                f"{r['coverage']:>8.4f} {r['overall']:>8.4f} {r['covered']:>8d} "
                f"{r['total_gt']:>6d} {r['total_claims']:>7d}"
            )
    print("=" * 80)

    # Per-class detail table
    print("\n")
    print("=" * 80)
    print("PER-CLASS RECALL (on covered GT sentences)")
    print("=" * 80)
    header2 = f"{'Dataset':<20s} {'Method':<15s} {'Supported':>12s} {'Refuted':>12s} {'NEI':>12s}"
    print(header2)
    print("-" * len(header2))
    for ds_name, ds_results in all_results.items():
        for method_name, r in ds_results.items():
            pc = r["per_class"]
            s = pc.get("supported", {})
            ref = pc.get("refuted", {})
            nee = pc.get("not enough evidence", {})
            print(
                f"{ds_name:<20s} {method_name:<15s} "
                f"{s.get('recall',0):>6.4f} {s.get('correct',0):>2d}/{s.get('n',0):<3d} "
                f"{ref.get('recall',0):>6.4f} {ref.get('correct',0):>2d}/{ref.get('n',0):<3d} "
                f"{nee.get('recall',0):>6.4f} {nee.get('correct',0):>2d}/{nee.get('n',0):<3d}"
            )
    print("=" * 80)


if __name__ == "__main__":
    main()
