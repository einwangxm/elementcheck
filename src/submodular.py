#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Submodular evidence selection demo with BAAI/bge-m3.

给定：
- 一个 Claim（或 Question）
- 若干候选证据段落 evidences（例如 Serper 返回的 10 条）

目标：
- 通过子模优化（facility location 风格） + 贪心算法
- 选出一个子集 S，使得：
    * 对 Claim 相关性高
    * 能尽量“代表”所有候选证据（覆盖性高）
    * 同时避免冗余（语义相似的段落不会被选太多）

依赖：
    pip install sentence-transformers
"""

from __future__ import annotations
from typing import List, Sequence, Set, Optional, Tuple
import numpy as np
import requests


# ========== 1. Embeddining & 相似度工具函数 ==========

def embed_texts(
    texts: Sequence[str],
    model_name: str = "bge-m3",
    vllm_base_url: str = "http://localhost:8016/v1",
    vllm_api_key: Optional[str] = None,
    timeout: int = 60,
) -> np.ndarray:
    """
    Call vLLM OpenAI-compatible embedding endpoint to encode texts.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    url = f"{vllm_base_url.rstrip('/')}/embeddings"
    headers = {"Content-Type": "application/json"}
    if vllm_api_key is not None:
        headers["Authorization"] = f"Bearer {vllm_api_key}"

    payload = {
        "model": model_name,
        "input": list(texts),
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    embeds = [item["embedding"] for item in data.get("data", [])]
    emb_array = np.array(embeds, dtype=np.float32)

    # L2 normalize embeddings to make dot product cosine similarity.
    if emb_array.size > 0:
        norms = np.linalg.norm(emb_array, axis=1, keepdims=True) + 1e-12
        emb_array = emb_array / norms

    return emb_array  # (n, d)


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    给定 shape = (n, d) 的 embedding 矩阵，返回 n x n 的余弦相似度矩阵。
    这里假设已经 L2-normalize 了，直接点积即可。
    """
    return embeddings @ embeddings.T  # (n, n)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    a, b: 1D 向量，返回余弦相似度
    （如果已经是单位向量，直接点积即可）
    """
    a_norm = a / (np.linalg.norm(a) + 1e-12)
    b_norm = b / (np.linalg.norm(b) + 1e-12)
    return float(np.dot(a_norm, b_norm))


# ========== 2. Facility-location 风格子模函数 ==========

def facility_location_gains(
    r: np.ndarray,
    s: np.ndarray,
    current_S: Set[int],
    current_best_scores: np.ndarray,
) -> np.ndarray:
    """
    计算在当前已选集合 S 下，每个候选 j 的增量收益 Δf(j)。

    子模函数定义：
        f(S) = sum_i max_{j in S} ( r_j * s_ij )

    参数：
        r: (n,)  每条证据对 Claim 的相关性分数 r_j
        s: (n, n)  证据–证据相似度矩阵 s_ij
        current_S: 当前已选索引集合 S
        current_best_scores: (n,) 对于每个 i，当前 max_{j in S} (r_j * s_ij)

    返回：
        gains: (n,) 数组，第 j 个位置是 Δf(j)，若 j 已在 S 中则为 0
    """
    n = s.shape[0]
    gains = np.zeros(n, dtype=np.float32)

    # 如果当前 S 为空，f(S) = 0，增量可以直接用 sum_i r_j * s_ij
    if not current_S:
        # 对每个 j:
        #   Δf(j) = sum_i r_j * s_ij
        gains = (r.reshape(1, n) * s.T).sum(axis=0)
        return gains

    # 一般情况：有 current_best_scores
    # 对每个候选 j，新增后：
    #   best_new_i = max( current_best_scores[i], r_j * s_ij )
    #   Δf(j) = sum_i ( best_new_i - current_best_scores[i] )
    for j in range(n):
        if j in current_S:
            gains[j] = 0.0
            continue
        # r_j * s_ij 对所有 i
        contrib_j = r[j] * s[:, j]  # shape (n,)
        best_new = np.maximum(current_best_scores, contrib_j)
        gains[j] = float((best_new - current_best_scores).sum())

    return gains


def greedy_facility_location(
    r: np.ndarray,
    s: np.ndarray,
    k: Optional[int] = None,
    token_counts: Optional[Sequence[int]] = None,
    max_tokens: Optional[int] = None,
) -> Tuple[Set[int], float]:
    """
    用贪心算法最大化 facility-location 子模函数：

        f(S) = sum_i max_{j in S} ( r_j * s_ij )

    支持两种约束：
        1. 固定选 k 条（k 不为 None）
        2. token 预算约束（max_tokens 不为 None, 需提供 token_counts）
    如果两种约束都给了，会同时遵守（更严格的那个生效）。

    参数：
        r: (n,) claim–证据相关性分数
        s: (n, n) 证据–证据相似度
        k: 最多选多少条证据（可选）
        token_counts: 每条证据的 token 数（可选）
        max_tokens: 总 token 预算（可选）

    返回：
        S: 选中的索引集合
        f_val: f(S) 的最终值
    """
    n = s.shape[0]
    # 如果没有任何候选证据，直接返回空集合和 0.0，避免在空数组上取 argmax
    if n == 0:
        return set(), 0.0

    if k is None and max_tokens is None:
        raise ValueError("At least one of k or max_tokens must be provided.")

    if token_counts is None:
        token_counts = [1] * n  # 如果没给，就默认每条 cost = 1

    token_counts = np.array(token_counts, dtype=np.int32)

    S: Set[int] = set()
    current_best_scores = np.zeros(n, dtype=np.float32)  # 对每个 i 的 max_{j in S} 值
    current_f_val = 0.0
    current_tokens = 0

    while True:
        # 如果达到了条数约束，退出
        if k is not None and len(S) >= k:
            break
        # 如果达到了 token 预算约束，退出
        if max_tokens is not None and current_tokens >= max_tokens:
            break

        gains = facility_location_gains(r, s, S, current_best_scores)

        # 对于超出 token 预算的候选，禁止选取（gain 置 0）
        for j in range(n):
            if j in S:
                gains[j] = 0.0
                continue
            if max_tokens is not None and (current_tokens + token_counts[j] > max_tokens):
                gains[j] = 0.0

        best_j = int(np.argmax(gains))
        best_gain = float(gains[best_j])

        # 如果所有候选的增量收益 <= 0，就可以提前停止
        if best_gain <= 0.0:
            break

        # 选中 best_j
        S.add(best_j)
        current_f_val += best_gain
        current_tokens += int(token_counts[best_j])

        # 更新 current_best_scores：best_scores[i] = max( old, r_best_j * s_ij )
        contrib_best = r[best_j] * s[:, best_j]
        current_best_scores = np.maximum(current_best_scores, contrib_best)

    return S, current_f_val


# ========== 3. 高层封装：给 claim + evidences 一次性跑完 ==========

def select_evidences_for_claims(
    claims: Sequence[str],
    evidences: Sequence[str],
    model_name: str = "bge-m3",
    top_m_for_r: Optional[int] = None,
    k: Optional[int] = 3,
    token_counts: Optional[Sequence[int]] = None,
    max_tokens: Optional[int] = None,
    vllm_base_url: str = "http://localhost:8016/v1",
    vllm_api_key: Optional[str] = None,
) -> Tuple[List[int], List[str]]:
    """
    Main entry for selecting evidences for multiple claims using submodular optimization.

    This function computes embeddings for all claims and evidences, aggregates
    relevance scores across claims, and then runs facility-location style
    greedy selection over evidences.

    Args:
        claims: Multiple input claims or questions.
        evidences: Candidate evidence snippets.
        model_name: Model name or path loaded by vLLM backend.
        top_m_for_r: Keep only top-M evidences by aggregated relevance.
        k: Maximum number of evidences to select.
        token_counts: Token count for each evidence (optional).
        max_tokens: Global token budget (optional).
        vllm_base_url: Base URL for vLLM OpenAI embedding endpoint.
        vllm_api_key: Optional API key for vLLM server.

    Returns:
        selected_indices: Indices in the original evidences list.
        selected_texts: Corresponding selected evidence texts.
    """
    assert k is not None or max_tokens is not None, "k 和 max_tokens 至少给一个"

    if not claims:
        raise ValueError("claims must not be empty for multi-claim selection.")

    # 1) embeddings via vLLM
    all_texts = list(claims) + list(evidences)
    all_embs = embed_texts(
        all_texts,
        model_name=model_name,
        vllm_base_url=vllm_base_url,
        vllm_api_key=vllm_api_key,
    )  # shape (m + n, d)

    num_claims = len(claims)
    claim_embs = all_embs[:num_claims]
    evid_embs = all_embs[num_claims:]
    n = evid_embs.shape[0]

    # 2) Aggregate claim–evidence relevance r_j across multiple claims.
    #    Here we use the maximum similarity over all claims for each evidence.
    #    Since embeddings are normalized, dot product equals cosine similarity.
    claim_evi_sim = claim_embs @ evid_embs.T  # (m, n)
    r = np.max(claim_evi_sim, axis=0).astype(np.float32)  # (n,)

    # 3) 证据–证据相似度矩阵 s_ij
    s = cosine_similarity_matrix(evid_embs)  # (n, n)

    # 4) 可选：按相关性 r 先过滤尾部
    idx_all = np.arange(n)
    if top_m_for_r is not None and top_m_for_r < n:
        sorted_idx = np.argsort(-r)  # 按 r 从大到小排序
        keep_idx = sorted_idx[:top_m_for_r]
        # 映射到子空间
        r_sub = r[keep_idx]
        s_sub = s[np.ix_(keep_idx, keep_idx)]
        if token_counts is not None:
            token_sub = np.array(token_counts)[keep_idx]
        else:
            token_sub = None

        S_sub, _ = greedy_facility_location(
            r=r_sub,
            s=s_sub,
            k=k,
            token_counts=token_sub,
            max_tokens=max_tokens,
        )
        # S_sub 是在 keep_idx 子空间里的索引，需要映射回原始索引
        selected_indices = [int(keep_idx[j]) for j in sorted(S_sub)]
    else:
        # 不过滤，直接在全部 n 条上做子模优化
        S, _ = greedy_facility_location(
            r=r,
            s=s,
            k=k,
            token_counts=token_counts,
            max_tokens=max_tokens,
        )
        selected_indices = sorted(list(S))

    selected_texts = [evidences[i] for i in selected_indices]
    return selected_indices, selected_texts


# ========== 4. 示例：如何调用 ==========

if __name__ == "__main__":
    # claim = "The analgesic function of mTreg cells depends on estrogen and progesterone."
    claim = 'Enhancing or utilizing CD8+ T cells is associated with inhibiting excessive microglial activation and may help delay the progression of tau protein-related diseases.' 
    evidences = [
    "Granzyme K+ CD8 T cells slow tauopathy progression by ... by HD Mason · Cited by 9 — Neurodegenerative diseases activate innate and adaptive immune responses that can either slow or accelerate disease progression.",
    "Switch of innate to adaptative immune responses in the brain ... by MR Costa · 2024 · Cited by 10 — A switch from an innate to an adaptative immune response during tauopathy progression, with both disease-associated microglia (DAM) and CD8+ T cells becoming ...",
    "Interaction of microglia and T cells: a deadly duo behind ... by B Askin · 2023 · Cited by 7 — ... cells and neurons; all of these factors contribute to disease progression. Activated T cells can be found in postmortem brains of different ...",
    "CD8+ T Cell-Mediated Mechanisms Contribute to the ... by Z Stojić-Vukanić · 2020 · Cited by 57 — Additionally, it is supposed that the generation/clearance of (o)Aβ in MS varies during the disease progression or depending on the phase of the disease (68, 69) ...",
    "Microglia and CD8+ T cell activation precede neuronal loss in ... by A Frolov · 2025 · Cited by 3 — ... CD8+ T cells, potentially contributing to disease progression in Spg15−/− mice. In summary, we identified a shift in microglial phenotypes ...",
    "Microglia-mediated T cell Infiltration Drives ... by X Chen · 2023 · Cited by 487 — ... CD8+ T cells in mediating neuronal loss in tauopathy (Fig. 3h) ... disease progression. T cell depletion prevent degeneration. To ...",
    "Cell States and Interactions of CD8 T Cells and Disease ... by M Yamakawa · 2024 · Cited by 5 — We define disease-enriched interactions involving CD8 T cells and multiple brain cell subclasses including two distinct microglial disease ...",
    "Stage-specific roles of clonally expanded CD8+ T cells in ... These results indicate that, with disease progression, CD8+ T cells undergo a phenotypic shift from an antigen-experienced, cytotoxic state ...",
    "Unraveling the dual nature of brain CD8+ T cells in ... by D Hu · 2024 · Cited by 9 — concluded that CD8+ T cells infiltrating the brain were detrimental, whereas FoxP3+ CD4+ Tregs were protective in this tauopathy AD model.",
    "Infiltrating CD8+ T cells exacerbate Alzheimer's disease ... by M Jorfi · 2023 · Cited by 140 — Infiltration of CD8+ T cells into AD cultures led to increased microglial activation, neuroinflammation and neurodegeneration. Using single-cell RNA-sequencing, ..."
]


    selected_idx, selected_evi = select_evidences_for_claims(
        claims=[claim],
        evidences=evidences,
        model_name="bge-m3",
        k=5,
        vllm_base_url="http://localhost:8016/v1",
    )

    print("Selected indices:", selected_idx)
    print("Selected evidences:\n")
    for i, ev in zip(selected_idx, selected_evi):
        print(f"[{i}] {ev}\n")
