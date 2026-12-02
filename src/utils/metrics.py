"""추천 시스템 랭킹 및 탑-K 평가지표."""

import math
from typing import List, Set


def get_hit_rate(recommended: List[int], ground_truth: Set[int], k: int = 10) -> float:
    """Hit Rate @ K 계산."""
    top_k = recommended[:k]
    return 1.0 if any(item in ground_truth for item in top_k) else 0.0


def get_recall(recommended: List[int], ground_truth: Set[int], k: int = 10) -> float:
    """Recall @ K 계산."""
    if not ground_truth:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in ground_truth)
    return hits / len(ground_truth)


def get_ndcg(recommended: List[int], ground_truth: Set[int], k: int = 10) -> float:
    """NDCG (Normalized Discounted Cumulative Gain) @ K 계산."""
    if not ground_truth:
        return 0.0
    top_k = recommended[:k]
    dcg = 0.0
    for idx, item in enumerate(top_k):
        if item in ground_truth:
            dcg += 1.0 / math.log2(idx + 2)
    
    # IDCG (모든 hit가 최상위에 위치할 때)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(ground_truth), k)))
    return dcg / idcg if idcg > 0 else 0.0
