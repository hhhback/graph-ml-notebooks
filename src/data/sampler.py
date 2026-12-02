"""추천 학습용 네거티브 샘플러 및 배치 생성 모듈."""

import random
from typing import Dict, List, Tuple
import numpy as np


class UniformNegativeSampler:
    """균등 분포 기반 네거티브 아이템 샘플러."""

    def __init__(self, num_items: int, user_pos_items: Dict[int, List[int]]) -> None:
        self.num_items = num_items
        self.user_pos_items = {u: set(items) for u, items in user_pos_items.items()}

    def sample_negative(self, user_idx: int) -> int:
        """해당 유저가 소비하지 않은 네거티브 아이템 인덱스 1개 샘플링."""
        pos_set = self.user_pos_items.get(user_idx, set())
        while True:
            neg = random.randint(0, self.num_items - 1)
            if neg not in pos_set:
                return neg

    def sample_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(User, Positive_Item, Negative_Item) 3-tuple 미니배치 샘플링."""
        users = list(self.user_pos_items.keys())
        sampled_users = np.random.choice(users, size=batch_size, replace=True)
        sampled_pos = []
        sampled_neg = []

        for u in sampled_users:
            pos_items = list(self.user_pos_items[u])
            pos = random.choice(pos_items)
            neg = self.sample_negative(u)
            sampled_pos.append(pos)
            sampled_neg.append(neg)

        return sampled_users, np.array(sampled_pos), np.array(sampled_neg)
