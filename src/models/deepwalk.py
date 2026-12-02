"""DeepWalk: 그래프 기반 랜덤 워크 노드 임베딩 생성기.

Reference:
    Perozzi et al., "DeepWalk: Online Learning of Social Representations", KDD 2014.
"""

import random
from typing import Dict, List
import pandas as pd


class DeepWalkRandomWalker:
    """User-Item 2분 그래프 상에서 랜덤 워크 시퀀스를 생성하는 클래스."""

    def __init__(self, ratings_df: pd.DataFrame, user_col: str = "userId", item_col: str = "movieId") -> None:
        self.user_to_items: Dict[any, List[any]] = ratings_df.groupby(user_col)[item_col].apply(list).to_dict()
        self.item_to_users: Dict[any, List[any]] = ratings_df.groupby(item_col)[user_col].apply(list).to_dict()
        self.all_items = list(self.item_to_users.keys())

    def random_walk(self, start_item: any, walk_length: int = 10) -> List[str]:
        """아이템 노드에서 시작해 아이템-유저-아이템 경로로 이동하는 랜덤 워크 생성."""
        walk = [str(start_item)]
        curr_item = start_item

        while len(walk) < walk_length:
            users = self.item_to_users.get(curr_item, [])
            if not users:
                break
            picked_user = random.choice(users)

            items = self.user_to_items.get(picked_user, [])
            if not items:
                break
            curr_item = random.choice(items)
            walk.append(str(curr_item))

        return walk

    def generate_corpus(self, num_walks: int = 10, walk_length: int = 20) -> List[List[str]]:
        """전체 아이템을 시작점으로 하는 워크 말뭉치 생성 (Word2Vec 학습용)."""
        corpus = []
        for _ in range(num_walks):
            shuffled_items = self.all_items.copy()
            random.shuffle(shuffled_items)
            for item in shuffled_items:
                walk = self.random_walk(item, walk_length)
                if len(walk) > 1:
                    corpus.append(walk)
        return corpus
