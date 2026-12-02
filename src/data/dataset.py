"""그래프 추천 데이터셋 및 인접 행렬 구축 모듈."""

from typing import Dict, Tuple, List
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


class BipartiteGraphDataset:
    """User-Item 2분 그래프(Bipartite Graph) 데이터셋 및 정규화 인접 행렬 생성기."""

    def __init__(self, ratings_df: pd.DataFrame, user_col: str = "userId", item_col: str = "movieId") -> None:
        self.df = ratings_df.copy()
        self.user_col = user_col
        self.item_col = item_col

        # User / Item ID 인코더 & 디코더 생성
        self.user_encoder, self.user_decoder = self._generate_encoder_decoder(self.user_col)
        self.item_encoder, self.item_decoder = self._generate_encoder_decoder(self.item_col)
        self.num_users = len(self.user_encoder)
        self.num_items = len(self.item_encoder)

        self.df["user_idx"] = self.df[self.user_col].map(self.user_encoder)
        self.df["item_idx"] = self.df[self.item_col].map(self.item_encoder)

        # 상호작용 매핑 구성
        self.train_user_items: Dict[int, List[int]] = {}
        for row in self.df.itertuples():
            u = getattr(row, "user_idx")
            i = getattr(row, "item_idx")
            if u not in self.train_user_items:
                self.train_user_items[u] = []
            self.train_user_items[u].append(i)

    def _generate_encoder_decoder(self, col: str) -> Tuple[Dict[any, int], Dict[int, any]]:
        unique_vals = self.df[col].unique()
        encoder = {val: idx for idx, val in enumerate(unique_vals)}
        decoder = {idx: val for idx, val in enumerate(unique_vals)}
        return encoder, decoder

    def get_norm_adj_mat(self) -> sp.csr_matrix:
        """LightGCN 스타일 대칭 정규화 인접 행렬: D^{-1/2} A D^{-1/2} 계산."""
        R = sp.dok_matrix((self.num_users, self.num_items), dtype=np.float32)
        for u, items in self.train_user_items.items():
            for i in items:
                R[u, i] = 1.0
        R = R.tocsr()

        # [0, R; R^T, 0] 2분 그래프 인접 행렬
        adj_mat = sp.bmat([[None, R], [R.T, None]], format="csr")

        # 차수 합 (Degree vector)
        rowsum = np.array(adj_mat.sum(axis=1)).flatten()
        d_inv_sqrt = np.power(rowsum, -0.5, where=rowsum > 0)
        d_inv_sqrt[rowsum == 0.0] = 0.0
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)

        # 정규화: D^{-1/2} A D^{-1/2}
        norm_adj = d_mat_inv_sqrt.dot(adj_mat).dot(d_mat_inv_sqrt).tocsr()
        return norm_adj


def convert_sp_mat_to_sp_tensor(X: sp.spmatrix, device: torch.device) -> torch.Tensor:
    """Scipy Sparse Matrix를 PyTorch Sparse Float Tensor로 변환."""
    coo = X.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((coo.row, coo.col))).long()
    values = torch.from_numpy(coo.data).float()
    shape = torch.Size(coo.shape)
    return torch.sparse_coo_tensor(indices, values, shape, device=device)
