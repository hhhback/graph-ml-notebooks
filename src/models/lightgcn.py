"""LightGCN (Light Graph Convolutional Network) 추천 모델 구현.

Reference:
    He et al., "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation", SIGIR 2020.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCN(nn.Module):
    """비선형 활성화 함수와 특징 변환(W)을 제거한 초경량 그래프 협업 필터링 모델."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        num_layers: int = 3,
        reg_weight: float = 1e-4,
        node_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.reg_weight = reg_weight
        self.node_dropout = node_dropout

        # 0차 임베딩 초기화 (Xavier Uniform)
        self.user_embedding = nn.Embedding(self.num_users, self.embedding_dim)
        self.item_embedding = nn.Embedding(self.num_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def _apply_node_dropout(self, adj_tensor: torch.Tensor) -> torch.Tensor:
        """PyTorch 희소 텐서 노드 드롭아웃 적용."""
        if not self.training or self.node_dropout <= 0.0:
            return adj_tensor

        indices = adj_tensor.coalesce().indices()
        values = adj_tensor.coalesce().values()
        nnz = values.shape[0]

        keep_prob = 1.0 - self.node_dropout
        random_tensor = keep_prob + torch.rand(nnz, device=adj_tensor.device)
        dropout_mask = torch.floor(random_tensor).bool()

        drop_indices = indices[:, dropout_mask]
        drop_values = values[dropout_mask] * (1.0 / keep_prob)

        return torch.sparse_coo_tensor(drop_indices, drop_values, adj_tensor.shape, device=adj_tensor.device)

    def propagate(self, adj_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """K-layer LightGCN 메시지 전파: E^{(k+1)} = \tilde{A} E^{(k)}."""
        adj = self._apply_node_dropout(adj_tensor)

        all_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        embs = [all_emb]

        for _ in range(self.num_layers):
            all_emb = torch.sparse.mm(adj, all_emb)
            embs.append(all_emb)

        # 각 레이어의 평균 임베딩 결합: E = \frac{1}{K+1} \sum_{k=0}^K E^{(k)}
        embs_stack = torch.stack(embs, dim=1)
        final_emb = torch.mean(embs_stack, dim=1)

        user_final, item_final = torch.split(final_emb, [self.num_users, self.num_items], dim=0)
        return user_final, item_final

    def compute_bpr_loss(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        adj_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """BPR (Bayesian Personalized Ranking) Loss + L2 정규화 손실 계산."""
        user_final, item_final = self.propagate(adj_tensor)

        u_emb = user_final[users]
        p_emb = item_final[pos_items]
        n_emb = item_final[neg_items]

        # 랭킹 점수 계산: 내적
        pos_scores = torch.sum(u_emb * p_emb, dim=1)
        neg_scores = torch.sum(u_emb * n_emb, dim=1)

        # BPR Loss: -ln(sigmoid(pos - neg))
        bpr_loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))

        # L2 정규화 손실 (0차 초기 임베딩 기준 규제)
        u_init = self.user_embedding(users)
        p_init = self.item_embedding(pos_items)
        n_init = self.item_embedding(neg_items)
        l2_loss = self.reg_weight * (u_init.norm(2).pow(2) + p_init.norm(2).pow(2) + n_init.norm(2).pow(2)) / (2 * len(users))

        return bpr_loss + l2_loss

    @torch.no_grad()
    def predict_top_k(
        self,
        user_idx: int,
        adj_tensor: torch.Tensor,
        k: int = 10,
    ) -> torch.Tensor:
        """단일 유저에 대한 상위 K개 추천 아이템 인덱스 반환."""
        user_final, item_final = self.propagate(adj_tensor)
        u_emb = user_final[user_idx : user_idx + 1]
        scores = torch.matmul(u_emb, item_final.t()).squeeze(0)
        top_k_items = torch.topk(scores, k=k).indices
        return top_k_items
