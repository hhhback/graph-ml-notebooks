"""GraphSAGE (Inductive Representation Learning on Large Graphs) 구현.

Reference:
    Hamilton et al., "Inductive Representation Learning on Large Graphs", NeurIPS 2017.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class MeanPoolingAggregator(nn.Module):
    """이웃 노드 표현을 Mean-pooling 집계 후 선형 변환하는 레이어."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.linear = nn.Linear(in_features * 2, out_features, bias=True)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, self_feats: torch.Tensor, neighbor_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            self_feats: [batch_size, in_features] 중심 노드 특징
            neighbor_feats: [batch_size, num_neighbors, in_features] 이웃 노드 특징
        """
        # 이웃 평균 집계
        mean_neighbors = torch.mean(neighbor_feats, dim=1)
        # 자기 자신과 이웃 결합 (Concatenation)
        combined = torch.cat([self_feats, mean_neighbors], dim=-1)
        out = self.linear(self.dropout(combined))
        out = F.normalize(out, p=2, dim=-1)
        return out


class GraphSAGE(nn.Module):
    """다층 GraphSAGE 인덕티브 임베딩 모델."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.aggregators = nn.ModuleList()

        if num_layers == 1:
            self.aggregators.append(MeanPoolingAggregator(in_features, out_features, dropout))
        else:
            self.aggregators.append(MeanPoolingAggregator(in_features, hidden_features, dropout))
            for _ in range(num_layers - 2):
                self.aggregators.append(MeanPoolingAggregator(hidden_features, hidden_features, dropout))
            self.aggregators.append(MeanPoolingAggregator(hidden_features, out_features, dropout))

    def forward(self, node_layers_feats: List[torch.Tensor]) -> torch.Tensor:
        """
        계층별 서브샘플링된 이웃 특징 리스트를 받아 최종 중심 노드 임베딩을 계산합니다.
        """
        h = node_layers_feats
        for layer_idx, agg in enumerate(self.aggregators):
            next_h = []
            for k in range(len(h) - 1):
                self_f = h[k]
                neigh_f = h[k + 1]
                # neighbor reshape if needed
                out_f = agg(self_f, neigh_f)
                next_h.append(out_f)
            h = next_h
        return h[0]
