"""Modularize the GraphSAGE and Pixie code in the supplied notebooks.

Despite its name, ``06_Pinsage.ipynb`` implements mean GraphSAGE with
cross-entropy. ``04_Pixie.ipynb`` implements a separate random-walk scorer.
Neither notebook contains importance-pooling convolution, a max-margin loss,
or a connection between Pixie visit counts and GraphSAGE message passing.

No dataset download, filesystem access, installation, or training runs on
import. The caller supplies graph tensors, sampled adjacencies, and features.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.metrics.pairwise import cosine_similarity
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch_geometric.nn import SAGEConv

SampledAdjacency: TypeAlias = tuple[Tensor, Tensor | None, tuple[int, int]]
FloatArray: TypeAlias = NDArray[np.float64]
IndexArray: TypeAlias = NDArray[np.intp]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch without claiming GPU determinism.

    Args:
        seed: Seed accepted by NumPy's legacy random number generator.

    Notes:
        The notebooks did not set a seed. Calling this helper is optional.
        Pixie uses Python for walk lengths and NumPy for graph transitions.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GraphSAGE(nn.Module):
    """Preserve the two-layer classifier from ``06_Pinsage.ipynb``.

    Both convolutions use mean aggregation. Both are followed by batch
    normalization and ReLU, including the final layer. Dropout with p=0.5
    is applied only after the first layer.

    Args:
        in_channels: Number of input node features.
        hidden_channels: Hidden dimension; the notebook uses 128.
        out_channels: Number of classes in the input dataset.

    Notes:
        The original parameter names and construction order are retained.
        This is a GraphSAGE classifier, not an importance-weighted PinSAGE
        ranking model. BatchNorm retains its usual training-batch limits.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr="mean")
        self.conv2 = SAGEConv(hidden_channels, out_channels, aggr="mean")
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x: Tensor, adjs: Sequence[SampledAdjacency]) -> Tensor:
        """Compute class scores for the final sampled target nodes.

        Args:
            x: Node features in the sampler's ``n_id`` order, on the same
                device as this model. Shape: [num_sampled_nodes, features].
            adjs: Two ``(edge_index, e_id, size)`` tuples in message-passing
                order, as returned by PyG NeighborSampler with a COO Tensor
                input. ``size`` is (num_source_nodes, num_target_nodes).

        Returns:
            Scores of shape [adjs[-1][2][1], out_channels]. The original
            final ReLU is retained; no softmax or L2 normalization is added.

        Raises:
            ValueError: The layer count or sampled feature sizes are invalid.
            TypeError: An adjacency is not a COO edge-index Tensor.

        Notes:
            Unpacking adjacency tuples and selecting target features fixes
            the notebook's invalid ``adjs[i].t()`` calls. Target nodes must
            occupy the first ``size[1]`` rows of the current feature tensor.
        """
        if len(adjs) != 2:
            raise ValueError("GraphSAGE requires exactly two sampled adjacencies.")

        layers = ((self.conv1, self.bn1), (self.conv2, self.bn2))
        for layer_index, ((conv, batch_norm), adj) in enumerate(zip(layers, adjs)):
            edge_index, _, size = adj
            if not isinstance(edge_index, Tensor):
                raise TypeError("Use NeighborSampler with a COO edge-index Tensor.")
            if x.ndim != 2 or x.size(0) != size[0]:
                raise ValueError("Feature rows must match the sampled source size.")
            if not 0 < size[1] <= size[0]:
                raise ValueError("The sampled target size must be in [1, size[0]].")

            x_target = x[: size[1]]
            x = conv((x, x_target), edge_index.to(x.device), size=size)
            x = F.relu(batch_norm(x))
            if layer_index == 0:
                x = F.dropout(x, p=0.5, training=self.training)
        return x

    @staticmethod
    def loss(scores: Tensor, targets: Tensor) -> Tensor:
        """Compute the notebook's cross-entropy loss with default reduction.

        Args:
            scores: Model outputs of shape [batch_size, num_classes].
            targets: Integer class labels of shape [batch_size].

        Returns:
            Scalar mean cross-entropy. No ranking margin is introduced.
        """
        return F.cross_entropy(scores, targets)

    def configure_optimizers(self) -> tuple[AdamW, StepLR]:
        """Create the optimizer and scheduler with the original settings.

        Returns:
            AdamW(lr=0.01, weight_decay=5e-4) and
            StepLR(step_size=5, gamma=0.7). Neither is stepped here.

        Notes:
            Call once per training run. Scheduler call timing belongs to
            the training loop and is not silently changed by this module.
        """
        optimizer = AdamW(self.parameters(), lr=0.01, weight_decay=5e-4)
        scheduler = StepLR(optimizer, step_size=5, gamma=0.7)
        return optimizer, scheduler


class PixieRandomWalker:
    """Preserve the standalone Pixie scorer from ``04_Pixie.ipynb``.

    Args:
        graph: Binary pin-by-board incidence matrix. Movies are pins and
            users are boards. Unqueried isolated pins are allowed.
        pin_features: Optional [num_pins, num_features] genre features.
        board_features: Optional [num_boards, num_features] genre counts.
        max_walk_length: Original ``a``; default 100. Lengths are drawn
            uniformly from 0 through this value, inclusive.
        num_steps: Original ``N``; default 1000. This is a stopping
            threshold, not an exact cap on the returned visit count.

    Notes:
        This class returns visit counts and recommendation scores. It does
        not build GNN neighborhoods or normalized importance weights.
        Graph state replaces the notebook's captured global variables.
    """

    def __init__(
        self,
        graph: FloatArray,
        *,
        pin_features: FloatArray | None = None,
        board_features: FloatArray | None = None,
        max_walk_length: int = 100,
        num_steps: float = 1000,
    ) -> None:
        graph_array = np.array(graph, dtype=np.float64, copy=True)
        if graph_array.ndim != 2 or 0 in graph_array.shape:
            raise ValueError("graph must be a nonempty two-dimensional matrix.")
        if not np.all((graph_array == 0) | (graph_array == 1)):
            raise ValueError("graph must contain only 0 and 1.")
        if not isinstance(max_walk_length, int) or max_walk_length <= 0:
            raise ValueError("max_walk_length must be a positive integer.")
        self._validate_budget(num_steps)

        self._graph = graph_array
        self._graph.setflags(write=False)
        self._degrees = self._graph.sum(axis=1)
        self._max_degree = float(self._degrees.max())
        self.pin_features = pin_features
        self.board_features = board_features
        self.max_walk_length = max_walk_length
        self.num_steps = num_steps

        for features, expected_rows in (
            (pin_features, graph_array.shape[0]),
            (board_features, graph_array.shape[1]),
        ):
            if features is not None:
                if features.ndim != 2 or features.shape[0] != expected_rows:
                    raise ValueError("Feature rows must match their graph nodes.")

    @staticmethod
    def _validate_budget(num_steps: float) -> None:
        """Reject negative or nonfinite stopping thresholds."""
        if not np.isfinite(num_steps) or num_steps < 0:
            raise ValueError("num_steps must be finite and nonnegative.")

    def _validate_query(self, query: int) -> None:
        """Reject invalid or isolated query pins before sampling."""
        if isinstance(query, (bool, np.bool_)) or not isinstance(query, (int, np.integer)):
            raise ValueError("query must be an integer pin index.")
        if not 0 <= query < self._graph.shape[0]:
            raise ValueError("query is outside the pin index range.")
        if self._degrees[query] == 0:
            raise ValueError("A query pin must have at least one adjacent board.")

    def _sample(
        self,
        candidates: IndexArray,
        user_embedding: FloatArray | None,
        *,
        board: bool,
    ) -> int:
        """Preserve RandomSampling and PersonalizedRandomSampling exactly.

        The legacy similarity indexing is intentionally retained. For a
        single user row it sorts all candidates, then samples uniformly;
        it does not select the 50 most similar candidates.
        """
        if not isinstance(user_embedding, np.ndarray):
            return int(np.random.choice(candidates))

        features = self.board_features if board else self.pin_features
        if features is None:
            raise ValueError("Personalized sampling requires both feature matrices.")
        similarity = cosine_similarity(user_embedding, features[candidates, :])
        legacy_order = similarity.argsort()[::-1][:50][0]
        return int(np.random.choice(candidates[legacy_order]))

    def random_walk(
        self,
        query: int,
        user_embedding: FloatArray | None = None,
        *,
        num_steps: float | None = None,
    ) -> FloatArray:
        """Count pin visits with the original pin-to-board-to-pin walks.

        Args:
            query: Starting pin index; each new walk restarts here.
            user_embedding: Optional 2D user features for the legacy
                personalized sampling branch. The notebook evaluates None.
            num_steps: Optional stopping threshold, overriding the default.

        Returns:
            Float64 visit counts for every pin. The last walk is completed
            even if it exceeds the threshold. Visits to query are included.

        Notes:
            The original while-True behavior is retained: num_steps=0
            still draws and executes one walk, which can have length zero.
        """
        self._validate_query(query)
        budget = self.num_steps if num_steps is None else num_steps
        self._validate_budget(budget)
        total_steps = 0
        visits = np.zeros(self._graph.shape[0], dtype=np.float64)

        while True:
            current_pin = query
            current_steps = random.randrange(self.max_walk_length + 1)
            for _ in range(current_steps):
                boards = np.where(self._graph[current_pin, :] == 1)[0]
                current_board = self._sample(boards, user_embedding, board=True)
                pins = np.where(self._graph[:, current_board] == 1)[0]
                current_pin = self._sample(pins, user_embedding, board=False)
                visits[current_pin] += 1

            total_steps += current_steps
            if total_steps >= budget:
                break
        return visits

    def query_weight(self, query: int) -> float:
        """Return the original CarculatorS value d * (C - log2(d)).

        Args:
            query: Pin whose positive degree d is used.

        Returns:
            Query weight, with C equal to this graph's maximum pin degree.
        """
        self._validate_query(query)
        degree = self._degrees[query]
        return float(degree * (self._max_degree - np.log2(degree)))

    def random_walk_multiple(
        self,
        queries: Sequence[int],
        user_embedding: FloatArray | None = None,
        *,
        num_steps: float | None = None,
    ) -> FloatArray:
        """Combine multiple queries with the original weighted walk budget.

        Args:
            queries: Ordered pin indices, usually newest interactions first.
                Order and duplicate queries affect the score and are retained.
            user_embedding: Optional features passed to each random walk.
            num_steps: Optional total-budget parameter, overriding the default.

        Returns:
            (sum(sqrt(V_q))) ** 2. An empty query sequence returns zeros.

        Notes:
            N_q = (w_q * N * s_q) / sum(s_q), with
            w_q = 1 / log2(query_position + 2). The floating-point budget is
            not rounded, and w_q is not included in the denominator.
        """
        budget = self.num_steps if num_steps is None else num_steps
        self._validate_budget(budget)
        weights = [self.query_weight(query) for query in queries]
        weight_sum = sum(weights)
        scores = np.zeros(self._graph.shape[0], dtype=np.float64)

        for position, (query, weight) in enumerate(zip(queries, weights)):
            recency_weight = 1 / np.log2(position + 2)
            query_budget = (recency_weight * budget * weight) / weight_sum
            visits = self.random_walk(
                query, user_embedding=user_embedding, num_steps=query_budget
            )
            scores += np.sqrt(visits)
        return scores**2

    def recommend(
        self,
        interactions: Sequence[int],
        user_embedding: FloatArray | None = None,
    ) -> list[int]:
        """Return the notebook's top 10 recommendations from 10 recent pins.

        Args:
            interactions: Training interactions in chronological order.
            user_embedding: Optional features for personalized sampling.

        Returns:
            Up to 10 pin indices sorted by descending score using the
            original NumPy argsort expression. Seen pins are not filtered.
        """
        queries = list(interactions)[::-1][:10]
        scores = self.random_walk_multiple(queries, user_embedding)
        return scores.argsort()[::-1][:10].tolist()
