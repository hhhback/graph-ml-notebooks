"""Compare the refactored Pixie class against the actual supplied notebook.

Run from the extracted archive, supplying the original attachment yourself::

    python tests/test_pixie_parity.py --notebook-source /path/to/source.txt -v

Alternatively set PINSAGE_NOTEBOOK_SOURCE to that file. No local machine path
or copy of the notebook is embedded here. The test executes the original five
Pixie functions and the refactored Pixie class extracted through Python AST.
This deliberately needs only NumPy/scikit-learn: it does not import or verify
the PyTorch/GraphSAGE portion of the module.
"""

from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import random
import unittest
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


NOTEBOOK_SOURCE: Path | None = None
MODULE_SOURCE = Path(__file__).resolve().parents[1] / "src" / "models" / "pinsage.py"


def load_walker(module_path: Path) -> type:
    """Execute the actual Pixie class with deferred type annotations."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PixieRandomWalker"
    ]
    if len(classes) != 1:
        raise ValueError("Expected exactly one PixieRandomWalker class.")
    header = ast.parse("from __future__ import annotations\n").body
    extracted = ast.fix_missing_locations(ast.Module(body=header + classes, type_ignores=[]))
    namespace = {
        "np": np,
        "random": random,
        "cosine_similarity": cosine_similarity,
        "Sequence": Sequence,
    }
    exec(compile(extracted, str(module_path), "exec"), namespace)
    return namespace["PixieRandomWalker"]


def load_original(
    source_path: Path,
    graph: np.ndarray,
    pin_features: np.ndarray,
    board_features: np.ndarray,
) -> dict[str, Any]:
    """Load the unchanged Cell 17 function definitions with their globals."""
    text = source_path.read_text(encoding="utf-8")
    pixie = text.split("=== NOTEBOOK: 04_Pixie.ipynb ===", 1)[1]
    cell = pixie.split("# --- Cell 17 ---", 1)[1].split("# --- Cell 18 ---", 1)[0]
    names = {
        "PersonalizedRandomSampling",
        "RandomSampling",
        "PixieRandomWalk",
        "CarculatorS",
        "PixieRandomWalkMultiple",
    }
    functions = [
        node for node in ast.parse(cell).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in functions} != names:
        raise ValueError("The source does not contain all five expected Pixie functions.")
    namespace = {
        "np": np,
        "random": random,
        "cosine_similarity": cosine_similarity,
        "G": graph,
        "C": max(graph.sum(axis=1)),
        "pins_feature": pin_features,
        "boards_feature": board_features,
        "a": 100,
        "N": 1000,
    }
    extracted = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    exec(compile(extracted, str(source_path), "exec"), namespace)
    return namespace


class PixieParityTests(unittest.TestCase):
    """Check original outputs and both RNG states after every comparison."""

    parity_comparisons = 0

    @classmethod
    def setUpClass(cls) -> None:
        source = NOTEBOOK_SOURCE or os.environ.get("PINSAGE_NOTEBOOK_SOURCE")
        if source is None:
            raise unittest.SkipTest("Supply the original notebook with --notebook-source.")
        cls.source_path = Path(source)
        cls.walker_type = load_walker(MODULE_SOURCE)
        cls.graph = np.array(
            [
                [1, 1, 0, 0, 0, 0],
                [1, 0, 1, 0, 0, 0],
                [0, 1, 1, 1, 0, 0],
                [0, 0, 1, 1, 0, 0],
                [0, 0, 0, 1, 1, 0],
                [0, 0, 0, 0, 1, 1],
                [1, 0, 0, 0, 0, 1],
                [0, 1, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=np.float64,
        )
        fixture_rng = np.random.RandomState(901)
        cls.pin_features = fixture_rng.uniform(0, 1, size=(9, 7))
        cls.board_features = cls.graph.T @ cls.pin_features
        cls.user = fixture_rng.uniform(0, 1, size=(1, 7))
        cls.original = load_original(
            cls.source_path, cls.graph, cls.pin_features, cls.board_features
        )
        cls.walker = cls.walker_type(
            cls.graph,
            pin_features=cls.pin_features,
            board_features=cls.board_features,
        )

    def assert_same_run(
        self,
        original_call: Callable[[], Any],
        refactored_call: Callable[[], Any],
        seed: int,
    ) -> Any:
        """Assert exact results and exact Python/NumPy RNG continuation."""
        random.seed(seed)
        np.random.seed(seed)
        expected = original_call()
        expected_python_state = random.getstate()
        expected_numpy_state = np.random.get_state()

        random.seed(seed)
        np.random.seed(seed)
        actual = refactored_call()
        actual_python_state = random.getstate()
        actual_numpy_state = np.random.get_state()

        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual_python_state, expected_python_state)
        self.assertEqual(actual_numpy_state[0], expected_numpy_state[0])
        np.testing.assert_array_equal(actual_numpy_state[1], expected_numpy_state[1])
        self.assertEqual(actual_numpy_state[2:], expected_numpy_state[2:])
        type(self).parity_comparisons += 1
        return actual

    def test_single_walk_counts_and_rng(self) -> None:
        for seed in (0, 1, 7, 19, 42):
            for budget in (0, 0.25, 17.75, 1000):
                with self.subTest(seed=seed, budget=budget):
                    self.assert_same_run(
                        lambda: self.original["PixieRandomWalk"](q=2, N=budget),
                        lambda: self.walker.random_walk(2, num_steps=budget),
                        seed,
                    )

    def test_multiple_queries_scores_and_rng(self) -> None:
        for seed in (0, 1, 7, 19, 42):
            for queries in ([], [2], [2, 5, 0], [0, 5, 2], [2, 2, 5]):
                for budget in (0, 37.5, 1000):
                    with self.subTest(seed=seed, queries=queries, budget=budget):
                        self.assert_same_run(
                            lambda: self.original["PixieRandomWalkMultiple"](
                                Q=queries, N=budget
                            ),
                            lambda: self.walker.random_walk_multiple(
                                queries, num_steps=budget
                            ),
                            seed,
                        )

    def test_personalized_single_and_multiple(self) -> None:
        for seed in (0, 7, 42):
            for budget in (0, 17.75, 1000):
                with self.subTest(seed=seed, budget=budget, mode="single"):
                    self.assert_same_run(
                        lambda: self.original["PixieRandomWalk"](
                            q=2, U=self.user, N=budget
                        ),
                        lambda: self.walker.random_walk(
                            2, self.user, num_steps=budget
                        ),
                        seed,
                    )
            for queries in ([], [2], [2, 2, 5]):
                for budget in (23.5, 1000):
                    with self.subTest(seed=seed, queries=queries, budget=budget):
                        self.assert_same_run(
                            lambda: self.original["PixieRandomWalkMultiple"](
                                Q=queries, U=self.user, N=budget
                            ),
                            lambda: self.walker.random_walk_multiple(
                                queries, self.user, num_steps=budget
                            ),
                            seed,
                        )

    def test_personalized_more_than_50_candidates(self) -> None:
        # Both transition directions have >50 candidates. This distinguishes
        # the original row slicing from an unrequested corrected top-50 rule.
        graph = np.ones((61, 63), dtype=np.float64)
        fixture_rng = np.random.RandomState(1002)
        pin_features = fixture_rng.uniform(0, 1, size=(61, 7))
        board_features = fixture_rng.uniform(0, 1, size=(63, 7))
        original = load_original(self.source_path, graph, pin_features, board_features)
        walker = self.walker_type(
            graph, pin_features=pin_features, board_features=board_features
        )
        for seed in (0, 7, 42):
            with self.subTest(seed=seed, mode="walk"):
                self.assert_same_run(
                    lambda: original["PixieRandomWalk"](q=2, U=self.user, N=75.5),
                    lambda: walker.random_walk(2, self.user, num_steps=75.5),
                    seed,
                )
            for board in (False, True):
                candidates = np.arange(graph.shape[1 if board else 0])
                with self.subTest(seed=seed, board=board, mode="candidate"):
                    self.assert_same_run(
                        lambda: [original["PersonalizedRandomSampling"](
                            candidates, self.user, Board=board
                        ) for _ in range(100)],
                        lambda: [walker._sample(
                            candidates, self.user, board=board
                        ) for _ in range(100)],
                        seed,
                    )

    def test_recommendation_order_and_rng(self) -> None:
        for seed in (0, 42):
            for interactions in ([], [0], [0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 5, 3]):
                for user in (None, self.user):
                    with self.subTest(seed=seed, interactions=interactions,
                                      personalized=user is not None):
                        self.assert_same_run(
                            lambda: self.original["PixieRandomWalkMultiple"](
                                Q=interactions[::-1][:10], U=user
                            ).argsort()[::-1][:10].tolist(),
                            lambda: self.walker.recommend(interactions, user),
                            seed,
                        )

    def test_query_weight_and_unqueried_isolated_pin(self) -> None:
        for query in range(8):
            with self.subTest(query=query):
                self.assertEqual(self.walker.query_weight(query),
                                 self.original["CarculatorS"](query))
        # The ninth pin is isolated but does not invalidate the graph.
        visits = self.walker.random_walk(0, num_steps=1)
        self.assertEqual(visits.shape, (9,))
        self.assertEqual(visits[-1], 0)

    def test_zero_budget_and_overshoot_are_preserved(self) -> None:
        seed = 0
        random.seed(seed)
        first_length = random.randrange(101)
        self.assertGreater(first_length, 1)
        for budget in (0, 1):
            with self.subTest(budget=budget):
                visits = self.assert_same_run(
                    lambda: self.original["PixieRandomWalk"](q=0, N=budget),
                    lambda: self.walker.random_walk(0, num_steps=budget),
                    seed,
                )
                self.assertEqual(visits.sum(), first_length)
                self.assertGreater(visits.sum(), budget)

    def test_invalid_inputs_fail_before_random_sampling(self) -> None:
        for length in (0, -1):
            with self.subTest(length=length), self.assertRaises(ValueError):
                self.walker_type(self.graph, max_walk_length=length)
        for query in (-1, 8, 9):
            with self.subTest(query=query):
                random.seed(5)
                np.random.seed(5)
                python_state = random.getstate()
                numpy_state = np.random.get_state()
                with self.assertRaises(ValueError):
                    self.walker.random_walk(query)
                self.assertEqual(random.getstate(), python_state)
                np.testing.assert_array_equal(np.random.get_state()[1], numpy_state[1])
                self.assertEqual(np.random.get_state()[2:], numpy_state[2:])
        for budget in (-1, float("inf"), float("nan")):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                self.walker.random_walk(0, num_steps=budget)


def main() -> None:
    """Read portable file arguments and run unittest."""
    global NOTEBOOK_SOURCE, MODULE_SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook-source", type=Path,
                        default=os.environ.get("PINSAGE_NOTEBOOK_SOURCE"))
    parser.add_argument("--module-source", type=Path, default=MODULE_SOURCE)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.notebook_source is None:
        parser.error("--notebook-source or PINSAGE_NOTEBOOK_SOURCE is required")
    NOTEBOOK_SOURCE = Path(args.notebook_source)
    MODULE_SOURCE = args.module_source
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PixieParityTests)
    result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite)
    print(f"Exact output + dual-RNG parity comparisons: {PixieParityTests.parity_comparisons}")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
