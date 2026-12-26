"""Experiment matrix and parameter mapping shared by the three engines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Experiment:
    name: str
    dataset: str
    task: str
    trees: int
    max_features: int | str
    max_depth: int = 0
    min_samples_leaf: int = 1
    min_samples_split: int = 2
    bootstrap: bool = True
    sample_fraction: float = 1.0
    seed: int = 42
    suite: str = "core"
    purpose: str = ""

    def as_dict(self, columns: int) -> dict[str, Any]:
        data = asdict(self)
        data["features_argument"] = self.max_features
        data["max_features_resolved"] = resolve_max_features(self, columns)
        return data


def resolve_max_features(spec: Experiment, columns: int) -> int:
    if isinstance(spec.max_features, int):
        return spec.max_features
    if spec.max_features == "sqrt":
        return max(1, int(columns**0.5))
    if spec.max_features == "log2":
        return max(1, int(columns.bit_length() - 1) if columns > 0 else 0)
    raise ValueError(f"unknown max_features rule: {spec.max_features!r}")


def ranger_min_node_size(spec: Experiment) -> int:
    """Translate sklearn/Blood split and leaf limits to ranger's split-size limit.

    ranger stops at ``num_samples_node <= min.node.size`` and requires each child
    to have at least ``min.bucket`` rows. Thus a split needs at least
    ``min_samples_split`` rows and room for two leaves of ``min_samples_leaf``.
    """
    return max(spec.min_samples_split - 1, 2 * spec.min_samples_leaf - 1, 1)


CORE_EXPERIMENTS: list[Experiment] = [
    Experiment(
        name="parity_class_tree",
        dataset="parity_class",
        task="classification",
        trees=1,
        max_features=2,
        bootstrap=False,
        suite="fixture",
        purpose="Tie-free classification fixture: one unpruned tree on two features.",
    ),
    Experiment(
        name="parity_reg_tree",
        dataset="parity_reg",
        task="regression",
        trees=1,
        max_features=2,
        bootstrap=False,
        suite="fixture",
        purpose="Tie-free regression fixture: one unpruned squared-error tree on two features.",
    ),
    Experiment(
        name="wine_one_tree",
        dataset="wine",
        task="classification",
        trees=1,
        max_features=13,
        bootstrap=False,
        suite="parity",
        purpose="Unpruned single CART tree without row or feature subsampling.",
    ),
    Experiment(
        name="wine_forest",
        dataset="wine",
        task="classification",
        trees=200,
        max_features=3,
        purpose="UCI Wine forest with sqrt(13) = 3 features tried per split.",
    ),
    Experiment(
        name="concrete_one_tree",
        dataset="concrete",
        task="regression",
        trees=1,
        max_features=8,
        bootstrap=False,
        suite="parity",
        purpose="Unpruned single squared-error tree on all eight features.",
    ),
    Experiment(
        name="concrete_forest",
        dataset="concrete",
        task="regression",
        trees=200,
        max_features=3,
        purpose="UCI Concrete forest with three features tried per split.",
    ),
    Experiment(
        name="synthetic_class_forest",
        dataset="synthetic_class",
        task="classification",
        trees=100,
        max_features=3,
        purpose="Larger three-class forest with 12 features.",
    ),
    Experiment(
        name="synthetic_reg_forest",
        dataset="synthetic_reg",
        task="regression",
        trees=100,
        max_features=3,
        purpose="Larger noisy regression forest with 10 features.",
    ),
    Experiment(
        name="synthetic_class_trees10",
        dataset="synthetic_class",
        task="classification",
        trees=10,
        max_features=3,
        suite="scaling",
        purpose="Tree-count scaling on the synthetic classification split.",
    ),
    Experiment(
        name="synthetic_class_trees50",
        dataset="synthetic_class",
        task="classification",
        trees=50,
        max_features=3,
        suite="scaling",
        purpose="Tree-count scaling on the synthetic classification split.",
    ),
]


ENGINES = ("blood", "scikit-learn", "ranger")
