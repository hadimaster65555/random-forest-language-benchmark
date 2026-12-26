"""Create deterministic train/test splits shared by every engine.

Inputs are committed CSV files in ``data/``. Outputs are headerless TSV files
under ``benchmarks/work/data/<dataset>/``: training rows end in the target;
test features and held-out targets are kept separately so no engine sees the
test targets while predicting.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
WORK_DIR = ROOT / "benchmarks" / "work" / "data"

SOURCES = {
    "wine": {
        "title": "Wine",
        "url": "https://archive.ics.uci.edu/dataset/109/wine",
        "doi": "10.24432/C5PC7J",
        "license": "CC BY 4.0",
        "task": "classification",
        "notes": "UCI class labels 1-3 are encoded as 0-2. Feature columns are kept in UCI order.",
    },
    "concrete": {
        "title": "Concrete Compressive Strength",
        "url": "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength",
        "doi": "10.24432/C5PK67",
        "license": "CC BY 4.0",
        "task": "regression",
        "notes": "First eight columns are ingredients and age; target is compressive strength in MPa.",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_csv(name: str) -> tuple[np.ndarray, np.ndarray]:
    path = DATA_DIR / f"{name}.csv"
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = [[float(value) for value in row] for row in reader if row]
    if not rows:
        raise ValueError(f"{path} has no rows")
    matrix = np.asarray(rows, dtype=np.float64)
    if len(header) != matrix.shape[1]:
        raise ValueError(f"{path}: header/data width mismatch")
    return matrix[:, :-1], matrix[:, -1]


def _row(values: np.ndarray) -> str:
    return "\t".join(format(float(value), ".17g") for value in values)


def _write_split(
    name: str,
    task: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    out = WORK_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.tsv").open("w") as handle:
        for x, y in zip(x_train, y_train, strict=True):
            handle.write(_row(np.append(x, y)) + "\n")
    with (out / "test.tsv").open("w") as handle:
        for x in x_test:
            handle.write(_row(x) + "\n")
    (out / "test_targets.json").write_text(
        json.dumps([float(value) for value in y_test], indent=2) + "\n"
    )
    manifest = {
        "name": name,
        "task": task,
        "rows_total": int(x_train.shape[0] + x_test.shape[0]),
        "features": int(x_train.shape[1]),
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        **metadata,
    }
    if task == "classification":
        manifest["classes"] = int(len(np.unique(np.concatenate([y_train, y_test]))))
        manifest["train_class_counts"] = [int(v) for v in np.bincount(y_train.astype(int))]
        manifest["test_class_counts"] = [int(v) for v in np.bincount(y_test.astype(int))]
    (out / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")


def prepare_all() -> dict[str, dict[str, Any]]:
    """Build all split files and return manifests keyed by dataset name."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, dict[str, Any]] = {}

    # UCI Wine: stratified 70/30 split.
    x, y = _load_csv("wine")
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, test_idx = next(splitter.split(x, y))
    labels = y.astype(np.int64)
    if not np.array_equal(np.unique(labels), np.arange(3)):
        raise ValueError("Wine target is not encoded as 0,1,2")
    _write_split(
        "wine",
        "classification",
        x[train_idx],
        labels[train_idx],
        x[test_idx],
        labels[test_idx],
        {
            **SOURCES["wine"],
            "source_csv": "data/wine.csv",
            "source_sha256": _sha256(DATA_DIR / "wine.csv"),
            "split": "StratifiedShuffleSplit(test_size=0.30, random_state=42)",
        },
    )
    manifests["wine"] = json.loads((WORK_DIR / "wine" / "metadata.json").read_text())

    # UCI Concrete: random 75/25 split.
    x, y = _load_csv("concrete")
    train_idx, test_idx = train_test_split(
        np.arange(x.shape[0]), test_size=0.25, random_state=42, shuffle=True
    )
    _write_split(
        "concrete",
        "regression",
        x[train_idx],
        y[train_idx],
        x[test_idx],
        y[test_idx],
        {
            **SOURCES["concrete"],
            "source_csv": "data/concrete.csv",
            "source_sha256": _sha256(DATA_DIR / "concrete.csv"),
            "split": "train_test_split(test_size=0.25, random_state=42)",
        },
    )
    manifests["concrete"] = json.loads((WORK_DIR / "concrete" / "metadata.json").read_text())

    # Synthetic classification: captures feature-sampling behavior with more rows.
    x, y = make_classification(
        n_samples=1600,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        n_classes=3,
        n_clusters_per_class=1,
        class_sep=1.1,
        flip_y=0.01,
        random_state=2026,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y.astype(np.int64), test_size=0.25, random_state=42, stratify=y
    )
    _write_split(
        "synthetic_class",
        "classification",
        x_train,
        y_train,
        x_test,
        y_test,
        {
            "title": "Synthetic classification",
            "task": "classification",
            "notes": "sklearn make_classification: 12 features (8 informative, 2 redundant), 3 classes, class_sep=1.1, flip_y=0.01.",
            "generator": {
                "n_samples": 1600, "n_features": 12, "n_informative": 8,
                "n_redundant": 2, "n_classes": 3, "n_clusters_per_class": 1,
                "class_sep": 1.1, "flip_y": 0.01, "random_state": 2026,
            },
            "split": "train_test_split(test_size=0.25, random_state=42, stratify=y)",
        },
    )
    manifests["synthetic_class"] = json.loads(
        (WORK_DIR / "synthetic_class" / "metadata.json").read_text()
    )

    # Synthetic regression: nonlinear-ish signal with noise and non-default feature subsampling.
    x, y = make_regression(
        n_samples=1600,
        n_features=10,
        n_informative=7,
        noise=3.0,
        random_state=2026,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42
    )
    _write_split(
        "synthetic_reg",
        "regression",
        x_train,
        y_train,
        x_test,
        y_test,
        {
            "title": "Synthetic regression",
            "task": "regression",
            "notes": "sklearn make_regression: 10 features (7 informative), Gaussian noise 3.0.",
            "generator": {
                "n_samples": 1600, "n_features": 10, "n_informative": 7,
                "noise": 3.0, "random_state": 2026,
            },
            "split": "train_test_split(test_size=0.25, random_state=42)",
        },
    )
    manifests["synthetic_reg"] = json.loads(
        (WORK_DIR / "synthetic_reg" / "metadata.json").read_text()
    )

    # Tiny tie-free fixtures for the cross-engine single-tree check. The first
    # feature has an unambiguous best split at every node; the second is noise.
    parity_features = np.asarray([
        [0.0, 0.9], [0.1, 0.2],
        [1.0, 0.8], [1.1, 0.1], [1.2, 0.5],
        [2.0, 0.7], [2.1, 0.3], [2.2, 0.6], [2.3, 0.4],
    ], dtype=np.float64)
    parity_labels = np.asarray([0, 0, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    parity_test = np.asarray([
        [0.05, 0.45], [1.05, 0.35], [1.15, 0.65], [2.25, 0.25], [2.05, 0.75],
    ], dtype=np.float64)
    parity_test_labels = np.asarray([0, 1, 1, 2, 2], dtype=np.int64)
    _write_split(
        "parity_class",
        "classification",
        parity_features,
        parity_labels,
        parity_test,
        parity_test_labels,
        {
            "title": "Tie-free classification fixture",
            "task": "classification",
            "notes": "Nine rows in three ordered groups on feature 1; feature 2 is scrambled noise. Every best split is unique.",
            "split": "fixed handcrafted fixture; all rows used for training, five fixed test rows",
        },
    )
    manifests["parity_class"] = json.loads(
        (WORK_DIR / "parity_class" / "metadata.json").read_text()
    )

    reg_x = np.arange(8, dtype=np.float64)
    reg_noise = np.asarray([3.5, 0.5, 6.5, 2.5, 7.5, 1.5, 5.5, 4.5], dtype=np.float64)
    parity_reg_features = np.column_stack([reg_x, reg_noise])
    parity_reg_targets = 2.0 * reg_x + 1.0
    # Query points sit inside leaf intervals, never exactly on a midpoint split.
    parity_reg_test = np.asarray([
        [0.25, 4.0], [2.75, 1.0], [3.75, 8.0], [4.25, 6.0], [6.75, 2.0],
    ], dtype=np.float64)
    parity_reg_test_targets = 2.0 * parity_reg_test[:, 0] + 1.0
    _write_split(
        "parity_reg",
        "regression",
        parity_reg_features,
        parity_reg_targets,
        parity_reg_test,
        parity_reg_test_targets,
        {
            "title": "Tie-free regression fixture",
            "task": "regression",
            "notes": "Target is 2*x + 1 on ordered feature 1; feature 2 is a scrambled permutation. Every squared-error split is unique.",
            "split": "fixed handcrafted fixture; all rows used for training, five fixed test rows",
        },
    )
    manifests["parity_reg"] = json.loads(
        (WORK_DIR / "parity_reg" / "metadata.json").read_text()
    )
    return manifests


if __name__ == "__main__":
    built = prepare_all()
    for key, manifest in built.items():
        print(
            f"{key}: {manifest['rows_total']} rows, {manifest['features']} features, "
            f"train/test {manifest['train_rows']}/{manifest['test_rows']}"
        )
