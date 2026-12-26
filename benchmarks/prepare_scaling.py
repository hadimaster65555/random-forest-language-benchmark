"""Generate binary synthetic scaling datasets with 100 columns.

Training sizes are 10K, 100K, 500K and 1M rows. A shared 100K-row held-out
test set is generated from the same process with a different seed. Files are
little-endian float64: features row-major, targets as a flat float64 vector
(class labels are 0.0 / 1.0). Generation is chunked so memory stays small.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "benchmarks" / "work" / "scaling"
DATA_DIR = WORK_DIR / "data"

FEATURES = 100
TRAIN_SIZES = (10_000, 100_000, 500_000, 1_000_000)
TEST_ROWS = 100_000
CLASSES = 2
INFORMATIVE = 10
CHUNK_ROWS = 10_000
DATA_SEED = 2026
TEST_SEED = 2027
COEFFICIENT_SEED = 314

def _dataset_name(rows: int) -> str:
    if rows % 1_000_000 == 0:
        return f"rows_{rows // 1_000_000}m"
    if rows % 1_000 == 0:
        return f"rows_{rows // 1_000}k"
    return f"rows_{rows}"


SCALING_PARAMS = {
    "trees": 8,
    "max_features": 10,
    "max_depth": 8,
    "min_samples_leaf": 50,
    "min_samples_split": 2,
    "bootstrap": True,
    "sample_fraction": 0.1,
    "seed": 42,
}


def _coefficients() -> np.ndarray:
    rng = np.random.default_rng(COEFFICIENT_SEED)
    return rng.uniform(-1.0, 1.0, size=INFORMATIVE)


def _make_labels(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    weights = _coefficients()
    linear = x[:, :INFORMATIVE] @ weights
    nonlinear = 0.75 * x[:, 0] * x[:, 1] - 0.5 * x[:, 2] ** 2
    logits = linear + nonlinear + rng.normal(0.0, 0.75, size=x.shape[0])
    return (logits > 0.0).astype(np.float64)


def _write_features_and_targets(
    features_path: Path,
    targets_path: Path,
    rows: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    positive = 0
    with features_path.open("wb") as features_out, targets_path.open("wb") as targets_out:
        remaining = rows
        while remaining > 0:
            chunk = min(CHUNK_ROWS, remaining)
            x = rng.standard_normal((chunk, FEATURES))
            y = _make_labels(x, rng)
            x.astype("<f8", copy=False).tofile(features_out)
            y.astype("<f8", copy=False).tofile(targets_out)
            positive += int(y.sum())
            remaining -= chunk
    return {
        "class_1_fraction": positive / rows,
        "feature_mean": 0.0,
        "feature_std": 1.0,
    }


def prepare_scaling(*, force: bool = False) -> dict:
    """Generate all binary scaling inputs and return the manifest."""
    manifest_path = DATA_DIR / "manifest.json"
    if not force and manifest_path.exists():
        return json.loads(manifest_path.read_text())
    if force and DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    test_dir = DATA_DIR / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_stats = _write_features_and_targets(
        test_dir / "features.f64", test_dir / "targets.f64", TEST_ROWS, TEST_SEED
    )

    datasets: dict[str, dict] = {}
    for rows in TRAIN_SIZES:
        name = _dataset_name(rows)
        out = DATA_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        print(f"Generating {name}: {rows} x {FEATURES} float64 ...", flush=True)
        stats = _write_features_and_targets(
            out / "train_features.f64", out / "train_targets.f64", rows, DATA_SEED
        )
        datasets[str(rows)] = {
            "name": name,
            "rows": rows,
            "features": FEATURES,
            "train_features_bytes": rows * FEATURES * 8,
            "train_targets_bytes": rows * 8,
            "train_features": str((out / "train_features.f64").relative_to(ROOT)),
            "train_targets": str((out / "train_targets.f64").relative_to(ROOT)),
            **stats,
        }

    manifest = {
        "title": "Synthetic 100-column binary classification scaling set",
        "task": "classification",
        "features": FEATURES,
        "classes": CLASSES,
        "informative_features": INFORMATIVE,
        "rows": list(TRAIN_SIZES),
        "test_rows": TEST_ROWS,
        "test_features": str((test_dir / "features.f64").relative_to(ROOT)),
        "test_targets": str((test_dir / "targets.f64").relative_to(ROOT)),
        "params": SCALING_PARAMS,
        "generator": {
            "data_seed": DATA_SEED,
            "test_seed": TEST_SEED,
            "coefficient_seed": COEFFICIENT_SEED,
            "chunk_rows": CHUNK_ROWS,
            "features": "independent standard normal N(0,1), all 100 columns",
            "labels": "binary threshold of a nonlinear logit on the first 10 features plus Gaussian noise sigma 0.75",
        },
        "test_stats": test_stats,
        "datasets": datasets,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    result = prepare_scaling(force="--force" in __import__("sys").argv)
    for rows, info in result["datasets"].items():
        print(f"{info['name']}: {info['rows']} rows, {info['train_features_bytes'] / 2**20:.1f} MiB features")
    print(f"shared test: {result['test_rows']} rows")
