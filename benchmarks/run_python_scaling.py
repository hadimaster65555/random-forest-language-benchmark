"""Run scikit-learn on binary float64 scaling matrices.

Usage: python run_python_scaling.py train_x.f64 train_y.f64 test_x.f64 config.json output.json
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier


def read_matrix(path: str, rows: int, columns: int) -> np.ndarray:
    values = np.fromfile(path, dtype="<f8")
    expected = rows * columns
    if values.size != expected:
        raise ValueError(f"{path}: expected {expected} float64 values, got {values.size}")
    return values.reshape(rows, columns)


def read_targets(path: str, rows: int) -> np.ndarray:
    values = np.fromfile(path, dtype="<f8")
    if values.size != rows:
        raise ValueError(f"{path}: expected {rows} targets, got {values.size}")
    return values


def main() -> int:
    train_x_path, train_y_path, test_x_path, config_path, output_path = sys.argv[1:6]
    config = json.loads(Path(config_path).read_text())
    rows = int(config["train_rows"])
    columns = int(config["features"])
    test_rows = int(config["test_rows"])
    k = int(config["classes"])
    threads = int(config.get("threads", 1))

    x_train = read_matrix(train_x_path, rows, columns)
    y_raw = read_targets(train_y_path, rows)
    y_train = y_raw.astype(np.int64)
    if not np.all(y_train == y_raw):
        raise ValueError("classification targets must be integer-coded")
    x_test = read_matrix(test_x_path, test_rows, columns)

    model = RandomForestClassifier(
        n_estimators=int(config["trees"]),
        max_features=int(config["max_features"]),
        max_depth=None if int(config["max_depth"]) == 0 else int(config["max_depth"]),
        min_samples_leaf=int(config["min_samples_leaf"]),
        min_samples_split=int(config["min_samples_split"]),
        bootstrap=bool(config["bootstrap"]),
        max_samples=float(config["sample_fraction"]),
        random_state=int(config["seed"]),
        n_jobs=threads,
        oob_score=False,
    )

    started = time.perf_counter_ns()
    model.fit(x_train, y_train)
    train_ns = time.perf_counter_ns() - started

    started = time.perf_counter_ns()
    probabilities = model.predict_proba(x_test)
    predict_ns = time.perf_counter_ns() - started

    order = [int(c) for c in model.classes_]
    if order != list(range(k)):
        raise ValueError(f"unexpected class order: {order}")
    labels = probabilities.argmax(axis=1).astype(int)
    payload = {
        "engine": "scikit-learn",
        "version": sklearn.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "task": "classification",
        "model_config": {
            "n_estimators": int(config["trees"]),
            "max_features": int(config["max_features"]),
            "max_depth": None if int(config["max_depth"]) == 0 else int(config["max_depth"]),
            "min_samples_leaf": int(config["min_samples_leaf"]),
            "min_samples_split": int(config["min_samples_split"]),
            "bootstrap": bool(config["bootstrap"]),
            "max_samples": float(config["sample_fraction"]),
            "random_state": int(config["seed"]),
            "n_jobs": threads,
            "oob_score": False,
        },
        "train_ns": train_ns,
        "predict_ns": predict_ns,
        "train_rows": rows,
        "test_rows": test_rows,
        "features": columns,
        "probabilities": [float(v) for v in probabilities.reshape(-1)],
        "labels": [int(v) for v in labels],
    }
    Path(output_path).write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
