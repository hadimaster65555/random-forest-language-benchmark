"""Run one scikit-learn random forest fit and write predictions + timings as JSON.

Usage: python run_python.py TASK TRAIN_TSV TEST_TSV CONFIG_JSON OUTPUT_JSON
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def main() -> int:
    task, train_path, test_path, config_path, output_path = sys.argv[1:6]
    config = json.loads(Path(config_path).read_text())
    train = np.loadtxt(train_path, delimiter="\t", dtype=np.float64, ndmin=2)
    test = np.loadtxt(test_path, delimiter="\t", dtype=np.float64, ndmin=2)
    x_train, y_train = train[:, :-1], train[:, -1]
    x_test = test
    features = x_train.shape[1]
    threads = int(config.get("threads", 1))

    common = dict(
        n_estimators=int(config["trees"]),
        max_features=int(config["max_features_resolved"]),
        max_depth=None if int(config["max_depth"]) == 0 else int(config["max_depth"]),
        min_samples_leaf=int(config["min_samples_leaf"]),
        min_samples_split=int(config["min_samples_split"]),
        bootstrap=bool(config["bootstrap"]),
        random_state=int(config["seed"]),
        n_jobs=threads,
        oob_score=False,
    )
    if bool(config["bootstrap"]) and float(config["sample_fraction"]) != 1.0:
        common["max_samples"] = float(config["sample_fraction"])

    if task == "classification":
        labels_train = y_train.astype(np.int64)
        if not np.all(labels_train == y_train):
            raise ValueError("classification targets must be integer-coded")
        model = RandomForestClassifier(**common)
        started = time.perf_counter_ns()
        model.fit(x_train, labels_train)
        train_ns = time.perf_counter_ns() - started

        started = time.perf_counter_ns()
        probabilities = model.predict_proba(x_test)
        predict_ns = time.perf_counter_ns() - started
        # Classes are 0..K-1; keep the output explicitly ordered to match the other engines.
        order = [int(c) for c in model.classes_]
        if order != list(range(len(order))):
            raise ValueError(f"unexpected class order from scikit-learn: {order}")
        predicted_labels = probabilities.argmax(axis=1).astype(int)
        payload = {
            "task": task,
            "engine": "scikit-learn",
            "version": sklearn.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "model_config": {
                "n_estimators": common["n_estimators"],
                "max_features": common["max_features"],
                "max_depth": common["max_depth"],
                "min_samples_leaf": common["min_samples_leaf"],
                "min_samples_split": common["min_samples_split"],
                "bootstrap": common["bootstrap"],
                "max_samples": common.get("max_samples"),
                "random_state": common["random_state"],
                "n_jobs": threads,
                "oob_score": False,
            },
            "train_ns": train_ns,
            "predict_ns": predict_ns,
            "train_rows": int(x_train.shape[0]),
            "test_rows": int(x_test.shape[0]),
            "features": int(features),
            "probabilities": [float(v) for v in probabilities.reshape(-1)],
            "labels": [int(v) for v in predicted_labels],
        }
    elif task == "regression":
        model = RandomForestRegressor(**common)
        started = time.perf_counter_ns()
        model.fit(x_train, y_train)
        train_ns = time.perf_counter_ns() - started

        started = time.perf_counter_ns()
        predictions = model.predict(x_test)
        predict_ns = time.perf_counter_ns() - started
        payload = {
            "task": task,
            "engine": "scikit-learn",
            "version": sklearn.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "model_config": {
                "n_estimators": common["n_estimators"],
                "max_features": common["max_features"],
                "max_depth": common["max_depth"],
                "min_samples_leaf": common["min_samples_leaf"],
                "min_samples_split": common["min_samples_split"],
                "bootstrap": common["bootstrap"],
                "max_samples": common.get("max_samples"),
                "random_state": common["random_state"],
                "n_jobs": threads,
                "oob_score": False,
            },
            "train_ns": train_ns,
            "predict_ns": predict_ns,
            "train_rows": int(x_train.shape[0]),
            "test_rows": int(x_test.shape[0]),
            "features": int(features),
            "predictions": [float(v) for v in predictions],
        }
    else:
        raise ValueError(f"unknown task: {task}")

    Path(output_path).write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
