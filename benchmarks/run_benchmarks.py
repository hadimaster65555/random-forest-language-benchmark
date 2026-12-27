"""Run the shared experiment matrix across Blood, scikit-learn and ranger.

Outputs:
  results/latest/results.json   structured metrics, timings, agreements
  results/latest/summary.csv    one row per (experiment, engine)
  results/latest/report.md      human-readable report
  benchmarks/work/runs/...      raw engine outputs and prediction arrays
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, r2_score

from benchmarks.prepare_data import ROOT, WORK_DIR, prepare_all
from benchmarks.specs import (
    CORE_EXPERIMENTS,
    ENGINES as DEFAULT_ENGINES,
    Experiment,
    ranger_min_node_size,
    resolve_max_features,
)
from benchmarks.native_runners import (
    ALL_ENGINES,
    NATIVE_ENGINES,
    build_native,
    native_version,
    parse_engines,
    report_variant,
    runner_path,
)

ENGINES = DEFAULT_ENGINES
RUNS_DIR = ROOT / "benchmarks" / "work" / "runs"
RESULTS_DIR = ROOT / "results" / "latest"
BLOOD_RUNNER = ROOT / "bin" / "blood_forest_runner"

CSV_COLUMNS = [
    "experiment", "suite", "dataset", "task", "engine", "version", "trees",
    "features", "max_features", "max_depth", "min_samples_leaf",
    "min_samples_split", "bootstrap", "seed", "threads", "trials",
    "train_rows", "test_rows", "train_ms", "train_ms_min", "train_ms_max",
    "predict_ms", "predict_ms_min", "predict_ms_max", "peak_rss_mib",
    "peak_rss_mib_min", "peak_rss_mib_max", "accuracy", "macro_f1",
    "log_loss", "rmse", "mae", "r2", "oob_coverage", "oob_mean_count",
    "oob_accuracy", "oob_log_loss", "oob_rmse",
]


def command_output(cmd: list[str]) -> str | None:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def find_blood_compiler() -> str:
    candidate = os.environ.get("BLOOD_BIN") or shutil.which("blood")
    if candidate:
        return candidate
    fallback = Path.home() / ".blood" / "bin" / "blood"
    if fallback.exists():
        return str(fallback)
    raise RuntimeError("Blood compiler not found; install it or set BLOOD_BIN")


def build_blood() -> str:
    compiler = find_blood_compiler()
    BLOOD_RUNNER.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [compiler, "build", "--release", "-o", str(BLOOD_RUNNER)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Blood release build failed:\n" + proc.stdout + proc.stderr
        )
    version = command_output([compiler, "--version"]) or "unknown"
    print(f"Built {BLOOD_RUNNER.relative_to(ROOT)} with {version}")
    return version


def parse_peak_rss(stderr: str, system: str = platform.system()) -> int | None:
    if system == "Darwin":
        matches = re.findall(r"(\d+)\s+maximum resident set size", stderr)
        return int(matches[-1]) if matches else None
    matches = re.findall(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    return int(matches[-1]) * 1024 if matches else None


def run_measured(
    cmd: list[str], log_path: Path, threads: int = 1,
) -> tuple[int | None, float]:
    """Run cmd, returning peak RSS (bytes) and elapsed wall seconds."""
    system = platform.system()
    time_bin = "/usr/bin/time" if Path("/usr/bin/time").exists() else None
    if time_bin and system == "Darwin":
        wrapped = [time_bin, "-l", *cmd]
    elif time_bin and system == "Linux":
        wrapped = [time_bin, "-v", *cmd]
    else:
        wrapped = cmd
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = str(threads)
    env["BLOOD_THREADS"] = str(threads)
    started = datetime.now(timezone.utc)
    proc = subprocess.run(wrapped, cwd=ROOT, env=env, capture_output=True, text=True)
    wall = (datetime.now(timezone.utc) - started).total_seconds()
    log_path.write_text(
        "$ " + " ".join(wrapped) + "\n\n[stdout]\n" + proc.stdout
        + "\n[stderr]\n" + proc.stderr
    )
    if proc.returncode != 0:
        detail = (proc.stdout + "\n" + proc.stderr)[-4000:]
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{detail}")
    return parse_peak_rss(proc.stderr), wall


def classification_metrics(
    labels: list[int] | np.ndarray, probabilities: list[float] | np.ndarray,
    truth: np.ndarray, k: int,
) -> dict[str, float]:
    pred = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1, k)
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", labels=list(range(k)))),
        "log_loss": float(log_loss(truth, probs, labels=list(range(k)))),
        "rmse": None, "mae": None, "r2": None,
    }


def regression_metrics(
    predictions: list[float] | np.ndarray, truth: np.ndarray,
) -> dict[str, float | None]:
    pred = np.asarray(predictions, dtype=np.float64)
    return {
        "accuracy": None, "macro_f1": None, "log_loss": None,
        "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "mae": float(mean_absolute_error(truth, pred)),
        "r2": float(r2_score(truth, pred)),
    }


def oob_metrics_blood(
    engine_dir: Path, task: str, train_truth: np.ndarray, k: int | None,
    train_ns: int, predict_ns: int, oob_ns: int | None,
) -> dict[str, Any]:
    values = np.asarray(json.loads((engine_dir / "result.oob_values.json").read_text()), dtype=np.float64)
    counts = np.asarray(json.loads((engine_dir / "result.oob_counts.json").read_text()), dtype=np.int64)
    rows = len(counts)
    covered = counts > 0
    result: dict[str, Any] = {
        "coverage": float(covered.mean()) if rows else 0.0,
        "mean_count": float(counts.mean()) if rows else 0.0,
        "covered_rows": int(covered.sum()),
        "total_rows": int(rows),
        "accuracy": None, "log_loss": None, "rmse": None,
    }
    if not covered.any():
        return result
    if task == "classification":
        assert k is not None
        probs = values.reshape(rows, k)[covered]
        truth = train_truth[covered]
        result["accuracy"] = float(accuracy_score(truth, probs.argmax(axis=1)))
        result["log_loss"] = float(log_loss(truth, probs, labels=list(range(k))))
    else:
        pred = values[covered]
        truth = train_truth[covered]
        result["rmse"] = float(np.sqrt(np.mean((pred - truth) ** 2)))
    return result


def load_blood_result(
    engine_dir: Path, spec: Experiment, task: str, k: int | None,
    train_truth: np.ndarray, version: str, threads: int = 1,
) -> dict[str, Any]:
    timing = json.loads((engine_dir / "result.timing.json").read_text())
    result: dict[str, Any] = {
        "engine": "blood",
        "version": version,
        "task": task,
        "train_ns": int(timing["train_ns"]),
        "predict_ns": int(timing["predict_ns"]),
        "oob_ns": int(timing.get("oob_ns", 0)),
        "train_rows": int(timing["train_rows"]),
        "test_rows": int(timing["test_rows"]),
        "features": int(timing["features"]),
        "model_config": {
            "n_estimators": spec.trees,
            "max_features": spec.max_features,
            "max_features_resolved": resolve_max_features(spec, int(timing["features"])),
            "max_depth": None if spec.max_depth == 0 else spec.max_depth,
            "min_samples_leaf": spec.min_samples_leaf,
            "min_samples_split": spec.min_samples_split,
            "bootstrap": spec.bootstrap,
            "sample_fraction": spec.sample_fraction,
            "seed": spec.seed,
            "threads": threads,
        },
        "oob": oob_metrics_blood(
            engine_dir, task, train_truth, k,
            int(timing["train_ns"]), int(timing["predict_ns"]),
            int(timing.get("oob_ns", 0)),
        ),
    }
    if task == "classification":
        result["probabilities"] = json.loads((engine_dir / "result.probabilities.json").read_text())
        result["labels"] = json.loads((engine_dir / "result.labels.json").read_text())
    else:
        result["predictions"] = json.loads((engine_dir / "result.predictions.json").read_text())
    return result


def load_native_result(
    engine: str,
    engine_dir: Path,
    spec: Experiment,
    task: str,
    k: int | None,
    version: str,
    threads: int = 1,
    train_truth: np.ndarray | None = None,
) -> dict[str, Any]:
    timing = json.loads((engine_dir / "result.timing.json").read_text())
    result: dict[str, Any] = {
        "engine": engine,
        "version": version,
        "task": task,
        "train_ns": int(timing["train_ns"]),
        "predict_ns": int(timing["predict_ns"]),
        "oob_ns": int(timing.get("oob_ns", 0)),
        "train_rows": int(timing["train_rows"]),
        "test_rows": int(timing["test_rows"]),
        "features": int(timing["features"]),
        "model_config": {
            "n_estimators": spec.trees,
            "max_features": spec.max_features,
            "max_features_resolved": resolve_max_features(spec, int(timing["features"])),
            "max_depth": None if spec.max_depth == 0 else spec.max_depth,
            "min_samples_leaf": spec.min_samples_leaf,
            "min_samples_split": spec.min_samples_split,
            "bootstrap": spec.bootstrap,
            "sample_fraction": spec.sample_fraction,
            "seed": spec.seed,
            "threads": threads,
        },
        "oob": None,
    }
    if task == "classification":
        result["probabilities"] = json.loads(
            (engine_dir / "result.probabilities.json").read_text()
        )
        result["labels"] = json.loads((engine_dir / "result.labels.json").read_text())
    else:
        result["predictions"] = json.loads(
            (engine_dir / "result.predictions.json").read_text()
        )
    if (
        train_truth is not None
        and (engine_dir / "result.oob_values.json").exists()
        and (engine_dir / "result.oob_counts.json").exists()
    ):
        result["oob"] = oob_metrics_blood(
            engine_dir,
            task,
            train_truth,
            k,
            int(result["train_ns"]),
            int(result["predict_ns"]),
            int(result["oob_ns"]),
        )
    return result


def native_command(
    engine: str,
    spec: Experiment,
    columns: int,
    train: Path,
    test: Path,
    engine_dir: Path,
    k: int | None,
    threads: int = 1,
) -> tuple[list[str], Path]:
    runner = runner_path(engine)
    if not runner.exists():
        raise RuntimeError(f"missing native runner {runner}")
    prefix = engine_dir / "result"
    command = [
        str(runner), spec.task, str(train), str(test), str(prefix),
        str(spec.trees), str(resolve_max_features(spec, columns)), str(spec.max_depth),
        str(spec.min_samples_leaf), str(spec.min_samples_split),
        "1" if spec.bootstrap else "0", format(spec.sample_fraction, ".17g"),
        str(spec.seed), str(k or 0), str(threads),
    ]
    return command, prefix


def blood_command(
    spec: Experiment, columns: int, train: Path, test: Path, engine_dir: Path,
    k: int | None, threads: int = 1,
) -> tuple[list[str], Path]:
    prefix = engine_dir / "result"
    command = [
        str(BLOOD_RUNNER), spec.task, str(train), str(test), str(prefix),
        str(spec.trees), str(resolve_max_features(spec, columns)), str(spec.max_depth),
        str(spec.min_samples_leaf), str(spec.min_samples_split),
        "1" if spec.bootstrap else "0", format(spec.sample_fraction, ".17g"),
        str(spec.seed), str(k or 0), str(threads),
    ]
    return command, prefix


def run_experiment(
    spec: Experiment,
    manifest: dict[str, Any],
    blood_version: str,
    threads: int = 1,
    engine_versions: dict[str, str] | None = None,
    trials: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    dataset_dir = WORK_DIR / spec.dataset
    train = dataset_dir / "train.tsv"
    test = dataset_dir / "test.tsv"
    columns = int(manifest["features"])
    k = int(manifest["classes"]) if spec.task == "classification" else None
    test_truth = np.asarray(json.loads((dataset_dir / "test_targets.json").read_text()))
    if spec.task == "classification":
        test_truth = test_truth.astype(np.int64)
    train_matrix = np.loadtxt(train, delimiter="\t", dtype=np.float64, ndmin=2)
    train_truth = train_matrix[:, -1]
    if spec.task == "classification":
        train_truth = train_truth.astype(np.int64)

    experiment_dir = RUNS_DIR / spec.name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    config = spec.as_dict(columns)
    config["ranger_min_node_size"] = ranger_min_node_size(spec)
    config["classes"] = k
    config["threads"] = threads
    config_path = experiment_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    all_rows: dict[str, list[dict[str, Any]]] = {engine: [] for engine in ENGINES}
    raw_runs: dict[str, list[dict[str, Any]]] = {engine: [] for engine in ENGINES}
    versions = engine_versions or {}

    for trial in range(trials):
        order = list(ENGINES)
        shift = trial % len(order)
        order = order[shift:] + order[:shift]
        for engine in order:
            engine_dir = experiment_dir / f"trial_{trial}" / engine
            engine_dir.mkdir(parents=True, exist_ok=True)
            if engine == "blood":
                command, _ = blood_command(spec, columns, train, test, engine_dir, k, threads)
                output_path = engine_dir / "result.timing.json"
            elif engine == "scikit-learn":
                output_path = engine_dir / "result.json"
                command = [
                    sys.executable, str(ROOT / "benchmarks" / "run_python.py"),
                    spec.task, str(train), str(test), str(config_path), str(output_path),
                ]
            elif engine == "ranger":
                output_path = engine_dir / "result.json"
                command = [
                    "Rscript", str(ROOT / "benchmarks" / "run_ranger.R"),
                    spec.task, str(train), str(test), str(config_path), str(output_path),
                ]
            elif engine in NATIVE_ENGINES:
                command, _ = native_command(engine, spec, columns, train, test, engine_dir, k, threads)
                output_path = engine_dir / "result.timing.json"
            else:
                raise AssertionError(engine)

            print(
                f"  [{spec.name}] trial {trial + 1}/{trials} {engine} ...",
                flush=True,
            )
            peak_rss, wall_s = run_measured(command, engine_dir / "process.log", threads)
            if not output_path.exists():
                raise RuntimeError(f"{engine} did not write {output_path}")

            if engine == "blood":
                result = load_blood_result(
                    engine_dir, spec, spec.task, k, train_truth, blood_version, threads
                )
            elif engine in NATIVE_ENGINES:
                result = load_native_result(
                    engine,
                    engine_dir,
                    spec,
                    spec.task,
                    k,
                    versions.get(engine, "unknown"),
                    threads,
                    train_truth,
                )
            else:
                result = json.loads(output_path.read_text())
                result["oob"] = None
                result["oob_ns"] = None
            raw_runs[engine].append(result)
            if spec.task == "classification":
                metrics = classification_metrics(
                    result["labels"], result["probabilities"], test_truth, k or 0
                )
            else:
                metrics = regression_metrics(result["predictions"], test_truth)

            oob = result.get("oob")
            row = {
                "experiment": spec.name,
                "suite": spec.suite,
                "dataset": spec.dataset,
                "task": spec.task,
                "engine": engine,
                "version": result.get("version", "unknown"),
                "trees": spec.trees,
                "features": columns,
                "max_features": resolve_max_features(spec, columns),
                "max_depth": spec.max_depth,
                "min_samples_leaf": spec.min_samples_leaf,
                "min_samples_split": spec.min_samples_split,
                "bootstrap": spec.bootstrap,
                "seed": spec.seed,
                "threads": threads,
                "train_rows": result["train_rows"],
                "test_rows": result["test_rows"],
                "train_ns": int(result["train_ns"]),
                "predict_ns": int(result["predict_ns"]),
                "train_ms": int(result["train_ns"]) / 1e6,
                "predict_ms": int(result["predict_ns"]) / 1e6,
                "peak_rss_bytes": peak_rss,
                "peak_rss_mib": None if peak_rss is None else peak_rss / (1024 * 1024),
                "wall_s": wall_s,
                **metrics,
                "oob_coverage": None if not oob else oob["coverage"],
                "oob_mean_count": None if not oob else oob["mean_count"],
                "oob_accuracy": None if not oob else oob["accuracy"],
                "oob_log_loss": None if not oob else oob["log_loss"],
                "oob_rmse": None if not oob else oob["rmse"],
                "oob_covered_rows": None if not oob else oob["covered_rows"],
                "oob_total_rows": None if not oob else oob["total_rows"],
                "oob_ns": result.get("oob_ns"),
            }
            all_rows[engine].append(row)

    records: list[dict[str, Any]] = []
    raw: dict[str, dict[str, Any]] = {}
    for engine in ENGINES:
        runs = all_rows[engine]
        train_values = [r["train_ns"] for r in runs]
        predict_values = [r["predict_ns"] for r in runs]
        train_ns = int(round(statistics.median(train_values)))
        predict_ns = int(round(statistics.median(predict_values)))
        rss_values = [r["peak_rss_bytes"] for r in runs if r["peak_rss_bytes"] is not None]
        peak_rss = int(round(statistics.median(rss_values))) if rss_values else None
        wall_s = statistics.median([r["wall_s"] for r in runs])
        chosen_index = min(
            range(len(runs)),
            key=lambda index: abs(runs[index]["train_ns"] - train_ns),
        )
        chosen = runs[chosen_index]
        raw[engine] = raw_runs[engine][chosen_index]
        oob_ns_values = [r["oob_ns"] for r in runs if r.get("oob_ns") is not None]
        oob_ns = int(round(statistics.median(oob_ns_values))) if oob_ns_values else None
        records.append({
            **chosen,
            "trials": trials,
            "train_ns": train_ns,
            "predict_ns": predict_ns,
            "train_ms": train_ns / 1e6,
            "train_ms_min": min(train_values) / 1e6,
            "train_ms_max": max(train_values) / 1e6,
            "predict_ms": predict_ns / 1e6,
            "predict_ms_min": min(predict_values) / 1e6,
            "predict_ms_max": max(predict_values) / 1e6,
            "peak_rss_bytes": peak_rss,
            "peak_rss_mib": None if peak_rss is None else peak_rss / (1024 * 1024),
            "peak_rss_mib_min": None if not rss_values else min(rss_values) / (1024 * 1024),
            "peak_rss_mib_max": None if not rss_values else max(rss_values) / (1024 * 1024),
            "wall_s": wall_s,
            "oob_ns": oob_ns,
            "trial_records": [dict(run) for run in runs],
        })

    comparisons: dict[str, dict[str, Any]] = {}
    for i, first in enumerate(ENGINES):
        for second in ENGINES[i + 1:]:
            a, b = raw[first], raw[second]
            if spec.task == "classification":
                pa = np.asarray(a["probabilities"], dtype=np.float64).reshape(-1, k or 0)
                pb = np.asarray(b["probabilities"], dtype=np.float64).reshape(-1, k or 0)
                la = np.asarray(a["labels"], dtype=np.int64)
                lb = np.asarray(b["labels"], dtype=np.int64)
                comparisons[f"{first} vs {second}"] = {
                    "label_agreement": float(np.mean(la == lb)),
                    "differing_rows": int(np.sum(la != lb)),
                    "max_probability_difference": float(np.max(np.abs(pa - pb))),
                    "probability_rmse": float(np.sqrt(np.mean((pa - pb) ** 2))),
                }
            else:
                pa = np.asarray(a["predictions"], dtype=np.float64)
                pb = np.asarray(b["predictions"], dtype=np.float64)
                comparisons[f"{first} vs {second}"] = {
                    "prediction_rmse_between": float(np.sqrt(np.mean((pa - pb) ** 2))),
                    "max_prediction_difference": float(np.max(np.abs(pa - pb))),
                }
    if spec.suite == "fixture":
        for pair, values in comparisons.items():
            if spec.task == "classification":
                if (values["label_agreement"] != 1.0
                        or values["max_probability_difference"] > 1e-10):
                    raise AssertionError(
                        f"tie-free fixture {spec.name} disagrees for {pair}: {values}"
                    )
            elif values["max_prediction_difference"] > 1e-9:
                raise AssertionError(
                    f"tie-free fixture {spec.name} disagrees for {pair}: {values}"
                )
    return records, comparisons


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def fmt_spread(
    value: float | None,
    low: float | None,
    high: float | None,
    digits: int,
    trials: int,
) -> str:
    text = fmt(value, digits)
    if trials > 1:
        text += f" [{fmt(low, digits)}–{fmt(high, digits)}]"
    return text


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def table_for_experiment(
    records: list[dict[str, Any]], spec: Experiment, trials: int = 1,
) -> str:
    rows = []
    for rec in sorted(
        [r for r in records if r["experiment"] == spec.name],
        key=lambda r: ENGINES.index(r["engine"]),
    ):
        if spec.task == "classification":
            rows.append([
                rec["engine"], rec["version"], fmt(rec["accuracy"], 4),
                fmt(rec["macro_f1"], 4), fmt(rec["log_loss"], 4),
                fmt_spread(rec["train_ms"], rec.get("train_ms_min"), rec.get("train_ms_max"), 2, trials),
                fmt_spread(rec["predict_ms"], rec.get("predict_ms_min"), rec.get("predict_ms_max"), 2, trials),
                fmt_spread(rec["peak_rss_mib"], rec.get("peak_rss_mib_min"), rec.get("peak_rss_mib_max"), 1, trials),
            ])
        else:
            rows.append([
                rec["engine"], rec["version"], fmt(rec["rmse"], 3),
                fmt(rec["mae"], 3), fmt(rec["r2"], 4),
                fmt_spread(rec["train_ms"], rec.get("train_ms_min"), rec.get("train_ms_max"), 2, trials),
                fmt_spread(rec["predict_ms"], rec.get("predict_ms_min"), rec.get("predict_ms_max"), 2, trials),
                fmt_spread(rec["peak_rss_mib"], rec.get("peak_rss_mib_min"), rec.get("peak_rss_mib_max"), 1, trials),
            ])
    headers = (
        ["Engine", "Version", "Accuracy", "Macro-F1", "Log loss", "Fit (ms)", "Predict (ms)", "Peak RSS (MiB)"]
        if spec.task == "classification" else
        ["Engine", "Version", "RMSE", "MAE", "R²", "Fit (ms)", "Predict (ms)", "Peak RSS (MiB)"]
    )
    return markdown_table(headers, rows)


def build_report(
    records: list[dict[str, Any]], comparisons: dict[str, dict[str, Any]],
    manifests: dict[str, dict[str, Any]], environment: dict[str, Any],
    generated_at: str,
) -> str:
    by_name = {spec.name: spec for spec in CORE_EXPERIMENTS}
    lines: list[str] = []
    add = lines.append

    add("# Random forests in Blood: multi-language comparison")
    add("")
    add(f"Generated {generated_at} on {environment['platform']}.")
    add("")
    add("## What was compared")
    add("")
    threads = int(environment.get("threads", 1))
    trials = int(environment.get("trials", 1))
    thread_phrase = "one worker thread" if threads == 1 else f"{threads} worker threads"
    trial_phrase = "one run" if trials == 1 else f"the median of {trials} runs"
    add(
        "The same headerless numeric splits were fitted by the selected engines: Blood, "
        "scikit-learn's `RandomForestClassifier` / `RandomForestRegressor`, R's `ranger`, "
        "and native Rust, V, Odin, and Kova runners when selected. The native runners "
        "port the same exact forest algorithm as Blood and include the same feature "
        "validation in their timed fit and prediction calls. All forests were built with "
        f"{thread_phrase}; each cell uses {trial_phrase} with rotated engine order. Fit and "
        "predict times measure only the library call inside each engine process; process "
        "start-up, file reading and parsing are excluded. Peak RSS is the whole engine "
        "process's maximum resident set, so it includes the runtime and input data and "
        "is not model-only memory."
    )
    add("")
    add("## Environment and versions")
    add("")
    add("| Component | Value |")
    add("|---|---|")
    env_keys = ["platform", "cpu", "memory", "threads", "blood", "python", "scikit_learn", "numpy", "r", "ranger"]
    env_keys.extend(engine for engine in NATIVE_ENGINES if engine in environment)
    for key in env_keys:
        add(f"| {key} | {environment.get(key, 'unknown')} |")
    add("")
    add(
        "Native build flags: Rust `cargo build --release`; V `-prod -cflags "
        "'-ffp-contract=off'`; Odin `-o:speed`; Kova `kova build --release` with "
        "runtime checks enabled."
    )
    add("")
    add("## Datasets and splits")
    add("")
    dataset_rows = []
    for name, manifest in manifests.items():
        source = manifest.get("title", name)
        if "url" in manifest:
            source = f"[{source}]({manifest['url']})"
        dataset_rows.append([
            name, str(manifest["task"]), str(manifest["rows_total"]),
            str(manifest["features"]), f"{manifest['train_rows']}/{manifest['test_rows']}",
            source, manifest.get("split", "seeded generator"),
        ])
    add(markdown_table(
        ["Dataset", "Task", "Rows", "Features", "Train/Test", "Source", "Split"],
        dataset_rows,
    ))
    add("")
    add(
        "UCI Wine and Concrete come from the UC Irvine Machine Learning Repository "
        "(CC BY 4.0); see `data/README.md` for provenance. Synthetic datasets use "
        "`sklearn.datasets.make_classification` and `make_regression` with fixed seeds. "
        "Every engine receives identical files under `benchmarks/work/data/`."
    )
    add("")
    add("## Configuration and parameter mapping")
    add("")
    param_rows = []
    for spec in CORE_EXPERIMENTS:
        param_rows.append([
            spec.name, spec.dataset, spec.suite, str(spec.trees), str(spec.max_features),
            "unlimited" if spec.max_depth == 0 else str(spec.max_depth),
            str(spec.min_samples_leaf), str(spec.min_samples_split),
            "yes" if spec.bootstrap else "no", str(spec.seed),
        ])
    add(markdown_table(
        ["Experiment", "Dataset", "Suite", "Trees", "Features/split", "Max depth",
         "Min leaf", "Min split", "Bootstrap", "Seed"],
        param_rows,
    ))
    add("")
    add(
        "- **Feature sampling:** the resolved integer is passed as Blood `max_features`, "
        "scikit-learn `max_features`, and ranger `mtry`.\n"
        "- **Leaf controls:** Blood and scikit-learn use `min_samples_leaf` and "
        "`min_samples_split`; ranger uses `min.bucket = min_samples_leaf` and "
        "`min.node.size = max(min_samples_split - 1, 2 * min_samples_leaf - 1)`.\n"
        "- **Task settings:** classification uses Gini impurity, probability averaging "
        "(ranger `probability = TRUE`), and averaged leaf probabilities in all engines. "
        "Regression uses squared-error / variance splits and leaf-mean averaging.\n"
        "- **Randomness:** the same seed is supplied to each engine, but library engines "
        "have their own pseudo-random streams, so bootstrap samples and feature subsets "
        "are not the same draws. Blood, Rust, V, Odin, and Kova use the same SplitMix64 "
        "algorithm and therefore produce identical predictions.\n"
        "- **Out-of-bag:** ranger uses `oob.error = FALSE` while fitting so timing excludes "
        "OOB work; Blood and Kova compute OOB estimates after their timed fit and "
        "prediction calls."
    )
    add("")
    add("## Classification results")
    add("")
    forest_class = [s for s in CORE_EXPERIMENTS if s.suite == "core" and s.task == "classification"]
    for spec in forest_class:
        add(f"### {spec.name}")
        add("")
        add(f"{spec.purpose} Test rows: {manifests[spec.dataset]['test_rows']}.")
        add("")
        add(table_for_experiment(records, spec, trials))
        add("")
    add("## Tree-count scaling on synthetic classification")
    add("")
    add(
        "These runs all use the synthetic classification split with three features tried "
        "per split. Only the number of trees changes, so each column can be read down to "
        "see how fit time, prediction time and accuracy move with forest size."
    )
    add("")
    scaling_specs = [s for s in CORE_EXPERIMENTS if s.suite == "scaling"]
    scaling_rows = []
    for spec in scaling_specs:
        for rec in sorted(
            [r for r in records if r["experiment"] == spec.name],
            key=lambda r: ENGINES.index(r["engine"]),
        ):
            scaling_rows.append([
                str(spec.trees), rec["engine"], fmt(rec["accuracy"], 4),
                fmt(rec["macro_f1"], 4),
                fmt_spread(rec["train_ms"], rec.get("train_ms_min"), rec.get("train_ms_max"), 2, trials),
                fmt_spread(rec["predict_ms"], rec.get("predict_ms_min"), rec.get("predict_ms_max"), 2, trials),
                fmt_spread(rec["peak_rss_mib"], rec.get("peak_rss_mib_min"), rec.get("peak_rss_mib_max"), 1, trials),
            ])
    add(markdown_table(
        ["Trees", "Engine", "Accuracy", "Macro-F1", "Fit (ms)", "Predict (ms)",
         "Peak RSS (MiB)"],
        scaling_rows,
    ))
    add("")
    add("## Regression results")
    add("")
    for spec in [s for s in CORE_EXPERIMENTS if s.suite == "core" and s.task == "regression"]:
        add(f"### {spec.name}")
        add("")
        add(f"{spec.purpose} Test rows: {manifests[spec.dataset]['test_rows']}.")
        add("")
        add(table_for_experiment(records, spec, trials))
        add("")
    add("Metrics on the held-out split: higher accuracy, macro-F1 and R² are better; lower log loss, RMSE and MAE are better.")
    add("")
    add("## Single-tree comparison")
    add("")
    add(
        "The tie-free fixtures (`parity_class`, `parity_reg`) have one informative feature "
        "with an unambiguous best split at every node and one noise feature. All three "
        "selected engines fit one unpruned tree without bootstrap or feature subsampling; "
        "the harness refuses to finish if their predictions differ beyond a tiny tolerance. "
        "The two real-dataset single-tree runs use the same rule but can disagree when "
        "equally good splits exist, because each implementation scans features in a "
        "different order. This is why full single-tree predictions on Wine and Concrete "
        "are reported as agreement rather than required to match bit for bit."
    )
    add("")

    def add_single_tree(spec: Experiment) -> None:
        add(f"#### {spec.name}")
        add("")
        add(table_for_experiment(records, spec, trials))
        add("")
        pair_rows = []
        for pair, values in comparisons[spec.name].items():
            if spec.task == "classification":
                pair_rows.append([
                    pair, fmt(values["label_agreement"], 4),
                    str(values["differing_rows"]),
                    fmt(values["max_probability_difference"], 6),
                    fmt(values["probability_rmse"], 6),
                ])
            else:
                pair_rows.append([
                    pair, "", "", fmt(values["max_prediction_difference"], 6),
                    fmt(values["prediction_rmse_between"], 6),
                ])
        headers = (
            ["Engine pair", "Label agreement", "Differing rows",
             "Max probability gap", "Probability RMSE"]
            if spec.task == "classification" else
            ["Engine pair", "", "", "Max prediction gap", "Prediction RMSE"]
        )
        add(markdown_table(headers, pair_rows))
        add("")

    add("### Tie-free exact checks")
    add("")
    for spec in [s for s in CORE_EXPERIMENTS if s.suite == "fixture"]:
        add_single_tree(spec)
    add("### Real-data single trees")
    add("")
    for spec in [s for s in CORE_EXPERIMENTS if s.suite == "parity"]:
        add_single_tree(spec)
    add("## Out-of-bag diagnostics")
    add("")
    add(
        "Blood and Kova compute OOB predictions only from trees that did not include a "
        "training row in their bootstrap sample. `coverage` is the share of training rows "
        "with at least one such tree; `mean count` is the average number of OOB trees per "
        "row. These figures are diagnostics and are not measured forest timings."
    )
    add("")
    oob_rows = []
    for rec in records:
        if rec["oob_coverage"] is None:
            continue
        oob_rows.append([
            rec["experiment"], rec["engine"], fmt(rec["oob_coverage"], 3),
            fmt(rec["oob_mean_count"], 1),
            fmt(rec["oob_accuracy"], 4),
            fmt(rec["oob_log_loss"], 4),
            fmt(rec["oob_rmse"], 3),
            fmt((rec["oob_ns"] or 0) / 1e6, 2),
        ])
    add(markdown_table(
        ["Experiment", "Engine", "Coverage", "Mean count", "OOB accuracy",
         "OOB log loss", "OOB RMSE", "OOB time (ms)"],
        oob_rows,
    ))
    add("")
    add("## How to read these timings")
    add("")
    timing_runs = (
        "Each configuration is a single run. Timings can move with CPU frequency, "
        "cache state and scheduling noise; no confidence intervals are reported.\n"
        if trials == 1 else
        f"Fit, prediction, and peak RSS are medians of {trials} trials with rotated engine "
        "order; brackets show the minimum and maximum observed values. Accuracy, F1, log "
        "loss, RMSE, MAE, and R² are computed from the trial closest to the median fit "
        "time; deterministic engines produce the same predictions in every trial. All "
        "per-trial scalar records are kept in `results.json`.\n"
    )
    add(
        "- " + timing_runs +
        "- R's elapsed timer has millisecond resolution, so very short ranger "
        "prediction times are quantized.\n"
        "- Peak RSS is a whole-process measure. Comparing runners with different "
        "runtimes and input loaders is not the same as comparing model memory alone.\n"
        "- A faster fit or a higher score on one small split is not a general ranking. "
        "Use the shared harness to rerun with more seeds, tree counts or datasets."
    )
    add("")
    add("## Reproduce")
    add("")
    add("```sh")
    add("uv sync --python 3.12")
    engine_arg = ""
    if tuple(ENGINES) != DEFAULT_ENGINES:
        engine_arg = f" --engines {','.join(ENGINES)}"
    add(
        f"uv run python -m benchmarks.run_benchmarks --threads {threads} "
        f"--trials {trials}{engine_arg}"
    )
    add("```")
    add("")
    add(
        f"Raw per-engine outputs and prediction arrays are under `{RUNS_DIR.relative_to(ROOT)}/`; "
        f"the summary table is `{RESULTS_DIR.relative_to(ROOT)}/summary.csv` and structured "
        f"results are `{RESULTS_DIR.relative_to(ROOT)}/results.json`."
    )
    add("")
    return "\n".join(lines)


def save_outputs(
    records: list[dict[str, Any]], comparisons: dict[str, dict[str, Any]],
    manifests: dict[str, dict[str, Any]], environment: dict[str, Any],
    generated_at: str,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    serializable_records = [
        {key: value for key, value in rec.items()
         if key not in ("probabilities", "predictions", "labels")}
        for rec in records
    ]

    payload = {
        "generated_at": generated_at,
        "environment": environment,
        "manifests": manifests,
        "experiments": [s.__dict__ for s in CORE_EXPERIMENTS],
        "records": serializable_records,
        "comparisons": comparisons,
    }
    (RESULTS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")

    with (RESULTS_DIR / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for rec in serializable_records:
            writer.writerow({key: ("" if rec.get(key) is None else rec.get(key)) for key in CSV_COLUMNS})
    (RESULTS_DIR / "report.md").write_text(
        build_report(records, comparisons, manifests, environment, generated_at)
    )


def main() -> int:
    global ENGINES, RUNS_DIR, RESULTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build", action="store_true", help="use existing runners")
    parser.add_argument("--threads", type=int, default=1, help="worker threads per engine (default 1)")
    parser.add_argument("--trials", type=int, default=1, help="repeated runs per cell (default 1)")
    parser.add_argument(
        "--engines",
        default="blood,scikit-learn,ranger",
        help="comma-separated engines (blood,scikit-learn,ranger,rust,v,odin,kova)",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    try:
        ENGINES = parse_engines(args.engines)
    except ValueError as error:
        parser.error(str(error))
    suffix = report_variant(ENGINES, args.threads, DEFAULT_ENGINES)
    if suffix:
        RUNS_DIR = ROOT / "benchmarks" / "work" / f"runs{suffix}"
        RESULTS_DIR = ROOT / "results" / f"latest{suffix}"

    if "blood" in ENGINES:
        if args.skip_build and BLOOD_RUNNER.exists():
            compiler = find_blood_compiler()
            blood_version = command_output([compiler, "--version"]) or "unknown"
            print(f"Using existing {BLOOD_RUNNER.relative_to(ROOT)} ({blood_version})")
        else:
            blood_version = build_blood()
    else:
        compiler = find_blood_compiler()
        blood_version = command_output([compiler, "--version"]) or "unknown"

    native_versions: dict[str, str] = {}
    for engine in ENGINES:
        if engine not in NATIVE_ENGINES:
            continue
        if args.skip_build:
            if not runner_path(engine).exists():
                raise RuntimeError(
                    f"missing native runner {runner_path(engine)}; build it or omit --skip-build"
                )
        else:
            build_native(engine)
        native_versions[engine] = native_version(engine)

    ranger_check = "not used"
    if "ranger" in ENGINES:
        if shutil.which("Rscript") is None:
            raise RuntimeError("Rscript is required for the ranger comparison")
        ranger_check = command_output([
            "Rscript", "-e", 'cat(as.character(packageVersion("ranger")))',
        ])
        if not ranger_check:
            raise RuntimeError("R package ranger is required for the ranger comparison")

    if RUNS_DIR.exists():
        shutil.rmtree(RUNS_DIR)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    manifests = prepare_all()

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cpu = command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
    memory_bytes = command_output(["sysctl", "-n", "hw.memsize"])
    environment = {
        "platform": platform.platform(),
        "cpu": cpu or platform.processor() or platform.machine(),
        "memory": (
            f"{int(memory_bytes) / (1024 ** 3):.1f} GiB"
            if memory_bytes and memory_bytes.isdigit() else "unknown"
        ),
        "threads": args.threads,
        "trials": args.trials,
        "blood": blood_version,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "r": command_output(["Rscript", "-e", "cat(R.version.string)"]) or "unknown",
        "ranger": ranger_check,
    }
    environment.update(native_versions)
    engine_versions = {
        "blood": blood_version,
        "scikit-learn": str(sklearn.__version__),
        "ranger": str(ranger_check),
        **native_versions,
    }

    all_records: list[dict[str, Any]] = []
    all_comparisons: dict[str, dict[str, Any]] = {}
    for spec in CORE_EXPERIMENTS:
        manifest = manifests[spec.dataset]
        print(f"Running {spec.name} ({spec.task}, {spec.trees} trees)...", flush=True)
        records, comparisons = run_experiment(
            spec, manifest, blood_version, args.threads, engine_versions, args.trials
        )
        all_records.extend(records)
        all_comparisons[spec.name] = comparisons

    save_outputs(all_records, all_comparisons, manifests, environment, generated_at)
    print(f"Wrote {RESULTS_DIR / 'report.md'}")
    print(f"Wrote {RESULTS_DIR / 'summary.csv'}")
    print(f"Wrote {RESULTS_DIR / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
