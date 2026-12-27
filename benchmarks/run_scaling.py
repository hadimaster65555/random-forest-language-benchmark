"""Scaling comparison on synthetic 100-feature data: 10K to 1M training rows.

Outputs:
  results/scaling/report.md
  results/scaling/summary.csv
  results/scaling/results.json
  benchmarks/work/scaling/runs/... raw engine outputs and logs
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from benchmarks.prepare_scaling import prepare_scaling
from benchmarks.specs import ENGINES as DEFAULT_SPEC_ENGINES
from benchmarks.native_runners import (
    NATIVE_ENGINES,
    build_native,
    native_version,
    parse_engines,
    report_variant,
    runner_path,
)
from benchmarks.run_benchmarks import (
    ROOT,
    build_blood,
    classification_metrics,
    command_output,
    find_blood_compiler,
    fmt,
    markdown_table,
    run_measured,
)

ENGINES = DEFAULT_SPEC_ENGINES
SCALE_RUNS_DIR = ROOT / "benchmarks" / "work" / "scaling" / "runs"
SCALE_RESULTS_DIR = ROOT / "results" / "scaling"
BLOOD_RUNNER = ROOT / "bin" / "blood_forest_runner"

CSV_COLUMNS = [
    "experiment", "rows", "test_rows", "features", "engine", "version", "threads",
    "trials", "train_ms", "train_s", "train_s_min", "train_s_max",
    "predict_ms", "predict_ms_min", "predict_ms_max",
    "peak_rss_mib", "peak_rss_mib_min", "peak_rss_mib_max",
    "accuracy", "macro_f1", "log_loss", "train_input_mib", "wall_s",
]


def load_result(
    engine: str, engine_dir: Path, result_path: Path, version: str,
) -> dict[str, Any]:
    if engine == "blood" or engine in NATIVE_ENGINES:
        timing = json.loads(result_path.read_text())
        result = {
            "engine": engine,
            "version": version,
            "task": "classification",
            "train_ns": int(timing["train_ns"]),
            "predict_ns": int(timing["predict_ns"]),
            "train_rows": int(timing["train_rows"]),
            "test_rows": int(timing["test_rows"]),
            "features": int(timing["features"]),
            "probabilities": json.loads((engine_dir / "result.probabilities.json").read_text()),
            "labels": json.loads((engine_dir / "result.labels.json").read_text()),
        }
    else:
        result = json.loads(result_path.read_text())
    return result


def run_dataset(
    dataset_name: str, dataset_info: dict[str, Any], manifest: dict[str, Any],
    config: dict[str, Any], config_path: Path, truth_test: np.ndarray,
    blood_version: str, threads: int = 1,
    engine_versions: dict[str, str] | None = None,
    trials: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    train_x = ROOT / dataset_info["train_features"]
    train_y = ROOT / dataset_info["train_targets"]
    test_x = ROOT / manifest["test_features"]
    exp_dir = SCALE_RUNS_DIR / dataset_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    all_runs: dict[str, list[dict[str, Any]]] = {engine: [] for engine in ENGINES}
    raw_runs: dict[str, list[dict[str, Any]]] = {engine: [] for engine in ENGINES}
    versions = engine_versions or {}

    for trial in range(trials):
        order = list(ENGINES)
        shift = trial % len(order)
        order = order[shift:] + order[:shift]
        for engine in order:
            engine_dir = exp_dir / f"trial_{trial}" / engine
            engine_dir.mkdir(parents=True, exist_ok=True)
            if engine == "blood":
                prefix = engine_dir / "result"
                command = [
                    str(BLOOD_RUNNER), "classification-bin",
                    str(train_x), str(train_y), str(test_x), str(prefix),
                    str(config["trees"]), str(config["max_features"]), str(config["max_depth"]),
                    str(config["min_samples_leaf"]), str(config["min_samples_split"]),
                    "1" if config["bootstrap"] else "0",
                    format(float(config["sample_fraction"]), ".17g"),
                    str(config["seed"]), str(config["classes"]), str(config["features"]),
                    str(threads),
                ]
                result_path = engine_dir / "result.timing.json"
            elif engine == "scikit-learn":
                result_path = engine_dir / "result.json"
                command = [
                    sys.executable, str(ROOT / "benchmarks" / "run_python_scaling.py"),
                    str(train_x), str(train_y), str(test_x), str(config_path), str(result_path),
                ]
            elif engine == "ranger":
                result_path = engine_dir / "result.json"
                command = [
                    "Rscript", str(ROOT / "benchmarks" / "run_ranger_scaling.R"),
                    str(train_x), str(train_y), str(test_x), str(config_path), str(result_path),
                ]
            elif engine in NATIVE_ENGINES:
                runner = runner_path(engine)
                if not runner.exists():
                    raise RuntimeError(f"missing native runner {runner}")
                prefix = engine_dir / "result"
                result_path = engine_dir / "result.timing.json"
                command = [
                    str(runner), "classification-bin",
                    str(train_x), str(train_y), str(test_x), str(prefix),
                    str(config["trees"]), str(config["max_features"]), str(config["max_depth"]),
                    str(config["min_samples_leaf"]), str(config["min_samples_split"]),
                    "1" if config["bootstrap"] else "0",
                    format(float(config["sample_fraction"]), ".17g"),
                    str(config["seed"]), str(config["classes"]), str(config["features"]),
                    str(threads),
                ]
            else:
                raise AssertionError(engine)

            print(
                f"  [{dataset_name}] trial {trial + 1}/{trials} {engine} ...",
                flush=True,
            )
            peak_rss, wall_s = run_measured(command, engine_dir / "process.log", threads)
            if not result_path.exists():
                raise RuntimeError(f"{engine} did not write {result_path}")
            version = versions.get(engine, blood_version)
            result = load_result(engine, engine_dir, result_path, version)
            raw_runs[engine].append(result)
            metrics = classification_metrics(
                result["labels"], result["probabilities"], truth_test, int(config["classes"])
            )
            train_input_mib = dataset_info["train_features_bytes"] / (1024 * 1024)
            all_runs[engine].append({
                "experiment": dataset_name,
                "rows": int(dataset_info["rows"]),
                "test_rows": int(manifest["test_rows"]),
                "features": int(manifest["features"]),
                "engine": engine,
                "version": result.get("version", "unknown"),
                "threads": threads,
                "train_ns": int(result["train_ns"]),
                "predict_ns": int(result["predict_ns"]),
                "peak_rss_bytes": peak_rss,
                "wall_s": wall_s,
                "train_input_mib": train_input_mib,
                **metrics,
                "oob": None,
            })

    records: list[dict[str, Any]] = []
    raw: dict[str, dict[str, Any]] = {}
    for engine in ENGINES:
        runs = all_runs[engine]
        train_ns = int(round(statistics.median([r["train_ns"] for r in runs])))
        predict_ns = int(round(statistics.median([r["predict_ns"] for r in runs])))
        rss_values = [r["peak_rss_bytes"] for r in runs if r["peak_rss_bytes"] is not None]
        peak_rss = int(round(statistics.median(rss_values))) if rss_values else None
        wall_values = [r["wall_s"] for r in runs]
        wall_s = statistics.median(wall_values)
        # Choose the run closest to the median fit time for metrics and raw predictions.
        chosen_index = min(
            range(len(runs)),
            key=lambda index: abs(runs[index]["train_ns"] - train_ns),
        )
        chosen = runs[chosen_index]
        raw[engine] = raw_runs[engine][chosen_index]
        train_values = [r["train_ns"] for r in runs]
        predict_values = [r["predict_ns"] for r in runs]
        records.append({
            **chosen,
            "trials": trials,
            "train_ns": train_ns,
            "predict_ns": predict_ns,
            "train_ms": train_ns / 1e6,
            "predict_ms": predict_ns / 1e6,
            "train_s": train_ns / 1e9,
            "predict_s": predict_ns / 1e9,
            "train_s_min": min(train_values) / 1e9,
            "train_s_max": max(train_values) / 1e9,
            "predict_ms_min": min(predict_values) / 1e6,
            "predict_ms_max": max(predict_values) / 1e6,
            "peak_rss_bytes": peak_rss,
            "peak_rss_mib": None if peak_rss is None else peak_rss / (1024 * 1024),
            "peak_rss_mib_min": None if not rss_values else min(rss_values) / (1024 * 1024),
            "peak_rss_mib_max": None if not rss_values else max(rss_values) / (1024 * 1024),
            "wall_s": wall_s,
            "trial_records": [dict(run) for run in runs],
        })

    comparisons: dict[str, dict[str, Any]] = {}
    k = int(config["classes"])
    for index, first in enumerate(ENGINES):
        for second in ENGINES[index + 1:]:
            pa = np.asarray(raw[first]["probabilities"], dtype=np.float64).reshape(-1, k)
            pb = np.asarray(raw[second]["probabilities"], dtype=np.float64).reshape(-1, k)
            la = np.asarray(raw[first]["labels"], dtype=np.int64)
            lb = np.asarray(raw[second]["labels"], dtype=np.int64)
            comparisons[f"{first} vs {second}"] = {
                "label_agreement": float(np.mean(la == lb)),
                "differing_rows": int(np.sum(la != lb)),
                "max_probability_difference": float(np.max(np.abs(pa - pb))),
                "probability_rmse": float(np.sqrt(np.mean((pa - pb) ** 2))),
            }
    return records, comparisons


def record_for(records: list[dict[str, Any]], experiment: str, engine: str) -> dict[str, Any]:
    for record in records:
        if record["experiment"] == experiment and record["engine"] == engine:
            return record
    raise KeyError((experiment, engine))


def build_scaling_report(
    records: list[dict[str, Any]], comparisons: dict[str, dict[str, Any]],
    manifest: dict[str, Any], environment: dict[str, Any], generated_at: str,
) -> str:
    lines: list[str] = []
    add = lines.append
    dataset_names = [info["name"] for info in manifest["datasets"].values()]

    add("# Scaling random forests to 1 million rows × 100 columns")
    add("")
    add(f"Generated {generated_at} on {environment['platform']} ({environment['cpu']}, {environment['memory']}).")
    add("")
    threads = int(environment.get("threads", 1))
    trials = int(environment.get("trials", 1))
    thread_phrase = "one worker thread" if threads == 1 else f"{threads} worker threads"
    trial_phrase = "one run per cell" if trials == 1 else f"median of {trials} runs per cell"
    add("## Setup")
    add("")
    add(
        "This suite measures how the selected engines scale when only the "
        "training row count changes. All rows have **100 numeric columns**. Every engine "
        "receives the same little-endian float64 matrix files, shares the same **100,000-row "
        f"held-out test set**, and uses identical forest settings on {thread_phrase}. "
        "The native Rust, V, Odin, and Kova runners port the same exact forest algorithm; "
        "they accept the same binary inputs, include the same feature validation in their "
        "timed fit/predict calls, and write the same timing and prediction files."
    )
    add("")
    engine_rows = []
    for name, key in (
        ("blood", "blood"),
        ("scikit-learn", "scikit_learn"),
        ("ranger", "ranger"),
        ("rust", "rust"),
        ("v", "v"),
        ("odin", "odin"),
        ("kova", "kova"),
    ):
        if key in environment and environment[key] not in ("not used", None, "unknown"):
            engine_rows.append([name, str(environment[key])])
    if engine_rows:
        add("### Engine versions")
        add("")
        add(markdown_table(["Engine", "Version"], engine_rows))
        add("")
        add(
            "Native build flags: Rust `cargo build --release`; V `-prod -cflags "
            "'-ffp-contract=off'`; Odin `-o:speed`; Kova `kova build --release` with "
            "runtime checks enabled."
        )
        add("")
    add("### Synthetic data")
    add("")
    add(
        "Each of the 100 features is an independent standard-normal draw. The binary label "
        "comes from a fixed nonlinear logit over the first 10 (informative) features: "
        "`x[:10] @ w + 0.75*x0*x1 - 0.5*x2^2 + N(0, 0.75) > 0`, with weights drawn once "
        "from seed 314. Training files use seed 2026; the shared test file uses seed 2027. "
        "The remaining 90 columns are noise. Data is generated in 10,000-row chunks, so "
        "generation memory does not dominate this machine."
    )
    add("")
    size_rows = []
    for info in manifest["datasets"].values():
        size_rows.append([
            info["name"], f"{info['rows']:,}", str(info["features"]),
            fmt(info["train_features_bytes"] / (1024 * 1024), 1),
            f"{info['class_1_fraction']:.4f}",
        ])
    add(markdown_table(
        ["Dataset", "Training rows", "Columns", "Feature file (MiB)", "Class 1 fraction"],
        size_rows,
    ))
    add("")
    add(
        f"Shared test set: {manifest['test_rows']:,} rows × {manifest['features']} columns "
        f"({manifest['test_stats']['class_1_fraction']:.4f} class-1 fraction)."
    )
    add("")
    add("### Fixed forest configuration")
    add("")
    params = manifest["params"]
    add(markdown_table(
        ["Setting", "Value", "Notes"],
        [
            ["Trees", str(params["trees"]), "first-party, built by each engine"],
            ["Features tried per split", str(params["max_features"]), "Blood/Rust/V/Odin/Kova max_features = sklearn max_features = ranger mtry"],
            ["Max depth", str(params["max_depth"]), "8 splits from root to leaf at most"],
            ["Min samples per leaf", str(params["min_samples_leaf"]), "Blood/Rust/V/Odin/Kova/sklearn min_samples_leaf; ranger min.bucket"],
            ["Min samples to split", str(params["min_samples_split"]), "mapped to ranger min.node.size = 99"],
            ["Bootstrap", "yes", "sample with replacement per tree"],
            ["Sample fraction", f"{params['sample_fraction']:.2f}", "per-tree bootstrap draw: 1K, 10K, 50K, 100K rows"],
            ["Seed", str(params["seed"]), "same seed supplied to each engine; RNG streams differ"],
            ["Threads", str(threads), f"Blood, native runners, sklearn n_jobs and ranger num.threads = {threads}"],
            ["Test rows", f"{manifest['test_rows']:,}", "identical shared test set for every training size"],
        ],
    ))
    add("")
    add(
        "The shallow depth, 50-row leaf minimum and 10% bootstrap fraction keep a 1M-row "
        "forest executable on an 8 GiB machine and let dataset size be the changing factor. "
        "They are deliberate scaling settings, not a tuning exercise; absolute quality is "
        "not expected to match the higher-accuracy defaults in the main comparison. "
        "ranger uses `probability = TRUE`, Gini splits and `oob.error = FALSE`; scikit-learn "
        "uses `oob_score = False`; Blood and the native binary runners skip OOB computation "
        "so all timed fits exclude it."
    )
    add("")
    blood_fit = "fit_classifier" if threads == 1 else "fit_classifier_parallel"
    blood_predict = "predict_proba" if threads == 1 else "predict_proba_parallel"
    add("### Timing and memory boundaries")
    add("")
    add(
        "- **Fit (s)** is only the library `fit` call after the whole training matrix is "
        f"loaded: Blood `{blood_fit}`; scikit-learn `RandomForestClassifier.fit`; "
        "ranger `ranger(...)`; Rust/V/Odin/Kova native forest fit functions.\n"
        "- **Inference (ms)** is only the prediction call on the shared 100K-row test "
        f"matrix: Blood `{blood_predict}`; scikit-learn `predict_proba`; ranger `predict`; "
        "Rust/V/Odin/Kova native forest prediction functions. "
        "Both probability and class-label argmax are computed in Python/R/Blood outside "
        "the prediction timer after probabilities are returned.\n"
        "- **Peak RSS (MiB)** is each engine process's maximum resident set measured by "
        "`/usr/bin/time`. It includes the runtime and loaded data, so it is whole-process "
        "memory, not model-only memory. Blood and Kova stream the binary matrix in bounded "
        "chunks; scikit-learn uses NumPy `fromfile`; ranger uses `readBin` and a transpose. "
        "Loading time is excluded from fit timings but included in peak RSS.\n"
        f"- **{trial_phrase}**; no confidence intervals. Timings use {thread_phrase}."
    )
    add("")

    add("## Results")
    add("")
    add("`fit s` is training time in seconds; `infer ms` is prediction time on the "
        "100K-row test set in milliseconds.")
    add("")
    main_rows = []
    for name in dataset_names:
        for engine in ENGINES:
            rec = record_for(records, name, engine)
            main_rows.append([
                str(rec["rows"]), engine, fmt(rec["train_s"], 3),
                fmt(rec["predict_ms"], 2), fmt(rec["accuracy"], 4),
                fmt(rec["log_loss"], 4),
            ])
    add(markdown_table(
        ["Training rows", "Engine", "Fit (s)", "Infer (ms)", "Accuracy", "Log loss"],
        main_rows,
    ))
    add("")
    engine_names = list(ENGINES)
    add("### Fit time matrix (seconds)")
    add("")
    fit_rows = []
    for name in dataset_names:
        recs = [record_for(records, name, engine) for engine in engine_names]
        fit_rows.append([f"{recs[0]['rows']:,}"] + [fmt(r["train_s"], 3) for r in recs])
    add(markdown_table(["Training rows"] + engine_names, fit_rows))
    add("")
    add("### Inference time matrix (milliseconds, shared 100K-row test)")
    add("")
    infer_rows = []
    for name in dataset_names:
        recs = [record_for(records, name, engine) for engine in engine_names]
        infer_rows.append([f"{recs[0]['rows']:,}"] + [fmt(r["predict_ms"], 2) for r in recs])
    add(markdown_table(["Training rows"] + engine_names, infer_rows))
    add("")
    add("### Peak process RSS matrix (MiB)")
    add("")
    rss_rows = []
    for name in dataset_names:
        recs = [record_for(records, name, engine) for engine in engine_names]
        rss_rows.append(
            [f"{recs[0]['rows']:,}", fmt(recs[0]["train_input_mib"], 1)]
            + [fmt(r["peak_rss_mib"], 1) for r in recs]
        )
    add(markdown_table(
        ["Training rows", "Input feature file (MiB)"] + engine_names,
        rss_rows,
    ))
    add("")
    add("### Held-out label agreement")
    add("")
    base_engine = "blood" if "blood" in engine_names else engine_names[0]
    other_engines = [engine for engine in engine_names if engine != base_engine]
    agree_rows = []
    for name in dataset_names:
        comp = comparisons[name]
        row = [name]
        for engine in other_engines:
            key = f"{base_engine} vs {engine}"
            row.append(fmt(comp[key]["label_agreement"], 4) if key in comp else "—")
        agree_rows.append(row)
    add(markdown_table(["Dataset"] + [f"{base_engine} vs {engine}" for engine in other_engines], agree_rows))
    add("")
    add(
        "Agreement is measured on the shared test labels. Forests with independent RNG "
        "streams are not expected to make identical predictions, so this is a diagnostic, "
        "not a pass/fail criterion."
    )
    add("")

    add("### Scaling summary")
    add("")
    first_name = dataset_names[0]
    last_name = dataset_names[-1]
    bullets = []
    for engine in engine_names:
        a = record_for(records, first_name, engine)
        b = record_for(records, last_name, engine)
        fit_ratio = b["train_s"] / a["train_s"] if a["train_s"] else float("nan")
        infer_ratio = b["predict_ms"] / a["predict_ms"] if a["predict_ms"] else float("nan")
        rss_delta = b["peak_rss_mib"] - a["peak_rss_mib"]
        bullets.append(
            f"- **{engine}:** fit {fmt(a['train_s'], 3)} s → {fmt(b['train_s'], 3)} s "
            f"({fit_ratio:.1f}×); inference {fmt(a['predict_ms'], 2)} ms → "
            f"{fmt(b['predict_ms'], 2)} ms ({infer_ratio:.1f}×); peak RSS "
            f"{fmt(a['peak_rss_mib'], 0)} → {fmt(b['peak_rss_mib'], 0)} MiB."
        )
    lines.extend(bullets)
    add("")
    for name in dataset_names:
        recs = [record_for(records, name, engine) for engine in engine_names]
        rows = recs[0]["rows"]
        fastest_fit = min(recs, key=lambda r: r["train_s"])
        fastest_infer = min(recs, key=lambda r: r["predict_ms"])
        lowest_rss = min(recs, key=lambda r: r["peak_rss_mib"] or float("inf"))
        best_acc = max(recs, key=lambda r: r["accuracy"])
        add(
            f"- **{rows:,} rows:** fastest fit {fastest_fit['engine']} "
            f"({fmt(fastest_fit['train_s'], 3)} s), fastest inference "
            f"{fastest_infer['engine']} ({fmt(fastest_infer['predict_ms'], 2)} ms), "
            f"lowest peak RSS {lowest_rss['engine']} "
            f"({fmt(lowest_rss['peak_rss_mib'], 1)} MiB), highest accuracy "
            f"{best_acc['engine']} ({fmt(best_acc['accuracy'], 4)})."
        )
    add("")
    if trials > 1:
        add(f"### Run-to-run spread at {last_name} (median [min–max])")
        add("")
        spread_rows = []
        for engine in engine_names:
            rec = record_for(records, last_name, engine)
            spread_rows.append([
                engine,
                f"{fmt(rec['train_s'], 3)} [{fmt(rec['train_s_min'], 3)}–{fmt(rec['train_s_max'], 3)}]",
                f"{fmt(rec['predict_ms'], 2)} [{fmt(rec['predict_ms_min'], 2)}–{fmt(rec['predict_ms_max'], 2)}]",
                f"{fmt(rec['peak_rss_mib'], 1)} [{fmt(rec['peak_rss_mib_min'], 1)}–{fmt(rec['peak_rss_mib_max'], 1)}]",
            ])
        add(markdown_table(
            ["Engine", "Fit s", "Infer ms", "Peak RSS MiB"],
            spread_rows,
        ))
        add("")
        add(
            "Each cell is the median of the repeated trials; brackets show the minimum and "
            "maximum observed values. All per-trial scalar records are kept in each "
            "engine's `trial_records` list in the results JSON."
        )
        add("")
    add("## Caveats")
    add("")
    add(
        "- Fit time here depends on the sampled training rows per tree. With "
        "`sample_fraction = 0.10`, the per-tree bootstrap sample grows 1K → 100K rows "
        "across the four sizes. Predictions always run on the fixed 100K-row test set, so "
        "inference time mostly reflects tree structure growth (depth 8, more leaves), not "
        "test-set growth.\n"
        "- Peak RSS is dominated by holding the input matrix. The 1M-row feature matrix "
        "alone is 762.9 MiB; process runtimes, copies and engine loaders add overhead. "
        "This is not an isolated model-object memory measurement.\n"
        "- scikit-learn uses float32 copies for tree building internally; Blood, ranger, V, "
        "Rust, Odin, and Kova use float64. Separate RNG streams mean bootstrap samples and "
        "feature draws differ between library engines even with the same seed. "
        "Blood/Rust/V/Odin/Kova port the same RNG and tree logic, so their predictions can "
        "match exactly.\n"
        "- " + (
            "These numbers come from a single run on an 8 GiB Apple M1."
            if trials == 1 else
            f"These numbers are medians of {trials} trials on an 8 GiB Apple M1; each "
            "engine ran in each position once."
        ) + " R's elapsed timer is millisecond-resolution, and asynchronous page-cache "
        "state can affect wall-clock values. Rerun on the target hardware before drawing "
        "deployment conclusions.\n"
        "- The DGP is synthetic classification only; these numbers do not cover regression, "
        "categorical features, missing values or execution with other thread counts."
    )
    add("")
    add("## Reproduce")
    add("")
    add("```sh")
    engine_arg = ""
    if tuple(ENGINES) != DEFAULT_SPEC_ENGINES:
        engine_arg = f" --engines {','.join(ENGINES)}"
    add(f"uv run python -m benchmarks.run_scaling --force-data --threads {threads} --trials {trials}{engine_arg}")
    add("```")
    add("")
    add(
        "This regenerates the ~1.4 GB binary inputs under `benchmarks/work/scaling/data/`, "
        "builds the selected runners, runs every engine on every size, and rewrites "
        f"`{SCALE_RESULTS_DIR.relative_to(ROOT)}/report.md`, `summary.csv` and `results.json`."
    )
    add("")
    return "\n".join(lines)


def save_outputs(
    records: list[dict[str, Any]], comparisons: dict[str, dict[str, Any]],
    manifest: dict[str, Any], environment: dict[str, Any], generated_at: str,
) -> None:
    SCALE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    serializable = []
    for rec in records:
        clean = {key: value for key, value in rec.items() if key not in ("probabilities", "labels")}
        serializable.append(clean)
    payload = {
        "generated_at": generated_at,
        "environment": environment,
        "manifest": manifest,
        "records": serializable,
        "comparisons": comparisons,
    }
    (SCALE_RESULTS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")

    with (SCALE_RESULTS_DIR / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for rec in serializable:
            writer.writerow({key: ("" if rec.get(key) is None else rec.get(key)) for key in CSV_COLUMNS})
    (SCALE_RESULTS_DIR / "report.md").write_text(
        build_scaling_report(records, comparisons, manifest, environment, generated_at)
    )


def main() -> int:
    global ENGINES, SCALE_RUNS_DIR, SCALE_RESULTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build", action="store_true", help="reuse existing runners")
    parser.add_argument("--force-data", action="store_true", help="regenerate ~1.4 GB scaling inputs")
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
    suffix = report_variant(ENGINES, args.threads, DEFAULT_SPEC_ENGINES)
    if suffix:
        SCALE_RUNS_DIR = ROOT / "benchmarks" / "work" / "scaling" / f"runs{suffix}"
        SCALE_RESULTS_DIR = ROOT / "results" / f"scaling{suffix}"

    if args.skip_build and BLOOD_RUNNER.exists():
        compiler = find_blood_compiler()
        blood_version = command_output([compiler, "--version"]) or "unknown"
    else:
        blood_version = build_blood()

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
            raise RuntimeError("Rscript is required for the ranger scaling comparison")
        ranger_check = command_output(["Rscript", "-e", 'cat(as.character(packageVersion("ranger")))'])
        if not ranger_check:
            raise RuntimeError("R package ranger is required")

    manifest = prepare_scaling(force=args.force_data)
    truth_test = np.fromfile(ROOT / manifest["test_targets"], dtype="<f8")
    truth_test = truth_test.astype(np.int64)
    if truth_test.size != manifest["test_rows"]:
        raise RuntimeError("test target file length does not match manifest")

    if SCALE_RUNS_DIR.exists():
        shutil.rmtree(SCALE_RUNS_DIR)
    SCALE_RUNS_DIR.mkdir(parents=True, exist_ok=True)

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

    records: list[dict[str, Any]] = []
    comparisons: dict[str, dict[str, Any]] = {}
    for rows_text, info in manifest["datasets"].items():
        name = info["name"]
        config = dict(manifest["params"])
        config.update({
            "train_rows": int(info["rows"]),
            "test_rows": int(manifest["test_rows"]),
            "features": int(manifest["features"]),
            "classes": int(manifest["classes"]),
            "threads": args.threads,
            "ranger_min_node_size": max(
                int(manifest["params"]["min_samples_split"]) - 1,
                2 * int(manifest["params"]["min_samples_leaf"]) - 1,
                1,
            ),
        })
        exp_dir = SCALE_RUNS_DIR / name
        exp_dir.mkdir(parents=True, exist_ok=True)
        config_path = exp_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        print(f"Running {name}: {info['rows']:,} rows × {manifest['features']} columns ...", flush=True)
        recs, comps = run_dataset(
            name,
            info,
            manifest,
            config,
            config_path,
            truth_test,
            blood_version,
            args.threads,
            engine_versions,
            args.trials,
        )
        records.extend(recs)
        comparisons[name] = comps

    save_outputs(records, comparisons, manifest, environment, generated_at)
    print(f"Wrote {SCALE_RESULTS_DIR / 'report.md'}")
    print(f"Wrote {SCALE_RESULTS_DIR / 'summary.csv'}")
    print(f"Wrote {SCALE_RESULTS_DIR / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
