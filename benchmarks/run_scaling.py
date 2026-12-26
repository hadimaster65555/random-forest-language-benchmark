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
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from benchmarks.prepare_scaling import prepare_scaling
from benchmarks.specs import ENGINES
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

SCALE_RUNS_DIR = ROOT / "benchmarks" / "work" / "scaling" / "runs"
SCALE_RESULTS_DIR = ROOT / "results" / "scaling"
BLOOD_RUNNER = ROOT / "bin" / "blood_forest_runner"

CSV_COLUMNS = [
    "experiment", "rows", "test_rows", "features", "engine", "version", "threads",
    "train_ms", "predict_ms", "peak_rss_mib", "accuracy", "macro_f1",
    "log_loss", "train_input_mib", "wall_s",
]


def load_result(
    engine: str, engine_dir: Path, result_path: Path, version: str,
) -> dict[str, Any]:
    if engine == "blood":
        timing = json.loads(result_path.read_text())
        result = {
            "engine": "blood",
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
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    train_x = ROOT / dataset_info["train_features"]
    train_y = ROOT / dataset_info["train_targets"]
    test_x = ROOT / manifest["test_features"]
    exp_dir = SCALE_RUNS_DIR / dataset_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    raw: dict[str, dict[str, Any]] = {}

    for engine in ENGINES:
        engine_dir = exp_dir / engine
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
        else:
            raise AssertionError(engine)

        print(f"  [{dataset_name}] {engine} ...", flush=True)
        peak_rss, wall_s = run_measured(command, engine_dir / "process.log", threads)
        if not result_path.exists():
            raise RuntimeError(f"{engine} did not write {result_path}")
        result = load_result(engine, engine_dir, result_path, blood_version)
        raw[engine] = result
        metrics = classification_metrics(
            result["labels"], result["probabilities"], truth_test, int(config["classes"])
        )
        train_input_mib = dataset_info["train_features_bytes"] / (1024 * 1024)
        records.append({
            "experiment": dataset_name,
            "rows": int(dataset_info["rows"]),
            "test_rows": int(manifest["test_rows"]),
            "features": int(manifest["features"]),
            "engine": engine,
            "version": result.get("version", "unknown"),
            "threads": threads,
            "train_ns": int(result["train_ns"]),
            "predict_ns": int(result["predict_ns"]),
            "train_ms": int(result["train_ns"]) / 1e6,
            "predict_ms": int(result["predict_ns"]) / 1e6,
            "train_s": int(result["train_ns"]) / 1e9,
            "predict_s": int(result["predict_ns"]) / 1e9,
            "peak_rss_bytes": peak_rss,
            "peak_rss_mib": None if peak_rss is None else peak_rss / (1024 * 1024),
            "wall_s": wall_s,
            "train_input_mib": train_input_mib,
            **metrics,
            "oob": None,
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
    thread_phrase = "one worker thread" if threads == 1 else f"{threads} worker threads"
    add("## Setup")
    add("")
    add(
        "This suite measures how Blood, scikit-learn and ranger scale when only the "
        "training row count changes. All rows have **100 numeric columns**. Every engine "
        "receives the same little-endian float64 matrix files, shares the same **100,000-row "
        f"held-out test set**, and uses identical forest settings on {thread_phrase}."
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
            ["Features tried per split", str(params["max_features"]), "Blood max_features = sklearn max_features = ranger mtry"],
            ["Max depth", str(params["max_depth"]), "8 splits from root to leaf at most"],
            ["Min samples per leaf", str(params["min_samples_leaf"]), "Blood/sklearn min_samples_leaf; ranger min.bucket"],
            ["Min samples to split", str(params["min_samples_split"]), "mapped to ranger min.node.size = 99"],
            ["Bootstrap", "yes", "sample with replacement per tree"],
            ["Sample fraction", f"{params['sample_fraction']:.2f}", "per-tree bootstrap draw: 1K, 10K, 50K, 100K rows"],
            ["Seed", str(params["seed"]), "same seed supplied to each engine; RNG streams differ"],
            ["Threads", str(threads), f"Blood, sklearn n_jobs and ranger num.threads = {threads}"],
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
        "uses `oob_score = False`; Blood's binary runner skips OOB computation so all timed "
        "fits exclude it."
    )
    add("")
    blood_fit = "fit_classifier" if threads == 1 else "fit_classifier_parallel"
    blood_predict = "predict_proba" if threads == 1 else "predict_proba_parallel"
    add("### Timing and memory boundaries")
    add("")
    add(
        "- **Fit (s)** is only the library `fit` call after the whole training matrix is "
        f"loaded: Blood `{blood_fit}`; scikit-learn `RandomForestClassifier.fit`; "
        "ranger `ranger(...)`.\n"
        "- **Inference (ms)** is only the prediction call on the shared 100K-row test "
        f"matrix: Blood `{blood_predict}`; scikit-learn `predict_proba`; ranger `predict`. "
        "Both probability and class-label argmax are computed in Python/R/Blood outside "
        "the prediction timer after probabilities are returned.\n"
        "- **Peak RSS (MiB)** is each engine process's maximum resident set measured by "
        "`/usr/bin/time`. It includes the runtime and loaded data, so it is whole-process "
        "memory, not model-only memory. Blood streams the binary matrix in bounded chunks; "
        "scikit-learn uses NumPy `fromfile`; ranger uses `readBin` and a transpose. "
        "Loading time is excluded from fit timings but included in peak RSS.\n"
        f"- **One run per cell**; no confidence intervals. Timings use {thread_phrase}."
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
    add("### Fit time matrix (seconds)")
    add("")
    fit_rows = []
    for name in dataset_names:
        recs = [record_for(records, name, engine) for engine in ENGINES]
        fit_rows.append([f"{recs[0]['rows']:,}"] + [fmt(r["train_s"], 3) for r in recs])
    add(markdown_table(["Training rows", "Blood", "scikit-learn", "ranger"], fit_rows))
    add("")
    add("### Inference time matrix (milliseconds, shared 100K-row test)")
    add("")
    infer_rows = []
    for name in dataset_names:
        recs = [record_for(records, name, engine) for engine in ENGINES]
        infer_rows.append([f"{recs[0]['rows']:,}"] + [fmt(r["predict_ms"], 2) for r in recs])
    add(markdown_table(["Training rows", "Blood", "scikit-learn", "ranger"], infer_rows))
    add("")
    add("### Peak process RSS matrix (MiB)")
    add("")
    rss_rows = []
    for name in dataset_names:
        recs = [record_for(records, name, engine) for engine in ENGINES]
        rss_rows.append([
            f"{recs[0]['rows']:,}", fmt(recs[0]["train_input_mib"], 1),
            fmt(recs[0]["peak_rss_mib"], 1), fmt(recs[1]["peak_rss_mib"], 1),
            fmt(recs[2]["peak_rss_mib"], 1),
        ])
    add(markdown_table(
        ["Training rows", "Input feature file (MiB)", "Blood", "scikit-learn", "ranger"],
        rss_rows,
    ))
    add("")
    add("### Held-out label agreement")
    add("")
    agree_rows = []
    for name in dataset_names:
        comp = comparisons[name]
        agree_rows.append([
            name,
            fmt(comp["blood vs scikit-learn"]["label_agreement"], 4),
            fmt(comp["blood vs ranger"]["label_agreement"], 4),
            fmt(comp["scikit-learn vs ranger"]["label_agreement"], 4),
        ])
    add(markdown_table(
        ["Dataset", "Blood vs sklearn", "Blood vs ranger", "sklearn vs ranger"],
        agree_rows,
    ))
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
    for engine in ENGINES:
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
        recs = [record_for(records, name, engine) for engine in ENGINES]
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
        "- scikit-learn uses float32 copies for tree building internally; Blood and ranger "
        "use float64. Separate RNG streams mean bootstrap samples and feature draws differ "
        "between engines even with the same seed.\n"
        "- These numbers come from a single run on an 8 GiB Apple M1. R's elapsed timer is "
        "millisecond-resolution, and asynchronous page-cache state can affect wall-clock "
        "values. Rerun on the target hardware before drawing deployment conclusions.\n"
        "- The DGP is synthetic classification only; these numbers do not cover regression, "
        "categorical features, missing values or execution with other thread counts."
    )
    add("")
    add("## Reproduce")
    add("")
    add("```sh")
    add(f"uv run python -m benchmarks.run_scaling --force-data --threads {threads}")
    add("```")
    add("")
    add(
        "This regenerates the ~1.4 GB binary inputs under `benchmarks/work/scaling/data/`, "
        "builds the Blood release runner, runs every engine on every size, and rewrites "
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
    global SCALE_RUNS_DIR, SCALE_RESULTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build", action="store_true", help="reuse existing Blood release runner")
    parser.add_argument("--force-data", action="store_true", help="regenerate ~1.4 GB scaling inputs")
    parser.add_argument("--threads", type=int, default=1, help="worker threads per engine (default 1)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.threads > 1:
        SCALE_RUNS_DIR = ROOT / "benchmarks" / "work" / "scaling" / "runs_mt"
        SCALE_RESULTS_DIR = ROOT / "results" / "scaling_mt"

    if args.skip_build and BLOOD_RUNNER.exists():
        compiler = find_blood_compiler()
        blood_version = command_output([compiler, "--version"]) or "unknown"
    else:
        blood_version = build_blood()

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
        "blood": blood_version,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "r": command_output(["Rscript", "-e", "cat(R.version.string)"]) or "unknown",
        "ranger": ranger_check,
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
            name, info, manifest, config, config_path, truth_test, blood_version, args.threads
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
