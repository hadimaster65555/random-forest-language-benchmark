# Blood Forest

A native [Blood](https://github.com/anomalyco/blood) implementation of random forests for dense numeric classification and regression.

The project includes:

- A reusable Blood library for CART trees and random forests.
- A native benchmark runner.
- Correctness tests.
- A reproducible comparison against Python scikit-learn and R `ranger`.
- Native Rust, V, Odin, and Kova runners for multi-language benchmarking.
- A project Blood language skill.

The project pins Blood compiler **0.0.23** in `package.blood`.

## What is in this repository

| Path | Purpose |
|---|---|
| `lib.blood` | Random forest library: fitting, prediction, OOB estimates, validation, parallel APIs |
| `main.blood` | Native benchmark runner with TSV and binary float64 input |
| `forest_tests.blood` | 13 library tests |
| `benchmarks/` | Data preparation, engine runners, and comparison scripts |
| `benchmarks/native/` | Native Rust, V, Odin, and Kova random forest runners |
| `benchmarks/visualize.py` | Matplotlib/seaborn chart generator for benchmark results |
| `results/figures/` | Generated benchmark charts used in this README |
| `data/` | UCI CSV files and data notes |
| `results/latest/` | Main comparison, single-thread |
| `results/latest_mt/` | Main comparison, 8 threads |
| `results/scaling/` | 100-column scaling, single-thread |
| `results/scaling_mt/` | 100-column scaling, 8 threads |
| `results/latest_lang/` | Multi-language main comparison, single-thread |
| `results/latest_lang_mt/` | Multi-language main comparison, 8 threads |
| `results/scaling_lang/` | Multi-language scaling, single-thread |
| `results/scaling_lang_mt/` | Multi-language scaling, 8 threads |
| `.opencode/skills/blood-language/` | Project Blood skill and references |

## Quick start

### Build and test

```sh
~/.blood/bin/blood test
~/.blood/bin/blood check
~/.blood/bin/blood lint
~/.blood/bin/blood build --release -o bin/blood_forest_runner
```

All 13 Blood tests pass. `blood check`, `blood lint`, and the release build are clean. The Kova runner package has two passing tests (`kova test benchmarks/native/kova_rf`).

Native language runners can be built with:

```sh
cargo build --release --manifest-path benchmarks/native/rust_rf/Cargo.toml
cp benchmarks/native/rust_rf/target/release/rf_runner_rust bin/rf_runner_rust

v -prod -cflags '-ffp-contract=off' \
  -o bin/rf_runner_v benchmarks/native/v_rf/rf_runner.v

~/.local/share/odin/odin build benchmarks/native/odin_rf \
  -o:speed -out:bin/rf_runner_odin

~/.local/bin/kova build --release --out-dir=bin benchmarks/native/kova_rf
```

### Use the library

`Config` defaults are:

- 100 trees
- all features per split (`max_features: 0`)
- unlimited depth (`max_depth: 0`)
- `min_samples_split: 2`
- `min_samples_leaf: 1`
- bootstrap on
- sample fraction `1.0`
- seed `42`

Use `sqrt_features(columns)` or `log2_features(columns)` to compute common feature counts.

```blood
namespace example

test "tiny classifier" {
    let data = blood_forest.ClassifierData {
        features: [0.0, 0.0, 0.1, 0.1, 0.8, 0.9, 1.0, 1.0],
        labels: [0, 0, 0, 1],
        rows: 4,
        columns: 2,
    }
    let config = blood_forest.Config { trees: 25, max_features: 1, seed: 7 }
    let model = blood_forest.fit_classifier(data, 2, config)?
    let probabilities = model.predict_proba([0.05, 0.95], 1)?
    assert probabilities[0] > 0.5
}
```

### API summary

```blood
fit_classifier(data: ClassifierData, n_classes: u64, config: Config) -> Classifier fails { Error }
fit_regressor(data: RegressionData, config: Config) -> Regressor fails { Error }

Classifier.predict_proba(model, features: [f64], rows: u64) -> Vec<f64> fails { Error }
Classifier.predict(model, features, rows) -> Vec<u64> fails { Error }
Classifier.oob_proba(model, features, rows) -> OobPredictions fails { Error }

Regressor.predict(model, features, rows) -> Vec<f64> fails { Error }
Regressor.predict_values(model, features, rows) -> Vec<f64> fails { Error }
Regressor.oob_predictions(model, features, rows) -> OobPredictions fails { Error }
```

Parallel APIs use `std.tasks.Tasks`:

```blood
fit_classifier_parallel(data, n_classes, config) -> Classifier needs { std.tasks.Tasks } fails { Error }
fit_regressor_parallel(data, config) -> Regressor needs { std.tasks.Tasks } fails { Error }

Classifier.predict_proba_parallel(model, features, rows) -> Vec<f64> needs { std.tasks.Tasks } fails { Error }
Classifier.predict_parallel(model, features, rows) -> Vec<u64> needs { std.tasks.Tasks } fails { Error }
Regressor.predict_values_parallel(model, features, rows) -> Vec<f64> needs { std.tasks.Tasks } fails { Error }
Regressor.predict_parallel(model, features, rows) -> Vec<f64> needs { std.tasks.Tasks } fails { Error }
```

The original `fit_*` and `predict*` APIs are single-threaded. The parallel APIs use the workers provided by `std.tasks.PoolTasks`. `main.blood` provides `PoolTasks`, and `BLOOD_THREADS` controls the worker count.

### Requirements and limits

- Dense `f64` numeric features.
- One target per row.
- Classification labels must be integers in `0..n_classes-1`.
- Every class must appear in the training data.
- No missing values, categorical features, sample weights, or quantile forests.
- The library is designed for exact CART-style splits, not approximate histogram splits.

## How the forest works

The library builds classification and regression trees (CART).

### Tree building

Classification trees use Gini impurity. Regression trees use squared error. Split thresholds are placed at the midpoint between adjacent feature values.

Out-of-bag (OOB) estimates use only trees that did not see a row during bootstrap sampling.

Each tree uses:

- bootstrap row sampling, with an optional sample fraction
- a random subset of features at each split
- optional maximum depth
- minimum samples per leaf
- minimum samples required to split

### Exact split search optimizations

The split search was optimized without changing the single-thread results:

- Feature observations are sorted with an order-preserving `f64` to `u64` key and `sort_by_key`, which uses the standard library radix path.
- Gini scores are updated incrementally instead of rescanning every class at every threshold.
- Observation, feature-order, class-count, and total buffers are reused across splits and trees.
- Classification partitions row indices in place.
- Regression keeps a row-sorted index view so value-then-row tie behavior stays exact.

On the checked datasets, predictions, probabilities, and OOB outputs match the pre-optimization implementation exactly.

### Parallel mode

Parallel fitting splits trees across worker threads. Each tree gets a deterministic seed derived from `config.seed + tree_index`, so results do not depend on scheduling.

Parallel prediction splits test rows into chunks and predicts each chunk on a worker thread. The runner uses parallel prediction only when the test set is large enough to benefit from it.

## Correctness and tests

The 13 tests cover:

- feature-count helpers
- one-dimensional classification thresholds
- multiclass duplicate feature values
- depth and leaf constraints
- constant features and constant targets
- regression split selection
- unrestricted regression trees
- forest probability bounds and reproducibility
- bootstrap and OOB bookkeeping
- sample fractions
- invalid options and data errors
- prediction shape and finiteness validation
- parallel forest reproducibility and output shape

The benchmark harness also checks two tie-free single-tree fixtures. Blood, scikit-learn, and ranger must agree exactly on those fixtures. Real-data single trees are reported as agreement because equal-quality splits can be chosen in different orders. The native Rust, V, Odin, and Kova ports match Blood exactly on the parity fixtures, on the checked classification/regression runs, and on the scaling runs, in both single-thread and 8-thread modes. Kova also reproduces Blood's TSV out-of-bag values and counts.

## Benchmark setup

### Environment

| Component | Value |
|---|---|
| Machine | Apple M1, 8 cores, 8 GiB RAM |
| Platform | macOS arm64 |
| Blood | 0.0.23 |
| Python | 3.12.12 |
| scikit-learn | 1.10.0 |
| NumPy | 2.5.5 |
| R | 4.6.1 |
| ranger | 0.18.0 |
| Rust | rustc 1.103.0-nightly (087137af9 2026-12-26), Cargo 1.103.0-nightly |
| V | 0.5.2 |
| Odin | dev-2026-12-nightly:0cb00f8 |
| Kova | 0.2.0 (commit d5fbf30f0f47) |

Native build flags:

- Rust: `cargo build --release`
- V: `v -prod -cflags '-ffp-contract=off'`
- Odin: `odin build -o:speed`
- Kova: `kova build --release` with runtime checks enabled

The native Rust, V, Odin, and Kova runners implement the same exact CART forest, SplitMix64 draws, feature-order shuffling, midpoint thresholds, and parallel per-tree seeds as Blood. They match Blood exactly on the tie-free fixtures, checked main experiments, and all four scaling sizes in both worker modes. Kova also writes TSV out-of-bag values and counts matching Blood.

The native ports were optimized without changing tree outputs:

- Stable LSD radix sorting on a precomputed order-preserving `u64` key replaces comparator sorting during split search.
- Tree nodes are packed into 24 bytes (`f64` threshold plus four `u32` fields with a sentinel leaf feature).
- Observation, temporary radix, count, feature-order, and class-count buffers are reused.
- Rust and Odin sort equal-key regression groups in place; V and Kova retain a row-sorted regression index.
- V uses raw-pointer accesses in its inner loops to avoid V's per-element bounds-check helper calls.

### Datasets

Main comparison:

- UCI Wine: classification, 178 rows, 13 features, 124/54 train/test
- UCI Concrete: regression, 1,030 rows, 8 features, 772/258 train/test
- Synthetic classification: 1,600 rows, 12 features, 1,200/400 train/test
- Synthetic regression: 1,600 rows, 10 features, 1,200/400 train/test
- Two tiny tie-free parity fixtures

Scaling comparison:

- 100 numeric columns
- 10,000 / 100,000 / 500,000 / 1,000,000 training rows
- shared 100,000-row test set
- binary classification target from a fixed nonlinear logit on the first 10 informative features
- remaining 90 columns are noise

### Fixed forest settings

Main comparison uses explicit settings per experiment. The four core forests use:

- Wine: 200 trees, 3 features per split
- Synthetic classification: 100 trees, 3 features per split
- Concrete: 200 trees, 3 features per split
- Synthetic regression: 100 trees, 3 features per split

Scaling uses:

- 8 trees
- 10 features tried per split
- `max_depth = 8`
- `min_samples_leaf = 50`
- bootstrap with `sample_fraction = 0.10`
- seed 42

The scaling settings are shallow on purpose. They keep the 1M-row case runnable on an 8 GiB machine and let training size be the main changing factor. They are not tuned for maximum accuracy.

### Timing and memory rules

- **Fit time** measures only the library fit call after input loading. Blood and the native runners include input validation inside the timed fit call.
- **Inference time** measures only the prediction call on the test set; label argmax and metrics are outside the timer. Blood and the native runners include prediction validation inside the timed call.
- Kova TSV out-of-bag predictions are computed after the prediction call and timed separately; binary scaling runs skip OOB work.
- **Peak RSS** is whole-process memory from `/usr/bin/time`. It includes the runtime and loaded input data, not just the model.
- Data loading and parsing are outside fit and predict timers, but inside peak RSS.
- Every main and scaling cell is the **median of 7 trials** with rotated engine order. Minimum and maximum values are in the generated reports and `results.json`; each record also keeps its seven scalar `trial_records`.
- Single-thread runs use one worker thread for all engines.
- All-core runs use 8 worker threads for all engines.

## Visual results (7 trials)

### Core forest comparison

![Core forest comparison — fit time, prediction time, and peak RSS at 1 and 8 threads](results/figures/main_comparison.png)

*Each row pairs single-thread and 8-thread runs for one dataset. Every panel uses a log axis; lower is better. Points are medians of 7 rotated trials. Blood, Rust, V, Odin, and Kova produce identical predictions within each worker mode. Exact numbers and min–max ranges remain available as tables in the linked reports.*

### Large-data scaling

![Scaling overview — fit time, inference time, and peak RSS from 10K to 1M rows](results/figures/scaling_overview.png)

*Scaling from 10K to 1M training rows with 100 features and a shared 100K-row test set. Points are medians; error bars show min–max across 7 trials. All panels use log scales; lower is better.*

### Cost of using 8 workers at 1M rows

![Worker scaling speedup — fit speedup, inference speedup, and peak RSS change](results/figures/worker_speedup.png)

*Effect of using 8 workers instead of 1 at 1M rows. Bars start at zero; dashed lines mark 1× speedup and 0% memory change.*

### Multi-language findings after optimization

- **Rust** is fastest or tied to displayed precision on every single-thread scaling fit, at **1.919 s** at 1M rows versus Blood's 2.002 s. It also has the lowest peak RSS in every scaling cell and is fastest on single-thread inference from 100K rows upward.
- **Blood** remains very close behind Rust on fit and memory. It is fastest on 8-thread main fit for Concrete at **25.05 ms**.
- **Kova** improved dramatically: 1M-row fit is now **2.292 s** single-thread (down from 4.213 s before optimization) and **0.900 s** with 8 workers. It has the fastest 8-thread inference at 10K and 100K rows and peak RSS close to Blood and Rust.
- **V** improved the most: 1M-row fit dropped from 9.467 s to **2.373 s** single-thread and from 2.028 s to **0.859 s** with 8 workers. It is now competitive with the other native ports on fit and inference.
- **Odin** lands at **2.508 s** single-thread and **0.952 s** with 8 workers at 1M rows, with single-thread inference close to Rust.
- **scikit-learn** is fastest on single-thread inference at 10K rows, but uses more memory than the native implementations and is slower on large-data fit.
- **ranger** remains the slowest large-data engine on this machine, and its prediction timer has millisecond resolution.
- Parallelism at 1M rows improves Blood fit by **2.68×**, Rust by **2.60×**, V by **2.76×**, Odin by **2.63×**, and Kova by **2.55×**.
- At 1M rows, the input feature matrix is 762.9 MiB. Peak RSS is **879.5–932.0 MiB** for Blood, **868.7–904.4 MiB** for Rust, **1087.8–1088.5 MiB** for V, **878.4–910.9 MiB** for Odin, and **869.4–916.3 MiB** for Kova across the two worker modes.

## Reports and reproduction

Generated reports:

- [results/latest_lang/report.md](results/latest_lang/report.md) — main comparison, 1 thread, 7 trials
- [results/latest_lang_mt/report.md](results/latest_lang_mt/report.md) — main comparison, 8 threads, 7 trials
- [results/scaling_lang/report.md](results/scaling_lang/report.md) — scaling, 1 thread, 7 trials
- [results/scaling_lang_mt/report.md](results/scaling_lang_mt/report.md) — scaling, 8 threads, 7 trials
- [results/latest/report.md](results/latest/report.md), [results/latest_mt/report.md](results/latest_mt/report.md) — default three-engine comparison
- [results/scaling/report.md](results/scaling/report.md), [results/scaling_mt/report.md](results/scaling_mt/report.md) — default three-engine scaling

Each report has a matching `summary.csv` and `results.json`. Raw outputs and process logs are under `benchmarks/work/`.

Reproduce the seven-engine runs:

```sh
uv sync --python 3.12

# Main comparison, 7 trials
uv run python -m benchmarks.run_benchmarks --threads 1 --trials 7 \
  --engines blood,scikit-learn,ranger,rust,v,odin,kova
uv run python -m benchmarks.run_benchmarks --threads 8 --trials 7 \
  --engines blood,scikit-learn,ranger,rust,v,odin,kova

# 100-column scaling, 7 trials
uv run python -m benchmarks.run_scaling --threads 1 --trials 7 \
  --engines blood,scikit-learn,ranger,rust,v,odin,kova
uv run python -m benchmarks.run_scaling --threads 8 --trials 7 \
  --engines blood,scikit-learn,ranger,rust,v,odin,kova
```

Add `--force-data` to regenerate the ~1.4 GB scaling inputs. Use `--skip-build` to reuse existing binaries. Native runners are built by `benchmarks/native_runners.py` unless `--skip-build` is passed. Subset runs use separate `*_subset_*` directories and do not overwrite the full reports.

Regenerate the three charts from the latest seven-engine result JSON files:

```sh
uv run python -m benchmarks.visualize
```

This writes `results/figures/main_comparison.png`, `results/figures/scaling_overview.png`, and `results/figures/worker_speedup.png`. The Markdown reports keep their numeric tables as the accessible data-table alternative to the charts.

## Caveats

- Every benchmark cell is a median of 7 trials with rotated engine order; timings can still move with CPU frequency, cache state, and scheduling noise.
- Peak RSS is whole-process memory. It includes the runtime and loaded input data, not just the model.
- R's elapsed timer has millisecond resolution, so very short ranger times are rounded.
- scikit-learn uses float32 copies for tree building internally. Blood, ranger, Rust, V, Odin, and Kova use float64.
- Each library engine has its own random stream. Blood, Rust, V, Odin, and Kova use the same SplitMix64 algorithm and produce identical predictions in the matching worker mode. Parallel modes use per-tree seeds, so their predictions differ slightly from single-thread runs.
- All native ports use stable radix sorting on precomputed keys and compact tree nodes. V additionally uses raw-pointer accesses in hot loops to avoid per-element bounds-check helper calls; Kova keeps runtime checks enabled in release builds. These implementation details affect timing while preserving identical trees.
- V's regression path requires `-ffp-contract=off` for exact Blood parity.
- The scaling dataset is synthetic classification only. It does not cover regression, categorical features, missing values, or other thread counts.
- Rerun on the target machine before using these numbers for deployment decisions.
