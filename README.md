# Blood Forest

A native [Blood](https://github.com/anomalyco/blood) implementation of random forests for dense numeric classification and regression.

The project includes:

- A reusable Blood library for CART trees and random forests.
- A native benchmark runner.
- Correctness tests.
- A reproducible comparison against Python scikit-learn and R `ranger`.
- Native V, Rust, and Odin runners for multi-language benchmarking.
- A project Blood language skill.

The project pins Blood compiler **0.0.23** in `package.blood`.

## What is in this repository

| Path | Purpose |
|---|---|
| `lib.blood` | Random forest library: fitting, prediction, OOB estimates, validation, parallel APIs |
| `main.blood` | Native benchmark runner with TSV and binary float64 input |
| `forest_tests.blood` | 13 library tests |
| `benchmarks/` | Data preparation, engine runners, and comparison scripts |
| `benchmarks/native/` | Native Rust, V, and Odin random forest runners |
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

All 13 tests pass. `blood check`, `blood lint`, and the release build are clean.

Native language runners can be built with:

```sh
cargo build --release --manifest-path benchmarks/native/rust_rf/Cargo.toml
cp benchmarks/native/rust_rf/target/release/rf_runner_rust bin/rf_runner_rust

v -prod -cflags '-ffp-contract=off' \
  -o bin/rf_runner_v benchmarks/native/v_rf/rf_runner.v

~/.local/share/odin/odin build benchmarks/native/odin_rf \
  -o:speed -out:bin/rf_runner_odin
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

The benchmark harness also checks two tie-free single-tree fixtures. Blood, scikit-learn, and ranger must agree exactly on those fixtures. Real-data single trees are reported as agreement because equal-quality splits can be chosen in different orders. The native V, Rust, and Odin ports match Blood exactly on the parity fixtures and on the checked classification/regression runs, in both single-thread and 8-thread modes.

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
| Rust | rustc 1.103.0-nightly (087137af9 2026-12-26) |
| V | 0.5.2 |
| Odin | dev-2026-12-nightly:0cb00f8 |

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

- **Fit time** measures only the library fit call after input loading.
- **Inference time** measures only the prediction call on the test set.
- Blood and the native V/Rust/Odin runners include input validation inside their timed fit and prediction calls.
- **Peak RSS** is whole-process memory from `/usr/bin/time`. It includes the runtime and loaded input data, not just the model.
- Data loading and parsing are outside fit and predict timers, but inside peak RSS.
- Results are single runs per cell. There are no confidence intervals.
- Single-thread runs use one worker thread for all engines.
- All-core runs use 8 worker threads for all engines.

## Main comparison: single-thread

### Core forests

| Experiment | Engine | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---:|---:|---:|
| Wine, 200 trees | Blood | **6.42** | **0.25** | **2.5** |
| Wine, 200 trees | scikit-learn | 95.21 | 5.07 | 120.0 |
| Wine, 200 trees | ranger | 9 | 3 | 202.4 |
| Synthetic classification, 100 trees | Blood | 85.74 | **3.16** | **6.7** |
| Synthetic classification, 100 trees | scikit-learn | 150.45 | 5.36 | 124.1 |
| Synthetic classification, 100 trees | ranger | **76** | 9 | 213.6 |
| Concrete, 200 trees | Blood | 109.22 | **5.85** | **16.8** |
| Concrete, 200 trees | scikit-learn | 177.09 | 10.78 | 138.1 |
| Concrete, 200 trees | ranger | **91** | 10 | 225.8 |
| Synthetic regression, 100 trees | Blood | **117.74** | **5.40** | **14.5** |
| Synthetic regression, 100 trees | scikit-learn | 149.55 | 7.49 | 134.1 |
| Synthetic regression, 100 trees | ranger | 126 | 9 | 225.7 |

### Test-set quality

| Experiment | Metric | Blood | scikit-learn | ranger |
|---|---|---:|---:|---:|
| Wine | Accuracy | 1.0000 | 1.0000 | 1.0000 |
| Wine | Log loss | 0.1317 | 0.1350 | 0.1375 |
| Synthetic classification | Accuracy | 0.8875 | 0.8925 | 0.8925 |
| Synthetic classification | Log loss | 0.3835 | 0.3616 | 0.3650 |
| Concrete | RMSE | 5.379 | 5.350 | 5.275 |
| Concrete | R² | 0.8932 | 0.8943 | 0.8973 |
| Synthetic regression | RMSE | 32.340 | 32.543 | 31.491 |
| Synthetic regression | R² | 0.9052 | 0.9040 | 0.9101 |

Quality is close across engines. Differences come from different random streams and from equally good splits that can be chosen in different orders.

### Tree-count scaling on synthetic classification

| Trees | Engine | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---:|---|---:|---:|---:|
| 10 | Blood | **8.57** | **0.27** | **3.7** |
| 10 | scikit-learn | 16.73 | 0.68 | 119.5 |
| 10 | ranger | 12 | 2 | 201.6 |
| 50 | Blood | 42.98 | **1.51** | **5.0** |
| 50 | scikit-learn | 76.84 | 2.79 | 121.0 |
| 50 | ranger | **41** | 6 | 207.2 |

### Main single-thread findings

- Blood has the lowest peak RSS in every main comparison experiment.
- Blood is fastest on prediction in every main comparison experiment.
- Blood is fastest on fit for Wine and synthetic regression.
- ranger is slightly faster on fit for synthetic classification and Concrete.
- scikit-learn is slower than Blood on fit in all four core forests.
- Test-set quality is close across all three engines.

## Large-data scaling: single-thread

### Fit time (seconds, lower is better)

| Training rows | Input feature file (MiB) | Blood | scikit-learn | ranger |
|---:|---:|---:|---:|---:|
| 10,000 | 7.6 | **0.009** | 0.026 | 0.083 |
| 100,000 | 76.3 | **0.141** | 0.412 | 1.130 |
| 500,000 | 381.5 | **0.890** | 2.704 | 6.233 |
| 1,000,000 | 762.9 | **2.017** | 6.368 | 15.906 |

### Inference time on the shared 100,000-row test set (ms, lower is better)

| Training rows | Blood | scikit-learn | ranger |
|---:|---:|---:|---:|
| 10,000 | **33.93** | 34.17 | 952 |
| 100,000 | **33.00** | 44.60 | 906 |
| 500,000 | **28.74** | 50.14 | 953 |
| 1,000,000 | **28.86** | 46.23 | 938 |

### Peak process RSS (MiB, lower is better)

| Training rows | Blood | scikit-learn | ranger |
|---:|---:|---:|---:|
| 10,000 | **97.3** | 280.5 | 651.7 |
| 100,000 | **167.4** | 351.8 | 802.0 |
| 500,000 | **476.6** | 883.8 | 1973.7 |
| 1,000,000 | **879.4** | 1498.7 | 2202.6 |

### Single-thread scaling findings

- Blood is fastest on fit at every training size.
- Blood is fastest on inference at every training size.
- Blood has the lowest peak RSS at every training size.
- At 1M rows, Blood fits in **2.02 s**, compared with **6.37 s** for scikit-learn and **15.91 s** for ranger.
- At 1M rows, Blood predicts 100K test rows in **28.86 ms**, compared with **46.23 ms** for scikit-learn and **938 ms** for ranger.
- At 1M rows, Blood peak RSS is **879.4 MiB**. The input feature matrix alone is 762.9 MiB.
- Held-out accuracy at 1M rows is about **0.77** for all three engines.

## All-core results: 8 threads

The benchmark harness sets the same worker count for all engines:

- Blood: `BLOOD_THREADS` and the runner thread argument
- scikit-learn: `n_jobs`
- ranger: `num.threads`

### Scaling: fit time (seconds, lower is better)

| Training rows | Blood | scikit-learn | ranger |
|---:|---:|---:|---:|
| 10,000 | **0.003** | 0.035 | 0.074 |
| 100,000 | **0.042** | 0.131 | 0.949 |
| 500,000 | **0.290** | 0.757 | 5.051 |
| 1,000,000 | **0.694** | 1.703 | 12.977 |

### Scaling: inference time on the shared 100K-row test set (ms, lower is better)

| Training rows | Blood | scikit-learn | ranger |
|---:|---:|---:|---:|
| 10,000 | **14.62** | 19.45 | 979 |
| 100,000 | **14.88** | 23.32 | 942 |
| 500,000 | **14.24** | 23.41 | 959 |
| 1,000,000 | **16.33** | 27.71 | 961 |

### Scaling: peak process RSS (MiB, lower is better)

| Training rows | Blood | scikit-learn | ranger |
|---:|---:|---:|---:|
| 10,000 | **101.3** | 288.3 | 650.3 |
| 100,000 | **173.8** | 390.1 | 817.5 |
| 500,000 | **504.2** | 1049.8 | 2602.7 |
| 1,000,000 | **928.9** | 1900.4 | 2436.2 |

### All-core scaling findings

- Blood is fastest on fit at every training size.
- Blood is fastest on inference at every training size.
- Blood has the lowest peak RSS at every training size.
- At 1M rows, Blood fits in **0.694 s**, compared with **1.703 s** for scikit-learn and **12.977 s** for ranger.
- At 1M rows, Blood predicts 100K test rows in **16.33 ms**, compared with **27.71 ms** for scikit-learn and **961 ms** for ranger.
- At 1M rows, Blood peak RSS is **928.9 MiB**.

### Effect of using 8 threads for Blood

At 1M rows:

| Metric | 1 thread | 8 threads | Change |
|---|---:|---:|---:|
| Fit time | 2.017 s | 0.694 s | about 2.9× faster |
| Inference time | 28.86 ms | 16.33 ms | about 1.8× faster |
| Peak RSS | 879.4 MiB | 928.9 MiB | about 6% more memory |

Parallel Blood uses deterministic per-tree seeds derived from the configured seed and tree index. Results are reproducible across runs, but they differ slightly from the single-thread RNG stream. Held-out quality remains close.

### Main comparison: 8 threads

| Experiment | Engine | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---:|---:|---:|
| Wine, 200 trees | Blood | **1.58** | **0.27** | **3.8** |
| Wine, 200 trees | scikit-learn | 130.20 | 16.41 | 120.7 |
| Wine, 200 trees | ranger | 6 | 3 | 202.5 |
| Synthetic classification, 100 trees | Blood | **17.12** | **3.22** | **9.2** |
| Synthetic classification, 100 trees | scikit-learn | 88.60 | 16.43 | 125.4 |
| Synthetic classification, 100 trees | ranger | 25 | 5 | 214.0 |
| Concrete, 200 trees | Blood | **20.27** | 6.23 | **20.0** |
| Concrete, 200 trees | scikit-learn | 117.37 | 14.18 | 139.1 |
| Concrete, 200 trees | ranger | 28 | **4** | 225.7 |
| Synthetic regression, 100 trees | Blood | **24.39** | 5.44 | **18.9** |
| Synthetic regression, 100 trees | scikit-learn | 69.04 | 16.49 | 136.6 |
| Synthetic regression, 100 trees | ranger | 34 | **5** | 228.5 |

All-core main findings:

- Blood is fastest on fit for all four core forests.
- Blood is fastest on prediction for Wine and synthetic classification.
- Blood and ranger are close on prediction for Concrete and synthetic regression.
- Blood has the lowest peak RSS in all four experiments.
- scikit-learn prediction is slower on small test sets with 8 workers because parallel overhead is larger than the work.

## Multi-language comparison: V, Rust, and Odin

Native V, Rust, and Odin runners port the same exact forest algorithm as Blood: same SplitMix64 bootstrap draws, feature shuffles, split rules, tie-breaking, thresholds, and parallel per-tree seeds. They match Blood exactly on the parity fixtures and on the checked classification and regression runs, in both single-thread and 8-thread modes.

Toolchains and build flags:

- Rust: rustc 1.103.0-nightly, `cargo build --release`
- V: V 0.5.2, `v -prod -cflags '-ffp-contract=off'`
- Odin: dev-2026-12-nightly, `odin build -o:speed`

Scaling results below are medians of **7 trials** with rotated engine order. Minimum and maximum values for each cell are in `results/scaling_lang*/results.json` and the report spread table.

### Multi-language scaling: 1 thread

**Fit time (seconds, median, lower is better)**

| Training rows | Blood | Rust | V | Odin | scikit-learn | ranger |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.010 | **0.009** | 0.034 | 0.014 | 0.027 | 0.085 |
| 100,000 | **0.148** | 0.166 | 0.664 | 0.213 | 0.418 | 1.160 |
| 500,000 | **0.960** | 1.098 | 4.495 | 1.417 | 3.004 | 7.652 |
| 1,000,000 | **2.147** | 2.467 | 9.794 | 3.204 | 6.661 | 18.013 |

**Inference time on the shared 100K-row test set (ms, median, lower is better)**

| Training rows | Blood | Rust | V | Odin | scikit-learn | ranger |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 36.23 | 35.05 | 37.29 | 37.57 | **33.75** | 982 |
| 100,000 | 35.22 | **34.18** | 36.61 | 36.21 | 43.91 | 931 |
| 500,000 | 31.02 | **27.85** | 31.11 | 31.88 | 49.12 | 1047 |
| 1,000,000 | 29.33 | **26.73** | 30.75 | 30.49 | 65.00 | 975 |

**Peak process RSS (MiB, median, lower is better)**

| Training rows | Blood | Rust | V | Odin | scikit-learn | ranger |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 97.5 | **93.4** | 129.2 | 98.5 | 280.4 | 651.8 |
| 100,000 | 167.7 | **163.6** | 223.5 | 177.2 | 351.6 | 802.0 |
| 500,000 | 477.1 | **475.0** | 611.0 | 518.3 | 883.9 | 1675.0 |
| 1,000,000 | 879.9 | **864.1** | 1090.2 | 939.9 | 1426.3 | 2171.5 |

### Multi-language scaling: 8 threads

**Fit time (seconds, median, lower is better)**

| Training rows | Blood | Rust | V | Odin | scikit-learn | ranger |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | **0.003** | **0.003** | 0.008 | 0.004 | 0.023 | 0.075 |
| 100,000 | 0.045 | **0.042** | 0.154 | 0.055 | 0.126 | 0.975 |
| 500,000 | **0.296** | 0.306 | 0.951 | 0.382 | 0.778 | 5.980 |
| 1,000,000 | 0.774 | **0.616** | 2.073 | 0.921 | 1.946 | 12.696 |

**Inference time on the shared 100K-row test set (ms, median, lower is better)**

| Training rows | Blood | Rust | V | Odin | scikit-learn | ranger |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 16.23 | **10.43** | 13.05 | 16.30 | 23.35 | 1019 |
| 100,000 | 15.90 | **10.99** | 14.65 | 16.58 | 22.71 | 951 |
| 500,000 | 15.29 | **10.29** | 13.09 | 15.71 | 22.19 | 991 |
| 1,000,000 | 15.93 | **9.17** | 12.65 | 15.45 | 45.06 | 986 |

**Peak process RSS (MiB, median, lower is better)**

| Training rows | Blood | Rust | V | Odin | scikit-learn | ranger |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 101.4 | **94.8** | 129.3 | 98.6 | 286.5 | 650.3 |
| 100,000 | 174.2 | **164.7** | 225.2 | 178.1 | 390.1 | 796.9 |
| 500,000 | 502.5 | **480.6** | 621.6 | 523.6 | 1065.2 | 1528.9 |
| 1,000,000 | 931.6 | **879.0** | 1109.9 | 950.7 | 1578.7 | 2122.2 |

### Multi-language findings

- **Blood** is fastest on single-thread scaling fit from 100K rows upward; Rust is fastest at 10K rows by a small margin. Blood stays competitive with Rust and Odin on inference and memory.
- **Rust** is the strongest overall native port in the 8-thread scaling runs: fastest fit at 100K and 1M rows, fastest inference at every size, and lowest peak RSS at every size.
- **Odin** is close to Blood and Rust in fit time and memory. Its 8-thread inference is competitive with Blood and slower than Rust.
- **V** is the slowest fit implementation in these runs: 9.79 s single-thread and 2.07 s with 8 threads at 1M rows. Its inference time and memory are closer to the other native ports.
- All four native implementations (Blood, Rust, V, Odin) produce identical predictions and quality metrics where the same RNG stream and algorithm are used.
- V is especially sensitive to floating-point contraction in the regression path; `-ffp-contract=off` is required for exact Blood parity.

### Multi-language main comparison

**Fit time (ms, single-thread, lower is better)**

| Experiment | Blood | Rust | V | Odin | scikit-learn | ranger |
|---|---:|---:|---:|---:|---:|---:|
| Wine, 200 trees | 6.62 | **6.04** | 17.92 | 6.76 | 97.82 | 9 |
| Synthetic classification, 100 trees | 86.71 | **80.05** | 267.27 | 107.56 | 153.59 | 83 |
| Concrete, 200 trees | 110.43 | 117.63 | 363.03 | 132.35 | 178.94 | **91** |
| Synthetic regression, 100 trees | 119.76 | **110.61** | 314.80 | 136.42 | 150.48 | 127 |

**Fit time (ms, 8 threads, lower is better)**

| Experiment | Blood | Rust | V | Odin | scikit-learn | ranger |
|---|---:|---:|---:|---:|---:|---:|
| Wine, 200 trees | 1.73 | **1.49** | 5.81 | 1.67 | 121.37 | 6 |
| Synthetic classification, 100 trees | 19.87 | **16.64** | 59.31 | 26.43 | 95.96 | 23 |
| Concrete, 200 trees | **24.88** | 24.89 | 77.62 | 28.44 | 107.42 | 26 |
| Synthetic regression, 100 trees | **26.43** | 26.70 | 67.80 | 30.49 | 77.56 | 36 |

Prediction times on these small test sets are all under 0.4 ms for Wine and about 3–9 ms for the larger synthetic/Concrete sets. Blood, Rust, V, and Odin have nearly identical prediction times because they use the same tree structures and row traversal; scikit-learn and ranger include their own prediction overhead.

## Summary of findings

- Against scikit-learn and ranger, Blood is fastest on large-data fit and inference with one thread and with 8 threads.
- Across all six engines on single-thread scaling, Blood is fastest on fit from 100K rows upward; Rust is fastest at 10K rows by a small margin.
- Rust is the strongest native port in the 8-thread scaling runs: fastest fit at 100K and 1M rows, fastest inference at every size, and lowest peak RSS at every size.
- Blood uses less memory than scikit-learn and ranger in every scaling run. Rust uses slightly less than Blood; V uses more.
- At 1M rows, Blood peak RSS is 879.9 MiB with one thread and 931.6 MiB with 8 threads, against a 762.9 MiB feature matrix.
- On small single-thread datasets, ranger is slightly faster than Blood on fit for synthetic classification and Concrete, but Rust is fastest overall for Wine, synthetic classification, and synthetic regression. ranger is fastest overall on Concrete.
- With 8 threads, Blood is fastest on fit for Concrete and synthetic regression; Rust is fastest for Wine and synthetic classification.
- Test-set quality is close across Blood, scikit-learn, and ranger. Blood, Rust, V, and Odin produce identical predictions and quality metrics when given the same algorithm and RNG stream.
- Parallelism gives Blood a large speedup at 1M rows: about 2.9× faster fit and 1.8× faster inference, with about 6% more peak memory.
- Single-thread Blood results match the pre-optimization implementation exactly on the checked datasets.
- V is the slowest native fit implementation in these benchmarks. Odin is close to Blood and Rust in fit time and memory.

## Reproduce the benchmarks

```sh
uv sync --python 3.12

# Main comparison, single-thread
uv run python -m benchmarks.run_benchmarks

# Main comparison, 8 threads
uv run python -m benchmarks.run_benchmarks --threads 8

# 100-column scaling, single-thread
uv run python -m benchmarks.run_scaling --force-data

# 100-column scaling, 8 threads
uv run python -m benchmarks.run_scaling --force-data --threads 8

# Multi-language main comparison, single-thread
uv run python -m benchmarks.run_benchmarks \
  --engines blood,scikit-learn,ranger,rust,v,odin

# Multi-language main comparison, 8 threads
uv run python -m benchmarks.run_benchmarks --threads 8 \
  --engines blood,scikit-learn,ranger,rust,v,odin

# Multi-language scaling, 7 trials, single-thread
uv run python -m benchmarks.run_scaling --threads 1 --trials 7 \
  --engines blood,scikit-learn,ranger,rust,v,odin

# Multi-language scaling, 7 trials, 8 threads
uv run python -m benchmarks.run_scaling --threads 8 --trials 7 \
  --engines blood,scikit-learn,ranger,rust,v,odin
```

Use `--skip-build` to reuse the existing release runner. Native runners are built by `benchmarks/native_runners.py` unless `--skip-build` is passed.

Outputs:

- `results/latest/report.md`, `summary.csv`, `results.json`
- `results/latest_mt/report.md`, `summary.csv`, `results.json`
- `results/scaling/report.md`, `summary.csv`, `results.json`
- `results/scaling_mt/report.md`, `summary.csv`, `results.json`
- `results/latest_lang/report.md`, `summary.csv`, `results.json`
- `results/latest_lang_mt/report.md`, `summary.csv`, `results.json`
- `results/scaling_lang/report.md`, `summary.csv`, `results.json`
- `results/scaling_lang_mt/report.md`, `summary.csv`, `results.json`

Raw per-engine outputs and logs are under `benchmarks/work/`.

## Caveats

- Main comparison results are single runs. Scaling results are medians of 7 trials with rotated engine order; timings can still move with CPU frequency, cache state, and scheduling noise.
- Peak RSS is whole-process memory. It includes the runtime and loaded input data, not just the model.
- R's elapsed timer has millisecond resolution, so very short ranger times are rounded.
- scikit-learn uses float32 copies for tree building internally. Blood, ranger, V, Rust, and Odin use float64.
- Each library engine has its own random stream. The same seed does not produce the same bootstrap samples or feature draws across library engines. Blood, Rust, V, and Odin port the same RNG and tree logic, so their outputs match exactly.
- Parallel Blood, Rust, V, and Odin use per-tree seeds, so their predictions differ slightly from single-thread runs.
- The native ports use comparison sorting for feature observations, while Blood uses a radix-sort path. This is one reason V and Odin fit times differ from Blood even though all four produce the same trees.
- The scaling dataset is synthetic classification only. It does not cover regression, categorical features, missing values, or other thread counts.
- Rerun on the target machine before using these numbers for deployment decisions.
