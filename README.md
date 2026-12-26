# Blood Forest

A native [Blood](https://github.com/anomalyco/blood) implementation of random forests for dense numeric classification and regression.

The project includes:

- A reusable Blood library for CART trees and random forests.
- A native benchmark runner.
- Correctness tests.
- A reproducible comparison against Python scikit-learn and R `ranger`.
- A project Blood language skill.

The project pins Blood compiler **0.0.23** in `package.blood`.

## What is in this repository

| Path | Purpose |
|---|---|
| `lib.blood` | Random forest library: fitting, prediction, OOB estimates, validation, parallel APIs |
| `main.blood` | Native benchmark runner with TSV and binary float64 input |
| `forest_tests.blood` | 13 library tests |
| `benchmarks/` | Data preparation, engine runners, and comparison scripts |
| `data/` | UCI CSV files and data notes |
| `results/latest/` | Main comparison, single-thread |
| `results/latest_mt/` | Main comparison, 8 threads |
| `results/scaling/` | 100-column scaling, single-thread |
| `results/scaling_mt/` | 100-column scaling, 8 threads |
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

The benchmark harness also checks two tie-free single-tree fixtures. Blood, scikit-learn, and ranger must agree exactly on those fixtures. Real-data single trees are reported as agreement because equal-quality splits can be chosen in different orders.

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

## Summary of findings

- Blood is fastest on large-data fit and inference, both with one thread and with 8 threads.
- Blood uses the least memory in every scaling run.
- At 1M rows, Blood peak RSS is close to the raw input size: 879.4 MiB with one thread and 928.9 MiB with 8 threads, against a 762.9 MiB feature matrix.
- On small datasets, ranger is still slightly faster on fit for synthetic classification and Concrete in single-thread mode.
- With 8 threads, Blood is fastest on fit for all four core forests.
- Test-set quality is close across Blood, scikit-learn, and ranger. Differences are small and expected because each engine uses its own random stream.
- Parallelism gives a large speedup at 1M rows: about 2.9× faster fit and 1.8× faster inference, with about 6% more peak memory.
- Single-thread Blood results match the pre-optimization implementation exactly on the checked datasets.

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
```

Use `--skip-build` to reuse the existing release runner.

Outputs:

- `results/latest/report.md`, `summary.csv`, `results.json`
- `results/latest_mt/report.md`, `summary.csv`, `results.json`
- `results/scaling/report.md`, `summary.csv`, `results.json`
- `results/scaling_mt/report.md`, `summary.csv`, `results.json`

Raw per-engine outputs and logs are under `benchmarks/work/`.

## Caveats

- Each configuration is a single run. Timings can move with CPU frequency, cache state, and scheduling noise.
- Peak RSS is whole-process memory. It includes the runtime and loaded input data, not just the model.
- R's elapsed timer has millisecond resolution, so very short ranger times are rounded.
- scikit-learn uses float32 copies for tree building internally. Blood and ranger use float64.
- Each engine has its own random stream. The same seed does not produce the same bootstrap samples or feature draws across engines.
- Parallel Blood uses per-tree seeds, so its predictions differ slightly from single-thread Blood.
- The scaling dataset is synthetic classification only. It does not cover regression, categorical features, missing values, or other thread counts.
- Rerun on the target machine before using these numbers for deployment decisions.
