# Scaling random forests to 1 million rows × 100 columns

Generated 2026-12-26 10:43 UTC on macOS-27.3.1-arm64-arm-64bit (Apple M1, 8.0 GiB).

## Setup

This suite measures how Blood, scikit-learn and ranger scale when only the training row count changes. All rows have **100 numeric columns**. Every engine receives the same little-endian float64 matrix files, shares the same **100,000-row held-out test set**, and uses identical forest settings on one worker thread.

### Synthetic data

Each of the 100 features is an independent standard-normal draw. The binary label comes from a fixed nonlinear logit over the first 10 (informative) features: `x[:10] @ w + 0.75*x0*x1 - 0.5*x2^2 + N(0, 0.75) > 0`, with weights drawn once from seed 314. Training files use seed 2026; the shared test file uses seed 2027. The remaining 90 columns are noise. Data is generated in 10,000-row chunks, so generation memory does not dominate this machine.

| Dataset | Training rows | Columns | Feature file (MiB) | Class 1 fraction |
|---|---|---|---|---|
| rows_10k | 10,000 | 100 | 7.6 | 0.4044 |
| rows_100k | 100,000 | 100 | 76.3 | 0.4050 |
| rows_500k | 500,000 | 100 | 381.5 | 0.4032 |
| rows_1m | 1,000,000 | 100 | 762.9 | 0.4030 |

Shared test set: 100,000 rows × 100 columns (0.4031 class-1 fraction).

### Fixed forest configuration

| Setting | Value | Notes |
|---|---|---|
| Trees | 8 | first-party, built by each engine |
| Features tried per split | 10 | Blood max_features = sklearn max_features = ranger mtry |
| Max depth | 8 | 8 splits from root to leaf at most |
| Min samples per leaf | 50 | Blood/sklearn min_samples_leaf; ranger min.bucket |
| Min samples to split | 2 | mapped to ranger min.node.size = 99 |
| Bootstrap | yes | sample with replacement per tree |
| Sample fraction | 0.10 | per-tree bootstrap draw: 1K, 10K, 50K, 100K rows |
| Seed | 42 | same seed supplied to each engine; RNG streams differ |
| Threads | 1 | Blood single-threaded; sklearn n_jobs=1; ranger num.threads=1 |
| Test rows | 100,000 | identical shared test set for every training size |

The shallow depth, 50-row leaf minimum and 10% bootstrap fraction keep a 1M-row forest executable on an 8 GiB machine and let dataset size be the changing factor. They are deliberate scaling settings, not a tuning exercise; absolute quality is not expected to match the higher-accuracy defaults in the main comparison. ranger uses `probability = TRUE`, Gini splits and `oob.error = FALSE`; scikit-learn uses `oob_score = False`; Blood's binary runner skips OOB computation so all timed fits exclude it.

### Timing and memory boundaries

- **Fit (s)** is only the library `fit` call after the whole training matrix is loaded: Blood `fit_classifier`; scikit-learn `RandomForestClassifier.fit`; ranger `ranger(...)`.
- **Inference (ms)** is only the prediction call on the shared 100K-row test matrix: Blood `predict_proba`; scikit-learn `predict_proba`; ranger `predict`. Both probability and class-label argmax are computed in Python/R/Blood outside the prediction timer after probabilities are returned.
- **Peak RSS (MiB)** is each engine process's maximum resident set measured by `/usr/bin/time`. It includes the runtime and loaded data, so it is whole-process memory, not model-only memory. Blood streams the binary matrix in bounded chunks; scikit-learn uses NumPy `fromfile`; ranger uses `readBin` and a transpose. Loading time is excluded from fit timings but included in peak RSS.
- **One run per cell**; no confidence intervals. Timings are single-threaded.

## Results

`fit s` is training time in seconds; `infer ms` is prediction time on the 100K-row test set in milliseconds.

| Training rows | Engine | Fit (s) | Infer (ms) | Accuracy | Log loss |
|---|---|---|---|---|---|
| 10000 | blood | 0.009 | 33.93 | 0.6907 | 0.5945 |
| 10000 | scikit-learn | 0.026 | 34.17 | 0.7115 | 0.5808 |
| 10000 | ranger | 0.083 | 952.00 | 0.5969 | 0.6708 |
| 100000 | blood | 0.141 | 33.00 | 0.7737 | 0.5219 |
| 100000 | scikit-learn | 0.412 | 44.60 | 0.7687 | 0.5367 |
| 100000 | ranger | 1.130 | 906.00 | 0.7229 | 0.5611 |
| 500000 | blood | 0.890 | 28.74 | 0.7751 | 0.5245 |
| 500000 | scikit-learn | 2.704 | 50.14 | 0.7774 | 0.5254 |
| 500000 | ranger | 6.233 | 953.00 | 0.7598 | 0.5414 |
| 1000000 | blood | 2.017 | 28.86 | 0.7773 | 0.5183 |
| 1000000 | scikit-learn | 6.368 | 46.23 | 0.7712 | 0.5345 |
| 1000000 | ranger | 15.906 | 938.00 | 0.7734 | 0.5278 |

### Fit time matrix (seconds)

| Training rows | Blood | scikit-learn | ranger |
|---|---|---|---|
| 10,000 | 0.009 | 0.026 | 0.083 |
| 100,000 | 0.141 | 0.412 | 1.130 |
| 500,000 | 0.890 | 2.704 | 6.233 |
| 1,000,000 | 2.017 | 6.368 | 15.906 |

### Inference time matrix (milliseconds, shared 100K-row test)

| Training rows | Blood | scikit-learn | ranger |
|---|---|---|---|
| 10,000 | 33.93 | 34.17 | 952.00 |
| 100,000 | 33.00 | 44.60 | 906.00 |
| 500,000 | 28.74 | 50.14 | 953.00 |
| 1,000,000 | 28.86 | 46.23 | 938.00 |

### Peak process RSS matrix (MiB)

| Training rows | Input feature file (MiB) | Blood | scikit-learn | ranger |
|---|---|---|---|---|
| 10,000 | 7.6 | 97.3 | 280.5 | 651.7 |
| 100,000 | 76.3 | 167.4 | 351.8 | 802.0 |
| 500,000 | 381.5 | 476.6 | 883.8 | 1973.7 |
| 1,000,000 | 762.9 | 879.4 | 1498.7 | 2202.6 |

### Held-out label agreement

| Dataset | Blood vs sklearn | Blood vs ranger | sklearn vs ranger |
|---|---|---|---|
| rows_10k | 0.8177 | 0.8488 | 0.8209 |
| rows_100k | 0.8348 | 0.8028 | 0.7878 |
| rows_500k | 0.8356 | 0.8448 | 0.8383 |
| rows_1m | 0.8563 | 0.8608 | 0.8508 |

Agreement is measured on the shared test labels. Forests with independent RNG streams are not expected to make identical predictions, so this is a diagnostic, not a pass/fail criterion.

### Scaling summary

- **blood:** fit 0.009 s → 2.017 s (228.5×); inference 33.93 ms → 28.86 ms (0.9×); peak RSS 97 → 879 MiB.
- **scikit-learn:** fit 0.026 s → 6.368 s (247.6×); inference 34.17 ms → 46.23 ms (1.4×); peak RSS 280 → 1499 MiB.
- **ranger:** fit 0.083 s → 15.906 s (191.6×); inference 952.00 ms → 938.00 ms (1.0×); peak RSS 652 → 2203 MiB.

- **10,000 rows:** fastest fit blood (0.009 s), fastest inference blood (33.93 ms), lowest peak RSS blood (97.3 MiB), highest accuracy scikit-learn (0.7115).
- **100,000 rows:** fastest fit blood (0.141 s), fastest inference blood (33.00 ms), lowest peak RSS blood (167.4 MiB), highest accuracy blood (0.7737).
- **500,000 rows:** fastest fit blood (0.890 s), fastest inference blood (28.74 ms), lowest peak RSS blood (476.6 MiB), highest accuracy scikit-learn (0.7774).
- **1,000,000 rows:** fastest fit blood (2.017 s), fastest inference blood (28.86 ms), lowest peak RSS blood (879.4 MiB), highest accuracy blood (0.7773).

## Caveats

- Fit time here depends on the sampled training rows per tree. With `sample_fraction = 0.10`, the per-tree bootstrap sample grows 1K → 100K rows across the four sizes. Predictions always run on the fixed 100K-row test set, so inference time mostly reflects tree structure growth (depth 8, more leaves), not test-set growth.
- Peak RSS is dominated by holding the input matrix. The 1M-row feature matrix alone is 762.9 MiB; process runtimes, copies and engine loaders add overhead. This is not an isolated model-object memory measurement.
- scikit-learn uses float32 copies for tree building internally; Blood and ranger use float64. Separate RNG streams mean bootstrap samples and feature draws differ between engines even with the same seed.
- These numbers come from a single run on an 8 GiB Apple M1. R's elapsed timer is millisecond-resolution, and asynchronous page-cache state can affect wall-clock values. Rerun on the target hardware before drawing deployment conclusions.
- The DGP is synthetic classification only; these numbers do not cover regression, categorical features, missing values or multi-threaded execution.

## Reproduce

```sh
uv run python -m benchmarks.run_scaling --force-data
```

This regenerates the ~1.4 GB binary inputs under `benchmarks/work/scaling/data/`, builds the Blood release runner, runs every engine on every size, and rewrites `results/scaling/report.md`, `summary.csv` and `results.json`.
