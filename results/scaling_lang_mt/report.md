# Scaling random forests to 1 million rows × 100 columns

Generated 2026-12-27 07:23 UTC on macOS-27.3.1-arm64-arm-64bit (Apple M1, 8.0 GiB).

## Setup

This suite measures how the selected engines scale when only the training row count changes. All rows have **100 numeric columns**. Every engine receives the same little-endian float64 matrix files, shares the same **100,000-row held-out test set**, and uses identical forest settings on 8 worker threads. The native Rust, V, Odin, and Kova runners port the same exact forest algorithm; they accept the same binary inputs, include the same feature validation in their timed fit/predict calls, and write the same timing and prediction files.

### Engine versions

| Engine | Version |
|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) |
| scikit-learn | 1.10.0 |
| ranger | 0.18.0 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) |
| v | V 0.5.2 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 |
| kova | kova 0.2.0 (commit d5fbf30f0f47) |

Native build flags: Rust `cargo build --release`; V `-prod -cflags '-ffp-contract=off'`; Odin `-o:speed`; Kova `kova build --release` with runtime checks enabled.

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
| Features tried per split | 10 | Blood/Rust/V/Odin/Kova max_features = sklearn max_features = ranger mtry |
| Max depth | 8 | 8 splits from root to leaf at most |
| Min samples per leaf | 50 | Blood/Rust/V/Odin/Kova/sklearn min_samples_leaf; ranger min.bucket |
| Min samples to split | 2 | mapped to ranger min.node.size = 99 |
| Bootstrap | yes | sample with replacement per tree |
| Sample fraction | 0.10 | per-tree bootstrap draw: 1K, 10K, 50K, 100K rows |
| Seed | 42 | same seed supplied to each engine; RNG streams differ |
| Threads | 8 | Blood, native runners, sklearn n_jobs and ranger num.threads = 8 |
| Test rows | 100,000 | identical shared test set for every training size |

The shallow depth, 50-row leaf minimum and 10% bootstrap fraction keep a 1M-row forest executable on an 8 GiB machine and let dataset size be the changing factor. They are deliberate scaling settings, not a tuning exercise; absolute quality is not expected to match the higher-accuracy defaults in the main comparison. ranger uses `probability = TRUE`, Gini splits and `oob.error = FALSE`; scikit-learn uses `oob_score = False`; Blood and the native binary runners skip OOB computation so all timed fits exclude it.

### Timing and memory boundaries

- **Fit (s)** is only the library `fit` call after the whole training matrix is loaded: Blood `fit_classifier_parallel`; scikit-learn `RandomForestClassifier.fit`; ranger `ranger(...)`; Rust/V/Odin/Kova native forest fit functions.
- **Inference (ms)** is only the prediction call on the shared 100K-row test matrix: Blood `predict_proba_parallel`; scikit-learn `predict_proba`; ranger `predict`; Rust/V/Odin/Kova native forest prediction functions. Both probability and class-label argmax are computed in Python/R/Blood outside the prediction timer after probabilities are returned.
- **Peak RSS (MiB)** is each engine process's maximum resident set measured by `/usr/bin/time`. It includes the runtime and loaded data, so it is whole-process memory, not model-only memory. Blood and Kova stream the binary matrix in bounded chunks; scikit-learn uses NumPy `fromfile`; ranger uses `readBin` and a transpose. Loading time is excluded from fit timings but included in peak RSS.
- **median of 7 runs per cell**; no confidence intervals. Timings use 8 worker threads.

## Results

`fit s` is training time in seconds; `infer ms` is prediction time on the 100K-row test set in milliseconds.

| Training rows | Engine | Fit (s) | Infer (ms) | Accuracy | Log loss |
|---|---|---|---|---|---|
| 10000 | blood | 0.003 | 14.73 | 0.7007 | 0.5897 |
| 10000 | scikit-learn | 0.024 | 24.42 | 0.7115 | 0.5808 |
| 10000 | ranger | 0.074 | 989.00 | 0.5969 | 0.6708 |
| 10000 | rust | 0.003 | 12.76 | 0.7007 | 0.5897 |
| 10000 | v | 0.006 | 12.53 | 0.7007 | 0.5897 |
| 10000 | odin | 0.004 | 16.17 | 0.7007 | 0.5897 |
| 10000 | kova | 0.004 | 11.14 | 0.7007 | 0.5897 |
| 100000 | blood | 0.044 | 16.12 | 0.7720 | 0.5288 |
| 100000 | scikit-learn | 0.124 | 23.11 | 0.7687 | 0.5367 |
| 100000 | ranger | 0.952 | 939.00 | 0.7229 | 0.5611 |
| 100000 | rust | 0.041 | 15.41 | 0.7720 | 0.5288 |
| 100000 | v | 0.078 | 13.15 | 0.7720 | 0.5288 |
| 100000 | odin | 0.052 | 15.55 | 0.7720 | 0.5288 |
| 100000 | kova | 0.055 | 12.82 | 0.7720 | 0.5288 |
| 500000 | blood | 0.303 | 20.85 | 0.7813 | 0.5104 |
| 500000 | scikit-learn | 0.871 | 26.32 | 0.7774 | 0.5254 |
| 500000 | ranger | 5.142 | 974.00 | 0.7598 | 0.5414 |
| 500000 | rust | 0.279 | 14.54 | 0.7813 | 0.5104 |
| 500000 | v | 0.365 | 16.71 | 0.7813 | 0.5104 |
| 500000 | odin | 0.394 | 24.51 | 0.7813 | 0.5104 |
| 500000 | kova | 0.363 | 18.19 | 0.7813 | 0.5104 |
| 1000000 | blood | 0.746 | 23.50 | 0.7766 | 0.5296 |
| 1000000 | scikit-learn | 2.148 | 27.23 | 0.7712 | 0.5345 |
| 1000000 | ranger | 12.842 | 968.00 | 0.7734 | 0.5278 |
| 1000000 | rust | 0.738 | 17.54 | 0.7766 | 0.5296 |
| 1000000 | v | 0.859 | 18.57 | 0.7766 | 0.5296 |
| 1000000 | odin | 0.952 | 24.15 | 0.7766 | 0.5296 |
| 1000000 | kova | 0.900 | 21.13 | 0.7766 | 0.5296 |

### Fit time matrix (seconds)

| Training rows | blood | scikit-learn | ranger | rust | v | odin | kova |
|---|---|---|---|---|---|---|---|
| 10,000 | 0.003 | 0.024 | 0.074 | 0.003 | 0.006 | 0.004 | 0.004 |
| 100,000 | 0.044 | 0.124 | 0.952 | 0.041 | 0.078 | 0.052 | 0.055 |
| 500,000 | 0.303 | 0.871 | 5.142 | 0.279 | 0.365 | 0.394 | 0.363 |
| 1,000,000 | 0.746 | 2.148 | 12.842 | 0.738 | 0.859 | 0.952 | 0.900 |

### Inference time matrix (milliseconds, shared 100K-row test)

| Training rows | blood | scikit-learn | ranger | rust | v | odin | kova |
|---|---|---|---|---|---|---|---|
| 10,000 | 14.73 | 24.42 | 989.00 | 12.76 | 12.53 | 16.17 | 11.14 |
| 100,000 | 16.12 | 23.11 | 939.00 | 15.41 | 13.15 | 15.55 | 12.82 |
| 500,000 | 20.85 | 26.32 | 974.00 | 14.54 | 16.71 | 24.51 | 18.19 |
| 1,000,000 | 23.50 | 27.23 | 968.00 | 17.54 | 18.57 | 24.15 | 21.13 |

### Peak process RSS matrix (MiB)

| Training rows | Input feature file (MiB) | blood | scikit-learn | ranger | rust | v | odin | kova |
|---|---|---|---|---|---|---|---|---|
| 10,000 | 7.6 | 101.3 | 288.7 | 650.3 | 95.1 | 129.4 | 98.3 | 100.6 |
| 100,000 | 76.3 | 173.7 | 390.5 | 812.9 | 165.6 | 224.2 | 171.5 | 176.5 |
| 500,000 | 381.5 | 503.5 | 1062.5 | 2242.8 | 493.0 | 610.2 | 500.8 | 505.5 |
| 1,000,000 | 762.9 | 932.0 | 1863.5 | 2414.0 | 904.4 | 1088.5 | 910.9 | 916.3 |

### Held-out label agreement

| Dataset | blood vs scikit-learn | blood vs ranger | blood vs rust | blood vs v | blood vs odin | blood vs kova |
|---|---|---|---|---|---|---|
| rows_10k | 0.8214 | 0.8336 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| rows_100k | 0.8311 | 0.7890 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| rows_500k | 0.8441 | 0.8430 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| rows_1m | 0.8602 | 0.8600 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Agreement is measured on the shared test labels. Forests with independent RNG streams are not expected to make identical predictions, so this is a diagnostic, not a pass/fail criterion.

### Scaling summary

- **blood:** fit 0.003 s → 0.746 s (242.9×); inference 14.73 ms → 23.50 ms (1.6×); peak RSS 101 → 932 MiB.
- **scikit-learn:** fit 0.024 s → 2.148 s (89.3×); inference 24.42 ms → 27.23 ms (1.1×); peak RSS 289 → 1863 MiB.
- **ranger:** fit 0.074 s → 12.842 s (173.5×); inference 989.00 ms → 968.00 ms (1.0×); peak RSS 650 → 2414 MiB.
- **rust:** fit 0.003 s → 0.738 s (277.0×); inference 12.76 ms → 17.54 ms (1.4×); peak RSS 95 → 904 MiB.
- **v:** fit 0.006 s → 0.859 s (137.7×); inference 12.53 ms → 18.57 ms (1.5×); peak RSS 129 → 1089 MiB.
- **odin:** fit 0.004 s → 0.952 s (266.4×); inference 16.17 ms → 24.15 ms (1.5×); peak RSS 98 → 911 MiB.
- **kova:** fit 0.004 s → 0.900 s (225.1×); inference 11.14 ms → 21.13 ms (1.9×); peak RSS 101 → 916 MiB.

- **10,000 rows:** fastest fit rust (0.003 s), fastest inference kova (11.14 ms), lowest peak RSS rust (95.1 MiB), highest accuracy scikit-learn (0.7115).
- **100,000 rows:** fastest fit rust (0.041 s), fastest inference kova (12.82 ms), lowest peak RSS rust (165.6 MiB), highest accuracy blood (0.7720).
- **500,000 rows:** fastest fit rust (0.279 s), fastest inference rust (14.54 ms), lowest peak RSS rust (493.0 MiB), highest accuracy blood (0.7813).
- **1,000,000 rows:** fastest fit rust (0.738 s), fastest inference rust (17.54 ms), lowest peak RSS rust (904.4 MiB), highest accuracy blood (0.7766).

### Run-to-run spread at rows_1m (median [min–max])

| Engine | Fit s | Infer ms | Peak RSS MiB |
|---|---|---|---|
| blood | 0.746 [0.729–0.828] | 23.50 [23.09–32.67] | 932.0 [926.8–934.4] |
| scikit-learn | 2.148 [2.026–2.935] | 27.23 [23.27–66.93] | 1863.5 [1186.5–1878.8] |
| ranger | 12.842 [12.577–521.815] | 968.00 [961.00–1162.00] | 2414.0 [2022.5–3025.8] |
| rust | 0.738 [0.694–1.228] | 17.54 [14.72–56.25] | 904.4 [903.4–905.8] |
| v | 0.859 [0.801–1.113] | 18.57 [15.64–22.16] | 1088.5 [1086.1–1088.7] |
| odin | 0.952 [0.925–1.059] | 24.15 [23.08–26.18] | 910.9 [910.9–910.9] |
| kova | 0.900 [0.854–1.135] | 21.13 [19.31–29.80] | 916.3 [916.1–916.7] |

Each cell is the median of the repeated trials; brackets show the minimum and maximum observed values. All per-trial scalar records are kept in each engine's `trial_records` list in the results JSON.

## Caveats

- Fit time here depends on the sampled training rows per tree. With `sample_fraction = 0.10`, the per-tree bootstrap sample grows 1K → 100K rows across the four sizes. Predictions always run on the fixed 100K-row test set, so inference time mostly reflects tree structure growth (depth 8, more leaves), not test-set growth.
- Peak RSS is dominated by holding the input matrix. The 1M-row feature matrix alone is 762.9 MiB; process runtimes, copies and engine loaders add overhead. This is not an isolated model-object memory measurement.
- scikit-learn uses float32 copies for tree building internally; Blood, ranger, V, Rust, Odin, and Kova use float64. Separate RNG streams mean bootstrap samples and feature draws differ between library engines even with the same seed. Blood/Rust/V/Odin/Kova port the same RNG and tree logic, so their predictions can match exactly.
- These numbers are medians of 7 trials on an 8 GiB Apple M1; each engine ran in each position once. R's elapsed timer is millisecond-resolution, and asynchronous page-cache state can affect wall-clock values. Rerun on the target hardware before drawing deployment conclusions.
- The DGP is synthetic classification only; these numbers do not cover regression, categorical features, missing values or execution with other thread counts.

## Reproduce

```sh
uv run python -m benchmarks.run_scaling --force-data --threads 8 --trials 7 --engines blood,scikit-learn,ranger,rust,v,odin,kova
```

This regenerates the ~1.4 GB binary inputs under `benchmarks/work/scaling/data/`, builds the selected runners, runs every engine on every size, and rewrites `results/scaling_lang_mt/report.md`, `summary.csv` and `results.json`.
