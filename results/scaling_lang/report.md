# Scaling random forests to 1 million rows × 100 columns

Generated 2026-12-27 07:14 UTC on macOS-27.3.1-arm64-arm-64bit (Apple M1, 8.0 GiB).

## Setup

This suite measures how the selected engines scale when only the training row count changes. All rows have **100 numeric columns**. Every engine receives the same little-endian float64 matrix files, shares the same **100,000-row held-out test set**, and uses identical forest settings on one worker thread. The native Rust, V, Odin, and Kova runners port the same exact forest algorithm; they accept the same binary inputs, include the same feature validation in their timed fit/predict calls, and write the same timing and prediction files.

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
| Threads | 1 | Blood, native runners, sklearn n_jobs and ranger num.threads = 1 |
| Test rows | 100,000 | identical shared test set for every training size |

The shallow depth, 50-row leaf minimum and 10% bootstrap fraction keep a 1M-row forest executable on an 8 GiB machine and let dataset size be the changing factor. They are deliberate scaling settings, not a tuning exercise; absolute quality is not expected to match the higher-accuracy defaults in the main comparison. ranger uses `probability = TRUE`, Gini splits and `oob.error = FALSE`; scikit-learn uses `oob_score = False`; Blood and the native binary runners skip OOB computation so all timed fits exclude it.

### Timing and memory boundaries

- **Fit (s)** is only the library `fit` call after the whole training matrix is loaded: Blood `fit_classifier`; scikit-learn `RandomForestClassifier.fit`; ranger `ranger(...)`; Rust/V/Odin/Kova native forest fit functions.
- **Inference (ms)** is only the prediction call on the shared 100K-row test matrix: Blood `predict_proba`; scikit-learn `predict_proba`; ranger `predict`; Rust/V/Odin/Kova native forest prediction functions. Both probability and class-label argmax are computed in Python/R/Blood outside the prediction timer after probabilities are returned.
- **Peak RSS (MiB)** is each engine process's maximum resident set measured by `/usr/bin/time`. It includes the runtime and loaded data, so it is whole-process memory, not model-only memory. Blood and Kova stream the binary matrix in bounded chunks; scikit-learn uses NumPy `fromfile`; ranger uses `readBin` and a transpose. Loading time is excluded from fit timings but included in peak RSS.
- **median of 7 runs per cell**; no confidence intervals. Timings use one worker thread.

## Results

`fit s` is training time in seconds; `infer ms` is prediction time on the 100K-row test set in milliseconds.

| Training rows | Engine | Fit (s) | Infer (ms) | Accuracy | Log loss |
|---|---|---|---|---|---|
| 10000 | blood | 0.009 | 35.47 | 0.6907 | 0.5945 |
| 10000 | scikit-learn | 0.026 | 33.65 | 0.7115 | 0.5808 |
| 10000 | ranger | 0.083 | 963.00 | 0.5969 | 0.6708 |
| 10000 | rust | 0.009 | 35.31 | 0.6907 | 0.5945 |
| 10000 | v | 0.027 | 36.80 | 0.6907 | 0.5945 |
| 10000 | odin | 0.012 | 36.89 | 0.6907 | 0.5945 |
| 10000 | kova | 0.015 | 37.20 | 0.6907 | 0.5945 |
| 100000 | blood | 0.144 | 34.70 | 0.7737 | 0.5219 |
| 100000 | scikit-learn | 0.413 | 43.73 | 0.7687 | 0.5367 |
| 100000 | ranger | 1.139 | 923.00 | 0.7229 | 0.5611 |
| 100000 | rust | 0.144 | 33.07 | 0.7737 | 0.5219 |
| 100000 | v | 0.368 | 34.24 | 0.7737 | 0.5219 |
| 100000 | odin | 0.191 | 34.59 | 0.7737 | 0.5219 |
| 100000 | kova | 0.201 | 37.00 | 0.7737 | 0.5219 |
| 500000 | blood | 0.886 | 30.53 | 0.7751 | 0.5245 |
| 500000 | scikit-learn | 2.661 | 47.38 | 0.7774 | 0.5254 |
| 500000 | ranger | 6.026 | 970.00 | 0.7598 | 0.5414 |
| 500000 | rust | 0.851 | 27.61 | 0.7751 | 0.5245 |
| 500000 | v | 1.280 | 28.59 | 0.7751 | 0.5245 |
| 500000 | odin | 1.135 | 29.90 | 0.7751 | 0.5245 |
| 500000 | kova | 1.047 | 31.97 | 0.7751 | 0.5245 |
| 1000000 | blood | 2.002 | 29.15 | 0.7773 | 0.5183 |
| 1000000 | scikit-learn | 6.210 | 46.35 | 0.7712 | 0.5345 |
| 1000000 | ranger | 15.313 | 950.00 | 0.7734 | 0.5278 |
| 1000000 | rust | 1.919 | 26.13 | 0.7773 | 0.5183 |
| 1000000 | v | 2.373 | 27.92 | 0.7773 | 0.5183 |
| 1000000 | odin | 2.508 | 27.80 | 0.7773 | 0.5183 |
| 1000000 | kova | 2.292 | 30.28 | 0.7773 | 0.5183 |

### Fit time matrix (seconds)

| Training rows | blood | scikit-learn | ranger | rust | v | odin | kova |
|---|---|---|---|---|---|---|---|
| 10,000 | 0.009 | 0.026 | 0.083 | 0.009 | 0.027 | 0.012 | 0.015 |
| 100,000 | 0.144 | 0.413 | 1.139 | 0.144 | 0.368 | 0.191 | 0.201 |
| 500,000 | 0.886 | 2.661 | 6.026 | 0.851 | 1.280 | 1.135 | 1.047 |
| 1,000,000 | 2.002 | 6.210 | 15.313 | 1.919 | 2.373 | 2.508 | 2.292 |

### Inference time matrix (milliseconds, shared 100K-row test)

| Training rows | blood | scikit-learn | ranger | rust | v | odin | kova |
|---|---|---|---|---|---|---|---|
| 10,000 | 35.47 | 33.65 | 963.00 | 35.31 | 36.80 | 36.89 | 37.20 |
| 100,000 | 34.70 | 43.73 | 923.00 | 33.07 | 34.24 | 34.59 | 37.00 |
| 500,000 | 30.53 | 47.38 | 970.00 | 27.61 | 28.59 | 29.90 | 31.97 |
| 1,000,000 | 29.15 | 46.35 | 950.00 | 26.13 | 27.92 | 27.80 | 30.28 |

### Peak process RSS matrix (MiB)

| Training rows | Input feature file (MiB) | blood | scikit-learn | ranger | rust | v | odin | kova |
|---|---|---|---|---|---|---|---|---|
| 10,000 | 7.6 | 97.5 | 280.4 | 651.7 | 93.4 | 129.2 | 97.8 | 95.0 |
| 100,000 | 76.3 | 167.6 | 351.6 | 802.0 | 163.5 | 223.2 | 168.5 | 165.9 |
| 500,000 | 381.5 | 476.8 | 883.8 | 2285.0 | 474.9 | 609.3 | 484.0 | 477.9 |
| 1,000,000 | 762.9 | 879.5 | 1498.6 | 2408.8 | 868.7 | 1087.8 | 878.4 | 869.4 |

### Held-out label agreement

| Dataset | blood vs scikit-learn | blood vs ranger | blood vs rust | blood vs v | blood vs odin | blood vs kova |
|---|---|---|---|---|---|---|
| rows_10k | 0.8177 | 0.8488 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| rows_100k | 0.8348 | 0.8028 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| rows_500k | 0.8356 | 0.8448 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| rows_1m | 0.8563 | 0.8608 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Agreement is measured on the shared test labels. Forests with independent RNG streams are not expected to make identical predictions, so this is a diagnostic, not a pass/fail criterion.

### Scaling summary

- **blood:** fit 0.009 s → 2.002 s (214.0×); inference 35.47 ms → 29.15 ms (0.8×); peak RSS 98 → 880 MiB.
- **scikit-learn:** fit 0.026 s → 6.210 s (234.5×); inference 33.65 ms → 46.35 ms (1.4×); peak RSS 280 → 1499 MiB.
- **ranger:** fit 0.083 s → 15.313 s (184.5×); inference 963.00 ms → 950.00 ms (1.0×); peak RSS 652 → 2409 MiB.
- **rust:** fit 0.009 s → 1.919 s (218.1×); inference 35.31 ms → 26.13 ms (0.7×); peak RSS 93 → 869 MiB.
- **v:** fit 0.027 s → 2.373 s (86.7×); inference 36.80 ms → 27.92 ms (0.8×); peak RSS 129 → 1088 MiB.
- **odin:** fit 0.012 s → 2.508 s (210.4×); inference 36.89 ms → 27.80 ms (0.8×); peak RSS 98 → 878 MiB.
- **kova:** fit 0.015 s → 2.292 s (152.6×); inference 37.20 ms → 30.28 ms (0.8×); peak RSS 95 → 869 MiB.

- **10,000 rows:** fastest fit rust (0.009 s), fastest inference scikit-learn (33.65 ms), lowest peak RSS rust (93.4 MiB), highest accuracy scikit-learn (0.7115).
- **100,000 rows:** fastest fit rust (0.144 s), fastest inference rust (33.07 ms), lowest peak RSS rust (163.5 MiB), highest accuracy blood (0.7737).
- **500,000 rows:** fastest fit rust (0.851 s), fastest inference rust (27.61 ms), lowest peak RSS rust (474.9 MiB), highest accuracy scikit-learn (0.7774).
- **1,000,000 rows:** fastest fit rust (1.919 s), fastest inference rust (26.13 ms), lowest peak RSS rust (868.7 MiB), highest accuracy blood (0.7773).

### Run-to-run spread at rows_1m (median [min–max])

| Engine | Fit s | Infer ms | Peak RSS MiB |
|---|---|---|---|
| blood | 2.002 [1.997–2.018] | 29.15 [28.74–29.83] | 879.5 [879.5–879.6] |
| scikit-learn | 6.210 [6.194–6.240] | 46.35 [45.26–50.25] | 1498.6 [1498.5–1498.8] |
| ranger | 15.313 [14.742–16.624] | 950.00 [942.00–986.00] | 2408.8 [2105.6–2841.3] |
| rust | 1.919 [1.916–1.946] | 26.13 [26.07–26.36] | 868.7 [868.6–868.7] |
| v | 2.373 [2.361–2.472] | 27.92 [27.80–28.57] | 1087.8 [1087.8–1087.8] |
| odin | 2.508 [2.500–2.515] | 27.80 [27.65–27.88] | 878.4 [878.4–878.4] |
| kova | 2.292 [2.277–2.424] | 30.28 [30.20–32.97] | 869.4 [869.3–869.4] |

Each cell is the median of the repeated trials; brackets show the minimum and maximum observed values. All per-trial scalar records are kept in each engine's `trial_records` list in the results JSON.

## Caveats

- Fit time here depends on the sampled training rows per tree. With `sample_fraction = 0.10`, the per-tree bootstrap sample grows 1K → 100K rows across the four sizes. Predictions always run on the fixed 100K-row test set, so inference time mostly reflects tree structure growth (depth 8, more leaves), not test-set growth.
- Peak RSS is dominated by holding the input matrix. The 1M-row feature matrix alone is 762.9 MiB; process runtimes, copies and engine loaders add overhead. This is not an isolated model-object memory measurement.
- scikit-learn uses float32 copies for tree building internally; Blood, ranger, V, Rust, Odin, and Kova use float64. Separate RNG streams mean bootstrap samples and feature draws differ between library engines even with the same seed. Blood/Rust/V/Odin/Kova port the same RNG and tree logic, so their predictions can match exactly.
- These numbers are medians of 7 trials on an 8 GiB Apple M1; each engine ran in each position once. R's elapsed timer is millisecond-resolution, and asynchronous page-cache state can affect wall-clock values. Rerun on the target hardware before drawing deployment conclusions.
- The DGP is synthetic classification only; these numbers do not cover regression, categorical features, missing values or execution with other thread counts.

## Reproduce

```sh
uv run python -m benchmarks.run_scaling --force-data --threads 1 --trials 7 --engines blood,scikit-learn,ranger,rust,v,odin,kova
```

This regenerates the ~1.4 GB binary inputs under `benchmarks/work/scaling/data/`, builds the selected runners, runs every engine on every size, and rewrites `results/scaling_lang/report.md`, `summary.csv` and `results.json`.
