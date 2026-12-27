# Scaling random forests to 1 million rows × 100 columns

Generated 2026-12-27 04:20 UTC on macOS-27.3.1-arm64-arm-64bit (Apple M1, 8.0 GiB).

## Setup

This suite measures how Blood, scikit-learn and ranger scale when only the training row count changes. All rows have **100 numeric columns**. Every engine receives the same little-endian float64 matrix files, shares the same **100,000-row held-out test set**, and uses identical forest settings on 8 worker threads. The V, Rust, and Odin runners are native ports of the same exact forest algorithm; they accept the same binary inputs, include the same feature validation in their timed fit/predict calls, and write the same timing and prediction files.

### Engine versions

| Engine | Version |
|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) |
| scikit-learn | 1.10.0 |
| ranger | 0.18.0 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) |
| v | V 0.5.2 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 |

Native build flags: Rust `cargo build --release`; V `-prod -cflags '-ffp-contract=off'`; Odin `-o:speed`.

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
| Features tried per split | 10 | Blood/V/Rust/Odin max_features = sklearn max_features = ranger mtry |
| Max depth | 8 | 8 splits from root to leaf at most |
| Min samples per leaf | 50 | Blood/V/Rust/Odin/sklearn min_samples_leaf; ranger min.bucket |
| Min samples to split | 2 | mapped to ranger min.node.size = 99 |
| Bootstrap | yes | sample with replacement per tree |
| Sample fraction | 0.10 | per-tree bootstrap draw: 1K, 10K, 50K, 100K rows |
| Seed | 42 | same seed supplied to each engine; RNG streams differ |
| Threads | 8 | Blood, sklearn n_jobs and ranger num.threads = 8 |
| Test rows | 100,000 | identical shared test set for every training size |

The shallow depth, 50-row leaf minimum and 10% bootstrap fraction keep a 1M-row forest executable on an 8 GiB machine and let dataset size be the changing factor. They are deliberate scaling settings, not a tuning exercise; absolute quality is not expected to match the higher-accuracy defaults in the main comparison. ranger uses `probability = TRUE`, Gini splits and `oob.error = FALSE`; scikit-learn uses `oob_score = False`; Blood's binary runner skips OOB computation so all timed fits exclude it.

### Timing and memory boundaries

- **Fit (s)** is only the library `fit` call after the whole training matrix is loaded: Blood `fit_classifier_parallel`; scikit-learn `RandomForestClassifier.fit`; ranger `ranger(...)`; V/Rust/Odin native forest fit functions.
- **Inference (ms)** is only the prediction call on the shared 100K-row test matrix: Blood `predict_proba_parallel`; scikit-learn `predict_proba`; ranger `predict`; V/Rust/Odin native forest prediction functions. Both probability and class-label argmax are computed in Python/R/Blood outside the prediction timer after probabilities are returned.
- **Peak RSS (MiB)** is each engine process's maximum resident set measured by `/usr/bin/time`. It includes the runtime and loaded data, so it is whole-process memory, not model-only memory. Blood streams the binary matrix in bounded chunks; scikit-learn uses NumPy `fromfile`; ranger uses `readBin` and a transpose. Loading time is excluded from fit timings but included in peak RSS.
- **median of 7 runs per cell**; no confidence intervals. Timings use 8 worker threads.

## Results

`fit s` is training time in seconds; `infer ms` is prediction time on the 100K-row test set in milliseconds.

| Training rows | Engine | Fit (s) | Infer (ms) | Accuracy | Log loss |
|---|---|---|---|---|---|
| 10000 | blood | 0.003 | 16.23 | 0.7007 | 0.5897 |
| 10000 | scikit-learn | 0.023 | 23.35 | 0.7115 | 0.5808 |
| 10000 | ranger | 0.075 | 1019.00 | 0.5969 | 0.6708 |
| 10000 | rust | 0.003 | 10.43 | 0.7007 | 0.5897 |
| 10000 | v | 0.008 | 13.05 | 0.7007 | 0.5897 |
| 10000 | odin | 0.004 | 16.30 | 0.7007 | 0.5897 |
| 100000 | blood | 0.045 | 15.90 | 0.7720 | 0.5288 |
| 100000 | scikit-learn | 0.126 | 22.71 | 0.7687 | 0.5367 |
| 100000 | ranger | 0.975 | 951.00 | 0.7229 | 0.5611 |
| 100000 | rust | 0.042 | 10.99 | 0.7720 | 0.5288 |
| 100000 | v | 0.154 | 14.65 | 0.7720 | 0.5288 |
| 100000 | odin | 0.055 | 16.58 | 0.7720 | 0.5288 |
| 500000 | blood | 0.296 | 15.29 | 0.7813 | 0.5104 |
| 500000 | scikit-learn | 0.778 | 22.19 | 0.7774 | 0.5254 |
| 500000 | ranger | 5.980 | 991.00 | 0.7598 | 0.5414 |
| 500000 | rust | 0.306 | 10.29 | 0.7813 | 0.5104 |
| 500000 | v | 0.951 | 13.09 | 0.7813 | 0.5104 |
| 500000 | odin | 0.382 | 15.71 | 0.7813 | 0.5104 |
| 1000000 | blood | 0.774 | 15.93 | 0.7766 | 0.5296 |
| 1000000 | scikit-learn | 1.946 | 45.06 | 0.7712 | 0.5345 |
| 1000000 | ranger | 12.696 | 986.00 | 0.7734 | 0.5278 |
| 1000000 | rust | 0.616 | 9.17 | 0.7766 | 0.5296 |
| 1000000 | v | 2.073 | 12.65 | 0.7766 | 0.5296 |
| 1000000 | odin | 0.921 | 15.45 | 0.7766 | 0.5296 |

### Fit time matrix (seconds)

| Training rows | blood | scikit-learn | ranger | rust | v | odin |
|---|---|---|---|---|---|---|
| 10,000 | 0.003 | 0.023 | 0.075 | 0.003 | 0.008 | 0.004 |
| 100,000 | 0.045 | 0.126 | 0.975 | 0.042 | 0.154 | 0.055 |
| 500,000 | 0.296 | 0.778 | 5.980 | 0.306 | 0.951 | 0.382 |
| 1,000,000 | 0.774 | 1.946 | 12.696 | 0.616 | 2.073 | 0.921 |

### Inference time matrix (milliseconds, shared 100K-row test)

| Training rows | blood | scikit-learn | ranger | rust | v | odin |
|---|---|---|---|---|---|---|
| 10,000 | 16.23 | 23.35 | 1019.00 | 10.43 | 13.05 | 16.30 |
| 100,000 | 15.90 | 22.71 | 951.00 | 10.99 | 14.65 | 16.58 |
| 500,000 | 15.29 | 22.19 | 991.00 | 10.29 | 13.09 | 15.71 |
| 1,000,000 | 15.93 | 45.06 | 986.00 | 9.17 | 12.65 | 15.45 |

### Peak process RSS matrix (MiB)

| Training rows | Input feature file (MiB) | blood | scikit-learn | ranger | rust | v | odin |
|---|---|---|---|---|---|---|---|
| 10,000 | 7.6 | 101.4 | 286.5 | 650.3 | 94.8 | 129.3 | 98.6 |
| 100,000 | 76.3 | 174.2 | 390.1 | 796.9 | 164.7 | 225.2 | 178.1 |
| 500,000 | 381.5 | 502.5 | 1065.2 | 1528.9 | 480.6 | 621.6 | 523.6 |
| 1,000,000 | 762.9 | 931.6 | 1578.7 | 2122.2 | 879.0 | 1109.9 | 950.7 |

### Held-out label agreement

| Dataset | blood vs scikit-learn | blood vs ranger | blood vs rust | blood vs v | blood vs odin |
|---|---|---|---|---|---|
| rows_10k | 0.8214 | 0.8336 | 1.0000 | 1.0000 | 1.0000 |
| rows_100k | 0.8311 | 0.7890 | 1.0000 | 1.0000 | 1.0000 |
| rows_500k | 0.8441 | 0.8430 | 1.0000 | 1.0000 | 1.0000 |
| rows_1m | 0.8602 | 0.8600 | 1.0000 | 1.0000 | 1.0000 |

Agreement is measured on the shared test labels. Forests with independent RNG streams are not expected to make identical predictions, so this is a diagnostic, not a pass/fail criterion.

### Scaling summary

- **blood:** fit 0.003 s → 0.774 s (244.9×); inference 16.23 ms → 15.93 ms (1.0×); peak RSS 101 → 932 MiB.
- **scikit-learn:** fit 0.023 s → 1.946 s (85.0×); inference 23.35 ms → 45.06 ms (1.9×); peak RSS 287 → 1579 MiB.
- **ranger:** fit 0.075 s → 12.696 s (169.3×); inference 1019.00 ms → 986.00 ms (1.0×); peak RSS 650 → 2122 MiB.
- **rust:** fit 0.003 s → 0.616 s (230.3×); inference 10.43 ms → 9.17 ms (0.9×); peak RSS 95 → 879 MiB.
- **v:** fit 0.008 s → 2.073 s (254.0×); inference 13.05 ms → 12.65 ms (1.0×); peak RSS 129 → 1110 MiB.
- **odin:** fit 0.004 s → 0.921 s (220.9×); inference 16.30 ms → 15.45 ms (0.9×); peak RSS 99 → 951 MiB.

- **10,000 rows:** fastest fit rust (0.003 s), fastest inference rust (10.43 ms), lowest peak RSS rust (94.8 MiB), highest accuracy scikit-learn (0.7115).
- **100,000 rows:** fastest fit rust (0.042 s), fastest inference rust (10.99 ms), lowest peak RSS rust (164.7 MiB), highest accuracy blood (0.7720).
- **500,000 rows:** fastest fit blood (0.296 s), fastest inference rust (10.29 ms), lowest peak RSS rust (480.6 MiB), highest accuracy blood (0.7813).
- **1,000,000 rows:** fastest fit rust (0.616 s), fastest inference rust (9.17 ms), lowest peak RSS rust (879.0 MiB), highest accuracy blood (0.7766).

### Run-to-run spread at rows_1m (median [min–max])

| Engine | Fit s | Infer ms | Peak RSS MiB |
|---|---|---|---|
| blood | 0.774 [0.678–0.796] | 15.93 [13.91–17.24] | 931.6 [929.1–937.3] |
| scikit-learn | 1.946 [1.796–3.204] | 45.06 [21.08–52.56] | 1578.7 [1235.4–1880.6] |
| ranger | 12.696 [12.333–17.373] | 986.00 [963.00–1019.00] | 2122.2 [1969.1–3129.2] |
| rust | 0.616 [0.603–0.709] | 9.17 [8.66–20.81] | 879.0 [878.9–879.8] |
| v | 2.073 [2.004–2.922] | 12.65 [12.30–17.46] | 1109.9 [1059.9–1113.0] |
| odin | 0.921 [0.826–1.128] | 15.45 [15.10–19.24] | 950.7 [950.4–951.3] |

Each cell is the median of the repeated trials; brackets show the minimum and maximum observed values. All per-trial records are kept in the results JSON.

## Caveats

- Fit time here depends on the sampled training rows per tree. With `sample_fraction = 0.10`, the per-tree bootstrap sample grows 1K → 100K rows across the four sizes. Predictions always run on the fixed 100K-row test set, so inference time mostly reflects tree structure growth (depth 8, more leaves), not test-set growth.
- Peak RSS is dominated by holding the input matrix. The 1M-row feature matrix alone is 762.9 MiB; process runtimes, copies and engine loaders add overhead. This is not an isolated model-object memory measurement.
- scikit-learn uses float32 copies for tree building internally; Blood, ranger, V, Rust, and Odin use float64. Separate RNG streams mean bootstrap samples and feature draws differ between library engines even with the same seed. Blood/V/Rust/Odin port the same RNG and tree logic, so their predictions can match exactly.
- These numbers come from a single run on an 8 GiB Apple M1. R's elapsed timer is millisecond-resolution, and asynchronous page-cache state can affect wall-clock values. Rerun on the target hardware before drawing deployment conclusions.
- The DGP is synthetic classification only; these numbers do not cover regression, categorical features, missing values or execution with other thread counts.

## Reproduce

```sh
uv run python -m benchmarks.run_scaling --force-data --threads 8 --trials 7 --engines blood,scikit-learn,ranger,rust,v,odin
```

This regenerates the ~1.4 GB binary inputs under `benchmarks/work/scaling/data/`, builds the Blood release runner, runs every engine on every size, and rewrites `results/scaling_lang_mt/report.md`, `summary.csv` and `results.json`.
