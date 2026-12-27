# Scaling random forests to 1 million rows × 100 columns

Generated 2026-12-27 04:10 UTC on macOS-27.3.1-arm64-arm-64bit (Apple M1, 8.0 GiB).

## Setup

This suite measures how Blood, scikit-learn and ranger scale when only the training row count changes. All rows have **100 numeric columns**. Every engine receives the same little-endian float64 matrix files, shares the same **100,000-row held-out test set**, and uses identical forest settings on one worker thread. The V, Rust, and Odin runners are native ports of the same exact forest algorithm; they accept the same binary inputs, include the same feature validation in their timed fit/predict calls, and write the same timing and prediction files.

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
| Threads | 1 | Blood, sklearn n_jobs and ranger num.threads = 1 |
| Test rows | 100,000 | identical shared test set for every training size |

The shallow depth, 50-row leaf minimum and 10% bootstrap fraction keep a 1M-row forest executable on an 8 GiB machine and let dataset size be the changing factor. They are deliberate scaling settings, not a tuning exercise; absolute quality is not expected to match the higher-accuracy defaults in the main comparison. ranger uses `probability = TRUE`, Gini splits and `oob.error = FALSE`; scikit-learn uses `oob_score = False`; Blood's binary runner skips OOB computation so all timed fits exclude it.

### Timing and memory boundaries

- **Fit (s)** is only the library `fit` call after the whole training matrix is loaded: Blood `fit_classifier`; scikit-learn `RandomForestClassifier.fit`; ranger `ranger(...)`; V/Rust/Odin native forest fit functions.
- **Inference (ms)** is only the prediction call on the shared 100K-row test matrix: Blood `predict_proba`; scikit-learn `predict_proba`; ranger `predict`; V/Rust/Odin native forest prediction functions. Both probability and class-label argmax are computed in Python/R/Blood outside the prediction timer after probabilities are returned.
- **Peak RSS (MiB)** is each engine process's maximum resident set measured by `/usr/bin/time`. It includes the runtime and loaded data, so it is whole-process memory, not model-only memory. Blood streams the binary matrix in bounded chunks; scikit-learn uses NumPy `fromfile`; ranger uses `readBin` and a transpose. Loading time is excluded from fit timings but included in peak RSS.
- **median of 7 runs per cell**; no confidence intervals. Timings use one worker thread.

## Results

`fit s` is training time in seconds; `infer ms` is prediction time on the 100K-row test set in milliseconds.

| Training rows | Engine | Fit (s) | Infer (ms) | Accuracy | Log loss |
|---|---|---|---|---|---|
| 10000 | blood | 0.010 | 36.23 | 0.6907 | 0.5945 |
| 10000 | scikit-learn | 0.027 | 33.75 | 0.7115 | 0.5808 |
| 10000 | ranger | 0.085 | 982.00 | 0.5969 | 0.6708 |
| 10000 | rust | 0.009 | 35.05 | 0.6907 | 0.5945 |
| 10000 | v | 0.034 | 37.29 | 0.6907 | 0.5945 |
| 10000 | odin | 0.014 | 37.57 | 0.6907 | 0.5945 |
| 100000 | blood | 0.148 | 35.22 | 0.7737 | 0.5219 |
| 100000 | scikit-learn | 0.418 | 43.91 | 0.7687 | 0.5367 |
| 100000 | ranger | 1.160 | 931.00 | 0.7229 | 0.5611 |
| 100000 | rust | 0.166 | 34.18 | 0.7737 | 0.5219 |
| 100000 | v | 0.664 | 36.61 | 0.7737 | 0.5219 |
| 100000 | odin | 0.213 | 36.21 | 0.7737 | 0.5219 |
| 500000 | blood | 0.960 | 31.02 | 0.7751 | 0.5245 |
| 500000 | scikit-learn | 3.004 | 49.12 | 0.7774 | 0.5254 |
| 500000 | ranger | 7.652 | 1047.00 | 0.7598 | 0.5414 |
| 500000 | rust | 1.098 | 27.85 | 0.7751 | 0.5245 |
| 500000 | v | 4.495 | 31.11 | 0.7751 | 0.5245 |
| 500000 | odin | 1.417 | 31.88 | 0.7751 | 0.5245 |
| 1000000 | blood | 2.147 | 29.33 | 0.7773 | 0.5183 |
| 1000000 | scikit-learn | 6.661 | 65.00 | 0.7712 | 0.5345 |
| 1000000 | ranger | 18.013 | 975.00 | 0.7734 | 0.5278 |
| 1000000 | rust | 2.467 | 26.73 | 0.7773 | 0.5183 |
| 1000000 | v | 9.794 | 30.75 | 0.7773 | 0.5183 |
| 1000000 | odin | 3.204 | 30.49 | 0.7773 | 0.5183 |

### Fit time matrix (seconds)

| Training rows | blood | scikit-learn | ranger | rust | v | odin |
|---|---|---|---|---|---|---|
| 10,000 | 0.010 | 0.027 | 0.085 | 0.009 | 0.034 | 0.014 |
| 100,000 | 0.148 | 0.418 | 1.160 | 0.166 | 0.664 | 0.213 |
| 500,000 | 0.960 | 3.004 | 7.652 | 1.098 | 4.495 | 1.417 |
| 1,000,000 | 2.147 | 6.661 | 18.013 | 2.467 | 9.794 | 3.204 |

### Inference time matrix (milliseconds, shared 100K-row test)

| Training rows | blood | scikit-learn | ranger | rust | v | odin |
|---|---|---|---|---|---|---|
| 10,000 | 36.23 | 33.75 | 982.00 | 35.05 | 37.29 | 37.57 |
| 100,000 | 35.22 | 43.91 | 931.00 | 34.18 | 36.61 | 36.21 |
| 500,000 | 31.02 | 49.12 | 1047.00 | 27.85 | 31.11 | 31.88 |
| 1,000,000 | 29.33 | 65.00 | 975.00 | 26.73 | 30.75 | 30.49 |

### Peak process RSS matrix (MiB)

| Training rows | Input feature file (MiB) | blood | scikit-learn | ranger | rust | v | odin |
|---|---|---|---|---|---|---|---|
| 10,000 | 7.6 | 97.5 | 280.4 | 651.8 | 93.4 | 129.2 | 98.5 |
| 100,000 | 76.3 | 167.7 | 351.6 | 802.0 | 163.6 | 223.5 | 177.2 |
| 500,000 | 381.5 | 477.1 | 883.9 | 1675.0 | 475.0 | 611.0 | 518.3 |
| 1,000,000 | 762.9 | 879.9 | 1426.3 | 2171.5 | 864.1 | 1090.2 | 939.9 |

### Held-out label agreement

| Dataset | blood vs scikit-learn | blood vs ranger | blood vs rust | blood vs v | blood vs odin |
|---|---|---|---|---|---|
| rows_10k | 0.8177 | 0.8488 | 1.0000 | 1.0000 | 1.0000 |
| rows_100k | 0.8348 | 0.8028 | 1.0000 | 1.0000 | 1.0000 |
| rows_500k | 0.8356 | 0.8448 | 1.0000 | 1.0000 | 1.0000 |
| rows_1m | 0.8563 | 0.8608 | 1.0000 | 1.0000 | 1.0000 |

Agreement is measured on the shared test labels. Forests with independent RNG streams are not expected to make identical predictions, so this is a diagnostic, not a pass/fail criterion.

### Scaling summary

- **blood:** fit 0.010 s → 2.147 s (212.7×); inference 36.23 ms → 29.33 ms (0.8×); peak RSS 98 → 880 MiB.
- **scikit-learn:** fit 0.027 s → 6.661 s (248.4×); inference 33.75 ms → 65.00 ms (1.9×); peak RSS 280 → 1426 MiB.
- **ranger:** fit 0.085 s → 18.013 s (211.9×); inference 982.00 ms → 975.00 ms (1.0×); peak RSS 652 → 2171 MiB.
- **rust:** fit 0.009 s → 2.467 s (270.8×); inference 35.05 ms → 26.73 ms (0.8×); peak RSS 93 → 864 MiB.
- **v:** fit 0.034 s → 9.794 s (289.8×); inference 37.29 ms → 30.75 ms (0.8×); peak RSS 129 → 1090 MiB.
- **odin:** fit 0.014 s → 3.204 s (236.0×); inference 37.57 ms → 30.49 ms (0.8×); peak RSS 98 → 940 MiB.

- **10,000 rows:** fastest fit rust (0.009 s), fastest inference scikit-learn (33.75 ms), lowest peak RSS rust (93.4 MiB), highest accuracy scikit-learn (0.7115).
- **100,000 rows:** fastest fit blood (0.148 s), fastest inference rust (34.18 ms), lowest peak RSS rust (163.6 MiB), highest accuracy blood (0.7737).
- **500,000 rows:** fastest fit blood (0.960 s), fastest inference rust (27.85 ms), lowest peak RSS rust (475.0 MiB), highest accuracy scikit-learn (0.7774).
- **1,000,000 rows:** fastest fit blood (2.147 s), fastest inference rust (26.73 ms), lowest peak RSS rust (864.1 MiB), highest accuracy blood (0.7773).

### Run-to-run spread at rows_1m (median [min–max])

| Engine | Fit s | Infer ms | Peak RSS MiB |
|---|---|---|---|
| blood | 2.147 [2.013–2.315] | 29.33 [28.91–41.92] | 879.9 [879.8–881.3] |
| scikit-learn | 6.661 [6.345–6.979] | 65.00 [51.42–78.66] | 1426.3 [1411.3–1498.6] |
| ranger | 18.013 [17.108–21.327] | 975.00 [967.00–1576.00] | 2171.5 [1941.2–2308.6] |
| rust | 2.467 [2.441–2.977] | 26.73 [26.37–35.81] | 864.1 [864.1–864.2] |
| v | 9.794 [9.415–10.098] | 30.75 [29.95–33.84] | 1090.2 [1090.1–1091.5] |
| odin | 3.204 [3.017–3.294] | 30.49 [30.07–36.20] | 939.9 [939.9–940.6] |

Each cell is the median of the repeated trials; brackets show the minimum and maximum observed values. All per-trial records are kept in the results JSON.

## Caveats

- Fit time here depends on the sampled training rows per tree. With `sample_fraction = 0.10`, the per-tree bootstrap sample grows 1K → 100K rows across the four sizes. Predictions always run on the fixed 100K-row test set, so inference time mostly reflects tree structure growth (depth 8, more leaves), not test-set growth.
- Peak RSS is dominated by holding the input matrix. The 1M-row feature matrix alone is 762.9 MiB; process runtimes, copies and engine loaders add overhead. This is not an isolated model-object memory measurement.
- scikit-learn uses float32 copies for tree building internally; Blood, ranger, V, Rust, and Odin use float64. Separate RNG streams mean bootstrap samples and feature draws differ between library engines even with the same seed. Blood/V/Rust/Odin port the same RNG and tree logic, so their predictions can match exactly.
- These numbers come from a single run on an 8 GiB Apple M1. R's elapsed timer is millisecond-resolution, and asynchronous page-cache state can affect wall-clock values. Rerun on the target hardware before drawing deployment conclusions.
- The DGP is synthetic classification only; these numbers do not cover regression, categorical features, missing values or execution with other thread counts.

## Reproduce

```sh
uv run python -m benchmarks.run_scaling --force-data --threads 1 --trials 7 --engines blood,scikit-learn,ranger,rust,v,odin
```

This regenerates the ~1.4 GB binary inputs under `benchmarks/work/scaling/data/`, builds the Blood release runner, runs every engine on every size, and rewrites `results/scaling_lang/report.md`, `summary.csv` and `results.json`.
