# Random forests in Blood: multi-language comparison

Generated 2026-12-27 07:12 UTC on macOS-27.3.1-arm64-arm-64bit.

## What was compared

The same headerless numeric splits were fitted by the selected engines: Blood, scikit-learn's `RandomForestClassifier` / `RandomForestRegressor`, R's `ranger`, and native Rust, V, Odin, and Kova runners when selected. The native runners port the same exact forest algorithm as Blood and include the same feature validation in their timed fit and prediction calls. All forests were built with 8 worker threads; each cell uses the median of 7 runs with rotated engine order. Fit and predict times measure only the library call inside each engine process; process start-up, file reading and parsing are excluded. Peak RSS is the whole engine process's maximum resident set, so it includes the runtime and input data and is not model-only memory.

## Environment and versions

| Component | Value |
|---|---|
| platform | macOS-27.3.1-arm64-arm-64bit |
| cpu | Apple M1 |
| memory | 8.0 GiB |
| threads | 8 |
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) |
| python | 3.12.12 |
| scikit_learn | 1.10.0 |
| numpy | 2.5.5 |
| r | R version 4.6.1 (2026-06-24) |
| ranger | 0.18.0 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) |
| v | V 0.5.2 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 |
| kova | kova 0.2.0 (commit d5fbf30f0f47) |

Native build flags: Rust `cargo build --release`; V `-prod -cflags '-ffp-contract=off'`; Odin `-o:speed`; Kova `kova build --release` with runtime checks enabled.

## Datasets and splits

| Dataset | Task | Rows | Features | Train/Test | Source | Split |
|---|---|---|---|---|---|---|
| wine | classification | 178 | 13 | 124/54 | [Wine](https://archive.ics.uci.edu/dataset/109/wine) | StratifiedShuffleSplit(test_size=0.30, random_state=42) |
| concrete | regression | 1030 | 8 | 772/258 | [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) | train_test_split(test_size=0.25, random_state=42) |
| synthetic_class | classification | 1600 | 12 | 1200/400 | Synthetic classification | train_test_split(test_size=0.25, random_state=42, stratify=y) |
| synthetic_reg | regression | 1600 | 10 | 1200/400 | Synthetic regression | train_test_split(test_size=0.25, random_state=42) |
| parity_class | classification | 14 | 2 | 9/5 | Tie-free classification fixture | fixed handcrafted fixture; all rows used for training, five fixed test rows |
| parity_reg | regression | 13 | 2 | 8/5 | Tie-free regression fixture | fixed handcrafted fixture; all rows used for training, five fixed test rows |

UCI Wine and Concrete come from the UC Irvine Machine Learning Repository (CC BY 4.0); see `data/README.md` for provenance. Synthetic datasets use `sklearn.datasets.make_classification` and `make_regression` with fixed seeds. Every engine receives identical files under `benchmarks/work/data/`.

## Configuration and parameter mapping

| Experiment | Dataset | Suite | Trees | Features/split | Max depth | Min leaf | Min split | Bootstrap | Seed |
|---|---|---|---|---|---|---|---|---|---|
| parity_class_tree | parity_class | fixture | 1 | 2 | unlimited | 1 | 2 | no | 42 |
| parity_reg_tree | parity_reg | fixture | 1 | 2 | unlimited | 1 | 2 | no | 42 |
| wine_one_tree | wine | parity | 1 | 13 | unlimited | 1 | 2 | no | 42 |
| wine_forest | wine | core | 200 | 3 | unlimited | 1 | 2 | yes | 42 |
| concrete_one_tree | concrete | parity | 1 | 8 | unlimited | 1 | 2 | no | 42 |
| concrete_forest | concrete | core | 200 | 3 | unlimited | 1 | 2 | yes | 42 |
| synthetic_class_forest | synthetic_class | core | 100 | 3 | unlimited | 1 | 2 | yes | 42 |
| synthetic_reg_forest | synthetic_reg | core | 100 | 3 | unlimited | 1 | 2 | yes | 42 |
| synthetic_class_trees10 | synthetic_class | scaling | 10 | 3 | unlimited | 1 | 2 | yes | 42 |
| synthetic_class_trees50 | synthetic_class | scaling | 50 | 3 | unlimited | 1 | 2 | yes | 42 |

- **Feature sampling:** the resolved integer is passed as Blood `max_features`, scikit-learn `max_features`, and ranger `mtry`.
- **Leaf controls:** Blood and scikit-learn use `min_samples_leaf` and `min_samples_split`; ranger uses `min.bucket = min_samples_leaf` and `min.node.size = max(min_samples_split - 1, 2 * min_samples_leaf - 1)`.
- **Task settings:** classification uses Gini impurity, probability averaging (ranger `probability = TRUE`), and averaged leaf probabilities in all engines. Regression uses squared-error / variance splits and leaf-mean averaging.
- **Randomness:** the same seed is supplied to each engine, but library engines have their own pseudo-random streams, so bootstrap samples and feature subsets are not the same draws. Blood, Rust, V, Odin, and Kova use the same SplitMix64 algorithm and therefore produce identical predictions.
- **Out-of-bag:** ranger uses `oob.error = FALSE` while fitting so timing excludes OOB work; Blood and Kova compute OOB estimates after their timed fit and prediction calls.

## Classification results

### wine_forest

UCI Wine forest with sqrt(13) = 3 features tried per split. Test rows: 54.

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 1.0000 | 1.0000 | 0.1303 | 1.61 [1.59–1.73] | 0.26 [0.26–0.28] | 3.8 [3.7–3.8] |
| scikit-learn | 1.10.0 | 1.0000 | 1.0000 | 0.1350 | 121.79 [114.92–129.06] | 16.31 [15.87–16.57] | 120.6 [120.5–120.6] |
| ranger | 0.18.0 | 1.0000 | 1.0000 | 0.1375 | 6.00 [6.00–7.00] | 3.00 [2.00–3.00] | 202.5 [202.5–202.6] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 1.0000 | 1.0000 | 0.1303 | 1.47 [1.46–1.58] | 0.26 [0.26–0.27] | 2.4 [2.4–2.5] |
| v | V 0.5.2 | 1.0000 | 1.0000 | 0.1303 | 5.20 [5.05–5.27] | 0.29 [0.29–0.30] | 6.7 [6.6–6.7] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 1.0000 | 1.0000 | 0.1303 | 1.63 [1.61–1.65] | 0.27 [0.26–0.28] | 7.9 [7.9–7.9] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 1.0000 | 1.0000 | 0.1303 | 1.89 [1.87–1.98] | 0.32 [0.30–0.33] | 5.5 [5.5–5.5] |

### synthetic_class_forest

Larger three-class forest with 12 features. Test rows: 400.

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.8900 | 0.8901 | 0.3651 | 18.71 [17.13–19.95] | 3.16 [3.11–3.34] | 9.1 [9.1–9.2] |
| scikit-learn | 1.10.0 | 0.8925 | 0.8925 | 0.3616 | 91.49 [90.04–100.92] | 16.32 [12.50–16.63] | 125.5 [125.2–125.7] |
| ranger | 0.18.0 | 0.8925 | 0.8925 | 0.3650 | 24.00 [24.00–31.00] | 5.00 [5.00–6.00] | 213.8 [213.7–215.0] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.8900 | 0.8901 | 0.3651 | 16.74 [16.40–17.07] | 3.24 [3.22–3.32] | 4.9 [4.8–4.9] |
| v | V 0.5.2 | 0.8900 | 0.8901 | 0.3651 | 43.53 [41.84–44.80] | 3.56 [3.49–3.97] | 10.7 [10.7–10.8] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.8900 | 0.8901 | 0.3651 | 20.61 [20.46–24.16] | 3.00 [2.98–3.07] | 14.7 [14.6–14.7] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 0.8900 | 0.8901 | 0.3651 | 23.94 [23.30–24.59] | 3.50 [3.46–3.58] | 11.1 [11.0–11.2] |

## Tree-count scaling on synthetic classification

These runs all use the synthetic classification split with three features tried per split. Only the number of trees changes, so each column can be read down to see how fit time, prediction time and accuracy move with forest size.

| Trees | Engine | Accuracy | Macro-F1 | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|
| 10 | blood | 0.8675 | 0.8673 | 2.17 [2.15–2.50] | 0.27 [0.27–0.28] | 5.9 [5.8–6.0] |
| 10 | scikit-learn | 0.8650 | 0.8648 | 22.91 [18.71–23.15] | 16.43 [16.11–16.59] | 120.3 [120.1–120.5] |
| 10 | ranger | 0.8600 | 0.8598 | 7.00 [7.00–7.00] | 2.00 [2.00–3.00] | 202.0 [201.7–202.1] |
| 10 | rust | 0.8675 | 0.8673 | 1.87 [1.74–2.58] | 0.30 [0.30–0.32] | 3.3 [3.3–3.4] |
| 10 | v | 0.8675 | 0.8673 | 5.77 [4.69–6.54] | 0.32 [0.31–0.32] | 7.2 [7.2–7.3] |
| 10 | odin | 0.8675 | 0.8673 | 2.22 [2.11–2.25] | 0.27 [0.27–0.27] | 4.4 [4.4–4.5] |
| 10 | kova | 0.8675 | 0.8673 | 2.92 [2.77–3.54] | 0.32 [0.31–0.32] | 8.6 [8.6–8.6] |
| 50 | blood | 0.8875 | 0.8876 | 9.06 [9.03–11.07] | 1.53 [1.49–1.63] | 7.4 [7.2–7.5] |
| 50 | scikit-learn | 0.9025 | 0.9025 | 57.66 [50.69–59.49] | 16.34 [12.07–16.54] | 122.4 [122.3–122.6] |
| 50 | ranger | 0.8975 | 0.8976 | 15.00 [14.00–16.00] | 4.00 [3.00–4.00] | 207.5 [207.3–207.8] |
| 50 | rust | 0.8875 | 0.8876 | 8.47 [8.03–9.97] | 1.59 [1.57–1.64] | 4.0 [4.0–4.1] |
| 50 | v | 0.8875 | 0.8876 | 22.46 [22.05–23.11] | 1.72 [1.68–1.80] | 9.9 [9.4–10.0] |
| 50 | odin | 0.8875 | 0.8876 | 9.91 [9.75–10.92] | 1.45 [1.45–1.47] | 9.0 [9.0–9.0] |
| 50 | kova | 0.8875 | 0.8876 | 12.39 [12.00–13.11] | 1.68 [1.66–1.71] | 10.0 [9.9–10.1] |

## Regression results

### concrete_forest

UCI Concrete forest with three features tried per split. Test rows: 258.

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 5.293 | 3.764 | 0.8966 | 25.05 [20.65–28.13] | 6.18 [5.90–6.62] | 19.7 [19.7–19.9] |
| scikit-learn | 1.10.0 | 5.350 | 3.737 | 0.8943 | 111.34 [102.03–117.44] | 15.35 [14.23–16.54] | 139.2 [139.0–139.3] |
| ranger | 0.18.0 | 5.275 | 3.773 | 0.8973 | 28.00 [27.00–29.00] | 5.00 [4.00–6.00] | 225.8 [225.6–227.4] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 5.293 | 3.764 | 0.8966 | 26.07 [23.92–27.96] | 5.59 [5.40–5.91] | 9.6 [9.5–10.0] |
| v | V 0.5.2 | 5.293 | 3.764 | 0.8966 | 71.17 [69.55–72.37] | 6.15 [5.98–6.38] | 21.7 [21.6–22.0] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 5.293 | 3.764 | 0.8966 | 25.21 [24.26–28.29] | 5.37 [5.13–5.47] | 53.9 [53.8–53.9] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 5.293 | 3.764 | 0.8966 | 30.29 [28.86–31.49] | 6.21 [6.17–6.52] | 16.8 [16.6–16.9] |

### synthetic_reg_forest

Larger noisy regression forest with 10 features. Test rows: 400.

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 31.631 | 22.997 | 0.9093 | 26.65 [23.20–26.90] | 5.25 [5.02–5.39] | 18.9 [18.6–19.0] |
| scikit-learn | 1.10.0 | 32.543 | 23.510 | 0.9040 | 72.94 [69.29–77.45] | 16.45 [12.60–16.58] | 136.6 [136.2–136.7] |
| ranger | 0.18.0 | 31.491 | 22.883 | 0.9101 | 34.00 [33.00–38.00] | 4.00 [4.00–5.00] | 227.1 [226.8–227.5] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 31.631 | 22.997 | 0.9093 | 21.76 [21.07–22.40] | 4.96 [4.90–5.15] | 10.0 [9.8–10.2] |
| v | V 0.5.2 | 31.631 | 22.997 | 0.9093 | 62.96 [62.01–66.99] | 5.37 [5.28–5.71] | 17.5 [17.3–17.6] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 31.631 | 22.997 | 0.9093 | 26.63 [24.70–28.16] | 4.65 [4.32–4.96] | 47.0 [46.9–47.0] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 31.631 | 22.997 | 0.9093 | 29.75 [29.22–30.58] | 5.56 [5.26–7.17] | 18.7 [18.6–18.8] |

Metrics on the held-out split: higher accuracy, macro-F1 and R² are better; lower log loss, RMSE and MAE are better.

## Single-tree comparison

The tie-free fixtures (`parity_class`, `parity_reg`) have one informative feature with an unambiguous best split at every node and one noise feature. All three selected engines fit one unpruned tree without bootstrap or feature subsampling; the harness refuses to finish if their predictions differ beyond a tiny tolerance. The two real-dataset single-tree runs use the same rule but can disagree when equally good splits exist, because each implementation scans features in a different order. This is why full single-tree predictions on Wine and Concrete are reported as agreement rather than required to match bit for bit.

### Tie-free exact checks

#### parity_class_tree

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 1.0000 | 1.0000 | 0.0000 | 0.01 [0.01–0.01] | 0.00 [0.00–0.00] | 2.0 [2.0–2.0] |
| scikit-learn | 1.10.0 | 1.0000 | 1.0000 | 0.0000 | 21.56 [17.12–22.80] | 0.42 [0.39–0.72] | 119.3 [119.2–119.4] |
| ranger | 0.18.0 | 1.0000 | 1.0000 | 0.0000 | 4.00 [4.00–4.00] | 1.00 [1.00–2.00] | 198.5 [198.4–198.5] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 1.0000 | 1.0000 | 0.0000 | 0.05 [0.05–0.06] | 0.00 [0.00–0.00] | 1.7 [1.7–1.7] |
| v | V 0.5.2 | 1.0000 | 1.0000 | 0.0000 | 0.04 [0.03–0.06] | 0.00 [0.00–0.00] | 2.5 [2.5–2.5] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 1.0000 | 1.0000 | 0.0000 | 0.05 [0.04–0.06] | 0.00 [0.00–0.00] | 1.7 [1.7–1.7] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 1.0000 | 1.0000 | 0.0000 | 0.07 [0.06–0.07] | 0.00 [0.00–0.00] | 2.1 [2.1–2.1] |

| Engine pair | Label agreement | Differing rows | Max probability gap | Probability RMSE |
|---|---|---|---|---|
| blood vs scikit-learn | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| v vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| v vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| odin vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |

#### parity_reg_tree

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.500 | 0.500 | 0.9860 | 0.01 [0.01–0.01] | 0.00 [0.00–0.00] | 2.0 [2.0–2.0] |
| scikit-learn | 1.10.0 | 0.500 | 0.500 | 0.9860 | 21.72 [17.99–22.08] | 0.45 [0.42–0.47] | 119.2 [119.2–119.4] |
| ranger | 0.18.0 | 0.500 | 0.500 | 0.9860 | 3.00 [3.00–4.00] | 1.00 [1.00–2.00] | 198.2 [198.1–198.3] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.500 | 0.500 | 0.9860 | 0.05 [0.05–0.06] | 0.00 [0.00–0.00] | 1.6 [1.6–1.7] |
| v | V 0.5.2 | 0.500 | 0.500 | 0.9860 | 0.04 [0.03–0.04] | 0.00 [0.00–0.00] | 2.5 [2.5–2.5] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.500 | 0.500 | 0.9860 | 0.04 [0.04–0.05] | 0.00 [0.00–0.00] | 1.7 [1.7–1.7] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 0.500 | 0.500 | 0.9860 | 0.06 [0.06–0.07] | 0.00 [0.00–0.00] | 2.0 [2.0–2.0] |

| Engine pair |  |  | Max prediction gap | Prediction RMSE |
|---|---|---|---|---|
| blood vs scikit-learn |  |  | 0.000000 | 0.000000 |
| blood vs ranger |  |  | 0.000000 | 0.000000 |
| blood vs rust |  |  | 0.000000 | 0.000000 |
| blood vs v |  |  | 0.000000 | 0.000000 |
| blood vs odin |  |  | 0.000000 | 0.000000 |
| blood vs kova |  |  | 0.000000 | 0.000000 |
| scikit-learn vs ranger |  |  | 0.000000 | 0.000000 |
| scikit-learn vs rust |  |  | 0.000000 | 0.000000 |
| scikit-learn vs v |  |  | 0.000000 | 0.000000 |
| scikit-learn vs odin |  |  | 0.000000 | 0.000000 |
| scikit-learn vs kova |  |  | 0.000000 | 0.000000 |
| ranger vs rust |  |  | 0.000000 | 0.000000 |
| ranger vs v |  |  | 0.000000 | 0.000000 |
| ranger vs odin |  |  | 0.000000 | 0.000000 |
| ranger vs kova |  |  | 0.000000 | 0.000000 |
| rust vs v |  |  | 0.000000 | 0.000000 |
| rust vs odin |  |  | 0.000000 | 0.000000 |
| rust vs kova |  |  | 0.000000 | 0.000000 |
| v vs odin |  |  | 0.000000 | 0.000000 |
| v vs kova |  |  | 0.000000 | 0.000000 |
| odin vs kova |  |  | 0.000000 | 0.000000 |

### Real-data single trees

#### wine_one_tree

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.9630 | 0.9656 | 1.3350 | 0.14 [0.13–0.14] | 0.00 [0.00–0.00] | 2.2 [2.2–2.2] |
| scikit-learn | 1.10.0 | 0.9259 | 0.9297 | 2.6699 | 22.03 [21.67–22.30] | 0.44 [0.40–0.45] | 119.3 [119.2–119.4] |
| ranger | 0.18.0 | 0.9630 | 0.9656 | 1.3350 | 4.00 [4.00–5.00] | 1.00 [1.00–2.00] | 199.2 [199.1–199.3] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.9630 | 0.9656 | 1.3350 | 0.16 [0.15–0.16] | 0.00 [0.00–0.00] | 1.8 [1.8–1.8] |
| v | V 0.5.2 | 0.9630 | 0.9656 | 1.3350 | 0.34 [0.34–0.35] | 0.00 [0.00–0.00] | 3.0 [3.0–3.0] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.9630 | 0.9656 | 1.3350 | 0.16 [0.15–0.17] | 0.00 [0.00–0.00] | 1.9 [1.9–1.9] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 0.9630 | 0.9656 | 1.3350 | 0.24 [0.24–0.26] | 0.00 [0.00–0.00] | 2.5 [2.5–2.5] |

| Engine pair | Label agreement | Differing rows | Max probability gap | Probability RMSE |
|---|---|---|---|---|
| blood vs scikit-learn | 0.9259 | 4 | 1.000000 | 0.222222 |
| blood vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs ranger | 0.9259 | 4 | 1.000000 | 0.222222 |
| scikit-learn vs rust | 0.9259 | 4 | 1.000000 | 0.222222 |
| scikit-learn vs v | 0.9259 | 4 | 1.000000 | 0.222222 |
| scikit-learn vs odin | 0.9259 | 4 | 1.000000 | 0.222222 |
| scikit-learn vs kova | 0.9259 | 4 | 1.000000 | 0.222222 |
| ranger vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| v vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| v vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |
| odin vs kova | 1.0000 | 0 | 0.000000 | 0.000000 |

#### concrete_one_tree

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 8.057 | 4.934 | 0.7604 | 1.33 [1.32–1.35] | 0.02 [0.02–0.02] | 2.9 [2.9–3.0] |
| scikit-learn | 1.10.0 | 7.842 | 4.637 | 0.7730 | 21.78 [21.65–22.06] | 0.55 [0.48–0.56] | 119.3 [119.2–119.4] |
| ranger | 0.18.0 | 6.976 | 4.403 | 0.8204 | 5.00 [4.00–5.00] | 1.00 [1.00–2.00] | 199.0 [199.0–199.2] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 8.057 | 4.934 | 0.7604 | 1.40 [1.40–1.47] | 0.03 [0.02–0.03] | 2.5 [2.4–2.5] |
| v | V 0.5.2 | 8.057 | 4.934 | 0.7604 | 3.86 [3.82–3.88] | 0.03 [0.03–0.03] | 4.5 [4.5–4.5] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 8.057 | 4.934 | 0.7604 | 1.53 [1.51–1.58] | 0.02 [0.02–0.02] | 2.9 [2.9–2.9] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 8.057 | 4.934 | 0.7604 | 1.98 [1.97–1.99] | 0.03 [0.03–0.03] | 3.4 [3.4–3.4] |

| Engine pair |  |  | Max prediction gap | Prediction RMSE |
|---|---|---|---|---|
| blood vs scikit-learn |  |  | 17.443743 | 2.637138 |
| blood vs ranger |  |  | 30.088733 | 3.755496 |
| blood vs rust |  |  | 0.000000 | 0.000000 |
| blood vs v |  |  | 0.000000 | 0.000000 |
| blood vs odin |  |  | 0.000000 | 0.000000 |
| blood vs kova |  |  | 0.000000 | 0.000000 |
| scikit-learn vs ranger |  |  | 30.088733 | 3.371696 |
| scikit-learn vs rust |  |  | 17.443743 | 2.637138 |
| scikit-learn vs v |  |  | 17.443743 | 2.637138 |
| scikit-learn vs odin |  |  | 17.443743 | 2.637138 |
| scikit-learn vs kova |  |  | 17.443743 | 2.637138 |
| ranger vs rust |  |  | 30.088733 | 3.755496 |
| ranger vs v |  |  | 30.088733 | 3.755496 |
| ranger vs odin |  |  | 30.088733 | 3.755496 |
| ranger vs kova |  |  | 30.088733 | 3.755496 |
| rust vs v |  |  | 0.000000 | 0.000000 |
| rust vs odin |  |  | 0.000000 | 0.000000 |
| rust vs kova |  |  | 0.000000 | 0.000000 |
| v vs odin |  |  | 0.000000 | 0.000000 |
| v vs kova |  |  | 0.000000 | 0.000000 |
| odin vs kova |  |  | 0.000000 | 0.000000 |

## Out-of-bag diagnostics

Blood and Kova compute OOB predictions only from trees that did not include a training row in their bootstrap sample. `coverage` is the share of training rows with at least one such tree; `mean count` is the average number of OOB trees per row. These figures are diagnostics and are not measured forest timings.

| Experiment | Engine | Coverage | Mean count | OOB accuracy | OOB log loss | OOB RMSE | OOB time (ms) |
|---|---|---|---|---|---|---|---|
| parity_class_tree | blood | 0.000 | 0.0 | — | — | — | 0.00 |
| parity_class_tree | kova | 0.000 | 0.0 | — | — | — | 0.00 |
| parity_reg_tree | blood | 0.000 | 0.0 | — | — | — | 0.00 |
| parity_reg_tree | kova | 0.000 | 0.0 | — | — | — | 0.00 |
| wine_one_tree | blood | 0.000 | 0.0 | — | — | — | 0.00 |
| wine_one_tree | kova | 0.000 | 0.0 | — | — | — | 0.00 |
| wine_forest | blood | 1.000 | 73.5 | 0.9677 | 0.1474 | — | 0.32 |
| wine_forest | kova | 1.000 | 73.5 | 0.9677 | 0.1474 | — | 0.32 |
| concrete_one_tree | blood | 0.000 | 0.0 | — | — | — | 0.01 |
| concrete_one_tree | kova | 0.000 | 0.0 | — | — | — | 0.01 |
| concrete_forest | blood | 1.000 | 73.6 | — | — | 5.227 | 5.50 |
| concrete_forest | kova | 1.000 | 73.6 | — | — | 5.227 | 5.64 |
| synthetic_class_forest | blood | 1.000 | 36.7 | 0.8817 | 0.4323 | — | 3.57 |
| synthetic_class_forest | kova | 1.000 | 36.7 | 0.8817 | 0.4323 | — | 3.75 |
| synthetic_reg_forest | blood | 1.000 | 36.7 | — | — | 35.463 | 4.50 |
| synthetic_reg_forest | kova | 1.000 | 36.7 | — | — | 35.463 | 4.85 |
| synthetic_class_trees10 | blood | 0.988 | 3.6 | 0.8120 | 2.8760 | — | 0.36 |
| synthetic_class_trees10 | kova | 0.988 | 3.6 | 0.8120 | 2.8760 | — | 0.39 |
| synthetic_class_trees50 | blood | 1.000 | 18.3 | 0.8825 | 0.4933 | — | 1.83 |
| synthetic_class_trees50 | kova | 1.000 | 18.3 | 0.8825 | 0.4933 | — | 1.89 |

## How to read these timings

- Fit, prediction, and peak RSS are medians of 7 trials with rotated engine order; brackets show the minimum and maximum observed values. Accuracy, F1, log loss, RMSE, MAE, and R² are computed from the trial closest to the median fit time; deterministic engines produce the same predictions in every trial. All per-trial scalar records are kept in `results.json`.
- R's elapsed timer has millisecond resolution, so very short ranger prediction times are quantized.
- Peak RSS is a whole-process measure. Comparing runners with different runtimes and input loaders is not the same as comparing model memory alone.
- A faster fit or a higher score on one small split is not a general ranking. Use the shared harness to rerun with more seeds, tree counts or datasets.

## Reproduce

```sh
uv sync --python 3.12
uv run python -m benchmarks.run_benchmarks --threads 8 --trials 7 --engines blood,scikit-learn,ranger,rust,v,odin,kova
```

Raw per-engine outputs and prediction arrays are under `benchmarks/work/runs_lang_mt/`; the summary table is `results/latest_lang_mt/summary.csv` and structured results are `results/latest_lang_mt/results.json`.
