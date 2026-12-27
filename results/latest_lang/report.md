# Random forests in Blood: multi-language comparison

Generated 2026-12-27 07:10 UTC on macOS-27.3.1-arm64-arm-64bit.

## What was compared

The same headerless numeric splits were fitted by the selected engines: Blood, scikit-learn's `RandomForestClassifier` / `RandomForestRegressor`, R's `ranger`, and native Rust, V, Odin, and Kova runners when selected. The native runners port the same exact forest algorithm as Blood and include the same feature validation in their timed fit and prediction calls. All forests were built with one worker thread; each cell uses the median of 7 runs with rotated engine order. Fit and predict times measure only the library call inside each engine process; process start-up, file reading and parsing are excluded. Peak RSS is the whole engine process's maximum resident set, so it includes the runtime and input data and is not model-only memory.

## Environment and versions

| Component | Value |
|---|---|
| platform | macOS-27.3.1-arm64-arm-64bit |
| cpu | Apple M1 |
| memory | 8.0 GiB |
| threads | 1 |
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
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 1.0000 | 1.0000 | 0.1317 | 6.61 [6.57–6.73] | 0.26 [0.26–0.28] | 2.6 [2.6–2.7] |
| scikit-learn | 1.10.0 | 1.0000 | 1.0000 | 0.1350 | 96.60 [96.18–96.83] | 5.10 [5.07–5.20] | 120.0 [119.9–120.1] |
| ranger | 0.18.0 | 1.0000 | 1.0000 | 0.1375 | 9.00 [8.00–9.00] | 3.00 [2.00–3.00] | 202.4 [202.3–202.5] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 1.0000 | 1.0000 | 0.1317 | 5.70 [5.64–5.78] | 0.26 [0.26–0.37] | 2.0 [2.0–2.0] |
| v | V 0.5.2 | 1.0000 | 1.0000 | 0.1317 | 14.67 [14.64–15.08] | 0.29 [0.29–0.30] | 3.8 [3.8–3.8] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 1.0000 | 1.0000 | 0.1317 | 6.15 [6.12–6.19] | 0.26 [0.25–0.26] | 2.4 [2.4–2.4] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 1.0000 | 1.0000 | 0.1317 | 8.75 [8.72–8.83] | 0.29 [0.29–0.30] | 2.4 [2.4–2.4] |

### synthetic_class_forest

Larger three-class forest with 12 features. Test rows: 400.

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.8875 | 0.8875 | 0.3835 | 86.31 [86.22–86.71] | 3.20 [3.09–3.23] | 6.9 [6.9–6.9] |
| scikit-learn | 1.10.0 | 0.8925 | 0.8925 | 0.3616 | 152.16 [151.95–152.90] | 5.39 [5.36–5.41] | 123.9 [123.8–124.1] |
| ranger | 0.18.0 | 0.8925 | 0.8925 | 0.3650 | 77.00 [77.00–78.00] | 9.00 [9.00–10.00] | 213.6 [213.0–214.7] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.8875 | 0.8875 | 0.3835 | 76.47 [76.35–76.74] | 3.23 [3.20–3.30] | 4.1 [4.1–4.1] |
| v | V 0.5.2 | 0.8875 | 0.8875 | 0.3835 | 218.17 [217.33–219.07] | 3.48 [3.46–3.51] | 8.4 [8.0–8.5] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.8875 | 0.8875 | 0.3835 | 92.65 [92.44–93.81] | 3.03 [2.98–3.08] | 6.3 [6.2–6.3] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 0.8875 | 0.8875 | 0.3835 | 123.12 [122.99–124.45] | 3.46 [3.44–3.50] | 4.8 [4.8–4.8] |

## Tree-count scaling on synthetic classification

These runs all use the synthetic classification split with three features tried per split. Only the number of trees changes, so each column can be read down to see how fit time, prediction time and accuracy move with forest size.

| Trees | Engine | Accuracy | Macro-F1 | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|
| 10 | blood | 0.8550 | 0.8549 | 8.68 [8.62–8.74] | 0.27 [0.27–0.28] | 3.9 [3.9–3.9] |
| 10 | scikit-learn | 0.8650 | 0.8648 | 17.03 [16.79–17.19] | 0.69 [0.68–0.71] | 119.5 [119.4–119.6] |
| 10 | ranger | 0.8600 | 0.8598 | 12.00 [12.00–13.00] | 2.00 [2.00–3.00] | 201.6 [201.5–201.7] |
| 10 | rust | 0.8550 | 0.8549 | 7.75 [7.65–7.91] | 0.30 [0.30–0.31] | 2.7 [2.7–2.7] |
| 10 | v | 0.8550 | 0.8549 | 21.98 [21.88–22.04] | 0.32 [0.31–0.33] | 6.7 [6.7–6.7] |
| 10 | odin | 0.8550 | 0.8549 | 9.25 [9.19–9.35] | 0.27 [0.26–0.27] | 3.6 [3.6–3.6] |
| 10 | kova | 0.8550 | 0.8549 | 12.34 [12.27–12.48] | 0.32 [0.31–0.32] | 3.2 [3.2–3.2] |
| 50 | blood | 0.8675 | 0.8674 | 43.08 [42.92–43.30] | 1.53 [1.49–1.55] | 5.2 [5.1–5.2] |
| 50 | scikit-learn | 0.9025 | 0.9025 | 77.35 [77.02–78.02] | 2.77 [2.72–2.78] | 120.9 [120.9–121.2] |
| 50 | ranger | 0.8975 | 0.8976 | 42.00 [41.00–42.00] | 6.00 [6.00–6.00] | 206.9 [206.7–207.3] |
| 50 | rust | 0.8675 | 0.8674 | 38.13 [38.03–38.25] | 1.58 [1.55–1.59] | 3.3 [3.3–3.3] |
| 50 | v | 0.8675 | 0.8674 | 108.95 [108.65–110.08] | 1.71 [1.70–1.72] | 6.7 [6.7–6.8] |
| 50 | odin | 0.8675 | 0.8674 | 46.14 [45.94–46.31] | 1.43 [1.41–1.47] | 4.8 [4.8–4.8] |
| 50 | kova | 0.8675 | 0.8674 | 61.33 [61.19–62.58] | 1.68 [1.65–1.75] | 3.9 [3.9–3.9] |

## Regression results

### concrete_forest

UCI Concrete forest with three features tried per split. Test rows: 258.

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 5.379 | 3.796 | 0.8932 | 110.05 [109.73–110.25] | 6.16 [5.76–6.60] | 17.0 [17.0–17.0] |
| scikit-learn | 1.10.0 | 5.350 | 3.737 | 0.8943 | 178.68 [177.64–181.16] | 10.79 [10.65–10.95] | 138.2 [138.1–138.3] |
| ranger | 0.18.0 | 5.275 | 3.773 | 0.8973 | 91.00 [91.00–93.00] | 11.00 [10.00–11.00] | 226.8 [225.1–227.5] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 5.379 | 3.796 | 0.8932 | 116.96 [116.42–118.27] | 5.51 [5.25–5.89] | 8.5 [8.4–8.8] |
| v | V 0.5.2 | 5.379 | 3.796 | 0.8932 | 311.81 [311.38–324.11] | 6.07 [5.88–6.35] | 20.1 [19.6–20.1] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 5.379 | 3.796 | 0.8932 | 126.18 [125.81–126.78] | 5.54 [5.05–5.66] | 41.4 [41.4–41.4] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 5.379 | 3.796 | 0.8932 | 154.09 [153.41–160.53] | 6.21 [5.96–6.36] | 9.2 [9.1–9.4] |

### synthetic_reg_forest

Larger noisy regression forest with 10 features. Test rows: 400.

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 32.340 | 23.371 | 0.9052 | 119.16 [118.86–120.31] | 5.38 [5.29–5.58] | 14.7 [14.7–14.7] |
| scikit-learn | 1.10.0 | 32.543 | 23.510 | 0.9040 | 149.99 [149.17–151.55] | 7.46 [7.43–7.81] | 134.2 [134.1–134.3] |
| ranger | 0.18.0 | 31.491 | 22.883 | 0.9101 | 127.00 [127.00–128.00] | 9.00 [9.00–10.00] | 226.0 [225.7–226.1] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 32.340 | 23.371 | 0.9052 | 103.58 [103.32–103.84] | 4.98 [4.88–5.04] | 8.4 [8.4–8.8] |
| v | V 0.5.2 | 32.340 | 23.371 | 0.9052 | 288.15 [287.82–289.11] | 5.37 [5.15–5.39] | 16.5 [16.5–16.6] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 32.340 | 23.371 | 0.9052 | 125.91 [125.51–126.33] | 4.65 [4.43–4.79] | 38.4 [38.4–38.4] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 32.340 | 23.371 | 0.9052 | 154.47 [154.20–155.29] | 5.50 [5.41–6.15] | 9.3 [9.3–9.3] |

Metrics on the held-out split: higher accuracy, macro-F1 and R² are better; lower log loss, RMSE and MAE are better.

## Single-tree comparison

The tie-free fixtures (`parity_class`, `parity_reg`) have one informative feature with an unambiguous best split at every node and one noise feature. All three selected engines fit one unpruned tree without bootstrap or feature subsampling; the harness refuses to finish if their predictions differ beyond a tiny tolerance. The two real-dataset single-tree runs use the same rule but can disagree when equally good splits exist, because each implementation scans features in a different order. This is why full single-tree predictions on Wine and Concrete are reported as agreement rather than required to match bit for bit.

### Tie-free exact checks

#### parity_class_tree

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 1.0000 | 1.0000 | 0.0000 | 0.01 [0.01–0.01] | 0.00 [0.00–0.00] | 2.0 [2.0–2.0] |
| scikit-learn | 1.10.0 | 1.0000 | 1.0000 | 0.0000 | 1.66 [1.59–1.76] | 0.18 [0.18–0.19] | 119.3 [119.2–119.5] |
| ranger | 0.18.0 | 1.0000 | 1.0000 | 0.0000 | 4.00 [3.00–5.00] | 1.00 [1.00–2.00] | 198.5 [198.4–198.6] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 1.0000 | 1.0000 | 0.0000 | 0.01 [0.01–0.01] | 0.00 [0.00–0.00] | 1.6 [1.6–1.6] |
| v | V 0.5.2 | 1.0000 | 1.0000 | 0.0000 | 0.01 [0.01–0.01] | 0.00 [0.00–0.00] | 2.5 [2.5–2.5] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 1.0000 | 1.0000 | 0.0000 | 0.01 [0.01–0.01] | 0.00 [0.00–0.00] | 1.7 [1.7–1.7] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 1.0000 | 1.0000 | 0.0000 | 0.01 [0.01–0.02] | 0.00 [0.00–0.00] | 1.9 [1.9–1.9] |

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
| scikit-learn | 1.10.0 | 0.500 | 0.500 | 0.9860 | 1.37 [1.35–1.43] | 0.19 [0.18–0.20] | 119.2 [119.1–119.4] |
| ranger | 0.18.0 | 0.500 | 0.500 | 0.9860 | 3.00 [3.00–5.00] | 1.00 [1.00–1.00] | 198.1 [198.0–198.2] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.500 | 0.500 | 0.9860 | 0.01 [0.01–0.01] | 0.00 [0.00–0.00] | 1.6 [1.6–1.6] |
| v | V 0.5.2 | 0.500 | 0.500 | 0.9860 | 0.01 [0.01–0.02] | 0.00 [0.00–0.00] | 2.5 [2.5–2.5] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.500 | 0.500 | 0.9860 | 0.01 [0.01–0.01] | 0.00 [0.00–0.00] | 1.7 [1.7–1.7] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 0.500 | 0.500 | 0.9860 | 0.01 [0.01–0.02] | 0.00 [0.00–0.00] | 1.9 [1.9–1.9] |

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
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.9630 | 0.9656 | 1.3350 | 0.13 [0.13–0.14] | 0.00 [0.00–0.00] | 2.2 [2.2–2.2] |
| scikit-learn | 1.10.0 | 0.9259 | 0.9297 | 2.6699 | 1.84 [1.82–1.87] | 0.19 [0.19–0.21] | 119.3 [119.1–119.4] |
| ranger | 0.18.0 | 0.9630 | 0.9656 | 1.3350 | 4.00 [4.00–5.00] | 1.00 [1.00–2.00] | 199.2 [199.2–199.2] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.9630 | 0.9656 | 1.3350 | 0.11 [0.11–0.11] | 0.00 [0.00–0.00] | 1.8 [1.8–1.8] |
| v | V 0.5.2 | 0.9630 | 0.9656 | 1.3350 | 0.30 [0.30–0.31] | 0.00 [0.00–0.00] | 3.0 [3.0–3.0] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.9630 | 0.9656 | 1.3350 | 0.12 [0.12–0.13] | 0.00 [0.00–0.00] | 1.9 [1.9–1.9] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 0.9630 | 0.9656 | 1.3350 | 0.18 [0.18–0.19] | 0.00 [0.00–0.00] | 2.1 [2.1–2.1] |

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
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 8.057 | 4.934 | 0.7604 | 1.32 [1.32–1.34] | 0.02 [0.02–0.02] | 2.9 [2.9–3.0] |
| scikit-learn | 1.10.0 | 7.842 | 4.637 | 0.7730 | 3.12 [3.10–3.14] | 0.23 [0.23–0.27] | 119.3 [119.2–119.4] |
| ranger | 0.18.0 | 6.976 | 4.403 | 0.8204 | 5.00 [4.00–5.00] | 1.00 [1.00–2.00] | 199.0 [199.0–199.1] |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 8.057 | 4.934 | 0.7604 | 1.34 [1.34–1.37] | 0.03 [0.03–0.03] | 2.4 [2.4–2.4] |
| v | V 0.5.2 | 8.057 | 4.934 | 0.7604 | 3.83 [3.78–4.08] | 0.03 [0.03–0.03] | 4.5 [4.5–4.5] |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 8.057 | 4.934 | 0.7604 | 1.48 [1.47–1.50] | 0.02 [0.02–0.03] | 2.9 [2.9–2.9] |
| kova | kova 0.2.0 (commit d5fbf30f0f47) | 8.057 | 4.934 | 0.7604 | 1.91 [1.91–1.95] | 0.03 [0.03–0.03] | 3.0 [3.0–3.0] |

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
| wine_forest | blood | 1.000 | 74.1 | 0.9758 | 0.1544 | — | 0.32 |
| wine_forest | kova | 1.000 | 74.1 | 0.9758 | 0.1544 | — | 0.32 |
| concrete_one_tree | blood | 0.000 | 0.0 | — | — | — | 0.01 |
| concrete_one_tree | kova | 0.000 | 0.0 | — | — | — | 0.01 |
| concrete_forest | blood | 1.000 | 73.5 | — | — | 5.172 | 5.41 |
| concrete_forest | kova | 1.000 | 73.5 | — | — | 5.172 | 5.61 |
| synthetic_class_forest | blood | 1.000 | 36.9 | 0.8783 | 0.4107 | — | 3.41 |
| synthetic_class_forest | kova | 1.000 | 36.9 | 0.8783 | 0.4107 | — | 3.77 |
| synthetic_reg_forest | blood | 1.000 | 36.9 | — | — | 36.722 | 4.74 |
| synthetic_reg_forest | kova | 1.000 | 36.9 | — | — | 36.722 | 4.86 |
| synthetic_class_trees10 | blood | 0.988 | 3.7 | 0.7901 | 2.4236 | — | 0.38 |
| synthetic_class_trees10 | kova | 0.988 | 3.7 | 0.7901 | 2.4236 | — | 0.40 |
| synthetic_class_trees50 | blood | 1.000 | 18.4 | 0.8708 | 0.5223 | — | 1.83 |
| synthetic_class_trees50 | kova | 1.000 | 18.4 | 0.8708 | 0.5223 | — | 1.91 |

## How to read these timings

- Fit, prediction, and peak RSS are medians of 7 trials with rotated engine order; brackets show the minimum and maximum observed values. Accuracy, F1, log loss, RMSE, MAE, and R² are computed from the trial closest to the median fit time; deterministic engines produce the same predictions in every trial. All per-trial scalar records are kept in `results.json`.
- R's elapsed timer has millisecond resolution, so very short ranger prediction times are quantized.
- Peak RSS is a whole-process measure. Comparing runners with different runtimes and input loaders is not the same as comparing model memory alone.
- A faster fit or a higher score on one small split is not a general ranking. Use the shared harness to rerun with more seeds, tree counts or datasets.

## Reproduce

```sh
uv sync --python 3.12
uv run python -m benchmarks.run_benchmarks --threads 1 --trials 7 --engines blood,scikit-learn,ranger,rust,v,odin,kova
```

Raw per-engine outputs and prediction arrays are under `benchmarks/work/runs_lang/`; the summary table is `results/latest_lang/summary.csv` and structured results are `results/latest_lang/results.json`.
