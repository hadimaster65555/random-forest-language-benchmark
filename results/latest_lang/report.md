# Random forests in Blood: comparison with scikit-learn and ranger

Generated 2026-12-27 04:26 UTC on macOS-27.3.1-arm64-arm-64bit.

## What was compared

The same headerless numeric splits were fitted by the selected engines: Blood, scikit-learn's `RandomForestClassifier` / `RandomForestRegressor`, R's `ranger`, and native V, Rust, and Odin runners when selected. The native runners port the same exact forest algorithm as Blood. All forests were built with one worker thread. Fit and predict times measure only the library call inside each engine process; process start-up, file reading and parsing are excluded. Peak RSS is the whole engine process's maximum resident set, so it includes the runtime and input data and is not model-only memory.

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

Native build flags: Rust `cargo build --release`; V `-prod -cflags '-ffp-contract=off'`; Odin `-o:speed`.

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
- **Randomness:** the same seed is supplied to each engine, but each engine has its own pseudo-random stream, so bootstrap samples and feature subsets are not the same draws. Forest predictions are therefore compared statistically, not for bitwise equality.
- **Out-of-bag:** ranger uses `oob.error = FALSE` while fitting so timing excludes OOB work; Blood computes OOB estimates after its timed fit and prediction calls.

## Classification results

### wine_forest

UCI Wine forest with sqrt(13) = 3 features tried per split. Test rows: 54.

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 1.0000 | 1.0000 | 0.1317 | 6.62 | 0.26 | 2.6 |
| scikit-learn | 1.10.0 | 1.0000 | 1.0000 | 0.1350 | 97.82 | 5.10 | 120.1 |
| ranger | 0.18.0 | 1.0000 | 1.0000 | 0.1375 | 9.00 | 3.00 | 202.9 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 1.0000 | 1.0000 | 0.1317 | 6.04 | 0.29 | 2.2 |
| v | V 0.5.2 | 1.0000 | 1.0000 | 0.1317 | 17.92 | 0.31 | 4.2 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 1.0000 | 1.0000 | 0.1317 | 6.76 | 0.30 | 3.9 |

### synthetic_class_forest

Larger three-class forest with 12 features. Test rows: 400.

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.8875 | 0.8875 | 0.3835 | 86.71 | 3.24 | 6.9 |
| scikit-learn | 1.10.0 | 0.8925 | 0.8925 | 0.3616 | 153.59 | 5.38 | 123.8 |
| ranger | 0.18.0 | 0.8925 | 0.8925 | 0.3650 | 83.00 | 10.00 | 214.5 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.8875 | 0.8875 | 0.3835 | 80.05 | 3.63 | 5.0 |
| v | V 0.5.2 | 0.8875 | 0.8875 | 0.3835 | 267.27 | 3.77 | 10.1 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.8875 | 0.8875 | 0.3835 | 107.56 | 3.50 | 26.1 |

## Tree-count scaling on synthetic classification

These runs all use the synthetic classification split with three features tried per split. Only the number of trees changes, so each column can be read down to see how fit time, prediction time and accuracy move with forest size.

| Trees | Engine | Accuracy | Macro-F1 | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|
| 10 | blood | 0.8550 | 0.8549 | 8.73 | 0.27 | 3.9 |
| 10 | scikit-learn | 0.8650 | 0.8648 | 16.82 | 0.70 | 119.5 |
| 10 | ranger | 0.8600 | 0.8598 | 12.00 | 2.00 | 201.7 |
| 10 | rust | 0.8550 | 0.8549 | 8.02 | 0.30 | 2.7 |
| 10 | v | 0.8550 | 0.8549 | 26.80 | 0.32 | 6.7 |
| 10 | odin | 0.8550 | 0.8549 | 10.70 | 0.29 | 5.7 |
| 50 | blood | 0.8675 | 0.8674 | 43.24 | 1.53 | 5.1 |
| 50 | scikit-learn | 0.9025 | 0.9025 | 78.16 | 2.84 | 121.0 |
| 50 | ranger | 0.8975 | 0.8976 | 42.00 | 6.00 | 206.8 |
| 50 | rust | 0.8675 | 0.8674 | 39.89 | 1.76 | 3.7 |
| 50 | v | 0.8675 | 0.8674 | 133.37 | 1.81 | 9.3 |
| 50 | odin | 0.8675 | 0.8674 | 53.43 | 1.54 | 14.7 |

## Regression results

### concrete_forest

UCI Concrete forest with three features tried per split. Test rows: 258.

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 5.379 | 3.796 | 0.8932 | 110.43 | 6.19 | 17.0 |
| scikit-learn | 1.10.0 | 5.350 | 3.737 | 0.8943 | 178.94 | 10.57 | 138.2 |
| ranger | 0.18.0 | 5.275 | 3.773 | 0.8973 | 91.00 | 11.00 | 225.8 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 5.379 | 3.796 | 0.8932 | 117.63 | 6.86 | 13.3 |
| v | V 0.5.2 | 5.379 | 3.796 | 0.8932 | 363.03 | 6.55 | 21.5 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 5.379 | 3.796 | 0.8932 | 132.35 | 5.66 | 48.4 |

### synthetic_reg_forest

Larger noisy regression forest with 10 features. Test rows: 400.

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 32.340 | 23.371 | 0.9052 | 119.76 | 5.31 | 14.7 |
| scikit-learn | 1.10.0 | 32.543 | 23.510 | 0.9040 | 150.48 | 7.45 | 134.3 |
| ranger | 0.18.0 | 31.491 | 22.883 | 0.9101 | 127.00 | 9.00 | 225.8 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 32.340 | 23.371 | 0.9052 | 110.61 | 5.91 | 12.2 |
| v | V 0.5.2 | 32.340 | 23.371 | 0.9052 | 314.80 | 6.02 | 16.4 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 32.340 | 23.371 | 0.9052 | 136.42 | 5.65 | 43.1 |

Metrics on the held-out split: higher accuracy, macro-F1 and R² are better; lower log loss, RMSE and MAE are better.

## Single-tree comparison

The tie-free fixtures (`parity_class`, `parity_reg`) have one informative feature with an unambiguous best split at every node and one noise feature. All three engines fit one unpruned tree without bootstrap or feature subsampling; the harness refuses to finish if their predictions differ beyond a tiny tolerance. The two real-dataset single-tree runs use the same rule but can disagree when equally good splits exist, because each implementation scans features in a different order. This is why full single-tree predictions on Wine and Concrete are reported as agreement rather than required to match bit for bit.

### Tie-free exact checks

#### parity_class_tree

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 1.0000 | 1.0000 | 0.0000 | 0.02 | 0.00 | 2.0 |
| scikit-learn | 1.10.0 | 1.0000 | 1.0000 | 0.0000 | 1.75 | 0.21 | 119.2 |
| ranger | 0.18.0 | 1.0000 | 1.0000 | 0.0000 | 4.00 | 1.00 | 198.5 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 1.0000 | 1.0000 | 0.0000 | 0.00 | 0.00 | 1.6 |
| v | V 0.5.2 | 1.0000 | 1.0000 | 0.0000 | 0.01 | 0.00 | 2.5 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 1.0000 | 1.0000 | 0.0000 | 0.01 | 0.00 | 1.6 |

| Engine pair | Label agreement | Differing rows | Max probability gap | Probability RMSE |
|---|---|---|---|---|
| blood vs scikit-learn | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| v vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |

#### parity_reg_tree

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.500 | 0.500 | 0.9860 | 0.01 | 0.00 | 2.0 |
| scikit-learn | 1.10.0 | 0.500 | 0.500 | 0.9860 | 1.34 | 0.18 | 119.3 |
| ranger | 0.18.0 | 0.500 | 0.500 | 0.9860 | 4.00 | 1.00 | 198.1 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.500 | 0.500 | 0.9860 | 0.00 | 0.00 | 1.5 |
| v | V 0.5.2 | 0.500 | 0.500 | 0.9860 | 0.01 | 0.00 | 2.5 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.500 | 0.500 | 0.9860 | 0.01 | 0.00 | 1.6 |

| Engine pair |  |  | Max prediction gap | Prediction RMSE |
|---|---|---|---|---|
| blood vs scikit-learn |  |  | 0.000000 | 0.000000 |
| blood vs ranger |  |  | 0.000000 | 0.000000 |
| blood vs rust |  |  | 0.000000 | 0.000000 |
| blood vs v |  |  | 0.000000 | 0.000000 |
| blood vs odin |  |  | 0.000000 | 0.000000 |
| scikit-learn vs ranger |  |  | 0.000000 | 0.000000 |
| scikit-learn vs rust |  |  | 0.000000 | 0.000000 |
| scikit-learn vs v |  |  | 0.000000 | 0.000000 |
| scikit-learn vs odin |  |  | 0.000000 | 0.000000 |
| ranger vs rust |  |  | 0.000000 | 0.000000 |
| ranger vs v |  |  | 0.000000 | 0.000000 |
| ranger vs odin |  |  | 0.000000 | 0.000000 |
| rust vs v |  |  | 0.000000 | 0.000000 |
| rust vs odin |  |  | 0.000000 | 0.000000 |
| v vs odin |  |  | 0.000000 | 0.000000 |

### Real-data single trees

#### wine_one_tree

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.9630 | 0.9656 | 1.3350 | 0.14 | 0.00 | 2.2 |
| scikit-learn | 1.10.0 | 0.9259 | 0.9297 | 2.6699 | 2.20 | 0.20 | 119.3 |
| ranger | 0.18.0 | 0.9630 | 0.9656 | 1.3350 | 4.00 | 1.00 | 199.2 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 0.9630 | 0.9656 | 1.3350 | 0.11 | 0.00 | 1.7 |
| v | V 0.5.2 | 0.9630 | 0.9656 | 1.3350 | 0.39 | 0.00 | 3.0 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 0.9630 | 0.9656 | 1.3350 | 0.13 | 0.00 | 1.8 |

| Engine pair | Label agreement | Differing rows | Max probability gap | Probability RMSE |
|---|---|---|---|---|
| blood vs scikit-learn | 0.9259 | 4 | 1.000000 | 0.222222 |
| blood vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs ranger | 0.9259 | 4 | 1.000000 | 0.222222 |
| scikit-learn vs rust | 0.9259 | 4 | 1.000000 | 0.222222 |
| scikit-learn vs v | 0.9259 | 4 | 1.000000 | 0.222222 |
| scikit-learn vs odin | 0.9259 | 4 | 1.000000 | 0.222222 |
| ranger vs rust | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| ranger vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs v | 1.0000 | 0 | 0.000000 | 0.000000 |
| rust vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |
| v vs odin | 1.0000 | 0 | 0.000000 | 0.000000 |

#### concrete_one_tree

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 8.057 | 4.934 | 0.7604 | 1.37 | 0.02 | 2.9 |
| scikit-learn | 1.10.0 | 7.842 | 4.637 | 0.7730 | 3.16 | 0.24 | 119.3 |
| ranger | 0.18.0 | 6.976 | 4.403 | 0.8204 | 5.00 | 1.00 | 199.0 |
| rust | rustc 1.103.0-nightly (087137af9 2026-12-26) | 8.057 | 4.934 | 0.7604 | 1.36 | 0.03 | 2.4 |
| v | V 0.5.2 | 8.057 | 4.934 | 0.7604 | 4.23 | 0.03 | 4.4 |
| odin | /Users/hadimaster/.local/bin/odin version dev-2026-12-nightly:0cb00f8 | 8.057 | 4.934 | 0.7604 | 1.59 | 0.02 | 2.9 |

| Engine pair |  |  | Max prediction gap | Prediction RMSE |
|---|---|---|---|---|
| blood vs scikit-learn |  |  | 17.443743 | 2.637138 |
| blood vs ranger |  |  | 30.088733 | 3.755496 |
| blood vs rust |  |  | 0.000000 | 0.000000 |
| blood vs v |  |  | 0.000000 | 0.000000 |
| blood vs odin |  |  | 0.000000 | 0.000000 |
| scikit-learn vs ranger |  |  | 30.088733 | 3.371696 |
| scikit-learn vs rust |  |  | 17.443743 | 2.637138 |
| scikit-learn vs v |  |  | 17.443743 | 2.637138 |
| scikit-learn vs odin |  |  | 17.443743 | 2.637138 |
| ranger vs rust |  |  | 30.088733 | 3.755496 |
| ranger vs v |  |  | 30.088733 | 3.755496 |
| ranger vs odin |  |  | 30.088733 | 3.755496 |
| rust vs v |  |  | 0.000000 | 0.000000 |
| rust vs odin |  |  | 0.000000 | 0.000000 |
| v vs odin |  |  | 0.000000 | 0.000000 |

## Out-of-bag diagnostics for Blood

Blood computes OOB predictions only from trees that did not include a training row in their bootstrap sample. `coverage` is the share of training rows with at least one such tree; `mean count` is the average number of OOB trees per row. These figures are diagnostics and are not measured forest timings.

| Experiment | Coverage | Mean count | OOB accuracy | OOB log loss | OOB RMSE | OOB time (ms) |
|---|---|---|---|---|---|---|
| parity_class_tree | 0.000 | 0.0 | — | — | — | 0.00 |
| parity_reg_tree | 0.000 | 0.0 | — | — | — | 0.00 |
| wine_one_tree | 0.000 | 0.0 | — | — | — | 0.00 |
| wine_forest | 1.000 | 74.1 | 0.9758 | 0.1544 | — | 0.31 |
| concrete_one_tree | 0.000 | 0.0 | — | — | — | 0.01 |
| concrete_forest | 1.000 | 73.5 | — | — | 5.172 | 5.55 |
| synthetic_class_forest | 1.000 | 36.9 | 0.8783 | 0.4107 | — | 3.35 |
| synthetic_reg_forest | 1.000 | 36.9 | — | — | 36.722 | 4.71 |
| synthetic_class_trees10 | 0.988 | 3.7 | 0.7901 | 2.4236 | — | 0.38 |
| synthetic_class_trees50 | 1.000 | 18.4 | 0.8708 | 0.5223 | — | 1.82 |

## How to read these timings

- Each configuration is a single run. Timings can move with CPU frequency, cache state and scheduling noise; no confidence intervals are reported.
- R's elapsed timer has millisecond resolution, so very short ranger prediction times are quantized.
- Peak RSS is a whole-process measure. Comparing runners with different runtimes and input loaders is not the same as comparing model memory alone.
- A faster fit or a higher score on one small split is not a general ranking. Use the shared harness to rerun with more seeds, tree counts or datasets.

## Reproduce

```sh
uv sync --python 3.12
uv run python -m benchmarks.run_benchmarks --threads 1 --engines blood,scikit-learn,ranger,rust,v,odin
```

Raw per-engine outputs and prediction arrays are under `benchmarks/work/runs_lang/`; the summary table is `results/latest_lang/summary.csv` and structured results are `results/latest_lang/results.json`.
