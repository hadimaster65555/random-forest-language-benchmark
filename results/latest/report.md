# Random forests in Blood: comparison with scikit-learn and ranger

Generated 2026-12-26 10:41 UTC on macOS-27.3.1-arm64-arm-64bit.

## What was compared

The same headerless numeric splits were fitted by three engines: a native Blood implementation (`blood_forest`), scikit-learn's `RandomForestClassifier` / `RandomForestRegressor`, and R's `ranger` package. All forests were built with one worker thread. Fit and predict times measure only the library call inside each engine process; process start-up, file reading and parsing are excluded. Peak RSS is the whole engine process's maximum resident set, so it includes the runtime and input data and is not model-only memory.

## Environment and versions

| Component | Value |
|---|---|
| platform | macOS-27.3.1-arm64-arm-64bit |
| cpu | Apple M1 |
| memory | 8.0 GiB |
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) |
| python | 3.12.12 |
| scikit_learn | 1.10.0 |
| numpy | 2.5.5 |
| r | R version 4.6.1 (2026-06-24) |
| ranger | 0.18.0 |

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
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 1.0000 | 1.0000 | 0.1317 | 6.42 | 0.25 | 2.5 |
| scikit-learn | 1.10.0 | 1.0000 | 1.0000 | 0.1350 | 95.21 | 5.07 | 120.0 |
| ranger | 0.18.0 | 1.0000 | 1.0000 | 0.1375 | 9.00 | 3.00 | 202.4 |

### synthetic_class_forest

Larger three-class forest with 12 features. Test rows: 400.

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.8875 | 0.8875 | 0.3835 | 85.74 | 3.16 | 6.7 |
| scikit-learn | 1.10.0 | 0.8925 | 0.8925 | 0.3616 | 150.45 | 5.36 | 124.1 |
| ranger | 0.18.0 | 0.8925 | 0.8925 | 0.3650 | 76.00 | 9.00 | 213.6 |

## Tree-count scaling on synthetic classification

These runs all use the synthetic classification split with three features tried per split. Only the number of trees changes, so each column can be read down to see how fit time, prediction time and accuracy move with forest size.

| Trees | Engine | Accuracy | Macro-F1 | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|
| 10 | blood | 0.8550 | 0.8549 | 8.57 | 0.27 | 3.7 |
| 10 | scikit-learn | 0.8650 | 0.8648 | 16.73 | 0.68 | 119.5 |
| 10 | ranger | 0.8600 | 0.8598 | 12.00 | 2.00 | 201.6 |
| 50 | blood | 0.8675 | 0.8674 | 42.98 | 1.51 | 5.0 |
| 50 | scikit-learn | 0.9025 | 0.9025 | 76.84 | 2.79 | 121.0 |
| 50 | ranger | 0.8975 | 0.8976 | 41.00 | 6.00 | 207.2 |

## Regression results

### concrete_forest

UCI Concrete forest with three features tried per split. Test rows: 258.

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 5.379 | 3.796 | 0.8932 | 109.22 | 5.85 | 16.8 |
| scikit-learn | 1.10.0 | 5.350 | 3.737 | 0.8943 | 177.09 | 10.78 | 138.1 |
| ranger | 0.18.0 | 5.275 | 3.773 | 0.8973 | 91.00 | 10.00 | 225.8 |

### synthetic_reg_forest

Larger noisy regression forest with 10 features. Test rows: 400.

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 32.340 | 23.371 | 0.9052 | 117.74 | 5.40 | 14.5 |
| scikit-learn | 1.10.0 | 32.543 | 23.510 | 0.9040 | 149.55 | 7.49 | 134.1 |
| ranger | 0.18.0 | 31.491 | 22.883 | 0.9101 | 126.00 | 9.00 | 225.7 |

Metrics on the held-out split: higher accuracy, macro-F1 and R² are better; lower log loss, RMSE and MAE are better.

## Single-tree comparison

The tie-free fixtures (`parity_class`, `parity_reg`) have one informative feature with an unambiguous best split at every node and one noise feature. All three engines fit one unpruned tree without bootstrap or feature subsampling; the harness refuses to finish if their predictions differ beyond a tiny tolerance. The two real-dataset single-tree runs use the same rule but can disagree when equally good splits exist, because each implementation scans features in a different order. This is why full single-tree predictions on Wine and Concrete are reported as agreement rather than required to match bit for bit.

### Tie-free exact checks

#### parity_class_tree

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 1.0000 | 1.0000 | 0.0000 | 0.00 | 0.00 | 1.8 |
| scikit-learn | 1.10.0 | 1.0000 | 1.0000 | 0.0000 | 1.64 | 0.19 | 119.3 |
| ranger | 0.18.0 | 1.0000 | 1.0000 | 0.0000 | 4.00 | 2.00 | 198.5 |

| Engine pair | Label agreement | Differing rows | Max probability gap | Probability RMSE |
|---|---|---|---|---|
| blood vs scikit-learn | 1.0000 | 0 | 0.000000 | 0.000000 |
| blood vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |

#### parity_reg_tree

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.500 | 0.500 | 0.9860 | 0.01 | 0.00 | 1.8 |
| scikit-learn | 1.10.0 | 0.500 | 0.500 | 0.9860 | 1.35 | 0.18 | 119.2 |
| ranger | 0.18.0 | 0.500 | 0.500 | 0.9860 | 4.00 | 1.00 | 198.1 |

| Engine pair |  |  | Max prediction gap | Prediction RMSE |
|---|---|---|---|---|
| blood vs scikit-learn |  |  | 0.000000 | 0.000000 |
| blood vs ranger |  |  | 0.000000 | 0.000000 |
| scikit-learn vs ranger |  |  | 0.000000 | 0.000000 |

### Real-data single trees

#### wine_one_tree

| Engine | Version | Accuracy | Macro-F1 | Log loss | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 0.9630 | 0.9656 | 1.3350 | 0.13 | 0.00 | 2.0 |
| scikit-learn | 1.10.0 | 0.9259 | 0.9297 | 2.6699 | 1.83 | 0.19 | 119.2 |
| ranger | 0.18.0 | 0.9630 | 0.9656 | 1.3350 | 4.00 | 2.00 | 199.3 |

| Engine pair | Label agreement | Differing rows | Max probability gap | Probability RMSE |
|---|---|---|---|---|
| blood vs scikit-learn | 0.9259 | 4 | 1.000000 | 0.222222 |
| blood vs ranger | 1.0000 | 0 | 0.000000 | 0.000000 |
| scikit-learn vs ranger | 0.9259 | 4 | 1.000000 | 0.222222 |

#### concrete_one_tree

| Engine | Version | RMSE | MAE | R² | Fit (ms) | Predict (ms) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) | 8.057 | 4.934 | 0.7604 | 1.36 | 0.02 | 2.8 |
| scikit-learn | 1.10.0 | 7.842 | 4.637 | 0.7730 | 3.15 | 0.23 | 119.3 |
| ranger | 0.18.0 | 6.976 | 4.403 | 0.8204 | 5.00 | 1.00 | 199.0 |

| Engine pair |  |  | Max prediction gap | Prediction RMSE |
|---|---|---|---|---|
| blood vs scikit-learn |  |  | 17.443743 | 2.637138 |
| blood vs ranger |  |  | 30.088733 | 3.755496 |
| scikit-learn vs ranger |  |  | 30.088733 | 3.371696 |

## Out-of-bag diagnostics for Blood

Blood computes OOB predictions only from trees that did not include a training row in their bootstrap sample. `coverage` is the share of training rows with at least one such tree; `mean count` is the average number of OOB trees per row. These figures are diagnostics and are not measured forest timings.

| Experiment | Coverage | Mean count | OOB accuracy | OOB log loss | OOB RMSE | OOB time (ms) |
|---|---|---|---|---|---|---|
| parity_class_tree | 0.000 | 0.0 | — | — | — | 0.00 |
| parity_reg_tree | 0.000 | 0.0 | — | — | — | 0.00 |
| wine_one_tree | 0.000 | 0.0 | — | — | — | 0.00 |
| wine_forest | 1.000 | 74.1 | 0.9758 | 0.1544 | — | 0.38 |
| concrete_one_tree | 0.000 | 0.0 | — | — | — | 0.02 |
| concrete_forest | 1.000 | 73.5 | — | — | 5.172 | 6.23 |
| synthetic_class_forest | 1.000 | 36.9 | 0.8783 | 0.4107 | — | 4.08 |
| synthetic_reg_forest | 1.000 | 36.9 | — | — | 36.722 | 5.35 |
| synthetic_class_trees10 | 0.988 | 3.7 | 0.7901 | 2.4236 | — | 0.45 |
| synthetic_class_trees50 | 1.000 | 18.4 | 0.8708 | 0.5223 | — | 2.12 |

## How to read these timings

- Each configuration is a single run. Timings can move with CPU frequency, cache state and scheduling noise; no confidence intervals are reported.
- R's elapsed timer has millisecond resolution, so very short ranger prediction times are quantized.
- Peak RSS is a whole-process measure. Comparing runners with different runtimes and input loaders is not the same as comparing model memory alone.
- A faster fit or a higher score on one small split is not a general ranking. Use the shared harness to rerun with more seeds, tree counts or datasets.

## Reproduce

```sh
uv sync --python 3.12
uv run python -m benchmarks.run_benchmarks
```

Raw per-engine outputs and prediction arrays are under `benchmarks/work/runs/`; the summary table is `results/latest/summary.csv` and structured results are `results/latest/results.json`.
