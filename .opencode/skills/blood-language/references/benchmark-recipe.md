# Benchmark recipe: Blood vs scikit-learn vs ranger

This is the exact protocol used by `benchmarks/run_benchmarks.py`.

## Fairness checklist

1. **One split, three engines.** `prepare_data.py` writes identical headerless TSV files:
   - `train.tsv`: `feature_1 \t ... \t feature_p \t target`
   - `test.tsv`: `feature_1 \t ... \t feature_p`
   - Held-out targets stay in `test_targets.json`; engines never see them while predicting.
2. **Explicit hyperparameters.** Never rely on library defaults that differ across engines. Resolve `sqrt`/`log2` to an integer and pass the same number as Blood `max_features`, scikit-learn `max_features`, and ranger `mtry`.
3. **Leaf controls.** Blood and scikit-learn take `min_samples_leaf` and `min_samples_split`. Ranger stops splitting when `num_samples_node <= min.node.size` and requires each child to have at least `min.bucket`. The shared mapping is:
   - `min.bucket = min_samples_leaf`
   - `min.node.size = max(min_samples_split - 1, 2 * min_samples_leaf - 1, 1)`
4. **Same task semantics.** Classification uses Gini splits and averaged leaf probabilities. Set ranger `probability = TRUE`; scikit-learn averages leaf class fractions; Blood stores and averages leaf class counts normalized per tree. Regression uses squared-error / variance splits and leaf mean averages in all three.
5. **Threads.** Force `n_jobs = 1`, ranger `num.threads = 1`, and `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`. Blood's library is single-threaded.
6. **Timing boundaries.** Build the Blood release binary before measuring. Read and parse data before starting the timer. Time only:
   - Blood: `fit_classifier`/`fit_regressor`, then `predict_proba`/`predict`
   - scikit-learn: `model.fit`, then `model.predict_proba`/`model.predict`
   - ranger: `ranger(...)`, then `predict(...)`
   Parsing, JSON encoding, label argmax, metrics, and OOB computation are outside fit/predict timers.
7. **No hidden OOB cost.** Set ranger `oob.error = FALSE` and scikit-learn `oob_score = False` for timed fits. Blood computes OOB estimates after the timed prediction call and reports them separately.
8. **Peak memory is separate.** Each engine process runs under `/usr/bin/time -l` (macOS) or `/usr/bin/time -v` (Linux). Report peak RSS as whole-process memory including runtime and loaded inputs; do not label it model-only memory.
9. **Same seed, different streams.** Each library has its own PRNG. Same seed gives reproducibility within an engine, not identical bootstrap samples across engines. Compare metrics across seeds; use tie-free fixtures for exact cross-engine correctness.

## Blood runner interface

Compiled from `main.blood` (entry `blood_forest.cli.main`):

```sh
/Users/hadimaster/.blood/bin/blood build --release -o bin/blood_forest_runner
./bin/blood_forest_runner TASK TRAIN_TSV TEST_TSV OUTPUT_PREFIX \
  TREES MAX_FEATURES MAX_DEPTH MIN_LEAF MIN_SPLIT BOOTSTRAP SAMPLE_FRACTION SEED CLASSES
```

- `TASK`: `classification` or `regression`.
- `MAX_FEATURES`: integer, or `sqrt` / `log2`.
- `BOOTSTRAP`: `0` or `1`.
- `CLASSES`: number of classes for classification; `0` for regression (all target values must be integer-coded `0..K-1`).
- Output files:
  - classification: `PREFIX.probabilities.json` (row-major `rows*K` flat array), `PREFIX.labels.json`
  - regression: `PREFIX.predictions.json`
  - timing: `PREFIX.timing.json` (`train_ns`, `predict_ns`, `oob_ns`, row/feature counts)
  - OOB: `PREFIX.oob_values.json`, `PREFIX.oob_counts.json` (values are 0 where count is 0)

### Timing in Blood

```blood
let fit_timer = std.time.Timer.start()
let model = fit_classifier(data, n_classes, config) catch { _ => fail Failure.Fit }
let train_ns = fit_timer.elapsed_ns()

let predict_timer = std.time.Timer.start()
let probabilities = model.predict_proba(test_features, test_rows) catch { _ => fail Failure.Fit }
let predict_ns = predict_timer.elapsed_ns()
```

Functions using `Timer` need `std.sys.Clock`; CLI code reading files needs `std.sys.Fs`, arguments need `std.sys.Env`, and output needs `std.sys.Stdio`.

### Serializing predictions

`std.json.encode(probabilities)` uses shortest round-trip float text, so the Python orchestrator reads back exactly the bits the engine wrote (within JSON decimal parsing). `std.json.encode` of `Vec<u64>` works for labels and OOB counts.

## Binary scaling runner (100 columns, up to 1M rows)

Large-matrix comparisons use little-endian float64 files instead of TSV to avoid text size and parsing overhead:

```sh
./bin/blood_forest_runner classification-bin \
  TRAIN_X.f64 TRAIN_Y.f64 TEST_X.f64 OUTPUT_PREFIX \
  TREES MAX_FEATURES MAX_DEPTH MIN_LEAF MIN_SPLIT BOOTSTRAP SAMPLE_FRACTION SEED CLASSES COLUMNS
```

- Feature files are row-major `ROWS * COLUMNS` float64; target files are `ROWS` float64 (classification labels are `0.0` / `1.0`).
- Outputs are the same `.probabilities.json`, `.labels.json` / `.predictions.json` and `.timing.json` names as the TSV runner. OOB is skipped in this runner; `oob_ns` is `0` and no OOB files are written.
- `read_f64s` reads bounded 8,192-value chunks through `std.sys.Fs.open_os` + `std.sys.Fs.read_exact_at` and closes via `errdefer`, so loading a 1M × 100 matrix does not keep a second full byte copy. Convert little-endian bytes with `std.f64.from_bits` and return `Vec<f64>`.
- Python (`run_python_scaling.py`) uses `np.fromfile(dtype="<f8")`; R (`run_ranger_scaling.R`) uses `readBin` and transposes into a row-major matrix before converting to a data frame. Loading is outside fit/predict timers but inside measured peak RSS.
- `prepare_scaling.py` generates the 100-feature synthetic set in 10K-row chunks: training sizes 10K, 100K, 500K, 1M plus a shared 100K-row test set. `run_scaling.py` runs all engines with fixed parameters (8 trees, 10 features per split, depth 8, min leaf 50, 10% bootstrap, seed 42, one thread), writes `results/scaling/report.md`, and reports fit time, inference time on the shared test set, peak RSS, accuracy and log loss.
- Re-run: `uv run python -m benchmarks.run_scaling --force-data` (about 1.4 GB of generated inputs). Keep the scaling settings identical across engines; they are deliberately shallow to make 1M rows tractable, not an accuracy-tuning benchmark.
- All-core runs: pass `--threads 8` to `run_scaling.py` or `run_benchmarks.py`. The harness sets `BLOOD_THREADS`, scikit-learn `n_jobs`, ranger `num.threads`, and the OpenMP/BLAS thread environment variables to the same count, and writes multi-thread outputs under `results/scaling_mt/` and `results/latest_mt/`. Blood's runner accepts an optional trailing thread-count argument; `threads > 1` selects the parallel fit/predict APIs.
- Multi-language runs: pass `--engines blood,scikit-learn,ranger,rust,v,odin,kova` to either harness. Native runners live under `benchmarks/native/` and write the same timing/prediction files as Blood; Kova also writes TSV OOB outputs matching Blood. `benchmarks/native_runners.py` builds them with `cargo build --release`, `v -prod -cflags '-ffp-contract=off'`, `odin build -o:speed`, and `kova build --release`. Results go to `results/scaling_lang/` or `results/latest_lang/` (and `_mt` when `--threads > 1`); subsets use `*_subset_*` paths. Pass `--trials 7` to either harness to rotate engine order and report median/min/max fit, inference, and RSS values with per-trial records in results JSON.

## Cross-engine correctness checks

- `parity_class` and `parity_reg` are small tie-free fixtures with one informative feature and one noise feature. The orchestrator runs a tolerance assertion after all engines finish: classification labels and probabilities must agree exactly (probability gap <= `1e-10`); regression predictions must agree within `1e-9`. A failure stops the benchmark.
- Real-data single trees (`wine_one_tree`, `concrete_one_tree`) are **not** asserted equal. Once splits reach pure small nodes, many features can tie for perfect splits; each engine scans features in a different order (Blood shuffles candidates from its seed), so trees and test predictions diverge legitimately. Report agreement and probability gaps instead.

## Reference runner details

- Python (`run_python.py`): `n_jobs=1`, explicit `max_features`, `RandomForestClassifier`/`RandomForestRegressor`; `oob_score=False`. JSON contains `train_ns`, `predict_ns`, flat probabilities/labels or predictions.
- R (`run_ranger.R`): formula interface with `y` as a factor for classification, `probability=TRUE`, `splitrule="gini"` or default variance, `replace` from bootstrap, `sample.fraction=1` when not bootstrapping, `num.threads=1`, `seed`, `oob.error=FALSE`. R's elapsed timer is millisecond-resolution.
- Orchestrator (`run_benchmarks.py`): builds Blood in release mode, resets `benchmarks/work/runs/`, prepares splits, invokes each engine in a fresh process with the time wrapper, computes accuracy / macro-F1 / log loss or RMSE / MAE / R² in Python, records OOB diagnostics, and writes:
  - `results/latest/report.md`
  - `results/latest/summary.csv`
  - `results/latest/results.json`
  - raw logs and predictions under `benchmarks/work/runs/<experiment>/<engine>/`

## Reproduce

```sh
uv sync --python 3.12
uv run python -m benchmarks.run_benchmarks
```

Requires `Rscript` with the `ranger` and `jsonlite` packages installed. Set `BLOOD_BIN` to the compiler binary if `blood` is not on `PATH`. Use `--skip-build` to reuse the existing `bin/blood_forest_runner` after confirming it is current.
