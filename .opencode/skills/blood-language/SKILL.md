---
name: Blood Language
description: Write, test, debug, and benchmark Blood language code in this project. Use whenever a task touches `.blood` files, `package.blood`, Blood compiler diagnostics, tests, random forest or CSV benchmark runners, standard-library APIs, or performance comparisons with scikit-learn and ranger. Consult this before writing Blood so ownership, failure, testing, and toolchain conventions match this repository.
---

# Blood Language

Blood is a native, statically typed systems language with ownership checking, typed effects, and a self-hosting compiler. This repository pins compiler **0.0.23** in `package.blood`; Blood is pre-alpha, so read the installed guides for the exact syntax in use.

## First moves

- Run `blood --version`. If `blood` is not on `PATH`, use `~/.blood/bin/blood`.
- Read the built-in cards relevant to the task: `blood guide language`, `blood guide ownership`, `blood guide testing`, `blood guide packages`, and `blood guide std`. They are short and match the pinned compiler.
- Source layout:
  - `lib.blood` — the `blood_forest` library (CART trees, bagging, predictions, OOB).
  - `main.blood` — optional native benchmark runner; `package.blood` sets `entry: "blood_forest.cli.main"`.
  - `forest_tests.blood` — library tests.
  - `benchmarks/` — Python/R reference runners and the shared comparison protocol.
  - `results/latest/report.md` — generated training and inference speed tables.
- Work in small compile-check loops. Prefer a focused `blood test -k "name"` while iterating; run the finish gate at the end.

## Workflow

```sh
/Users/hadimaster/.blood/bin/blood test -k "regression chooses"  # inner loop
/Users/hadimaster/.blood/bin/blood test                        # all tests
/Users/hadimaster/.blood/bin/blood check                      # types + ownership + effects
/Users/hadimaster/.blood/bin/blood lint                       # finish gate
/Users/hadimaster/.blood/bin/blood build --release -o bin/blood_forest_runner
```

- `blood test` exits **2** when no test matches. That is not a compile failure.
- `blood check`/`test` auto-sync edits; `--frozen` is only for an accepted store snapshot.
- Lint warnings fail the command. Make public APIs reachable from production code (or test via production paths), and avoid empty `catch` arms that silently swallow errors.
- Tests can use `provide { std.sys.Host } { ... }` when they intentionally touch files. Normal library tests should stay pure.

## Syntax that avoids most first-pass errors

- Local bindings use `let x = ...`, never `let mut`. Bindings are mutable; only borrows constrain writes.
- Parameters default to **read borrows**. Put mutability on the parameter name: `mut tree: Tree`, `move data: Data`, `needs { std.sys.Fs }`, `fails { Error }`. At call sites write `mut tree` / `move data` only when the declaration requires it.
- Methods use a typed first parameter: `pub fn Config.default() -> Config`, `pub fn Classifier.predict(m: Classifier, ...)`. Dot receivers are borrowed automatically.
- No semicolons. One statement per line. Use `//` comments only.
- Annotate literals when inference has no slot: `let query: [f64; 4] = [...]`, `[0.0f64, ...]`, `0u64`, `let rows: u64 = 20`. Comprehensions have one expression: `[i.to_f64() for i in 0..rows]`.
- Closures cannot capture. Use explicit parameters and call forms like `xs.filter { x => x.ok }`, `xs.sort_by({ (a: T, b: T) -> Ordering => ... })`.
- `Vec` auto-borrows to `[T]` in calls. `v.view_of()` returns a slice; `slice.to_vec()` copies to an owned `Vec`.
- `std.Vec.filled(n, value)`, `Vec.with_capacity(n)`, `.push`, `.len()`, `.sort_by`, `.shuffle` in std rand. Indexing traps; `.get_view(i)` returns `Option<view T>`.

## Errors, failures, and test catches

A failing function declares `fails { MyError, std.Malformed }`; call with `?`, map with `catch`, or handle with `try { ... } catch { Error.Variant => ... }`.

```blood
priv fn class_error(data: ClassifierData, config: Config) -> Option<Error> {
    let _model = fit_classifier(data, 2, config) catch { e => return .Some(e) }
    .None
}
```

- `catch { e => ... }` turns a failure into a fallback of the **success** type; it is not a `Result`. To inspect expected errors, use a small helper returning `Option<Error>` as above.
- Catch arms on a multi-error function must name the error type: `Failure.Usage => ...`, not `.Usage => ...`.
- `main` may return `u8` and/or declare `fails { std.sys.IoError }`. When mapping a failing call to exit codes, use `try { run(args)?; 0u8 } catch { Failure.Usage => ... }` with every arm returning a `u8`.

## Ownership in this codebase

Read `references/ownership-and-traps.md` before changing tree builders or data structures. The key patterns here:

- Building owned structs from borrowed parameters requires a copy: `features: features.to_vec()` inside the constructor helper.
- `std.rand.Rng` is a value threaded through recursion as `mut rng: std.rand.Rng`, with call sites `mut rng`.
- Recursive tree building pushes a placeholder node, recurses to get child indices, then overwrites the parent. Never hold a borrow into `nodes` while recursing into `nodes`; copy indices/`Copy` nodes first.
- `f64` is not `Ord`. For hot split scans, map finite values to an order-preserving `u64` key and call `Vec.sort_by_key` (radix sort); keep reusable `Observation` scratch buffers. For regression tie behavior, keep a row-sorted index view so stable value sorting matches value-then-row order without per-group sorts.
- `Node` and `Config` are small `Copy` structs; `Tree`, `Classifier`, and `Regressor` own their vectors.

## Determinism and correctness

- `std.rand.seeded(seed)` is SplitMix64; the same seed gives the same draws in the interpreter and native builds. Same seed across Blood, scikit-learn, and ranger is **not** the same random stream; Rust, V, Odin, and Kova port Blood's SplitMix64 stream and match it exactly.
- Thread `Config.seed` into all model randomness. Never use an unseeded RNG in library code.
- OOB estimates only use trees whose bootstrap sample omitted the row; report the number of OOB trees per row because coverage can be incomplete.
- Prefer tie-free fixtures for cross-language parity and inspect ties separately. Different feature scan orders legitimately choose different equally good splits on real data.

## Testing and benchmarking

- Add focused tests for: thresholds and depth/leaf constraints, duplicate/constant features, invalid input errors, determinism, bootstrap bookkeeping, OOB, and both tasks. See `forest_tests.blood`.
- For benchmarks, compare libraries on identical split files, set parameters explicitly, use one thread, exclude data parsing and compilation from model timers, and report peak process RSS separately from timings.
- The project runner uses `std.time.Timer.start()` / `.elapsed_ns()`, `std.json.encode` for shortest round-trip float JSON, headerless TSV for small comparisons, and chunked little-endian float64 binary files (`classification-bin` / `regression-bin`) for the 100-column, up-to-1M-row scaling suite. See `references/benchmark-recipe.md`.
- Scaling results live in `results/scaling/report.md`; reproduce with `uv run python -m benchmarks.run_scaling --force-data`. All-core results live in `results/scaling_mt/report.md` and `results/latest_mt/report.md`; reproduce with `--threads 8`.
- Parallel forest APIs (`fit_classifier_parallel`, `fit_regressor_parallel`, `predict_proba_parallel`, `predict_parallel`, `predict_values_parallel`) declare `needs { std.tasks.Tasks }`; `main.blood` provides `std.tasks.PoolTasks`, and `BLOOD_THREADS` controls worker width. Parallel fitting derives a deterministic seed from `config.seed + tree_index` so results do not depend on scheduling.
- Native Rust, V, Odin, and Kova runners live under `benchmarks/native/` and are selected with `--engines`. Multi-language reports are under `results/*_lang/` and `results/*_lang_mt/`; subset runs use separate `*_subset_*` paths so they do not overwrite full reports. Both harnesses support `--trials N` median/min/max aggregation and rotated engine order.

## Read next

- `references/ownership-and-traps.md` — parameter conventions, recursion, sort comparators, test helpers, error patterns.
- `references/benchmark-recipe.md` — exact runner protocol and fairness checklist for Blood vs Python vs R.
- `data/README.md` — dataset provenance and encoding.
- `results/latest/report.md` — training time, inference time, metrics, and agreement from the latest harness run.
