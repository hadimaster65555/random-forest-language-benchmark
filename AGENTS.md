This is a Blood package (`package.blood` + `.blood` files), pinned to Blood 0.0.23.

- Run `blood guide` for syntax/laws, `blood guide std` for typed stdlib signatures, and `blood guide list` for all topics. If `blood` is not on PATH, use `~/.blood/bin/blood`.
- Read `.opencode/skills/blood-language/SKILL.md` before changing `.blood`, benchmark, or test files. It covers this repo's ownership/error patterns and the benchmark protocol.
- Inner loop: `blood test -k "name"`. Finish gate: `blood check`, `blood lint`, and `blood build --release -o bin/blood_forest_runner`. Zero matching tests exit 2.
- Library source: `lib.blood`; tests: `forest_tests.blood`; native runner: `main.blood`; comparison harness: `benchmarks/`; Rust/V/Odin/Kova runners: `benchmarks/native/`.
- Reports: `results/latest/report.md` (UCI + synthetic comparison, includes fit and inference timings); `results/scaling/report.md` (100 columns, 10K to 1M rows, binary runner); multi-language reports: `results/latest_lang*/report.md` and `results/scaling_lang*/report.md`.
- Python comparison environment uses `uv` (`uv sync --python 3.12`). Commands: `uv run python -m benchmarks.run_benchmarks` and `uv run python -m benchmarks.run_scaling --force-data`. Multi-language: add `--engines blood,scikit-learn,ranger,rust,v,odin,kova`; main and scaling repeats: `--trials 7`.
