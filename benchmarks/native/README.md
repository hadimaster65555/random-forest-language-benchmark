# Native Rust, V, Odin, and Kova runners

These runners implement the same exact random forest algorithm as `lib.blood`:

- bootstrap rows with Blood's SplitMix64 `below` rejection sampling
- shuffled feature order per split
- Gini classification and squared-error regression splits
- midpoint thresholds
- the same leaf/depth constraints
- deterministic serial RNG streams and deterministic parallel per-tree seeds (`seed + tree_index`)
- the same binary float64 and TSV runner interfaces as `main.blood`

Performance-oriented implementation details shared by the native runners:

- feature observations are sorted with a stable LSD radix sort on a precomputed order-preserving `u64` key; equal-key regression groups are kept in row order to match Blood
- tree nodes use a compact 24-byte layout (`f64` threshold plus four `u32` fields, with a sentinel leaf feature)
- scratch buffers for observations, temporary radix output, counts, feature order, and class totals are reused; regression preserves Blood's key-then-row order for floating-point summation
- Rust and Odin sort equal-key regression groups in place; V and Kova retain a row-sorted index view for regression
- the V runner uses raw-pointer accesses inside hot loops to avoid V's per-element bounds-check helper calls; inputs are still validated at the runner boundary

They write `*.probabilities.json`, `*.labels.json` or `*.predictions.json`, and `*.timing.json` in the same format as the Blood runner. The Kova runner also writes `*.oob_values.json` and `*.oob_counts.json` for TSV runs, matching Blood; the binary scaling runner skips OOB computation. Rust, V, and Odin do not write out-of-bag outputs.

## Build commands

From the repository root:

```sh
# Rust
cargo build --release --manifest-path benchmarks/native/rust_rf/Cargo.toml
cp benchmarks/native/rust_rf/target/release/rf_runner_rust bin/rf_runner_rust

# V
v -prod -cflags '-ffp-contract=off' \
  -o bin/rf_runner_v benchmarks/native/v_rf/rf_runner.v

# Odin
odin build benchmarks/native/odin_rf -o:speed -out:bin/rf_runner_odin

# Kova
kova build --release --out-dir=bin benchmarks/native/kova_rf
```

`benchmarks/native_runners.py` runs these build commands automatically unless `--skip-build` is passed.

`-ffp-contract=off` for V keeps floating-point contraction off, so the V regression path matches Blood's split decisions exactly. V is also available with its default Boehm garbage collector; this is the configuration used for the benchmark comparison.

## Benchmarked toolchains

- Rust: rustc 1.103.0-nightly (087137af9 2026-12-26), Cargo 1.103.0-nightly
- V: V 0.5.2
- Odin: dev-2026-12-nightly:0cb00f8 (macOS ARM64 archive)
- Kova: 0.2.0 (commit d5fbf30f0f47), `kova build --release` with runtime checks enabled
