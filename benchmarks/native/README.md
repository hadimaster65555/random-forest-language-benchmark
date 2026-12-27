# Native V, Rust, and Odin runners

These runners implement the same exact random forest algorithm as `lib.blood`:

- bootstrap rows with Blood's SplitMix64 `below` rejection sampling
- shuffled feature order per split
- Gini classification and squared-error regression splits
- midpoint thresholds
- the same leaf/depth constraints
- deterministic serial RNG streams and deterministic parallel per-tree seeds (`seed + tree_index`)
- the same binary float64 and TSV runner interfaces as `main.blood`

They write `*.probabilities.json`, `*.labels.json` or `*.predictions.json`, and `*.timing.json` in the same format as the Blood runner. Out-of-bag outputs are not written by these native runners.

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
```

`benchmarks/native_runners.py` runs these build commands automatically unless `--skip-build` is passed.

`-ffp-contract=off` for V keeps floating-point contraction off, so the V regression path matches Blood's split decisions exactly. V is also available with its default Boehm garbage collector; this is the configuration used for the benchmark comparison.

## Benchmarked toolchains

- Rust: rustc 1.103.0-nightly (087137af9 2026-12-26), Cargo 1.103.0-nightly
- V: V 0.5.2
- Odin: dev-2026-12-nightly:0cb00f8 (macOS ARM64 archive)
