# Ownership, errors, and compiler traps

Observed with Blood 0.0.23 while building this library. Run `blood guide ownership`, `blood guide language`, and `blood guide traps` for the full rules.

## Parameter conventions

```blood
// Read borrow: default. Can read fields/items, cannot move them out.
priv fn leaf_node(offset: u64) -> Node { ... }

// Exclusive borrow: caller writes `mut tree`; function declaration puts `mut` first.
priv fn class_leaf(mut tree: Tree, counts: Vec<u64>, total: u64) -> u64 { ... }

// Owned parameter: caller writes `move x`. Struct fields consumed by a constructor
// require owned parameters or a clone.
priv fn class_data(move features: Vec<f64>, move labels: Vec<u64>) -> ClassifierData {
    ClassifierData { features, labels, ... }
}
```

- Declaration: `mut name: Type`, never `name: mut Type`.
- Calls: `f(mut tree)`, `f(move labels)`, but **not** `mut`/`move` when the callee only reads the value. The error `convention_mismatch` tells you which argument was over-qualified.
- Dot calls (`model.predict(...)`, `rng.shuffle(mut features)`) manage the receiver automatically; mutability still applies to other arguments.
- `let` is the only local binding form; `let mut` is rejected as old syntax. Locals can be assigned after declaration.

## Moving out of borrowed values

If a helper takes `features: [f64]` and stores it in a struct, it must copy:

```blood
ClassifierData { features: features.to_vec(), labels: labels.to_vec(), rows, columns }
```

Returning a view of a local is rejected (`region_escape_return` / `moved_read_param`). Return an owned value, usually `.to_vec()` or `.clone()`.

## Slices, `Vec`, and copies

- A `Vec<T>` auto-borrows to `[T]` at call sites. Keep function parameters as `[T]` unless you need to mutate.
- `v[i]` returns a borrow/view; assign a field after copying it into a local when calling mutating code (`let root = nodes[0]`).
- `for x in v` borrows. To edit items use `for x in mut v`; do not alias `v` elsewhere during that loop.
- `view_of()` borrows the vector as a slice. `.to_vec()` copies a slice to a fresh `Vec`; `.clone()` clones an owner.
- Avoid holding a node view while recursing into the same vector. Use indices and `Copy` node values:

```blood
let node_id = tree.nodes.len()
tree.nodes.push(leaf_node(0))
let left_id = build_regressor_node(..., mut rng, mut tree)
let right_id = build_regressor_node(..., mut rng, mut tree)
tree.nodes[node_id] = internal_node(best_feature, best_threshold, left_id, right_id)
node_id
```

## Sorting floats deterministically

`f64` is not `Ord`, and closures cannot capture. For small or cold paths, build sortable records with the value and row index and compare explicitly. For hot split scans, map finite `f64` bits to an order-preserving `u64` key and use `Vec.sort_by_key`, which uses the standard library's radix path:

```blood
@derive(Copy)
priv struct Observation { value: f64, row: u64 }

priv fn f64_sort_key(value: f64) -> u64 {
    let bits = std.f64.to_bits(value)
    let magnitude = bits & 0x7FFF_FFFF_FFFF_FFFF
    if magnitude == 0 { return 0x8000_0000_0000_0000 }
    if (bits >> 63) != 0 { ~bits } else { bits ^ 0x8000_0000_0000_0000 }
}

observations.sort_by_key({ (o: Observation) -> u64 => f64_sort_key(o.value) })
```

`sort_by_key` is stable, so feed observations in row order when value-then-row tie order matters (regression keeps a row-sorted index view). Classification split scores are order-independent within equal-value groups. Skip thresholds when adjacent values are equal; never create a threshold inside a group of identical feature values.

Floating midpoint: `low * 0.5 + high * 0.5` avoids the intermediate overflow of `low + (high - low) / 2`. Queries exactly equal to a split midpoint can fall on either side depending on how the midpoint is rounded, so keep parity test queries inside leaf intervals.

## Failures and catch

- Functions use `-> T fails { E }` and callers propagate with `?`.
- `f() catch { e => fallback }` yields the success type `T`; the handler is for mapping failure to a fallback.
- To inspect an expected error, return an `Option` from a helper:

```blood
priv fn regression_error(data: RegressionData, config: Config) -> Option<Error> {
    let _model = fit_regressor(data, config) catch { e => return .Some(e) }
    .None
}
```

Inside a test, mark the binding or return type so `.Some(e)` has a known type. `let x: Option<Error> = ...` works when directly catching a `Vec`-returning call only if the handler returns a `Vec`; prefer helpers for returning `Option`.

- Multi-error catch arms must be qualified: `Failure.Usage =>`, `std.sys.IoError` via `?`, etc. A bare `.Usage` pattern is rejected.
- A no-op catch arm triggers the `empty_catch_swallow` lint. Print errors with `?` inside a `fails { std.sys.IoError }` `main`, or handle them explicitly.
- `main` can return `u8` for an exit status and can be `fails { std.sys.IoError }`; runtime errors then exit nonzero.

## Strings and output

- `"text $value"` or `"text ${expr}"` formats values with `Show`.
- Build long text with `str.push(...)`; there is no `+` for strings.
- `std.sys.Fs.read_text(path)` / `std.sys.write_text(path, text)` require `needs { std.sys.Fs }`; `std.os.args()` requires `needs { std.sys.Env }`; `std.sys.Stdio.write_out(...)` requires `needs { std.sys.Stdio }`; `std.time.Timer` requires `needs { std.sys.Clock }`.
- JSON: `std.json.encode(value)` uses shortest round-trip f64 text. Derive `@derive(std.Json)` on structs or encode `Vec<f64>` / `Vec<u64>` directly.
- `split("\t")` returns string pieces; `std.num.parse_f64(token)` fails `std.Malformed`, so `catch { _ => fail Failure.Data }` maps it to a CLI error.

## Tests that compile

```blood
test "typed errors are reported" {
    let data = class_data([0.0, 1.0], [0, 1], 2, 1)
    assert class_error(data, 2, Config { trees: 0, ..test_config() })
        == .Some(Error.InvalidTrees)
}
```

- Fixed arrays passed to a `[f64]` parameter get their element type from that parameter. For local arrays, annotate: `let labels: [u64; 6] = [...]`.
- A helper returning `Option<Error>` lets `assert ... == .Some(Error.X)` compile without ambiguous `.Some`.
- Unused bindings trigger lint; prefix intentionally unused values with `_` (`_model`, `_output`).
- Test files sharing the namespace can call private helpers by bare name. Public exports that no production path reaches trigger `unwired_export`; call them from `main.blood` or keep them private.

## Common diagnostic mapping

| Diagnostic | Usual fix |
|---|---|
| `mutability goes before the parameter name` | Change `x: mut T` to `mut x: T`. |
| `old_syntax: let mut was removed` | Use `let x = ...`. |
| `moved_read_param` | Add `move` to the parameter or `.clone()` / `.to_vec()`. |
| `untyped_literal` | Annotate binding or suffix first element (`0.0f64`, `0u64`). |
| `unhandled_failure` | Add `?`, or map with `catch` / `try ... catch`. |
| `unsupported_pattern` in catch | Name the error type: `Failure.Usage =>`. |
| `moved_read_param` / `access` on struct literal | Construct from `.to_vec()` / `.clone()` or take parameter by `move`. |
| `type_mismatch` on `.Some(e)` | Annotate `Option<Error>` or return it from a helper. |
| `test ... refused: no matching tests` | `blood test` exits 2 for zero matches; `-k` text had a typo. |
