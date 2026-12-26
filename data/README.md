# Dataset provenance

Both datasets are distributed by the UC Irvine Machine Learning Repository under **CC BY 4.0**. Downloaded 2026-12-26. Only column names and the Wine class encoding were changed; feature values and targets are otherwise preserved.

## `wine.csv`

- **Dataset:** Wine
- **Page:** https://archive.ics.uci.edu/dataset/109/wine
- **DOI:** 10.24432/C5PC7J
- **Archive used:** https://archive.ics.uci.edu/static/public/109/wine.zip (`wine.data`)
- **Rows:** 178; **features:** 13; **task:** classification
- **Original layout:** comma-separated, first column is cultivar class 1–3, then 13 numeric chemical measurements.
- **Conversion:** header added as `feature_1,...,feature_13,target`; target class encoded `class - 1` → `0,1,2`. Feature column order follows the original file / UCI listing.
- **SHA-256 (`wine.csv`):** `1bdd918a08cd4c53052fd98cdd13ae355ff8b4c4c96813ea4af441cdfa7cada0`

## `concrete.csv`

- **Dataset:** Concrete Compressive Strength
- **Page:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **DOI:** 10.24432/C5PK67
- **Archive used:** https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip (`Concrete_Data.xls`)
- **Rows:** 1030; **features:** 8; **task:** regression
- **Original layout:** Excel sheet with 8 input columns (cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate, age) followed by compressive strength (MPa).
- **Conversion:** read with R `readxl::read_excel`, renamed to `feature_1,...,feature_8,target`, written as CSV. Column order is unchanged.
- **SHA-256 (`concrete.csv`):** `2af7be338f57e0ac69656b6b793926c0cf6ba6ff00597b86ca9c0daf3677c3493`

## Generated splits

`benchmarks/prepare_data.py` creates deterministic splits under `benchmarks/work/data/` (not committed):

| Dataset | Split |
|---|---|
| UCI Wine | stratified 70/30, `random_state=42` |
| UCI Concrete | random 75/25, `random_state=42` |
| `synthetic_class` | `make_classification(n_samples=1600, n_features=12, n_informative=8, n_redundant=2, n_classes=3, n_clusters_per_class=1, class_sep=1.1, flip_y=0.01, random_state=2026)` then stratified 75/25 `random_state=42` |
| `synthetic_reg` | `make_regression(n_samples=1600, n_features=10, n_informative=7, noise=3.0, random_state=2026)` then 75/25 `random_state=42` |
| `parity_class`, `parity_reg` | tiny tie-free handcrafted fixtures used for cross-engine exact agreement checks (all rows train; five fixed test rows) |

The UCI splits are derived solely from the committed CSV files, so rerunning the preparation step is deterministic for the pinned package versions.

## Large scaling datasets

`benchmarks/prepare_scaling.py` creates a separate synthetic binary suite under `benchmarks/work/scaling/data/` (not committed, about 1.4 GB total):

- 100 columns of independent standard-normal features for every row.
- Binary target from `x[:10] @ w + 0.75*x0*x1 - 0.5*x2^2 + N(0, 0.75) > 0`, with fixed weights from seed 314; the remaining 90 columns are noise.
- Training sets of 10K, 100K, 500K and 1M rows with data seed 2026, plus a shared 100K-row test set with seed 2027.
- Little-endian float64 `.f64` files: row-major feature matrices and flat target vectors. No data values are scaled or standardized after generation.
- The generator and fixed forest parameters are recorded in the generated `manifest.json` and in [`results/scaling/report.md`](../results/scaling/report.md).
