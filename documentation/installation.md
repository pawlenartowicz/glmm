# Installing glmm

## Rust

```bash
cargo add glmm
```

MSRV is Rust 1.85 — the floor is set by the `bobyqa` dependency. Linear
algebra runs on [`faer`](https://crates.io/crates/faer) 0.24.

The semver-covered surface is the matrix door (`fit`/`fit_with_start`,
`predict` and its types, `Data`, `ModelSpec`, `GroupIds`, `FitOptions`, `Fit`
and its methods, `FitError`, `limits` and the types around them), the
`formula` frontend (on by default: `lower`, `fit`, `fit_lowered`, `predict`,
`Table`, `Column`, `Lowered`, `Model`, `anova::compare`, `anova::term_tests`,
`anova::nesting`, `pairwise`, their types and the error types), the
`inference` types the two doors return, and `Simulator`. The crate docs
hold the full list.

Default features build the `formula` frontend (R-style formula strings, the
only thing that pulls in `regex`) — everything else is off by default. The
`loop_advanced` feature exposes an unstable, scratch-explicit hot-path
surface for warm-start callers such as simulation loops, with no
semver guarantees. The `orchestrate` feature exposes the typed fit
orchestration the Python and R packages are built on (the family/link string
vocabulary, the formula-and-data lowering, and the flattened result both
ports publish), also with no semver guarantees: its shape follows the ports'
needs. The `parallel` feature (experimental, no semver guarantee) lets an
adaptive-quadrature fit (`nagq > 1`) of more than 256 rows run on several
cores through rayon. `FitOptions::max_cores` sets how many: the default `None`
uses the caller's rayon pool, `Some(1)` starts no thread. Every other fit runs
on one core, and the feature does nothing on wasm32.

## Python

```bash
pip install glmm
```

Requires Python 3.10+. The only runtime dependency is NumPy — no
BLAS/LAPACK system dependency.

The package is built with the `parallel` feature: `max_cores` in `glmm.fit` and `glmm.compare` sets how many cores an adaptive-quadrature fit may use. See [`many-fits.md`](many-fits.md) for running many fits at once.

## R

From r-universe:

```r
install.packages("fastglmm", repos = c("https://pawlenartowicz.r-universe.dev", getOption("repos")))
```

From a checkout — needs Rust (`cargo` and `rustc >= 1.85` on the `PATH`):

```r
# in GLMM/glmm-r/
install.packages(".", repos = NULL, type = "source")
```

The package is built with the `parallel` feature: `max_cores` in `fastglmm()` and `compare()` sets how many cores an adaptive-quadrature fit may use. See [`many-fits.md`](many-fits.md) for running many fits at once.

The Rust surface lives in the repo's `glmm-r` crate (`glmm-r/rust`);
`glmm-r/src/rust` is a thin staticlib re-export the R build drives. Path
dependencies resolve only inside the repo checkout — a distributable, self-contained source tarball (with the
in-repo crates materialized and, optionally, all cargo dependencies vendored
for offline/CRAN builds) is produced from `glmm-r/` by:

```sh
tools/cran-tarball.sh [--vendor]
```

`R CMD check --as-cran` is clean on that tarball. Tests: `testthat`, with an
acceptance suite comparing fixed effects and variance components against
`lme4::glmer` on the benchmark shapes (skipped when lme4 is absent).
