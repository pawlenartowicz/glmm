# watch: how close the checks sit to their bands

A report, not a gate. With `GLMM_WATCH=1`, each check made through a class
helper (`glmm-rs/src/fit/common_tests.rs`, and
`glmm-rs/tests/oracle_support/` for the integration tests) prints
`WATCH <class> <file>:<line> <gap/band>`. Any other check, an `assert!` a test
makes directly, is not counted.
`watch.sh` runs the suite on the three CI targets with that set and lists, per
target and class, every site whose gap/band is above its watch level:

| Class | Watch level (gap/band) |
|---|---|
| `EXACT` (κ included) | 0.01 |
| `SEARCH_SE`, `SEARCH_SE_OWN`, `SEARCH_NO_SE`, `DEVIANCE` | 0.1 |

MC and ACCURACY checks print nothing, and neither does an integration-test gap
that passes under its `validation/grid/divergences.json` entry. A site that
prints more than once reports its largest ratio. The log-likelihood check's
ratio is signed and negative when glmm is better. The class helpers' own tests
(`class_helper_*`) are skipped.

```sh
validation/tools/watch/watch.sh [OUT_DIR]   # default target/watch
```

- native: `cargo test --features loop_advanced,counters,oracle-tests`, every
  test binary.
- `plain` and `simd`: the lib tests on `wasm32-wasip1` under wasmtime, without
  and with `-C target-feature=+simd128`, built in `target/wasm` and
  `target/wasm-simd` at the workspace root, one process per test.

`OUT_DIR` keeps each target's log, the wasm per-test outputs and pass/FAIL
lists. The report prints each target's number of sites read and its failing
tests; a target with no `WATCH` line, or a class with no watch level, exits 1.
A failing test does not stop the run. Run it at each release check and after
any change to the numerics. On a shared box, wrap it to bound the cores, for
example `taskset -c 0-3 validation/tools/watch/watch.sh`.
