#![cfg(feature = "formula")]
//! Saved-reference check: refit every `fast` cell of the accuracy grid and
//! compare it against the kept glmm run, `validation/grid/runs/glmm/last/`.
//!
//! This is a REGRESSION gate against the crate's own recorded answers, not a
//! cross-engine agreement check. It needs no R, no Julia and no network: the
//! manifest, the run and the data files it reads are all committed. Which is
//! what makes it the accuracy check that can run on every push, while the
//! oracle comparisons stay local.
//!
//! The comparison record is built by `fit_cell` in
//! `validation/grid/engines/common.rs` -- the same function the `grid_glmm`
//! engine that produced the reference calls. Sharing it is the point: a
//! convention that lived in two places (which SE arm is primary, whether
//! `sigma` is a variance or a scale, what `varcomp` holds) would drift, and the
//! drift would read as a regression.
//!
//! WHAT A FAILURE MEANS, in the order the test checks it:
//!   * no `last/` run, or one without `subset: "full"` -- nothing here covers
//!     the cells this gate reads. A partial run is not a smaller reference, it
//!     is not one.
//!   * `engine_version` mismatch on `major.minor` -- the crate moved to a new
//!     minor and nobody recorded a new reference run. Record one (see the
//!     message the test prints). A patch version may differ.
//!   * a `fast` cell with no record, or a record that did not converge -- the
//!     reference run is not usable as one.
//!   * a quantity outside the band -- the kernel changed an answer. On the
//!     anchor the kept run is a pin of the iterative fits, held at EXACT: re-record
//!     the run with a provenance line, or find what changed. Never settled by
//!     widening the band here.
//!
//! A second test, `every_copy_of_the_class_bands_equals_tol_r`, fits nothing: it
//! holds the tolerance constants copied into the Rust, Python and R tests and the
//! documentation examples to `validation/grid/tol.R`.

#[allow(dead_code)]
#[path = "../../validation/grid/engines/common.rs"]
mod grid_common;

use grid_common::fit_cell;
use serde_json::Value;
use std::collections::HashMap;

#[allow(dead_code)]
#[path = "oracle_support/class.rs"]
mod class;

use class::{dev_band, watch, EXACT_REL, NO_SE_REL, SE_FRAC};

/// Whether this build runs on the anchor, x86_64 Linux, where the kept run is
/// fitted. There the run is a pin and every parameter is held at EXACT; on any
/// other target the fits stop elsewhere inside their tolerance and the
/// parameters take the SEARCH band: β in units of the record's SE, the rest
/// [`NO_SE_REL`]. Deviance and log-likelihood take the DEVIANCE band
/// everywhere. Mirrors `assert_pin` in `src/fit/common_tests.rs` and
/// `ci_ref_rel` in `validation/grid/tol.R`.
const ANCHOR: bool = cfg!(all(target_arch = "x86_64", target_os = "linux"));

/// The relative band of a parameter other than β off the anchor, and of every
/// parameter on it.
const PARAM_REL: f64 = if ANCHOR { EXACT_REL } else { NO_SE_REL };

/// The grid directory, absolute at compile time so the test does not depend on
/// the working directory. Mirrors how `tests/oracle_support` resolves
/// `validation/goldens/`.
const GRID: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../validation/grid");

fn read_json(path: &str) -> Value {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

/// The glmm run this gate compares against: `runs/glmm/last/`, the one kept
/// full run (`validation/grid/promote.sh`). `scratch/` holds every other run, is
/// gitignored, and a local smoke run there must never be the reference a push
/// is gated on.
///
/// `subset` must be `"full"`. Only an invocation that fitted the whole manifest
/// covers the cells this gate reads, and `run.sh` is the only writer of that
/// field; promote.sh puts nothing else in `last/`, and this check is what
/// catches a hand-copied run.
fn committed_run() -> (String, Value) {
    let dir = format!("{GRID}/runs/glmm/last");
    if !std::path::Path::new(&format!("{dir}/run_meta.json")).exists()
        || !std::path::Path::new(&format!("{dir}/results.jsonl")).exists()
    {
        panic!(
            "no committed glmm run at {dir}. Record one with \
             `validation/grid/run.sh glmm --keep --label \"<date>\"` and commit it."
        );
    }
    let meta = read_json(&format!("{dir}/run_meta.json"));
    assert_eq!(
        meta["subset"].as_str(),
        Some("full"),
        "{dir} is not a full run; only a full run covers the cells this gate reads"
    );
    (dir, meta)
}

/// Every record of a run, keyed by cell id.
fn read_records(path: &str) -> std::collections::HashMap<String, Value> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Value = serde_json::from_str(l).unwrap_or_else(|e| panic!("{path}: {e}"));
            let id = v["cell"].as_str().expect("record.cell").to_string();
            (id, v)
        })
        .collect()
}

/// The gap of `got` against `want` in units of `tol(ctx, want)`, the absolute
/// band at that reference. Equal values score 0, so a relative band at a
/// reference of exactly 0 does not divide 0 by 0.
fn gap(got: f64, want: f64, ctx: &str, tol: &dyn Fn(&str, f64) -> f64) -> f64 {
    if got == want {
        return 0.0;
    }
    (got - want).abs() / tol(ctx, want)
}

/// Compare two records' values, which must have the same shape all the way
/// down: same array lengths, same object keys, same nulls, same strings, and
/// every number inside its band, `tol` of its reference; `worst` collects the
/// largest gap in band units. A shape difference is reported, not
/// papered over -- a `varcomp` block that lost a grouping, or a `se_hessian`
/// that turned up on a gaussian cell, is a regression and not a near miss.
/// A key absent from the record and a key present with an explicit `null`
/// compare equal on either side, because the caller already turned a missing
/// key into `Value::Null` before this function sees it: a schema change from
/// omitting a key to writing `null` for it, or the reverse, passes unnoticed.
fn cmp_json(
    got: &Value,
    want: &Value,
    ctx: &str,
    tol: &dyn Fn(&str, f64) -> f64,
    fails: &mut Vec<String>,
    worst: &mut f64,
) {
    match (got, want) {
        (Value::Null, Value::Null) => {}
        (Value::Bool(a), Value::Bool(b)) => {
            if a != b {
                fails.push(format!("{ctx}: {a} vs reference {b}"));
            }
        }
        (Value::String(a), Value::String(b)) => {
            if a != b {
                fails.push(format!("{ctx}: {a:?} vs reference {b:?}"));
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().expect("f64"), b.as_f64().expect("f64"));
            let r = gap(a, b, ctx, tol);
            let r = if r.is_nan() { f64::INFINITY } else { r };
            if r > *worst {
                *worst = r;
            }
            if r > 1.0 {
                fails.push(format!("{ctx}: {a} vs reference {b} ({r:.2e} of its band)"));
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                fails.push(format!(
                    "{ctx}: length {} vs reference {}",
                    a.len(),
                    b.len()
                ));
                return;
            }
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                cmp_json(x, y, &format!("{ctx}[{i}]"), tol, fails, worst);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            let ka: Vec<&String> = a.keys().collect();
            let kb: Vec<&String> = b.keys().collect();
            if ka != kb {
                fails.push(format!("{ctx}: keys {ka:?} vs reference {kb:?}"));
                return;
            }
            for k in ka {
                cmp_json(&a[k], &b[k], &format!("{ctx}.{k}"), tol, fails, worst);
            }
        }
        _ => fails.push(format!("{ctx}: shape changed -- {got} vs reference {want}")),
    }
}

/// The keys compared. Every fitted quantity the record carries but `coef_df`,
/// and nothing else.
///
/// `n_eval` is deliberately OUT: the optimizer's evaluation count is a path
/// length, and a different build or CPU can reach the same optimum by a
/// different route, so gating it would report a rounding difference as a
/// regression. `coef_df` is OUT because its Satterthwaite df come from a
/// finite-difference pass whose round-off across CPUs is likely above
/// the EXACT band; compare.R's port gate and its gate 5 (against lmerTest) hold
/// it instead. `wall_seconds` is null on an untimed run, `message` is prose,
/// and `engine`/`engine_version`/`cell`/`status`/`fits_per_sample` are
/// provenance the test checks separately or not at all. `deviance` is kept even
/// though `set_loglik` derives it from `loglik`: it costs nothing and it is the
/// quantity the grid's own hard gate reads.
const GATED: [&str; 11] = [
    "converged",
    "singular",
    "coef_names",
    "beta",
    "se_rx",
    "se_hessian",
    "varcomp",
    "sigma",
    "nb_theta",
    "loglik",
    "deviance",
];

#[test]
fn fast_cells_match_the_committed_glmm_run() {
    let manifest = read_json(&format!("{GRID}/manifest.json"));
    let (run_dir, meta) = committed_run();
    // Printed so the run being gated against is never a guess.
    println!(
        "reference run: {run_dir}\n  subset: {}   label: {}   cells: {}\n  \
         kept run's CPU: {}   anchor bands: {ANCHOR}",
        meta["subset"], meta["label"], meta["cells"], meta["cpu"],
    );

    // The reference has to have been fitted by this crate's minor line
    // (`major.minor`). A minor bump is the moment to record a new run; failing
    // here is how that gets remembered. A patch release reuses its minor's run,
    // and the bands below still catch any answer it moves.
    let minor = |v: &str| v.rsplit_once('.').map(|(mm, _)| mm.to_owned());
    let ref_version = meta["engine_version"].as_str().unwrap_or("");
    assert_eq!(
        minor(ref_version),
        minor(env!("CARGO_PKG_VERSION")),
        "the committed glmm run {run_dir} was fitted by glmm {ref_version}, but \
         this crate is {}. Record a new full run with `validation/grid/run.sh \
         glmm --keep --label \"<date>\"` and commit it.",
        env!("CARGO_PKG_VERSION")
    );

    let reference = read_records(&format!("{run_dir}/results.jsonl"));
    let cells: Vec<&Value> = manifest["cells"]
        .as_array()
        .expect("manifest.cells")
        .iter()
        .filter(|c| {
            c["tags"]
                .as_array()
                .is_some_and(|t| t.iter().any(|x| x == "fast"))
        })
        .collect();
    assert!(
        !cells.is_empty(),
        "no cell in {GRID}/manifest.json carries the `fast` tag"
    );

    let mut fails: Vec<String> = Vec::new();
    // Cell ids that produced at least one line in `fails`, tracked separately
    // from `fails` itself: `fails` holds one line per offending QUANTITY, so a
    // cell whose 12-coefficient `beta` all move counts as one bad cell, not 12.
    let mut fail_cells: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut worst = 0.0f64;
    let mut worst_cell = String::new();
    for cell in &cells {
        let id = cell["cell"].as_str().expect("cell.cell");
        let Some(want) = reference.get(id) else {
            fails.push(format!(
                "{id}: no record in the reference run -- it is tagged `fast`, so the \
                 run that was recorded did not cover the subset this gate reads"
            ));
            fail_cells.insert(id);
            continue;
        };
        // A reference record that is not a converged fit is not a reference. It
        // is skipped nowhere: it fails, because the alternative is a green run
        // that compared nothing on this cell.
        if want["status"].as_str() != Some("ok") || want["converged"] != Value::Bool(true) {
            fails.push(format!(
                "{id}: the reference record is status {} / converged {} -- record a \
                 clean run before gating against it",
                want["status"], want["converged"]
            ));
            fail_cells.insert(id);
            continue;
        }
        let got = fit_cell(cell, GRID, None, env!("CARGO_PKG_VERSION"));
        if got["converged"] != Value::Bool(true) {
            fails.push(format!(
                "{id}: this build did not converge -- {}",
                got["message"]
            ));
            fail_cells.insert(id);
            continue;
        }
        let fails_before_cell = fails.len();
        let mut cell_worst = 0.0f64;
        for key in GATED {
            let (g, w) = (
                got.get(key).unwrap_or(&Value::Null),
                want.get(key).unwrap_or(&Value::Null),
            );
            let ctx = format!("{id}.{key}");
            let mut key_worst = 0.0f64;
            let class = match key {
                // Two glmm fits of one objective, both ways; a log-likelihood
                // at half the deviance band.
                "deviance" => {
                    cmp_json(g, w, &ctx, &|_, w| dev_band(w), &mut fails, &mut key_worst);
                    "DEVIANCE"
                }
                "loglik" => {
                    let tol = |_: &str, w: f64| dev_band(2.0 * w) / 2.0;
                    cmp_json(g, w, &ctx, &tol, &mut fails, &mut key_worst);
                    "DEVIANCE"
                }
                "beta" if !ANCHOR => {
                    beta_in_se(g, w, want, &ctx, &mut fails, &mut key_worst);
                    "SEARCH_SE"
                }
                // On the anchor every parameter is read on the scale 1 + |ref|
                // (tol.R ci_ref_rel). Off it an SE or SD is NO_SE_REL relative,
                // and only a correlation, which sits near 0, is read on the scale 1.
                _ => {
                    let tol = |c: &str, w: f64| {
                        if ANCHOR || c.contains(".corr") {
                            PARAM_REL * (1.0 + w.abs())
                        } else {
                            PARAM_REL * w.abs()
                        }
                    };
                    cmp_json(g, w, &ctx, &tol, &mut fails, &mut key_worst);
                    if ANCHOR {
                        "EXACT"
                    } else {
                        "SEARCH_NO_SE"
                    }
                }
            };
            watch(class, key_worst);
            cell_worst = cell_worst.max(key_worst);
        }
        if fails.len() > fails_before_cell {
            fail_cells.insert(id);
        }
        if cell_worst > worst {
            worst = cell_worst;
            worst_cell = id.to_string();
        }
    }

    // Printed on every run, pass or fail.
    println!(
        "{} fast cells compared; worst gap {worst:.2e} of its band ({worst_cell})",
        cells.len()
    );
    assert!(
        fails.is_empty(),
        "{} of {} fast cells differ from the committed glmm run {run_dir}:\n{}",
        fail_cells.len(),
        cells.len(),
        fails.join("\n")
    );
}

/// β off the anchor: each coefficient within [`SE_FRAC`] of the reference
/// record's SE (`se_hessian`, else `se_rx`).
fn beta_in_se(
    got: &Value,
    want: &Value,
    record: &Value,
    ctx: &str,
    fails: &mut Vec<String>,
    worst: &mut f64,
) {
    let se = record["se_hessian"]
        .as_array()
        .or(record["se_rx"].as_array())
        .unwrap_or_else(|| panic!("{ctx}: the reference record has no SE"));
    let (Some(g), Some(w)) = (got.as_array(), want.as_array()) else {
        return cmp_json(got, want, ctx, &|_, _| f64::NAN, fails, worst);
    };
    if g.len() != w.len() || se.len() != w.len() {
        fails.push(format!(
            "{ctx}: length {} vs reference {}",
            g.len(),
            w.len()
        ));
        return;
    }
    for (i, ((x, y), s)) in g.iter().zip(w).zip(se).enumerate() {
        let s = s.as_f64().unwrap_or(f64::NAN);
        cmp_json(
            x,
            y,
            &format!("{ctx}[{i}]"),
            &|_, _| SE_FRAC * s,
            fails,
            worst,
        );
    }
}

/// `NAME = value`, `NAME <- value` and `const NAME: f64 = value;` lines of
/// `text`. A value is a product of numbers and names already read
/// (`2 * TOL$dev_eps`); a line with any other value is skipped.
fn constants(text: &str) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    for line in text.lines() {
        let line = line.split(['#', ';']).next().unwrap().trim();
        let Some((name, value)) = line.split_once(" <- ").or_else(|| line.split_once(" = ")) else {
            continue;
        };
        let name = name
            .trim()
            .trim_end_matches(": f64")
            .rsplit(' ')
            .next()
            .unwrap();
        let product = value
            .trim_end_matches(',')
            .split(" * ")
            .try_fold(1.0, |acc, t| {
                let t = t.trim().trim_start_matches("TOL$");
                t.parse()
                    .ok()
                    .or_else(|| out.get(t).copied())
                    .map(|v: f64| acc * v)
            });
        if let Some(v) = product {
            out.entry(name.to_string()).or_insert(v);
        }
    }
    out
}

/// The entries of `tol.R` that a copy's constant mirrors.
fn mirrored(name: &str) -> &'static [&'static str] {
    match name.trim_start_matches("TOL_") {
        "EXACT_REL" => &["port_rel"],
        "SE_FRAC" => &["beta_se"],
        "SE_FRAC_OWN" => &["beta_se_own"],
        "NO_SE_REL" => &["stddev_rel", "se_rel", "se_hessian_rel", "coef_df_rel"],
        "SE_REL" => &["se_rel"],
        "SE_HESSIAN_REL" => &["se_hessian_rel"],
        "STDDEV_REL" => &["stddev_rel"],
        "DEV_ABS" => &["dev_eps"],
        "DEV_BIG" => &["dev_big"],
        "LR_ABS" => &["lrt_abs"],
        "MC_SE_K" => &["MC_SE_K"],
        _ => &[],
    }
}

#[test]
fn every_copy_of_the_class_bands_equals_tol_r() {
    let read = |path: &str| {
        let path = format!("{}/../{path}", env!("CARGO_MANIFEST_DIR"));
        constants(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}")))
    };
    let tol = read("validation/grid/tol.R");
    // The number of constants each copy defines: a renamed or dropped one
    // changes the count instead of passing unread.
    for (path, count) in [
        ("glmm-rs/src/fit/common_tests.rs", 7),
        ("glmm-rs/tests/oracle_support/class.rs", 7),
        ("glmm-py/tests/bands.py", 4),
        ("glmm-r/tests/testthat/helper-bands.R", 6),
        ("documentation/examples/python/_oracle.py", 6),
        ("documentation/examples/r/_oracle.R", 6),
    ] {
        let mut compared = 0;
        for (name, value) in read(path) {
            let entries = mirrored(&name);
            compared += usize::from(!entries.is_empty());
            for entry in entries {
                assert_eq!(value, tol[*entry], "{path}: {name} against tol.R's {entry}");
            }
        }
        assert_eq!(compared, count, "{path}: constants compared");
    }
}
