//! glmm side of the optimizer-grid campaign (manifest.json): one JSONL
//! record per cell, appended to $GRID_OUT. Resume-safe: cells already present
//! in the output are skipped, so the watchdog (run.sh) can kill and
//! relaunch at will. Per-cell panics are caught and recorded as engine-fail —
//! grid corners are expected to break engines; a crash is a data point.
//!
//! Also drives other campaigns' generated corpora (the boundary-probe
//! measurement, `campaigns/boundary-probe/`): `GRID_MANIFEST` names their
//! manifest and `GRID_DATA_DIR` the directory holding their CSVs (default: this
//! campaign's `data/`). A cell's `corpus`, `nagq` and `reml` fields, where
//! present, are honored and copied into its record.
use std::io::Write;
use std::time::Instant;

use glmm::{FitOptions, WeightPower};
use serde_json::{json, Value};

#[path = "../../tools/common.rs"]
mod harness_common;
use harness_common::*;

const DIR: &str = env!("CARGO_MANIFEST_DIR");

fn main() {
    let manifest_path = std::env::var("GRID_MANIFEST")
        .unwrap_or_else(|_| format!("{DIR}/campaigns/speed-campaign/manifest.json"));
    let out_path = std::env::var("GRID_OUT")
        .unwrap_or_else(|_| format!("{DIR}/campaigns/speed-campaign/results/glmm_shipped.jsonl"));
    let tag = std::env::var("GRID_CONFIG_TAG").unwrap_or_default();
    let only = std::env::var("GRID_ONLY").unwrap_or_default();
    let data_dir = std::env::var("GRID_DATA_DIR")
        .unwrap_or_else(|_| format!("{DIR}/campaigns/speed-campaign/data"));
    // One cell per process (run.sh sets this for the glmm engine only — the
    // two sites change together): a cell's wall time swung 2-10x on sub-100ms
    // cells depending on the allocator/cache state left behind by whatever
    // ran before it in the same process, and on where kill-relaunch
    // boundaries fell between passes. A fresh process per cell gives every
    // cell the same timing context.
    let one_cell = !std::env::var("GRID_ONE_CELL")
        .unwrap_or_default()
        .is_empty();
    std::fs::create_dir_all(std::path::Path::new(&out_path).parent().unwrap()).unwrap();

    // run.sh owns the budget and exports it per launch; the fallback lets
    // this example still run standalone (change together with run.sh's
    // GRID_CELL_BUDGET export).
    let budget: f64 = std::env::var("GRID_CELL_BUDGET")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(240.0);

    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).expect("read grid manifest"))
            .expect("parse grid manifest");
    let done = done_case_ids(&out_path);
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out_path)
        .unwrap();

    for cell in manifest["cells"].as_array().expect("cells") {
        let case_id = cell["case_id"].as_str().unwrap();
        if !only.is_empty() && !only.split(',').any(|s| s == case_id) {
            continue;
        }
        if done.contains(case_id) {
            continue;
        }
        let rec = fit_cell(cell, &data_dir, &tag, budget);
        writeln!(out, "{}", serde_json::to_string(&rec).unwrap()).unwrap();
        out.flush().unwrap(); // line-per-fit flush: the watchdog watches mtime
        if one_cell {
            return;
        }
    }
}

/// θ̂ in the common cross-engine schema, one entry per grouping factor, from
/// `Fit::stddev_corr` (arbitrary q) — same shape as `grid/engines/glmm.rs::varcomp`
/// (minus the reference-order reindex: the diligent run's R side joins by
/// group name, not position) and R's `varcomp_of`/`goldens_agq.R`'s
/// GLMMadaptive branch, so all three engines' diligent output is directly
/// joinable on `{group, terms}`. `include_se` gates `stddev_se` to the mixed
/// non-Gaussian Hessian path (`Fit::stddev_se` is populated only there, and
/// only for scalar (q=1) groupings — see its doc comment); LMM callers pass
/// `false`.
fn varcomp(f: &glmm::Fit, re_groups: &[glmm::formula::ReGroupInfo], include_se: bool) -> Value {
    Value::Array(
        re_groups
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let (stddev, corr) = f.stddev_corr(i);
                let q = g.terms.len();
                let mut entry = json!({
                    "group": g.name,
                    "terms": g.terms,
                    "stddev": nums(&stddev),
                    "corr": Value::Array(corr.iter().map(|row| nums(row)).collect()),
                });
                if include_se && q == 1 {
                    entry["stddev_se"] = nums(&f.stddev_se(i));
                }
                entry
            })
            .collect(),
    )
}

fn done_case_ids(path: &str) -> std::collections::HashSet<String> {
    let Ok(s) = std::fs::read_to_string(path) else {
        return Default::default();
    };
    s.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| v["case_id"].as_str().map(str::to_string))
        .collect()
}

/// config_tag: `<site>:shipped[:<GRID_CONFIG_TAG>]`. The site
/// is derived from the LOWERED model — relations (`Crossed` vs `NestedWithin`,
/// which reflects the frontend's flat-nesting detection outcome) and slope
/// widths from `lo.model.re`, crossed level counts from `lo.ids.extra[g]`
/// (`max+1`; the lowered spec itself carries placeholder counts) — by mirroring
/// glmm-rs/src/fit/mod.rs's classify_design: over-envelope, any slope-carrying extra
/// grouping, or Σ crossed levels past MAX_CROSSED_LEVELS routes Sparse
/// (mirrors classify_design — change together).
fn config_tag(lo: &glmm::formula::Lowered, gaussian: bool, user_tag: &str) -> String {
    let sparse = match lo.model.re.as_ref() {
        None => false,
        Some(re) => {
            let crossed_levels: usize = re
                .extra_groupings
                .iter()
                .enumerate()
                .filter(|(_, g)| matches!(g.relation, glmm::GroupingRelation::Crossed))
                .map(|(g, _)| {
                    lo.ids.extra[g]
                        .iter()
                        .copied()
                        .max()
                        .map_or(1, |m| m as usize + 1)
                })
                .sum();
            re.extra_groupings.len() > glmm::limits::MAX_EXTRA_GROUPINGS
                || 1 + re.slopes.len() > glmm::limits::MAX_PRIMARY_Q
                || re.extra_groupings.iter().any(|g| !g.slopes.is_empty())
                || crossed_levels > glmm::limits::MAX_CROSSED_LEVELS
        }
    };
    let site = match (gaussian, sparse) {
        (true, false) => "lmm-dense",
        (true, true) => "lmm-sparse",
        (false, true) => "glmm-sparse",
        (false, false) => "glmm",
    };
    if user_tag.is_empty() {
        format!("{site}:shipped")
    } else {
        format!("{site}:shipped:{user_tag}")
    }
}

/// Fit one cell, timed (`wall_seconds`). `lower_seconds` (CSV→matrix
/// marshalling, `lower_grid_cell`) stays OUTSIDE the timed region — it is the
/// Rust-side analogue of MM's harness already holding a `DataFrame` before
/// `fit_cell` starts.
///
/// Timing protocol: one discarded warm-up fit, then up to two timed fits,
/// reporting the min-wall rep when both run. The warm-up absorbs one-time
/// per-process lazy init — faer's first triangular matmul costs ~4–9 ms;
/// without the warm-up that cost lands inside the timed solve of whichever
/// cell first takes the unbalanced dense-LMM path (a 40× `lmm_int1_g300p5_skew_base`
/// outlier). The min is honest: fits are deterministic (identical
/// eval sequence — `rep_mismatch` flags any drift) and timing noise on a
/// locked machine is one-sided. Mirrors fit.jl's warm-up discard.
///
/// `budget` (seconds, shared across the cell's fits — not per-fit) caps how
/// many fits are attempted: after each fit finishes, the next one starts only
/// if `elapsed + duration_of_the_fit_just_finished <= budget`, predicting the
/// next fit's duration from the one that just finished (fits within a cell
/// are deterministic and near-identical in duration) rather than checking
/// `elapsed < budget` — the plain form would start a fit at e.g. budget-1s
/// and let it run for minutes before the shell watchdog kills the whole
/// cell, discarding a perfectly good partial measurement. `wall_source`
/// records which case applied (`min_of_2`, `single`, `warmup`) and `n_reps`
/// (0, 1 or 2) the number of *timed* fits that contributed. run.sh owns the
/// budget number and passes it via `GRID_CELL_BUDGET` — change together.
fn fit_cell(cell: &Value, data_dir: &str, user_tag: &str, budget: f64) -> Value {
    let case_id = cell["case_id"].as_str().unwrap().to_string();
    let seed = cell["seed"].as_i64().unwrap_or(0);
    let mut rec = json!({
        "case_id": case_id, "seed": seed, "engine": "glmm",
        "optimizer": "bobyqa",
    });
    // Copied through when the manifest carries them: a multi-corpus manifest
    // groups its records by `corpus`, and `nagq` tells an AGQ fit from its
    // Laplace twin on the same site.
    for key in ["corpus", "nagq"] {
        if !cell[key].is_null() {
            rec[key] = cell[key].clone();
        }
    }
    // Lower first (own catch_unwind: a lowering panic is engine-fail with no
    // site to report), so config_tag can read the lowered relations/ids.
    let t_lower = Instant::now();
    let lowered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        lower_grid_cell(cell, data_dir)
    }));
    let lower_seconds = t_lower.elapsed().as_secs_f64();
    // Diligent manifests stamp `nagq` on the 33 AGQ-eligible cells;
    // absent on every other cell (shipped/eval-efficiency manifests included),
    // where this is a no-op leaving `FitOptions::nagq`'s default (1 = Laplace).
    let mut fit_opts = FitOptions::default();
    // One core, so times and memory do not depend on the machine's core count.
    fit_opts.max_cores = std::num::NonZeroUsize::new(1);
    // The weighted cells time the weights as given, as the oracles fit them.
    fit_opts.weight_power = Some(WeightPower::Fixed(1.0));
    if let Some(k) = cell["nagq"].as_u64() {
        fit_opts.nagq = k as u8;
    }
    // The estimator of a Gaussian mixed cell: `reml: false` is its ML fit.
    // `true` is the default's REML, and every other family ignores it.
    if let Some(r) = cell["reml"].as_bool() {
        fit_opts.reml = Some(r);
    }
    let (result, wall_seconds): (Option<glmm::Fit>, f64) = match &lowered {
        Ok((lo, gaussian, _)) => {
            rec["config_tag"] = json!(config_tag(lo, *gaussian, user_tag));
            let one_fit = || -> (Option<glmm::Fit>, f64) {
                let t_fit = Instant::now();
                let f = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    glmm::fit(&lo.data(), lo.spec(), &fit_opts).unwrap()
                }))
                .ok();
                let wall = t_fit.elapsed().as_secs_f64();
                (f, wall)
            };
            let warm = one_fit();
            if warm.0.is_none() {
                // Warm-up panicked — record it as-is; re-fitting the same
                // cell would panic again.
                rec["n_reps"] = json!(0);
                rec["wall_source"] = json!("warmup");
                warm
            } else if warm.1 + warm.1 > budget {
                // Predictive check: elapsed (= warm.1) + duration of the
                // fit that just finished (= warm.1) would exceed budget.
                rec["n_reps"] = json!(0);
                rec["wall_source"] = json!("warmup");
                warm
            } else {
                let a = one_fit();
                let elapsed = warm.1 + a.1;
                if elapsed + a.1 > budget {
                    rec["n_reps"] = json!(1);
                    rec["wall_source"] = json!("single");
                    a
                } else {
                    let b = one_fit();
                    rec["n_reps"] = json!(2);
                    rec["wall_source"] = json!("min_of_2");
                    if let (Some(fa), Some(fb)) = (&a.0, &b.0) {
                        // Determinism QA — identical work per rep is what makes
                        // min-of-2 honest; flag drift rather than silently
                        // taking the min over disagreeing fits.
                        if fa.deviance().to_bits() != fb.deviance().to_bits()
                            || fa.n_eval() != fb.n_eval()
                        {
                            rec["rep_mismatch"] = json!(true);
                        }
                    }
                    match (a.0.is_some(), b.0.is_some()) {
                        (true, false) => a,
                        (false, true) => b,
                        _ => {
                            if a.1 <= b.1 {
                                a
                            } else {
                                b
                            }
                        }
                    }
                }
            }
        }
        Err(_) => {
            rec["config_tag"] = json!(if user_tag.is_empty() {
                "lower-fail".to_string()
            } else {
                format!("lower-fail:{user_tag}")
            });
            (None, 0.0)
        }
    };
    match result {
        Some(f) => {
            let max_fun = lowered.as_ref().map(|(_, _, m)| *m).unwrap_or(0);
            let maxeval = !f.converged() && f.n_eval() >= max_fun;
            rec["n_eval"] = json!(f.n_eval());
            // Optimizer counters. Present only under the `counters`
            // feature; every other pass of this campaign writes no such field,
            // so analyze.R must treat them as optional.
            #[cfg(feature = "counters")]
            {
                use glmm::Stage;
                let c = f.counters();
                rec["stage1_evals"] = json!(c.stage_evals[0]);
                rec["stage2_evals"] = json!(c.stage_evals[1]);
                rec["stage1_shrink_evals"] = json!(c.evals_after_last_improve(Stage::One));
                rec["stage2_shrink_evals"] = json!(c.evals_after_last_improve(Stage::Two));
                rec["pirls_hist"] = json!(c.pirls_hist.to_vec());
                rec["agq_evals"] = json!(c.agq_evals);
                rec["agq_node_evals"] = json!(c.agq_node_evals);
                rec["post_pin_searches"] = json!(c.post_pin_searches);
            }
            rec["converged"] = json!(f.converged());
            rec["singular"] = json!(f.singular());
            // Which variance components were pinned at the boundary, per
            // grouping and dimension in `varcomp` order; `[]` when none was.
            rec["pinned"] = json!(f.diagnostics().pinned);
            rec["deviance"] = num(f.deviance());
            // The NB marginal log-likelihood (saturated term restored at θ̂) and θ̂
            // itself: the deviance alone is not comparable across fits that land
            // on different θ̂_NB.
            rec["loglik"] = num(f.loglik());
            rec["dispersion"] = num(f.dispersion());
            rec["beta"] = nums(f.beta());
            rec["se"] = nums(f.se());
            // theta hat (diligent-run recording): reduced to
            // stddev+corr per grouping via `Fit::stddev_corr`, mirroring
            // `grid/engines/glmm.rs::varcomp`/R's `varcomp_of` schema so the three
            // runners join on the same field. Empty for fixed-only fits (no
            // `re_groups`). `include_se` mirrors fit.rs: only the mixed
            // non-Gaussian path has a populated `stddev_se` (scalar groupings).
            rec["varcomp"] = lowered
                .as_ref()
                .ok()
                .map(|(lo, gaussian, _)| varcomp(&f, &lo.re_groups, !gaussian))
                .unwrap_or_else(|| json!([]));
            rec["status"] = json!(if maxeval {
                "maxeval"
            } else if f.converged() {
                "ok"
            } else {
                "engine-fail"
            });
        }
        None => {
            rec["n_eval"] = json!(0);
            rec["converged"] = json!(false);
            rec["singular"] = json!(false);
            rec["pinned"] = json!([]);
            rec["deviance"] = Value::Null;
            rec["beta"] = json!([]);
            rec["se"] = json!([]);
            rec["varcomp"] = json!([]);
            rec["status"] = json!("engine-fail");
        }
    }
    rec["lower_seconds"] = num(lower_seconds);
    rec["wall_seconds"] = num(wall_seconds);
    rec
}
