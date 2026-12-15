#![cfg(feature = "formula")]
//! Survey-weighted fits against WeMix 4.0.3, in the default test matrix: two
//! cells of the oracle tier's survey corpus (`survey_corpus` in
//! `validation_oracle.rs`, which runs only under `oracle-tests`), copied here
//! with their WeMix values. The deviance gates as in that tier (equal or
//! better within the DEVIANCE band), and β sits within 0.01 of glmm's SE.
//!
//! Provenance: the data are `validation/data/simulated/<cell>.csv`, written by
//! `validation/tools/prep/survey_cells.R`; the WeMix values are copied from
//! `validation/goldens/survey/<cell>.json`, written by
//! `validation/tools/goldens_survey.R` with `WeMix::mix(formula, data,
//! weights = c("w1", "w2"))` under WeMix 4.0.3 (`nQuad = 13` on the binomial
//! cell). WeMix's `lnl` keeps every constant, as glmm's loglik does.

use glmm::formula::{lower, Column, Table};
use glmm::{BinomialLink, Family, FitOptions};

#[allow(dead_code)]
#[path = "oracle_support/class.rs"]
mod class;

use class::{assert_loglik_not_worse, assert_within_se};

/// Fits `y ~ x + (1 | g)` on a survey cell's CSV (columns `y, x, g, w1, w2`)
/// with `w1`, `w2` as the level-1 and level-2 survey weights, and checks it
/// against WeMix's `lnl` and β.
fn check(cell: &str, csv: &str, family: Family, nagq: u8, lnl: f64, beta: [f64; 2]) {
    let mut lines = csv.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines
        .next()
        .expect("a header")
        .split(',')
        .map(|h| h.trim_matches('"'))
        .collect();
    assert_eq!(header, ["y", "x", "g", "w1", "w2"], "{cell}: columns");
    let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
    let num = |j: usize| -> Vec<f64> { rows.iter().map(|r| r[j].parse().unwrap()).collect() };
    let labels: Vec<String> = rows.iter().map(|r| r[2].to_string()).collect();
    let table = Table {
        n: rows.len(),
        columns: vec![
            ("y".into(), Column::Numeric(num(0))),
            ("x".into(), Column::Numeric(num(1))),
            ("g".into(), Column::factor_from_labels(&labels)),
        ],
    };
    let mut lo = lower("y ~ x + (1 | g)", &table, family).unwrap();
    lo.survey = Some(vec![num(3), num(4)]);
    let mut opts = FitOptions::default();
    opts.nagq = nagq;
    let fit = glmm::fit(&lo.data(), lo.spec(), &opts).unwrap();
    assert!(fit.converged(), "{cell}: not converged");
    assert_loglik_not_worse(fit.loglik(), lnl, &format!("{cell}: deviance"));
    assert_within_se(fit.beta(), &beta, fit.se(), &format!("{cell}: beta"));
}

#[test]
fn svy_gau_int_matches_wemix() {
    check(
        "svy_gau_int",
        include_str!("../../validation/data/simulated/svy_gau_int.csv"),
        Family::Gaussian,
        1,
        -28967.3649694226,
        [0.556193457996735, 0.790412366247937],
    );
}

#[test]
fn svy_bin_int_matches_wemix() {
    check(
        "svy_bin_int",
        include_str!("../../validation/data/simulated/svy_bin_int.csv"),
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        13,
        -12270.1810358794,
        [0.442228556939229, 0.772177942268441],
    );
}
