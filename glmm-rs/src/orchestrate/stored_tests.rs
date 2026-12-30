//! Tests of the readers of a port's stored fit.

use std::collections::HashMap;

use super::fit::den_df_fields;
use super::fit_tests::{csv_columns, direct, run, sim, table, Columns};
use super::predict_tests::stored;
use super::*;
use crate::fit::common_tests::{assert_exact, assert_exact_on_scale};
use crate::formula::anova::{linear_note_line, TermTable, TermTest};
use crate::formula::{Adjust, By, Column, PairwiseIntervals};
use crate::inference::contrast::NoDfReason;
use crate::inference::wald::wald_chisq;
use crate::inference::{DenDf, LinearNote, LinearTest};
use crate::{BinomialLink, Family, FitOptions, GammaLink, PoissonLink, SeType, WeightPower};

#[test]
fn confint_follows_the_df_method() {
    // qt(0.975, 8), qnorm(0.975) and qnorm(0.95) in R.
    let (qt8, qn, qn90) = (2.3060041352041654, 1.9599639845400534, 1.6448536269514715);
    let close = |a: f64, b: f64| assert_exact_on_scale(&[a], &[b], &[b.abs().max(1.0)], "confint");
    let nan = |ci: [f64; 2]| ci[0].is_nan() && ci[1].is_nan();
    let beta = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let se = [0.5, 0.5, 0.5, 0.5, 0.5, f64::NAN];
    let df = [8.0, f64::NAN, 0.0, -1.0, f64::INFINITY, 8.0];
    for method in [
        "residual",
        "satterthwaite",
        "bell_mccaffrey",
        "pustejovsky_tipton",
    ] {
        let ci = confint(&beta, &se, &df, DfMethod::parse(method).unwrap(), 0.95).unwrap();
        close(ci[0][0], 1.0 - qt8 * 0.5);
        close(ci[0][1], 1.0 + qt8 * 0.5);
        // A lost df on a fit that tests with t has no interval.
        for (i, c) in ci.iter().enumerate().skip(1) {
            assert!(nan(*c), "{method} row {i}: {c:?}");
        }
    }
    for method in ["none", "disabled", "failed"] {
        let method = DfMethod::parse(method).unwrap();
        let ci = confint(&beta, &se, &df, method, 0.95).unwrap();
        close(ci[0][0], 1.0 - qt8 * 0.5);
        close(ci[0][1], 1.0 + qt8 * 0.5);
        close(ci[1][0], 2.0 - qn * 0.5);
        close(ci[1][1], 2.0 + qn * 0.5);
        close(ci[2][0], 3.0 - qn * 0.5);
        close(ci[2][1], 3.0 + qn * 0.5);
        assert!(nan(ci[5]), "{method:?}");
        let ci90 = confint(&beta, &se, &df, method, 0.9).unwrap();
        close(ci90[1][1], 2.0 + qn90 * 0.5);
    }
    for bad in [0.0, 1.0, 1.5, -0.1, f64::NAN] {
        assert!(
            confint(&beta, &se, &df, DfMethod::NoDf, bad).is_err(),
            "level {bad}"
        );
    }
    assert!(confint(&beta, &se[..2], &df, DfMethod::NoDf, 0.95).is_err());
}

/// `effect_sizes` on what a port stored of a `run_fit` record, the
/// training columns lowered again, is `Fit::r2` and `Fit::icc` of the fit
/// on its own `Lowered`, bit for bit: an LMM with a random slope, a
/// binomial GLMM with a `cbind()` response (trial counts made by the
/// lowering) and a Poisson GLMM (values from a null refit). Without the
/// null refit the Poisson GLMM gives `None` and the others the same
/// values; a fit without random effects gives NaN.
#[test]
fn effect_sizes_on_stored_parts_are_the_fit_r2_and_icc() {
    let poisson = Family::Poisson {
        link: PoissonLink::Log,
    };
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let mut cbpp = csv_columns(
        include_str!("../../../validation/data/empirical/cbpp.csv"),
        &["herd", "period"],
    );
    let fail: Vec<f64> = cbpp.0["size"]
        .iter()
        .zip(&cbpp.0["incidence"])
        .map(|(n, k)| n - k)
        .collect();
    cbpp.0.insert("fail".to_string(), fail);
    let ours = |formula: &str, cols: &Columns, family, link, r: &FitResult, null_refit| {
        effect_sizes(
            formula,
            cols.0.clone(),
            cols.1.clone(),
            family_from_str(family, link).unwrap(),
            None,
            None,
            &stored(r),
            &r.aliased,
            r.converged,
            r.objective,
            false,
            null_refit,
            None,
            None,
        )
        .unwrap_or_else(|e| panic!("{formula}: {e}"))
    };
    for (formula, cols, fam, family, link) in [
        (
            "y ~ g * h + x + (1 + x | subj)",
            sim("sim_factorial"),
            Family::Gaussian,
            "gaussian",
            "identity",
        ),
        (
            "cbind(incidence, fail) ~ period + (1 | herd)",
            cbpp,
            binomial,
            "binomial",
            "logit",
        ),
        (
            "y ~ x + (1 | g)",
            sim("sim_poisson_bigsd"),
            poisson,
            "poisson",
            "log",
        ),
    ] {
        let r = run(formula, cols.clone(), family, link, 1, None, None);
        let (lo, _, fit) = direct(formula, &cols, fam, 1, None, None);
        let r2 = fit.r2(&lo.data(), lo.spec()).expect("a mixed model");
        let icc = fit.icc(&lo.data(), lo.spec()).expect("a mixed model");
        assert!(r2.marginal.is_finite(), "{formula}");
        let want: super::EffectSizes = (Ok(r2), Ok(icc));
        let got = ours(formula, &cols, family, link, &r, true);
        assert_eq!(format!("{got:?}"), format!("{:?}", Some(want)), "{formula}");
        let free = ours(formula, &cols, family, link, &r, false);
        let want_free = (fam != poisson).then_some(want);
        assert_eq!(format!("{free:?}"), format!("{want_free:?}"), "{formula}");
    }
    let cols = sim("sim_factorial");
    let ols = run(
        "y ~ g * h + x",
        cols.clone(),
        "gaussian",
        "identity",
        1,
        None,
        None,
    );
    let Some((Ok(r2), Ok(icc))) = ours("y ~ g * h + x", &cols, "gaussian", "identity", &ols, false)
    else {
        panic!("no refit on OLS")
    };
    assert!([r2.marginal, r2.conditional, icc.adjusted, icc.unadjusted]
        .iter()
        .all(|v| v.is_nan()));
}

/// A stored `beta` that does not match the lowered model is an error, not
/// the NaN values of a model `Fit::r2` does not cover.
#[test]
fn effect_sizes_on_a_wrong_length_beta_is_an_error() {
    let formula = "y ~ g * h + x + (1 + x | subj)";
    let cols = sim("sim_factorial");
    let r = run(formula, cols.clone(), "gaussian", "identity", 1, None, None);
    let mut parts = stored(&r);
    parts.beta.pop();
    let got = effect_sizes(
        formula,
        cols.0,
        cols.1,
        Family::Gaussian,
        None,
        None,
        &parts,
        &r.aliased,
        r.converged,
        r.objective,
        false,
        false,
        None,
        None,
    );
    let e = got.expect_err("a beta one short");
    assert!(e.contains("the fit was made on"), "{e}");
}

/// `contrast_test` on the fields `run_fit` stores gives the kernel's own
/// test of the same `L` bit for bit: `Fit::contrast_f` on a Gaussian LMM,
/// on OLS (rank-deficient design included) and on a Gamma GLM,
/// `wald_chisq` on a binomial GLMM. The stored record carries everything the test reads.
#[test]
fn contrast_test_on_the_stored_fields_is_the_kernel_test_bitwise() {
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let (mut numeric, factor) = sim("sim_factorial");
    let x2: Vec<f64> = numeric["x"].iter().map(|v| 2.0 * v).collect();
    numeric.insert("x2".to_string(), x2);
    let with_x2 = (numeric, factor);
    let cases = [
        (
            "y ~ g + h + x + (1 + x | subj)",
            sim("sim_factorial"),
            "gaussian",
            "identity",
            Family::Gaussian,
            "satterthwaite",
        ),
        (
            "y ~ g + h + x",
            sim("sim_factorial"),
            "gaussian",
            "identity",
            Family::Gaussian,
            "residual",
        ),
        (
            "y ~ g + x + x2 + h",
            with_x2,
            "gaussian",
            "identity",
            Family::Gaussian,
            "residual",
        ),
        (
            "y ~ x + grp",
            sim("glm_gamma"),
            "gamma",
            "log",
            Family::Gamma {
                link: GammaLink::Log,
            },
            "residual",
        ),
        (
            "y ~ g + h + x + (1 | subj)",
            sim("sim_factorial_bern"),
            "binomial",
            "logit",
            binomial,
            "none",
        ),
    ];
    let mut tested = 0;
    for (formula, data, family, link, fam, df_method) in cases {
        let r = run(formula, data.clone(), family, link, 1, None, None);
        let (_, _, fit) = direct(formula, &data, fam, 1, None, None);
        assert_eq!(r.df_method.as_str(), df_method, "{formula}");
        assert_eq!(
            r.satterthwaite_record.is_some(),
            df_method == "satterthwaite"
        );
        let p = r.beta.len();
        let unit = |j: usize| {
            (0..p)
                .map(|k| f64::from(u8::from(k == j)))
                .collect::<Vec<_>>()
        };
        let mixed: Vec<f64> = (0..p).map(|k| 0.5 * k as f64 - 1.0).collect();
        // Two rows, the same two plus their sum (rank 2 of 3), one row
        // touching every column (the aliased `x2` on the third case).
        let ls: Vec<Vec<f64>> = vec![
            [unit(1), unit(2)].concat(),
            [
                unit(1),
                mixed.clone(),
                unit(1).iter().zip(&mixed).map(|(a, b)| a + b).collect(),
            ]
            .concat(),
            mixed.clone(),
        ];
        for l in ls {
            let rows = l.len() / p;
            let table = contrast_test(
                r.df_method,
                &r.beta,
                &r.vcov,
                &r.model_vcov,
                &r.aliased,
                r.nobs,
                r.dispersion,
                r.satterthwaite_record.clone(),
                None,
                &r.names,
                &l,
                rows,
                None,
                None,
            )
            .expect("a test");
            let got = term_columns(&table);
            let want = match df_method {
                "none" => wald_chisq(&fit.beta, &fit.vcov_rows(), fit.aliased(), &l, rows),
                _ => LinearTest::from_contrast_f(
                    fit.contrast_f(&l, rows).expect("a df record"),
                    if df_method == "satterthwaite" {
                        DenDf::Satterthwaite
                    } else {
                        DenDf::Residual
                    },
                ),
            };
            let (den_df, den_df_kind) = den_df_fields(want.reference);
            assert_eq!(
                [
                    got.statistic[0],
                    got.num_df[0],
                    got.den_df[0],
                    got.p_value[0]
                ]
                .map(f64::to_bits),
                [want.statistic, want.num_df, den_df, want.p_value].map(f64::to_bits),
                "{formula}: {l:?}"
            );
            assert_eq!(
                (got.kind[0], got.den_df_kind[0]),
                (kind_tag(want.kind), den_df_kind)
            );
            let notes: Vec<String> = want
                .notes
                .iter()
                .map(|n| linear_note_line(*n, &r.names))
                .collect();
            assert_eq!(got.row_notes[0], notes, "{formula}: {l:?}");
            tested += 1;
        }
    }
    assert_eq!(tested, 15);
}

#[test]
fn contrast_test_refuses_a_missing_or_bad_record() {
    let r = run(
        "y ~ g + h + x + (1 | subj)",
        sim("sim_factorial"),
        "gaussian",
        "identity",
        1,
        None,
        None,
    );
    let e = vec![1.0; r.beta.len()];
    let test = |df_method: &str, record: Option<SatterthwaiteRecord>| {
        contrast_test(
            DfMethod::parse(df_method)?,
            &r.beta,
            &r.vcov,
            &[],
            &r.aliased,
            r.nobs,
            r.dispersion,
            record,
            None,
            &r.names,
            &e,
            1,
            None,
            None,
        )
    };
    let rec = r.satterthwaite_record.clone();
    assert!(test("satterthwaite", rec.clone()).is_ok());
    let err = |res: Result<TermTable, String>| res.unwrap_err();
    assert!(err(test("satterthwaite", None)).contains("needs its satterthwaite_record"));
    let mut short = rec.expect("a record");
    short.c.pop();
    assert!(err(test("satterthwaite", Some(short))).contains("is malformed"));
    assert!(err(test("other", None)).contains("unknown df_method"));
    let rhs = |h: &[f64]| {
        contrast_test(
            DfMethod::Satterthwaite,
            &r.beta,
            &r.vcov,
            &[],
            &r.aliased,
            r.nobs,
            r.dispersion,
            r.satterthwaite_record.clone(),
            None,
            &r.names,
            &e,
            1,
            Some(h),
            None,
        )
    };
    assert!(err(rhs(&[1.0, 2.0])).contains("rhs must have one value per row of L, 1; got 2"));
    assert!(err(rhs(&[f64::NAN])).contains("rhs must be finite numbers, got NaN"));
    // An all-zero L states 0 = h: a contradiction unless h is 0.
    let zero = vec![0.0; r.beta.len()];
    let zero_l = |h: f64| {
        contrast_test(
            DfMethod::Satterthwaite,
            &r.beta,
            &r.vcov,
            &[],
            &r.aliased,
            r.nobs,
            r.dispersion,
            r.satterthwaite_record.clone(),
            None,
            &r.names,
            &zero,
            1,
            Some(&[h]),
            None,
        )
    };
    assert!(err(zero_l(1.0)).contains("contradicts itself"));
    assert!(zero_l(0.0).is_ok());
    // A Gaussian LMM with no pass: the NaN F row with its reason.
    let row = term_columns(&test("failed", None).expect("a row"));
    assert_eq!((row.kind[0], row.den_df_kind[0]), ("F", "satterthwaite"));
    assert!([
        row.statistic[0],
        row.num_df[0],
        row.den_df[0],
        row.p_value[0],
        row.sum_sq[0]
    ]
    .iter()
    .all(|v| v.is_nan()));
    assert_eq!(
        row.row_notes[0],
        [linear_note_line(
            LinearNote::NoDf {
                reason: NoDfReason::Failed
            },
            &r.names
        )]
    );
}

/// `contrast_test` of `Lβ = h` against the statistic computed by hand from
/// the stored `beta` and `vcov`, `(Lβ̂ − h)ᵀ(L V Lᵀ)⁻¹(Lβ̂ − h)`, divided by
/// the rank on an F row, on each route: OLS F, Satterthwaite F, Wald χ² and
/// the robust one-row test. The df are those of `h = 0`, bit for bit. A
/// rank-deficient `L` whose `h` follows its rows' dependence is the test of
/// its independent rows; one whose `h` does not is refused.
#[test]
fn contrast_test_of_a_non_zero_rhs_is_the_hand_statistic() {
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let cases = [
        (
            "y ~ g + h + x",
            "sim_factorial",
            Family::Gaussian,
            None,
            "residual",
        ),
        (
            "y ~ g + h + x + (1 + x | subj)",
            "sim_factorial",
            Family::Gaussian,
            None,
            "satterthwaite",
        ),
        (
            "y ~ g + h + x + (1 | subj)",
            "sim_factorial_bern",
            binomial,
            None,
            "none",
        ),
        (
            "y ~ g + x + (1 | subj)",
            "sim_factorial",
            Family::Gaussian,
            Some(SeType::Robust),
            "pustejovsky_tipton",
        ),
    ];
    let mut tested = 0;
    for (formula, data, family, se_type, df_method) in cases {
        let (numeric, factor) = sim(data);
        let opts = FitOptions {
            se_type,
            ..FitOptions::default()
        };
        let r = run_fit(
            formula,
            numeric,
            factor,
            family,
            opts,
            None,
            None,
            None,
            None,
            TermTest::Wald,
        )
        .unwrap_or_else(|e| panic!("{formula}: {e}"));
        assert_eq!(r.df_method.as_str(), df_method, "{formula}");
        let p = r.beta.len();
        let unit = |j: usize| -> Vec<f64> { (0..p).map(|k| f64::from(u8::from(k == j))).collect() };
        let test = |l: &[f64], rows: usize, rhs: Option<&[f64]>| {
            contrast_test(
                r.df_method,
                &r.beta,
                &r.vcov,
                &r.model_vcov,
                &r.aliased,
                r.nobs,
                r.dispersion,
                r.satterthwaite_record.clone(),
                r.robust.clone(),
                &r.names,
                l,
                rows,
                rhs,
                None,
            )
        };
        let h = [r.beta[1] + 0.7, r.beta[2] - 0.4];
        let d = [r.beta[1] - h[0], r.beta[2] - h[1]];
        // One row on a robust fit (its robust test), two elsewhere.
        let rows = if r.robust.is_some() { 1 } else { 2 };
        let (l, want) = if rows == 1 {
            (unit(1), d[0] * d[0] / r.vcov[1][1])
        } else {
            let (a, b, c) = (r.vcov[1][1], r.vcov[1][2], r.vcov[2][2]);
            let quad =
                (c * d[0] * d[0] - 2.0 * b * d[0] * d[1] + a * d[1] * d[1]) / (a * c - b * b);
            let f = if df_method == "none" { 1.0 } else { 2.0 };
            ([unit(1), unit(2)].concat(), quad / f)
        };
        let got = term_columns(&test(&l, rows, Some(&h[..rows])).expect("a test"));
        let at_zero = term_columns(&test(&l, rows, None).expect("a test"));
        assert_exact(&[got.statistic[0]], &[want], 1.0, formula);
        assert_eq!(
            [got.num_df[0], got.den_df[0]].map(f64::to_bits),
            [at_zero.num_df[0], at_zero.den_df[0]].map(f64::to_bits),
            "{formula}"
        );
        assert!(got.statistic[0] != at_zero.statistic[0], "{formula}");
        tested += 1;

        if rows == 2 {
            let sum: Vec<f64> = unit(1).iter().zip(unit(2)).map(|(a, b)| a + b).collect();
            let three = [unit(1), unit(2), sum].concat();
            let deficient =
                term_columns(&test(&three, 3, Some(&[h[0], h[1], h[0] + h[1]])).expect("a test"));
            assert_exact(&[deficient.statistic[0]], &[want], 1.0, formula);
            assert_eq!(deficient.num_df[0], 2.0, "{formula}");
            let e = test(&three, 3, Some(&[h[0], h[1], h[0] + h[1] + 0.1])).unwrap_err();
            assert!(e.contains("contradicts itself"), "{formula}: {e}");
            tested += 1;
        }
    }
    assert_eq!(tested, 7);
}

/// A non-zero `rhs` on an `L` made ill-conditioned on purpose, rows `e_x` and
/// `e_x + 1e-5·e_xs` against `(0, 3e-5)`: the hypothesis `β_x = 0, β_xs = 3`,
/// accepted and tested as the same hypothesis written with rows
/// `e_x ± 1e-5·e_xs` against `±3e-5`, since the statistic does not change
/// under an invertible change of rows. `xs` is small (1e-5 of an O(1)
/// column), so `β_xs` and its SE are large and `L·C·Lᵀ` keeps both
/// directions in both forms. The form `L = I` is not the reference: scaled to
/// unit rows, its `L·C·Lᵀ` has eigenvalues about 1e10 apart, and the F test's
/// rank rule drops the `β_xs` direction.
#[test]
fn contrast_test_rhs_on_an_ill_conditioned_l() {
    let (mut numeric, factor) = sim("sim_factorial");
    let n = numeric["y"].len();
    let xs: Vec<f64> = (0..n)
        .map(|i| 1e-5 * (0.7 * i as f64 + 0.2).sin())
        .collect();
    numeric.insert("xs".to_string(), xs);
    let r = run_fit(
        "y ~ x + xs",
        numeric,
        factor,
        Family::Gaussian,
        FitOptions::default(),
        None,
        None,
        None,
        None,
        TermTest::Wald,
    )
    .expect("an OLS fit");
    let test = |l: &[f64], rhs: &[f64]| {
        let table = contrast_test(
            r.df_method,
            &r.beta,
            &r.vcov,
            &r.model_vcov,
            &r.aliased,
            r.nobs,
            r.dispersion,
            r.satterthwaite_record.clone(),
            None,
            &r.names,
            l,
            2,
            Some(rhs),
            None,
        )
        .expect("a test");
        term_columns(&table)
    };
    let ill = test(&[0.0, 1.0, 0.0, 0.0, 1.0, 1e-5], &[0.0, 3e-5]);
    let other = test(&[0.0, 1.0, 1e-5, 0.0, 1.0, -1e-5], &[3e-5, -3e-5]);
    assert_eq!((ill.num_df[0], other.num_df[0]), (2.0, 2.0));
    // κ(L) = σ₁/σ₂ ≈ √2 / (1e-5/√2) = 2e5, the larger of the two forms'.
    assert_exact(
        &[ill.statistic[0]],
        &[other.statistic[0]],
        2e5,
        "ill-conditioned L",
    );
}

/// `contrast_test` and `pairwise` on the fields `run_fit` stores of a
/// robust fit give the kernel's tests of that fit: a one-row `L`
/// the robust t² on its df, two rows the model-based F with its note,
/// each comparison its robust t; CR2 on a random intercept, HC2 on WLS.
/// Each formula also with an aliased column (`x2 = 2x`), whose stored
/// record's `t` is `p × p_Z`.
#[test]
fn contrast_test_and_pairwise_of_a_stored_robust_fit() {
    use crate::test_support::csv_table;
    let close = |a: f64, b: f64, what: &str| assert_exact(&[a], &[b], 1.0, what);
    for (formula, df_method, aliased) in [
        ("y ~ g + x + (1 | subj)", "pustejovsky_tipton", false),
        ("y ~ g + x", "bell_mccaffrey", false),
        ("y ~ g + x + x2 + (1 | subj)", "pustejovsky_tipton", true),
        ("y ~ g + x + x2", "bell_mccaffrey", true),
    ] {
        let (mut numeric, factor) = sim("sim_factorial");
        let n = numeric["y"].len();
        let x2: Vec<f64> = numeric["x"].iter().map(|v| 2.0 * v).collect();
        numeric.insert("x2".to_string(), x2.clone());
        let w: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64 / 2.0).collect();
        let r = run_fit(
            formula,
            numeric.clone(),
            factor.clone(),
            Family::Gaussian,
            FitOptions {
                condvar: true,
                weight_power: Some(WeightPower::Fixed(1.0)),
                se_type: Some(SeType::Robust),
                ..FitOptions::default()
            },
            Some(w.clone()),
            None,
            None,
            None,
            TermTest::Wald,
        )
        .unwrap_or_else(|e| panic!("{formula}: {e}"));
        assert_eq!(r.df_method.as_str(), df_method);
        assert_eq!(
            r.satterthwaite_record.is_some(),
            df_method == "pustejovsky_tipton"
        );
        let p = r.beta.len();
        if aliased {
            let rec = r.robust.clone().expect("a robust record");
            assert_eq!(r.aliased.iter().filter(|a| **a).count(), 1, "{formula}");
            assert_eq!(rec.t.len(), p * (p - 1), "{formula}");
        }

        let csv = include_str!("../../../validation/data/simulated/sim_factorial.csv");
        let mut table = csv_table(csv, &["subj", "g", "h"]);
        table.columns.push(("x2".to_string(), Column::Numeric(x2)));
        let mut lo = crate::formula::lower(formula, &table, crate::Family::Gaussian)
            .unwrap_or_else(|e| panic!("{formula}: {e}"));
        lo.weights = Some(w);
        let opts = crate::FitOptions {
            weight_power: Some(WeightPower::Fixed(1.0)),
            se_type: Some(SeType::Robust),
            ..crate::FitOptions::default()
        };
        let m = crate::formula::fit_lowered(formula, lo, &opts)
            .unwrap_or_else(|e| panic!("{formula}: {e}"));
        let fit = m.fit();
        assert!(fit.converged(), "{formula}: not converged");
        let unit = |j: usize| {
            (0..p)
                .map(|k| f64::from(u8::from(k == j)))
                .collect::<Vec<_>>()
        };
        let one: Vec<f64> = (0..p).map(|k| [0.0, 1.0, -1.0, 0.5, 0.0][k]).collect();
        for (l, rows) in [(one, 1), ([unit(1), unit(3)].concat(), 2)] {
            let table = contrast_test(
                r.df_method,
                &r.beta,
                &r.vcov,
                &r.model_vcov,
                &r.aliased,
                r.nobs,
                r.dispersion,
                r.satterthwaite_record.clone(),
                r.robust.clone(),
                &r.names,
                &l,
                rows,
                None,
                None,
            )
            .unwrap_or_else(|e| panic!("{formula} {rows}: {e}"));
            let got = term_columns(&table);
            let want = fit
                .contrast_f(&l, rows)
                .unwrap_or_else(|e| panic!("{formula} {rows}: {e}"));
            for (a, b) in [
                (got.statistic[0], want.f),
                (got.num_df[0], want.num_df),
                (got.den_df[0], want.den_df),
                (got.p_value[0], want.p_value),
            ] {
                close(a, b, &format!("{formula} {rows}"));
            }
            let notes: Vec<String> = want
                .notes
                .iter()
                .map(|n| linear_note_line(crate::inference::wald::linear_note(*n), &r.names))
                .collect();
            assert_eq!(got.row_notes[0], notes, "{formula} {rows}");
            assert_eq!(
                rows == 2,
                notes.contains(&linear_note_line(LinearNote::ModelBasedJointTest, &r.names)),
                "{formula} {rows}"
            );
        }
        let got = pairwise(
            formula,
            numeric,
            factor,
            Family::Gaussian,
            r.df_method,
            &r.beta,
            &r.vcov,
            &r.model_vcov,
            &r.aliased,
            r.nobs,
            r.satterthwaite_record.clone(),
            r.robust.clone(),
            "g",
            None,
            None,
            Adjust::None,
        )
        .unwrap_or_else(|e| panic!("{formula}: {e}"));
        let want = crate::formula::pairwise(&m, "g", None, Adjust::None)
            .unwrap_or_else(|e| panic!("{formula}: {e}"));
        assert_eq!(got.rows.len(), want.rows.len(), "{formula}");
        for (a, b) in got.rows.iter().zip(&want.rows) {
            for (x, y) in [
                (a.estimate, b.estimate),
                (a.se, b.se),
                (a.df, b.df),
                (a.statistic, b.statistic),
                (a.p_value, b.p_value),
            ] {
                close(x, y, &format!("{formula} {}", a.contrast));
            }
            assert_eq!(a.notes, b.notes, "{formula} {}", a.contrast);
        }
    }
}

// ── pairwise on a port's stored numbers ───────────────────────────────

/// One `pairwise` case: the formula, its data, the port family and link,
/// the kernel family, and the comparison asked for.
type PairwiseCase = (
    &'static str,
    Columns,
    &'static str,
    &'static str,
    Family,
    Option<(&'static str, Option<Vec<f64>>)>,
    Adjust,
);

/// A Satterthwaite LMM within the levels of `h`, OLS at two values of
/// `x` and with an empty cell (aliased columns, NaN rows), and a binomial
/// GLMM's z rows with odds ratios: every df route and both `by` kinds.
fn pairwise_cases() -> [PairwiseCase; 4] {
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    [
        (
            "y ~ g * h + x + (1 | subj)",
            sim("sim_factorial"),
            "gaussian",
            "identity",
            Family::Gaussian,
            Some(("h", None)),
            Adjust::Holm,
        ),
        (
            "y ~ g * h + x",
            sim("sim_factorial"),
            "gaussian",
            "identity",
            Family::Gaussian,
            Some(("x", Some(vec![-1.0, 0.5]))),
            Adjust::Tukey,
        ),
        (
            "y ~ g * h + x",
            sim("sim_factorial_empty"),
            "gaussian",
            "identity",
            Family::Gaussian,
            Some(("h", None)),
            Adjust::Bonferroni,
        ),
        (
            "y ~ g * h + x + (1 | subj)",
            sim("sim_factorial_bern"),
            "binomial",
            "logit",
            binomial,
            None,
            Adjust::Holm,
        ),
    ]
}

/// `pairwise` on the fields `run_fit` stores and its training columns
/// gives `formula::pairwise` on the same model bit for bit (`{:?}` of an
/// `f64` round-trips), and `pairwise_columns` carries every row field.
#[test]
fn stored_pairwise_equals_formula_pairwise() {
    for (formula, cols, family, link, fam, by, adjust) in pairwise_cases() {
        let r = run(formula, cols.clone(), family, link, 1, None, None);
        let model =
            crate::formula::fit(formula, &table(&cols), fam, &FitOptions::default()).expect("fits");
        let by_arg = by.as_ref().map(|(name, values)| match values {
            Some(v) => By::Values(name, v),
            None => By::Levels(name),
        });
        let want = crate::formula::pairwise(&model, "g", by_arg, adjust).expect("pairs");
        let got = pairwise(
            formula,
            cols.0,
            cols.1,
            family_from_str(family, link).unwrap(),
            r.df_method,
            &r.beta,
            &r.vcov,
            &r.model_vcov,
            &r.aliased,
            r.nobs,
            r.satterthwaite_record.clone(),
            None,
            "g",
            by.as_ref().map(|(name, _)| *name),
            by.and_then(|(_, values)| values),
            adjust,
        )
        .unwrap_or_else(|e| panic!("{formula}: {e}"));
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "{formula}");
        let c = pairwise_columns(&got, &r.names);
        assert_eq!(c.adjust, adjust_tag(adjust));
        assert_eq!(c.levels, 3);
        for (i, row) in got.rows.iter().enumerate() {
            assert_eq!(
                format!(
                    "{:?}",
                    [
                        c.estimate[i],
                        c.se[i],
                        c.df[i],
                        c.statistic[i],
                        c.p_value[i],
                        c.p_adjusted[i],
                        c.ratio[i],
                        c.ratio_se[i]
                    ]
                ),
                format!(
                    "{:?}",
                    [
                        row.estimate,
                        row.se,
                        row.df,
                        row.statistic,
                        row.p_value,
                        row.p_adjusted,
                        row.ratio,
                        row.ratio_se
                    ]
                )
            );
            assert_eq!(c.contrast[i], row.contrast);
            assert_eq!(c.by_level[i], row.by_level.clone().unwrap_or_default());
            assert_eq!(c.row_notes[i].len(), row.notes.len());
        }
    }
}

/// `pairwise_confint` on the columns a port stores of a pairwise table
/// gives `Pairwise::confint` of the kernel's table bit for bit, under the
/// table's own adjustment and under each of the others.
#[test]
fn stored_confint_equals_pairwise_confint() {
    let mut nan_rows = 0;
    for (formula, cols, _, _, fam, by, _) in pairwise_cases() {
        let model =
            crate::formula::fit(formula, &table(&cols), fam, &FitOptions::default()).expect("fits");
        for adjust in [
            Adjust::Holm,
            Adjust::Bonferroni,
            Adjust::Tukey,
            Adjust::None,
        ] {
            let by_arg = by.as_ref().map(|(name, values)| match values {
                Some(v) => By::Values(name, v),
                None => By::Levels(name),
            });
            let pw = crate::formula::pairwise(&model, "g", by_arg, adjust).expect("pairs");
            let want = pw.confint(0.9).expect("intervals");
            let c = pairwise_columns(&pw, &[]);
            let got = pairwise_confint(
                &c.estimate,
                &c.se,
                &c.df,
                &c.p_value,
                pw.adjust,
                c.levels,
                pw.ratio,
                0.9,
            )
            .expect("intervals");
            assert_eq!(format!("{got:?}"), format!("{want:?}"), "{formula}");
            nan_rows += got.rows.iter().filter(|r| r.lower.is_nan()).count();
        }
    }
    // The empty cell's rows, under each of the four adjustments.
    assert!(nan_rows > 0);
    let err = |r: Result<PairwiseIntervals, String>| r.unwrap_err();
    let one = [0.5];
    assert!(err(pairwise_confint(
        &one,
        &one,
        &one,
        &one,
        Adjust::None,
        3,
        None,
        0.95
    ))
    .contains("malformed"));
    assert!(err(pairwise_confint(
        &one,
        &one,
        &one,
        &one,
        Adjust::None,
        2,
        None,
        1.0
    ))
    .contains("level must be"));
}

/// A Gaussian `(1 + x | g)` survey fit of 12 groups of 8 rows, its group
/// intercepts and slopes and its noise deterministic, by `run_fit`.
fn survey_slope_fit() -> FitResult {
    let u0 = [
        -0.9, 0.4, 0.1, -0.3, 0.8, -0.5, 0.6, -0.1, 0.3, -0.7, 0.2, 0.5,
    ];
    let u1 = [
        0.3, -0.2, 0.4, 0.1, -0.4, 0.2, -0.1, 0.5, -0.3, 0.0, 0.25, -0.15,
    ];
    let (mut y, mut x, mut g, mut w1, mut w2) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..96 {
        let j = i / 8;
        let xi = (1.7 * i as f64 + 0.3).sin();
        let e = 0.6 * (2.9 * i as f64 + 1.1).sin();
        y.push(1.0 + 0.5 * xi + u0[j] + u1[j] * xi + e);
        x.push(xi);
        g.push(format!("s{j:02}"));
        w2.push(1.0 + 0.25 * (j % 4) as f64);
        w1.push(w2[i] * (1.0 + 0.5 * (i % 3) as f64));
    }
    let mut levels: Vec<String> = g.clone();
    levels.dedup();
    let codes: Vec<u32> = (0..96).map(|i| (i / 8) as u32).collect();
    run_fit(
        "y ~ x + (1 + x | g)",
        HashMap::from([("y".to_string(), y), ("x".to_string(), x)]),
        HashMap::from([("g".to_string(), (levels, codes))]),
        Family::Gaussian,
        FitOptions::default(),
        None,
        None,
        Some((vec![w1, w2], crate::SurveyScaling::None)),
        None,
        TermTest::Wald,
    )
    .expect("a survey fit")
}

/// `contrast_test` over a survey fit's parameters: the Wald χ² of a variance
/// and a covariance against hand values from the stored `estimate` and
/// `vcov`; a positive hypothesis on a variance alone; the refusal of a
/// variance tested against 0 or below; the NaN row of a held coordinate; and
/// the column-count error naming both widths.
#[test]
fn contrast_test_over_the_survey_parameters() {
    let r = survey_slope_fit();
    let s = r.survey.clone().expect("a survey record");
    assert!(r.converged && !r.singular, "{:?}", r.notes);
    let k = s.names.len();
    let at = |name: &str| s.names.iter().position(|n| n == name).expect(name);
    let (var, cov) = (at("g.(Intercept)"), at("g.(Intercept).x"));
    assert!(s.variance[var] && !s.variance[cov]);
    let unit = |a: usize| -> Vec<f64> { (0..k).map(|b| f64::from(u8::from(a == b))).collect() };
    let test = |s: &SurveyRecord, l: &[f64], rows: usize, rhs: Option<&[f64]>| {
        contrast_test(
            r.df_method,
            &r.beta,
            &r.vcov,
            &r.model_vcov,
            &r.aliased,
            r.nobs,
            r.dispersion,
            None,
            None,
            &r.names,
            l,
            rows,
            rhs,
            Some(s),
        )
    };

    let h = [s.estimate[var] + 0.3, 0.0];
    let d = [s.estimate[var] - h[0], s.estimate[cov] - h[1]];
    let (a, b, c) = (s.vcov[var][var], s.vcov[var][cov], s.vcov[cov][cov]);
    let want = (c * d[0] * d[0] - 2.0 * b * d[0] * d[1] + a * d[1] * d[1]) / (a * c - b * b);
    let table = test(&s, &[unit(var), unit(cov)].concat(), 2, Some(&h)).expect("a test");
    let got = term_columns(&table);
    assert_exact(&[got.statistic[0]], &[want], 1.0, "variance and covariance");
    assert_eq!((got.kind[0], got.num_df[0]), ("chisq", 2.0));
    assert_eq!(table.coef_names, s.names);

    let one = term_columns(&test(&s, &unit(var), 1, Some(&[0.5])).expect("a test"));
    let want = (s.estimate[var] - 0.5).powi(2) / a;
    assert_exact(&[one.statistic[0]], &[want], 1.0, "a positive hypothesis");

    let slope = at("g.x");
    let add = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
    let scaled: Vec<f64> = unit(var).iter().map(|v| -2.0 * v).collect();
    let joint = [add(&unit(var), &unit(cov)), unit(cov)].concat();
    // A variance the rows of L fix, at or below 0: a unit row, a scaled row,
    // and two rows that together set it to 0.
    for (l, rows, rhs, value) in [
        (unit(var), 1, None, "0"),
        (unit(var), 1, Some(vec![-1.0]), "-1"),
        (scaled, 1, Some(vec![1.0]), "-0.5"),
        (joint, 2, None, "0"),
    ] {
        let e = test(&s, &l, rows, rhs.as_deref()).unwrap_err();
        assert!(
            e.starts_with(&format!(
                "the hypothesis sets the variance g.(Intercept) to {value}, which is not above 0"
            )),
            "{e}"
        );
    }
    // A sum of variances at 0 forces each to 0; at a positive value it is tested.
    let sum = add(&unit(var), &unit(slope));
    let e = test(&s, &sum, 1, None).unwrap_err();
    assert!(
        e.starts_with(
            "a row of L adds up the variances g.(Intercept), g.x with weights of one sign and \
             tests the sum against 0, which is not above 0"
        ),
        "{e}"
    );
    assert!(test(&s, &sum, 1, Some(&[1.0])).is_ok());
    // A covariance against 0 is tested.
    assert!(test(&s, &unit(cov), 1, None).is_ok());
    // A record one estimate short is refused before `rhs` shifts it.
    let mut short = s.clone();
    short.estimate.pop();
    let e = test(&short, &unit(var), 1, Some(&[0.5])).unwrap_err();
    assert_eq!(e, "the fit's survey record is malformed: refit the model");

    // The slope variance held: its row and column of the sandwich NaN.
    let mut held = s.clone();
    for a in 0..k {
        held.vcov[a][slope] = f64::NAN;
        held.vcov[slope][a] = f64::NAN;
    }
    let both = [unit(var), unit(slope)].concat();
    let row = term_columns(&test(&held, &both, 2, Some(&[0.5, 0.5])).unwrap());
    assert!(row.statistic[0].is_nan() && row.p_value[0].is_nan());
    assert_eq!(
        row.row_notes[0],
        [linear_note_line(
            LinearNote::HeldParameter { column: slope },
            &s.names
        )]
    );
    assert!(row.row_notes[0][0].starts_with("The parameter g.x was held fixed"));
    let untouched = term_columns(&test(&held, &unit(cov), 1, None).unwrap());
    assert!(untouched.statistic[0].is_finite());

    let e = test(&s, &vec![0.0; k + 1], 1, None).unwrap_err();
    assert!(
        e.contains(&format!(
            "L must have {} columns, one per coefficient, aliased ones included, or {k}, one per \
             survey parameter",
            r.beta.len()
        )),
        "{e}"
    );
}
