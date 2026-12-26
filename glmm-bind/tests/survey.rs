//! Survey weights through the bind layer: the fit record's `survey`, the
//! stored-fit refusals and the summary's wording.

mod common;

use common::{field, fit_args, rec, text};
use glmm_bind::{call, BindError, Port, Record, Value};

/// The refusal of a likelihood-ratio method on a survey fit (`survey::PSEUDO_LIKELIHOOD`).
const PSEUDO: &str = "a survey-weighted fit has a pseudo-likelihood, so likelihood-ratio tests \
                      do not apply; use the Wald tests";

/// sleepstudy's columns as a port passes them, with survey weights of 1.
fn data() -> (Record, Record, Vec<f64>) {
    let (reaction, days, subject) = common::sleepstudy();
    let (levels, codes) = common::factor(&subject);
    let ones = vec![1.0; reaction.len()];
    let numeric = rec(vec![
        ("Reaction", Value::Vec(reaction)),
        ("Days", Value::Vec(days)),
    ]);
    let factors = rec(vec![(
        "Subject",
        Value::Factor {
            levels,
            codes: codes.iter().map(|&c| c as i32).collect(),
        },
    )]);
    (numeric, factors, ones)
}

const FORMULA: &str = "Reaction ~ Days + (1 | Subject)";

/// The training data and the survey weights (when `survey`) as every stored
/// call takes them.
fn model_data(survey: bool) -> Vec<(&'static str, Value)> {
    let (numeric, factors, ones) = data();
    let mut v = vec![
        ("formula", text(FORMULA)),
        ("numeric", Value::Record(numeric)),
        ("factors", Value::Record(factors)),
        ("family", text("gaussian")),
        ("link", text("identity")),
    ];
    if survey {
        v.push((
            "survey_levels",
            Value::List(vec![Value::Vec(ones.clone()), Value::Vec(ones)]),
        ));
    }
    v
}

/// The `fit` arguments of sleepstudy's random-intercept model by ML, with
/// survey weights of 1 when `survey`.
fn fit_call(survey: bool) -> Record {
    let (numeric, factors, ones) = data();
    let mut r = fit_args(FORMULA, numeric, factors, 0);
    r.set("reml", Value::Bool(false));
    if survey {
        r.set(
            "survey_levels",
            Value::List(vec![Value::Vec(ones.clone()), Value::Vec(ones)]),
        );
    }
    r
}

fn fit(survey: bool) -> Value {
    call(Port::Python, "fit", fit_call(survey)).unwrap()
}

/// One side of `compare_fits`: the fit record with its formula.
fn side(fit: &Value) -> Value {
    let Value::Record(r) = fit else { panic!() };
    let mut r = r.clone();
    r.set("formula", text(FORMULA));
    Value::Record(r)
}

#[test]
fn fit_record_survey_null_on_ordinary_and_filled_on_survey() {
    assert_eq!(field(&fit(false), "survey"), &Value::Null);
    let s = fit(true);
    let survey = field(&s, "survey");
    assert_eq!(field(survey, "n_groups"), &Value::IntVec(vec![18]));
    assert_eq!(
        field(survey, "levels"),
        &Value::StrVec(vec!["Subject".into()])
    );
    let Value::StrVec(names) = field(survey, "names") else {
        panic!()
    };
    assert_eq!(
        names,
        &["(Intercept)", "Days", "Subject.(Intercept)", "Residual"]
    );
    assert_eq!(
        field(survey, "variance"),
        &Value::BoolVec(vec![false, false, true, true])
    );
    let (Value::Vec(estimate), Value::Vec(beta)) = (field(survey, "estimate"), field(&s, "beta"))
    else {
        panic!()
    };
    assert_eq!(estimate.len(), 4);
    assert_eq!(&estimate[..2], &beta[..]);
    assert_eq!(field(&s, "se_type"), &text("robust"));
    assert_eq!(field(&s, "df_method"), &text("none"));
}

/// The summary of a survey fit of `Reaction ~ <slope> + (1 | Subject)`, with
/// sleepstudy's `Days` column named `slope`.
fn survey_summary_with_slope_named(slope: &str) -> Value {
    let (reaction, days, subject) = common::sleepstudy();
    let (levels, codes) = common::factor(&subject);
    let ones = vec![1.0; reaction.len()];
    let formula = format!("Reaction ~ {slope} + (1 | Subject)");
    let numeric = rec(vec![
        ("Reaction", Value::Vec(reaction)),
        (slope, Value::Vec(days)),
    ]);
    let factors = rec(vec![(
        "Subject",
        Value::Factor {
            levels,
            codes: codes.iter().map(|&c| c as i32).collect(),
        },
    )]);
    let mut r = fit_args(&formula, numeric, factors, 0);
    r.set("reml", Value::Bool(false));
    r.set(
        "survey_levels",
        Value::List(vec![Value::Vec(ones.clone()), Value::Vec(ones)]),
    );
    let Value::Record(mut f) = call(Port::Python, "fit", r).unwrap() else {
        panic!()
    };
    f.set("formula", text(&formula));
    call(
        Port::Python,
        "summary",
        rec(vec![("fit", Value::Record(f))]),
    )
    .unwrap()
}

#[test]
fn summary_variance_se_ignores_a_coefficient_of_the_same_name() {
    // A coefficient named `Residual` comes first in the survey names; the
    // residual variance's SE must still be the variance's.
    let plain = survey_summary_with_slope_named("Days");
    let clash = survey_summary_with_slope_named("Residual");
    assert_eq!(
        field(&clash, "residual_variance_se"),
        field(&plain, "residual_variance_se")
    );
}

#[test]
fn compare_fits_survey_refused() {
    let (a, b) = (side(&fit(true)), side(&fit(false)));
    for (m0, m1) in [(a.clone(), b.clone()), (b, a)] {
        let e = call(
            Port::Python,
            "compare_fits",
            rec(vec![("m0", m0), ("m1", m1)]),
        )
        .unwrap_err();
        assert_eq!(e.code, "compare_error");
        assert_eq!(e.message, PSEUDO);
    }
}

fn refused(r: Result<Value, BindError>) -> String {
    r.unwrap_err().message
}

#[test]
fn profile_intervals_survey_refused() {
    let mut args = model_data(true);
    args.push(("reml", Value::Bool(false)));
    args.push(("level", Value::F64(0.95)));
    let e = refused(call(Port::R, "profile_intervals", rec(args)));
    assert!(e.contains(PSEUDO), "{e}");
}

#[test]
fn simulate_survey_refused() {
    let f = fit(true);
    let keep = [
        "beta",
        "aliased",
        "vcov",
        "varcorr",
        "ranef",
        "ranef_levels",
        "condvar",
        "condvar_x",
        "condvar_cross",
        "dispersion",
    ];
    let parts = rec(keep.iter().map(|&k| (k, field(&f, k).clone())).collect());
    let mut args = model_data(true);
    args.push(("parts", Value::Record(parts)));
    args.push(("nsim", Value::I64(1)));
    args.push(("seed", Value::I64(1)));
    args.push(("row_base", Value::I64(0)));
    let e = refused(call(Port::Python, "simulate", rec(args)));
    assert_eq!(
        e,
        "simulate is not available on a survey-weighted fit: a draw from the fitted model \
         ignores the sampling design"
    );
}

#[test]
fn survey_levels_one_vector_is_refused() {
    let mut args = fit_call(false);
    args.set(
        "survey_levels",
        Value::List(vec![Value::Vec(vec![1.0; 180])]),
    );
    let e = refused(call(Port::Python, "fit", args));
    assert_eq!(
        e,
        "survey_weights has 1 column, so the model needs 0 nested grouping factors; it has 1"
    );
}

/// The survey fit of [`fit_call`] with row weights that vary within each
/// subject, scaled as `scaling` asks.
fn scaled_fit(scaling: &str) -> Result<Value, BindError> {
    let mut args = fit_call(false);
    let rows: Vec<f64> = (0..180).map(|i| 1.0 + (i % 3) as f64).collect();
    args.set(
        "survey_levels",
        Value::List(vec![Value::Vec(rows), Value::Vec(vec![1.0; 180])]),
    );
    args.set("survey_scaling", text(scaling));
    call(Port::Python, "fit", args)
}

#[test]
fn survey_scaling_reaches_the_kernel() {
    let none = scaled_fit("none").unwrap();
    let size = scaled_fit("size").unwrap();
    assert_eq!(field(field(&none, "survey"), "scaling"), &text("none"));
    assert_eq!(field(field(&size, "survey"), "scaling"), &text("size"));
    assert_ne!(field(&none, "loglik"), field(&size, "loglik"));
    assert_eq!(
        field(field(&fit(true), "survey"), "scaling"),
        &text("none"),
        "absent is none"
    );
}

#[test]
fn survey_scaling_refusals() {
    assert_eq!(
        refused(scaled_fit("sizes")),
        r#"survey_scaling must be "none", "size" or "effective", got "sizes""#
    );
    let mut args = fit_call(false);
    args.set("survey_scaling", text("effective"));
    assert_eq!(
        refused(call(Port::Python, "fit", args)),
        "survey_scaling needs survey_weights"
    );
}

#[test]
fn summary_survey_labels() {
    let f = fit(true);
    let Value::Record(mut r) = f else { panic!() };
    r.set("formula", text(FORMULA));
    let s = call(
        Port::Python,
        "summary",
        rec(vec![("fit", Value::Record(r))]),
    )
    .unwrap();
    assert_eq!(
        field(&s, "survey_header"),
        &text("Survey-weighted fit (pseudo-likelihood), 2 levels")
    );
    // The fit record alone names no weight columns: the port adds them.
    assert_eq!(field(&s, "weights_line"), &Value::Null);
    assert_eq!(field(&s, "se_label"), &text("sandwich (CR1)"));
    assert_eq!(field(&s, "ml_note"), &Value::Null);
    assert_eq!(field(&s, "test"), &text("z"));
    let Value::Record(c) = field(&s, "criterion") else {
        panic!()
    };
    assert_eq!(c.keys().collect::<Vec<_>>(), ["logLik"]);
    let Value::List(blocks) = field(&s, "random_effects") else {
        panic!()
    };
    let Value::Vec(se) = field(&blocks[0], "variance_se") else {
        panic!()
    };
    assert_eq!(se.len(), 1);
    assert!(se[0].is_finite() && se[0] > 0.0, "{se:?}");
    assert!(matches!(field(&s, "residual_variance_se"), Value::F64(v) if v.is_finite()));

    let plain = fit(false);
    let Value::Record(mut r) = plain else {
        panic!()
    };
    r.set("formula", text(FORMULA));
    let s = call(
        Port::Python,
        "summary",
        rec(vec![("fit", Value::Record(r))]),
    )
    .unwrap();
    for k in [
        "survey_header",
        "weights_line",
        "se_label",
        "residual_variance_se",
    ] {
        assert_eq!(field(&s, k), &Value::Null, "{k}");
    }
}

#[test]
fn survey_fit_stores_the_likelihood_ratio_refusal() {
    // Stored under anova_test "auto" too, so a port's later `test = "LRT"`
    // raises it with no refit.
    let f = fit(true);
    let lrt = field(&f, "term_table_type3_lrt");
    assert_eq!(field(lrt, "error"), &text(PSEUDO));
}

#[test]
fn survey_alias_refusal_numbers_the_column_as_the_port_does() {
    for (port, base, shown) in [(Port::Python, 0, "2"), (Port::R, 1, "3")] {
        let (mut numeric, factors, ones) = data();
        let Value::Vec(days) = numeric.get("Days").unwrap().clone() else {
            panic!()
        };
        numeric.set("Days2", Value::Vec(days.iter().map(|d| 2.0 * d).collect()));
        let mut r = fit_args(
            "Reaction ~ Days + Days2 + (1 | Subject)",
            numeric,
            factors,
            base,
        );
        r.set("reml", Value::Bool(false));
        r.set(
            "survey_levels",
            Value::List(vec![Value::Vec(ones.clone()), Value::Vec(ones)]),
        );
        let e = refused(call(port, "fit", r));
        assert!(
            e.starts_with(&format!("survey_weights: design column {shown} is aliased")),
            "{e}"
        );
    }
}

/// The summary of a three-level Gaussian survey fit of sleepstudy, the days
/// split into two halves within each subject (`(1 | Subject/half)`), with
/// the weight column names and `conditional` a port adds to the survey
/// record, fitted with `survey_scaling`.
fn three_level_summary(conditional: bool, scaling: &str) -> Value {
    let (reaction, days, subject) = common::sleepstudy();
    let half: Vec<String> = days
        .iter()
        .map(|&d| if d < 5.0 { "a" } else { "b" }.to_string())
        .collect();
    let ones = vec![1.0; reaction.len()];
    let as_factor = |labels: &[String]| {
        let (levels, codes) = common::factor(labels);
        Value::Factor {
            levels,
            codes: codes.iter().map(|&c| c as i32).collect(),
        }
    };
    let formula = "Reaction ~ Days + (1 | Subject/half)";
    let numeric = rec(vec![
        ("Reaction", Value::Vec(reaction)),
        ("Days", Value::Vec(days)),
    ]);
    let factors = rec(vec![
        ("Subject", as_factor(&subject)),
        ("half", as_factor(&half)),
    ]);
    let mut r = fit_args(formula, numeric, factors, 0);
    r.set("reml", Value::Bool(false));
    r.set(
        "survey_levels",
        Value::List(vec![Value::Vec(ones.clone()); 3]),
    );
    r.set("survey_scaling", text(scaling));
    let Value::Record(mut f) = call(Port::Python, "fit", r).unwrap() else {
        panic!()
    };
    let Value::Record(mut survey) = f.get("survey").unwrap().clone() else {
        panic!()
    };
    survey.set(
        "weights",
        Value::StrVec(vec!["w1".into(), "w2".into(), "w3".into()]),
    );
    survey.set("conditional", Value::Bool(conditional));
    f.set("survey", Value::Record(survey));
    f.set("formula", text(formula));
    call(
        Port::Python,
        "summary",
        rec(vec![("fit", Value::Record(f))]),
    )
    .unwrap()
}

#[test]
fn summary_three_level_header_and_weights_line() {
    let s = three_level_summary(false, "none");
    assert_eq!(
        field(&s, "survey_header"),
        &text("Survey-weighted fit (pseudo-likelihood), 3 levels")
    );
    assert_eq!(
        field(&s, "weights_line"),
        &text("Weights: w1 (rows), w2 (Subject:half), w3 (Subject)")
    );
    let s = three_level_summary(true, "none");
    assert_eq!(
        field(&s, "weights_line"),
        &text("Weights: w1 (rows), w2 (Subject:half), w3 (Subject), conditional")
    );
    let s = three_level_summary(true, "size");
    assert_eq!(
        field(&s, "weights_line"),
        &text(
            "Weights: w1 (rows), w2 (Subject:half), w3 (Subject), conditional, rows scaled to \
             Subject:half size"
        )
    );
    let s = three_level_summary(false, "effective");
    assert_eq!(
        field(&s, "weights_line"),
        &text("Weights: w1 (rows), w2 (Subject:half), w3 (Subject), rows scaled to effective size")
    );
}

/// The summary of a four-level Gaussian survey fit of sleepstudy on the flat
/// spelling: each subject's days split into two halves, and each half into
/// two parts, with labels unique in the whole data set.
#[test]
fn summary_four_level_header_and_weights_line() {
    let (reaction, days, subject) = common::sleepstudy();
    let half: Vec<String> = subject
        .iter()
        .zip(&days)
        .map(|(s, &d)| format!("{s}{}", if d < 5.0 { "a" } else { "b" }))
        .collect();
    let part: Vec<String> = half
        .iter()
        .zip(&days)
        .map(|(h, &d)| format!("{h}{}", if d % 5.0 < 2.0 { "p" } else { "q" }))
        .collect();
    let ones = vec![1.0; reaction.len()];
    let as_factor = |labels: &[String]| {
        let (levels, codes) = common::factor(labels);
        Value::Factor {
            levels,
            codes: codes.iter().map(|&c| c as i32).collect(),
        }
    };
    let formula = "Reaction ~ Days + (1 | part) + (1 | half) + (1 | Subject)";
    let numeric = rec(vec![
        ("Reaction", Value::Vec(reaction)),
        ("Days", Value::Vec(days)),
    ]);
    let factors = rec(vec![
        ("Subject", as_factor(&subject)),
        ("half", as_factor(&half)),
        ("part", as_factor(&part)),
    ]);
    let mut r = fit_args(formula, numeric, factors, 0);
    r.set("reml", Value::Bool(false));
    r.set("survey_levels", Value::List(vec![Value::Vec(ones); 4]));
    let Value::Record(mut f) = call(Port::Python, "fit", r).unwrap() else {
        panic!()
    };
    let Value::Record(mut survey) = f.get("survey").unwrap().clone() else {
        panic!()
    };
    survey.set(
        "weights",
        Value::StrVec(vec!["w1".into(), "w2".into(), "w3".into(), "w4".into()]),
    );
    survey.set("conditional", Value::Bool(false));
    f.set("survey", Value::Record(survey));
    f.set("formula", text(formula));
    let s = call(
        Port::Python,
        "summary",
        rec(vec![("fit", Value::Record(f))]),
    )
    .unwrap();
    assert_eq!(
        field(&s, "survey_header"),
        &text("Survey-weighted fit (pseudo-likelihood), 4 levels")
    );
    assert_eq!(
        field(&s, "weights_line"),
        &text("Weights: w1 (rows), w2 (part), w3 (half), w4 (Subject)")
    );
}

/// A binomial survey fit of `high ~ Days + (re | Subject)` on sleepstudy
/// (`high` is `Reaction > 300`, `D2` and `D3` the square and cube of `Days`)
/// with the automatic node count (`nagq` null), unequal row weights.
fn binomial_survey_fit(re: &str) -> Value {
    let (reaction, days, subject) = common::sleepstudy();
    let (levels, codes) = common::factor(&subject);
    let high: Vec<f64> = reaction.iter().map(|&r| f64::from(r > 300.0)).collect();
    let w1: Vec<f64> = (0..high.len()).map(|i| 1.0 + (i % 3) as f64).collect();
    let numeric = rec(vec![
        ("high", Value::Vec(high)),
        ("D2", Value::Vec(days.iter().map(|d| d * d).collect())),
        ("D3", Value::Vec(days.iter().map(|d| d * d * d).collect())),
        ("Days", Value::Vec(days)),
    ]);
    let factors = rec(vec![(
        "Subject",
        Value::Factor {
            levels,
            codes: codes.iter().map(|&c| c as i32).collect(),
        },
    )]);
    let mut r = fit_args(
        &format!("high ~ Days + ({re} | Subject)"),
        numeric,
        factors,
        0,
    );
    r.set("family", text("binomial"));
    r.set("link", Value::Null);
    r.set("nagq", Value::Null);
    let ones = vec![1.0; w1.len()];
    r.set(
        "survey_levels",
        Value::List(vec![Value::Vec(w1), Value::Vec(ones)]),
    );
    call(Port::Python, "fit", r).unwrap()
}

/// The automatic node count runs 25 nodes on a binomial survey fit with at
/// most 3 random effects, and Laplace with the `agq_fallback` note above.
#[test]
fn survey_auto_nagq_records_the_nodes_that_ran() {
    let fit = binomial_survey_fit("1");
    assert_eq!(field(&fit, "nagq"), &Value::I64(25));
    assert_eq!(field(&fit, "objective"), &text("agq"));
    assert_eq!(field(&fit, "notes"), &Value::List(vec![]));
    let fit = binomial_survey_fit("1 + Days + D2 + D3");
    assert_eq!(field(&fit, "nagq"), &Value::I64(1));
    assert_eq!(field(&fit, "objective"), &text("laplace"));
    let Value::List(notes) = field(&fit, "notes") else {
        panic!()
    };
    let agq: Vec<&Value> = notes
        .iter()
        .filter(|n| field(n, "kind") == &text("agq_fallback"))
        .collect();
    assert_eq!(agq.len(), 1, "{notes:?}");
    assert_eq!(
        field(agq[0], "message"),
        &text(
            "This survey model has 4 random effects over all levels, more than the 3 adaptive \
             quadrature takes, so it was fitted with the Laplace approximation instead of the \
             default 25 quadrature nodes."
        )
    );
}
