// The parser and its AST are public only with `orchestrate`.
#![cfg(feature = "orchestrate")]
//! Proves the parser parses the 28 canonical cases of MCPower's parser
//! identically to it; everything below the canonical suite is glmm-only
//! grammar.
//! Two corpora:
//!   - the 28-case canonical suite, inlined here as Rust data and checked via
//!     the canonical normalization below;
//!   - the random-effects cases as direct AST asserts.
//!
//! Pure — no data table, except `repeated_random_column_is_refused`, whose
//! refusal needs the lowering.

use glmm::formula::{parse, ParseError, ParsedFormula, RandomEffect, Term};

/// (id, formula, dependent, fixed effects, random effects).
type SuccessCase = (
    &'static str,
    &'static str,
    &'static str,
    &'static [&'static str],
    &'static [&'static str],
);

/// Normalize an AST to the port-neutral canonical shape: each term → its coefficient-name string, each RE → `intercept|g`
/// / `slope(v1,v2)|g`.
fn canonical(p: &ParsedFormula) -> (String, Vec<String>, Vec<String>) {
    let fixed = p
        .terms
        .iter()
        .map(|t| match t {
            Term::Main { name } => name.clone(),
            Term::Interaction { vars } => vars.join(":"),
        })
        .collect();
    let re = p
        .random_effects
        .iter()
        .map(|r| match r {
            RandomEffect::Intercept { group, .. } => format!("intercept|{group}"),
            RandomEffect::Slope { group, vars } => format!("slope({})|{group}", vars.join(",")),
            RandomEffect::NoIntercept { group, vars } => {
                format!("nointercept({})|{group}", vars.join(","))
            }
            RandomEffect::ZeroCorr {
                group,
                vars,
                intercept,
            } => format!(
                "zerocorr({}{})|{group}",
                if *intercept { "1," } else { "0," },
                vars.join(",")
            ),
        })
        .collect();
    (p.dependent.clone(), fixed, re)
}

/// (id, formula, dependent, fixed effects, random effects) — the success cases of
/// the canonical suite, verbatim from `canonical-suite.json`.
const SUCCESS: &[SuccessCase] = &[
    ("001_ols_simple", "y ~ x1 + x2", "y", &["x1", "x2"], &[]),
    (
        "002_star_expansion",
        "y ~ x1*x2*x3",
        "y",
        &["x1", "x2", "x3", "x1:x2", "x1:x3", "x2:x3", "x1:x2:x3"],
        &[],
    ),
    (
        "003_colon_interaction",
        "y ~ x1 + x2 + x1:x2",
        "y",
        &["x1", "x2", "x1:x2"],
        &[],
    ),
    (
        "008_default_dep",
        "x1 + x2",
        "explained_variable",
        &["x1", "x2"],
        &[],
    ),
    (
        "009_equals_separator",
        "y = x1 + x2",
        "y",
        &["x1", "x2"],
        &[],
    ),
    (
        "011_star_two",
        "y ~ x1*x2",
        "y",
        &["x1", "x2", "x1:x2"],
        &[],
    ),
    (
        "012_mixed_star_colon",
        "y ~ a*b + c:d",
        "y",
        &["a", "b", "a:b", "c:d"],
        &[],
    ),
    (
        "013_colon_three_way",
        "y ~ x1:x2:x3",
        "y",
        &["x1:x2:x3"],
        &[],
    ),
    ("014_dup_main", "y ~ x1 + x1 + x2", "y", &["x1", "x2"], &[]),
    (
        "015_star_plus_main",
        "y ~ x1*x2 + z",
        "y",
        &["x1", "x2", "x1:x2", "z"],
        &[],
    ),
    (
        "004_random_intercept",
        "y ~ x + (1|g)",
        "y",
        &["x"],
        &["intercept|g"],
    ),
    (
        "005_random_slope_one_var",
        "y ~ x + (1+x|g)",
        "y",
        &["x"],
        &["slope(x)|g"],
    ),
    (
        "006_random_slope_multi",
        "y ~ x + z + (1+x+z|g)",
        "y",
        &["x", "z"],
        &["slope(x,z)|g"],
    ),
    (
        "007_nested",
        "y ~ x + (1|A/B)",
        "y",
        &["x"],
        &["intercept|A", "intercept|A:B"],
    ),
    (
        "010_re_only_no_fixed",
        "y ~ (1|g)",
        "y",
        &[],
        &["intercept|g"],
    ),
    (
        "017_two_groups",
        "y ~ x + (1|g) + (1|h)",
        "y",
        &["x"],
        &["intercept|g", "intercept|h"],
    ),
    (
        "018_star_with_re",
        "y ~ x1*x2 + (1|g)",
        "y",
        &["x1", "x2", "x1:x2"],
        &["intercept|g"],
    ),
    (
        "019_nested_with_fixed",
        "y ~ x + z + (1|school/class)",
        "y",
        &["x", "z"],
        &["intercept|school", "intercept|school:class"],
    ),
    (
        "020_slope_on_interaction_var",
        "y ~ x1 + x2 + x1:x2 + (1+x1|g)",
        "y",
        &["x1", "x2", "x1:x2"],
        &["slope(x1)|g"],
    ),
    (
        "021_multivar_slope_and_intercept",
        "y ~ x + z + (1|g) + (1+x+z|h)",
        "y",
        &["x", "z"],
        // Formula order: the intercept term is written first, so it lowers
        // first (and becomes the primary grouping) even though the parser's
        // slope stage runs before its intercept stage.
        &["intercept|g", "slope(x,z)|h"],
    ),
    (
        "022_implicit_intercept_slope",
        "y ~ x + (x|g)",
        "y",
        &["x"],
        &["slope(x)|g"],
    ),
];

/// (id, formula, error substring) — the error cases of the canonical suite.
const ERRORS: &[(&str, &str, &str)] = &[
    ("err_empty", "", "formula is empty"),
    ("err_bad_identifier", "y ~ 1x", "formula syntax error"),
    ("err_term_removal", "y ~ x1 - x2", "term removal"),
];

/// The canonical suite's other error cases, which this parser accepts: several
/// terms on one grouping and an intercept-free term parse, and the lowering
/// refuses a column in two terms on one grouping
/// (`repeated_random_column_is_refused`).
const ERRORS_THAT_PARSE: &[SuccessCase] = &[
    (
        "016_intercept_and_slope_same_group",
        "y ~ x + (1|g) + (1+x|g)",
        "y",
        &["x"],
        &["intercept|g", "slope(x)|g"],
    ),
    (
        "err_duplicate_group",
        "y ~ x + (1|g) + (1|g)",
        "y",
        &["x"],
        &["intercept|g", "intercept|g"],
    ),
    (
        "err_intercept_suppression_zero",
        "y ~ x + (0+x|g)",
        "y",
        &["x"],
        &["nointercept(x)|g"],
    ),
    (
        "err_intercept_suppression_minus_one",
        "y ~ x + (-1+x|g)",
        "y",
        &["x"],
        &["nointercept(x)|g"],
    ),
];

#[test]
fn dotted_column_names_parse_as_in_r() {
    let p = parse("y.log ~ age.years*.hidden + log(x.1) + (1 + age.years | school.id)").unwrap();
    let (dep, fixed, re) = canonical(&p);
    assert_eq!(dep, "y.log");
    assert_eq!(
        fixed,
        ["age.years", ".hidden", "age.years:.hidden", "log(x.1)"].map(String::from)
    );
    assert_eq!(re, ["slope(age.years)|school.id".to_string()]);
    for f in ["y ~ .", "y ~ .5x", "y ~ x + ."] {
        assert!(parse(f).is_err(), "{f}");
    }
}

#[test]
fn dotted_names_reach_every_name_site() {
    for f in [
        "cbind(s.1, f.1) ~ x.a + (1 | g.h)",
        "y ~ x.a + offset(log(e.x)) + (1 | g.h)",
        "y ~ I(x.y^2) + (1 | a.b/c.d)",
        "y ~ x.a + (1 | a.b:c.d)",
        "y ~ x.a + (x.a || g.h)",
        "y ~ x.a + zerocorr(1 + x.a | g.h)",
        "y ~ ..x + x. + (1 | g.h)",
        "y ~ x.a + (.x | g.h)",
    ] {
        assert!(parse(f).is_ok(), "{f}");
    }
    let (_, _, re) = canonical(&parse("y ~ x + (1 | a.b/c.d)").unwrap());
    assert_eq!(re, ["intercept|a.b", "intercept|a.b:c.d"].map(String::from));
    let (_, _, re) = canonical(&parse("y ~ x + (1 | a.b:c.d)").unwrap());
    assert_eq!(re, ["intercept|a.b:c.d".to_string()]);
}

#[test]
fn canonical_suite_matches_mirror() {
    for &(id, formula, dep, fixed, re) in SUCCESS.iter().chain(ERRORS_THAT_PARSE) {
        let parsed = parse(formula).unwrap_or_else(|e| panic!("case {id} should parse, got {e}"));
        let (got_dep, got_fixed, got_re) = canonical(&parsed);
        assert_eq!(got_dep, dep, "case {id} dependent");
        assert_eq!(got_fixed, fixed, "case {id} fixed effects");
        assert_eq!(got_re, re, "case {id} random effects");
    }
    for &(id, formula, needle) in ERRORS {
        let msg = parse(formula)
            .expect_err(&format!("case {id} should error"))
            .to_string();
        assert!(msg.contains(needle), "case {id}: {msg:?} !~ {needle:?}");
    }
}

// ── The random-effects cases, as direct AST asserts ──

#[test]
fn interaction_grouping_combined_with_plain_intercept() {
    let f = parse("y ~ x + (1|recipe:replicate) + (1|g)").unwrap();
    assert_eq!(
        f.random_effects,
        vec![
            RandomEffect::Intercept {
                group: "recipe:replicate".into(),
                parent: None,
            },
            RandomEffect::Intercept {
                group: "g".into(),
                parent: None,
            },
        ]
    );
}

/// A column in two terms on one grouping, the intercept included, is refused
/// by the lowering (the parser cannot see a factor's columns), naming the
/// grouping and the column.
#[test]
fn repeated_random_column_is_refused() {
    use glmm::formula::{lower, Column, Error, Table};
    let labels = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let table = Table {
        columns: vec![
            (
                "y".into(),
                Column::Numeric(vec![1.0, 2.0, 0.5, 1.5, 2.5, 0.2]),
            ),
            (
                "x".into(),
                Column::Numeric(vec![0.1, 0.4, 0.2, 0.9, 0.3, 0.7]),
            ),
            (
                "g".into(),
                Column::factor_from_labels(&labels(&["a", "a", "b", "b", "c", "c"])),
            ),
            (
                "recipe".into(),
                Column::factor_from_labels(&labels(&["r", "s", "r", "s", "r", "s"])),
            ),
            (
                "replicate".into(),
                Column::factor_from_labels(&labels(&["1", "1", "2", "2", "3", "3"])),
            ),
        ],
        n: 6,
    };
    for (f, group, column) in [
        ("y ~ x + (1 | g) + (1 | g)", "g", "(Intercept)"),
        ("y ~ x + (x | g) + (0 + x | g)", "g", "x"),
        ("y ~ x + (1 | g) + (1 + x | g)", "g", "(Intercept)"),
        (
            "y ~ x + (1|recipe:replicate) + (1|recipe:replicate)",
            "recipe:replicate",
            "(Intercept)",
        ),
    ] {
        let err = match lower(f, &table, glmm::Family::Gaussian) {
            Ok(_) => panic!("{f}: expected a refusal"),
            Err(e) => e,
        };
        assert_eq!(
            err,
            Error::RandomColumnRepeated {
                group: group.into(),
                column: column.into()
            },
            "{f}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("(1 + x + f | g)") && msg.contains("(x + f || g)"),
            "{f}: {msg}"
        );
    }
}

/// `(lhs || g)` is one term per variable, the intercept its own term, as
/// lme4's `expandDoubleVerts` (reformulas 0.4.1) writes `(1 + x + f || g)`:
/// `(1 | g) + (0 + x | g) + (0 + f | g)`. A factor's term stays one term.
#[test]
fn double_bar_expands_like_lme4() {
    let int = |g: &str| RandomEffect::Intercept {
        group: g.into(),
        parent: None,
    };
    let no_int = |g: &str, v: &str| RandomEffect::NoIntercept {
        group: g.into(),
        vars: vec![v.into()],
    };
    for (f, want) in [
        (
            "y ~ x + f + (1 + x + f || g)",
            vec![int("g"), no_int("g", "x"), no_int("g", "f")],
        ),
        ("y ~ x + (x || g)", vec![int("g"), no_int("g", "x")]),
        (
            "y ~ x + z + (0 + x + z || g)",
            vec![no_int("g", "x"), no_int("g", "z")],
        ),
        (
            "y ~ x + (1 | h) + (x || g)",
            vec![int("h"), int("g"), no_int("g", "x")],
        ),
        ("y ~ x + (1 || g)", vec![int("g")]),
    ] {
        assert_eq!(parse(f).unwrap().random_effects, want, "{f}");
    }
    assert_eq!(
        parse("y ~ x + (0 || g)"),
        Err(ParseError::EmptySlopeTerm { group: "g".into() })
    );
}

/// `0 +` and `- 1` drop the random intercept from a term; a term with nothing
/// else left is an empty slope term.
#[test]
fn intercept_suppression_parses() {
    for f in [
        "y ~ x + (0 + x | g)",
        "y ~ x + (-1 + x | g)",
        "y ~ x + (x - 1 | g)",
        "y ~ x + (x + 0 | g)",
    ] {
        assert_eq!(
            parse(f).unwrap().random_effects,
            vec![RandomEffect::NoIntercept {
                group: "g".into(),
                vars: vec!["x".into()]
            }],
            "{f}"
        );
    }
    for f in ["y ~ x + (0 | g)", "y ~ x + (-1 | g)"] {
        assert_eq!(
            parse(f),
            Err(ParseError::EmptySlopeTerm { group: "g".into() }),
            "{f}"
        );
    }
    let msg = parse("y ~ x + (1 + x - 1 | g)").unwrap_err().to_string();
    assert!(msg.contains("both writes"), "{msg}");
}

/// `zerocorr(...)` is one node: only the lowering knows a factor's columns.
#[test]
fn zerocorr_parses() {
    let zc = |vars: &[&str], intercept| RandomEffect::ZeroCorr {
        group: "g".into(),
        vars: vars.iter().map(|v| v.to_string()).collect(),
        intercept,
    };
    for (f, want) in [
        ("y ~ x + zerocorr(1 + x | g)", zc(&["x"], true)),
        ("y ~ x + zerocorr(x | g)", zc(&["x"], true)),
        (
            "y ~ x + z + zerocorr(0 + x + z | g)",
            zc(&["x", "z"], false),
        ),
    ] {
        let p = parse(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        assert_eq!(p.random_effects, vec![want], "{f}");
    }
    assert_eq!(
        parse("y ~ x + zerocorr(1 | g)").unwrap().random_effects,
        vec![RandomEffect::Intercept {
            group: "g".into(),
            parent: None
        }]
    );
}

/// `||` and `zerocorr` expand over each grouping of a nesting, as lme4's
/// `expandDoubleVerts` does after `a/b` becomes `a + a:b`: every grouping
/// crossed, the declared nest only for the exact `(1 | a/b)`.
#[test]
fn double_bar_and_zerocorr_expand_over_a_nesting() {
    let split = vec![
        intercept("a"),
        no_intercept("a", &["x"]),
        intercept("a:b"),
        no_intercept("a:b", &["x"]),
    ];
    for (f, want) in [
        ("y ~ x + (1 + x || a/b)", split.clone()),
        ("y ~ x + (x || a/b)", split),
        (
            "y ~ x + zerocorr(1 + x | a/b)",
            vec![
                RandomEffect::ZeroCorr {
                    group: "a".into(),
                    vars: vec!["x".into()],
                    intercept: true,
                },
                RandomEffect::ZeroCorr {
                    group: "a:b".into(),
                    vars: vec!["x".into()],
                    intercept: true,
                },
            ],
        ),
    ] {
        assert_eq!(parse(f).unwrap().random_effects, want, "{f}");
    }
}

/// Whitespace is stripped before matching, so `(1+ + |g)` is the same
/// term as `(1++|g)`.
#[test]
fn a_slope_term_of_only_plus_signs_is_an_empty_slope_term() {
    for f in ["y ~ x + (1++|g)", "y ~ x + (1+ + |g)"] {
        let err = parse(f).unwrap_err();
        assert_eq!(err, ParseError::EmptySlopeTerm { group: "g".into() }, "{f}");
        assert_eq!(err.to_string(), "empty slope term for group g", "{f}");
    }
}

/// Random-effect terms parse to their canonical shape: a multi-variable
/// implicit-intercept slope, a redundant `1` in the implicit form dropped,
/// transform slopes, a transform fixed term beside a random intercept (the
/// slope regexes exclude parens, so `(x)+(1|g)` is not an implicit-intercept
/// slope term), and a slope variable repeated, which counts once as lme4's
/// `lFormula` collapses `(1+x+x|g)` (the random-effects mirror of
/// `a_variable_repeated_within_a_term_counts_once`).
#[test]
fn random_terms_parse_to_their_canonical_shape() {
    for (f, want) in [
        ("y ~ x + z + (x+z|g)", &["slope(x,z)|g"][..]),
        ("y ~ x + (x+1|g)", &["slope(x)|g"]),
        (
            "y ~ log(x) + (1 + log(x) | g) + (I(z^2) | h)",
            &["slope(log(x))|g", "slope(I(z^2))|h"],
        ),
        ("y ~ log(x) + (1|g)", &["intercept|g"]),
        ("y ~ x + (1 + x + x | g)", &["slope(x)|g"]),
        ("y ~ x + (x + x | g)", &["slope(x)|g"]),
    ] {
        let p = parse(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        assert_eq!(canonical(&p).2, want, "{f}");
    }
}

#[test]
fn nested_term_sorts_first_even_when_written_last() {
    // `NestedWithin` is interpreted relative to the primary grouping, so a
    // nested pair must supply the primary — it outranks formula order.
    let f = parse("y ~ x + (1|c1) + (1|g1/g2)").unwrap();
    assert_eq!(
        f.random_effects,
        vec![
            RandomEffect::Intercept {
                group: "g1".into(),
                parent: None,
            },
            RandomEffect::Intercept {
                group: "g1:g2".into(),
                parent: Some("g1".into()),
            },
            RandomEffect::Intercept {
                group: "c1".into(),
                parent: None,
            },
        ]
    );
}

/// Degenerate input: an RE term embedded in another. The nested stage removes
/// `(1|a/b)` and the slope stage then matches across the seam (`(1+x+|g)`),
/// whose text does not occur in the original RHS: the position lookup must
/// fall back (parse.rs `extract_stage`), not panic. What this input parses
/// to is not a contract.
#[test]
fn seam_match_from_embedded_re_term_does_not_panic() {
    let _ = parse("y ~ (1+x+(1|a/b)|g)");
}

// ── Fixed-intercept removal ─────────────────────────────────────────────────

#[test]
fn minus_one_and_zero_plus_drop_the_intercept() {
    for f in [
        "y ~ x - 1",
        "y ~ x -1",
        "y ~ -1 + x",
        "y ~ 0 + x",
        "y ~ x + 0",
        "y ~ 0 + x + (1|g)",
    ] {
        let p = parse(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        assert!(!p.has_intercept, "{f}");
        assert_eq!(p.predictors, vec!["x".to_string()], "{f}");
    }
    assert!(parse("y ~ x").unwrap().has_intercept);
    assert!(parse("y ~ x + (1|g)").unwrap().has_intercept);
}

#[test]
fn intercept_only_removal_leaves_no_terms() {
    let p = parse("y ~ -1 + (1|g)").unwrap();
    assert!(!p.has_intercept);
    assert!(p.terms.is_empty());
    assert_eq!(p.random_effects.len(), 1);
}

// ── Explicit fixed intercept ────────────────────────────────────────────────

#[test]
fn explicit_one_is_the_implied_intercept() {
    for (written, implied) in [
        ("y ~ 1 + x", "y ~ x"),
        ("y ~ x + 1", "y ~ x"),
        ("y ~ 1 + x + (1 + x | g)", "y ~ x + (1 + x | g)"),
        ("y ~ 1 + offset(log(e)) + x", "y ~ offset(log(e)) + x"),
        ("y ~ 1 + (1|g)", "y ~ (1|g)"),
        ("y ~ 1", "y ~ (1|g)"),
    ] {
        let p = parse(written).unwrap_or_else(|e| panic!("{written}: {e}"));
        let q = parse(implied).unwrap();
        assert!(p.has_intercept, "{written}");
        assert_eq!(p.predictors, q.predictors, "{written}");
        assert_eq!(p.terms, q.terms, "{written}");
    }
}

// ── Whitelist transforms ────────────────────────────────────────────────────

#[test]
fn whitelist_transforms_are_terms_named_as_r_spells_them() {
    let p = parse("y ~ log(x) + I(z ^ 2) + sqrt(w):f + exp(x)*z").unwrap();
    let (_, fixed, _) = canonical(&p);
    assert_eq!(
        fixed,
        ["log(x)", "I(z^2)", "sqrt(w):f", "exp(x)", "z", "exp(x):z"].map(String::from)
    );
    assert_eq!(p.predictors[0], "log(x)");
}

// ── offset() term ───────────────────────────────────────────────────────────

#[test]
fn offset_term_is_recorded_and_removed_from_the_design() {
    let p = parse("y ~ x + offset(log(exposure)) + (1|g)").unwrap();
    assert_eq!(p.offset.as_deref(), Some("log(exposure)"));
    let (_, fixed, re) = canonical(&p);
    assert_eq!(fixed, vec!["x".to_string()]);
    assert_eq!(re, vec!["intercept|g".to_string()]);
    assert_eq!(p.predictors, vec!["x".to_string()]);

    let p = parse("y ~ offset(e) + x").unwrap();
    assert_eq!(p.offset.as_deref(), Some("e"));
    assert!(parse("y ~ x").unwrap().offset.is_none());
}

// ── cbind() response ────────────────────────────────────────────────────────

#[test]
fn cbind_response_is_recorded() {
    let p = parse("cbind(inc, size - inc) ~ period + (1|herd)");
    assert!(p.is_err(), "arithmetic inside cbind is not accepted: {p:?}");
    let p = parse("cbind(inc, fail) ~ period + (1|herd)").unwrap();
    assert_eq!(p.cbind, Some(("inc".to_string(), "fail".to_string())));
    assert_eq!(p.dependent, "cbind(inc,fail)");
    assert!(parse("y ~ x").unwrap().cbind.is_none());
}

// ── Repeated terms ──────────────────────────────────────────────────────────

#[test]
fn an_interaction_repeated_in_another_order_is_one_term() {
    // R's `terms.formula` keys a term by its set of variables: `g:f` is the
    // term `f:g`, and the first spelling keeps its place.
    for (f, want) in [
        ("y ~ f*g + g:f", &["f", "g", "f:g"][..]),
        ("y ~ f*g + g*f", &["f", "g", "f:g"]),
        ("y ~ f:g + g:f", &["f:g"]),
        ("y ~ g:f + f:g", &["g:f"]),
        (
            "y ~ x + c:b:a + a*b*c",
            &["x", "c:b:a", "a", "b", "c", "a:b", "a:c", "b:c"],
        ),
    ] {
        let (_, fixed, _) = canonical(&parse(f).unwrap());
        assert_eq!(fixed, want, "{f}");
    }
}

#[test]
fn a_variable_repeated_within_a_term_counts_once() {
    // R codes a term as its set of variables: `x:x` is `x`, `f:g:f` is `f:g`.
    for (f, want) in [
        ("y ~ x:x", &["x"][..]),
        ("y ~ x + x:x", &["x"]),
        ("y ~ x*x", &["x"]),
        ("y ~ f:g:f", &["f:g"]),
        ("y ~ x*z*x", &["x", "z", "x:z"]),
    ] {
        let p = parse(f).unwrap();
        let (_, fixed, _) = canonical(&p);
        assert_eq!(fixed, want, "{f}");
    }
    assert_eq!(
        parse("y ~ x:x").unwrap().terms,
        [Term::Main { name: "x".into() }]
    );
}

#[test]
fn an_empty_name_in_an_interaction_is_a_syntax_error() {
    for f in [
        "y ~ :",
        "y ~ *",
        "y ~ x:",
        "y ~ :x",
        "y ~ x::z",
        "y ~ x + * + z",
    ] {
        assert!(
            matches!(parse(f), Err(glmm::formula::ParseError::Syntax { .. })),
            "expected a syntax error for {f}, got {:?}",
            parse(f)
        );
    }
}

#[test]
fn star_lists_interactions_in_r_order() {
    // R expands `a*b*c*d` as `((a*b)*c)*d`, so within a degree the
    // interactions come ordered by their last variable (`CrossTerms`, R's
    // `model.c`); `model.matrix` gives `a:b a:c b:c a:d b:d c:d`.
    let (_, fixed, _) = canonical(&parse("y ~ a*b*c*d").unwrap());
    assert_eq!(
        fixed,
        [
            "a", "b", "c", "d", "a:b", "a:c", "b:c", "a:d", "b:d", "c:d", "a:b:c", "a:b:d",
            "a:c:d", "b:c:d", "a:b:c:d"
        ]
        .map(String::from)
    );
}

// ── Non-ASCII names ─────────────────────────────────────────────────────────

#[test]
fn non_ascii_names_parse_wherever_a_bare_name_does() {
    let p = parse("y ~ log(café) + I(ł^2) + ł + (1 + ł | grupa_ł) + (ź | g)").unwrap();
    let (_, fixed, re) = canonical(&p);
    assert_eq!(fixed, ["log(café)", "I(ł^2)", "ł"].map(String::from));
    assert_eq!(re, ["slope(ł)|grupa_ł", "slope(ź)|g"].map(String::from));

    let (_, _, re) = canonical(&parse("y ~ x + (1 | szkoła) + (1 | pień:gałąź)").unwrap());
    assert_eq!(
        re,
        ["intercept|szkoła", "intercept|pień:gałąź"].map(String::from)
    );

    let p = parse("y ~ x + (1 | szkoła/klasa_ę)").unwrap();
    assert_eq!(
        p.random_effects[1],
        RandomEffect::Intercept {
            group: "szkoła:klasa_ę".into(),
            parent: Some("szkoła".into())
        }
    );

    let p = parse("cbind(sukces, porażka) ~ x + offset(log(ekspozycja_ś))").unwrap();
    assert_eq!(p.cbind, Some(("sukces".into(), "porażka".into())));
    assert_eq!(p.offset.as_deref(), Some("log(ekspozycja_ś)"));
}

/// Combining marks (an NFD `é`), emoji and their ZWJ / skin-tone sequences are
/// name characters too, at every site a bare name reaches.
#[test]
fn marks_emoji_and_cjk_names_parse_wherever_a_bare_name_does() {
    for n in ["e\u{301}", "😀", "👩\u{1F3FD}\u{200D}🔬", "体重"] {
        let fixed_of = |f: String| canonical(&parse(&f).unwrap()).1;
        let re_of = |f: String| canonical(&parse(&f).unwrap()).2;
        assert_eq!(fixed_of(format!("y ~ {n}")), [n.to_string()], "{n}");
        assert_eq!(
            re_of(format!("y ~ x + (1 + {n} | g)")),
            [format!("slope({n})|g")]
        );
        assert_eq!(
            re_of(format!("y ~ x + ({n} | g)")),
            [format!("slope({n})|g")]
        );
        assert_eq!(fixed_of(format!("y ~ log({n})")), [format!("log({n})")]);
        assert_eq!(
            re_of(format!("y ~ x + (1 | {n})")),
            [format!("intercept|{n}")]
        );
    }
    let (_, fixed, _) = canonical(&parse("y ~ 😀*z").unwrap());
    assert_eq!(fixed, ["😀", "z", "😀:z"].map(String::from));
    // A Unicode minus is not an operator: it joins one name, which the column
    // lookup then refuses as unknown.
    let (_, fixed, _) = canonical(&parse("y ~ x\u{2212}z").unwrap());
    assert_eq!(fixed, ["x\u{2212}z".to_string()]);
    for f in ["y ~ .5x", "y ~ 5x", "y ~ \u{663}x"] {
        assert!(parse(f).is_err(), "{f}");
    }
}

// ── A dangling `+` and the `^` operator ─────────────────────────────────────

/// `pos` is the character index of the `+` in the formula string, not its
/// byte offset (`ł` is two bytes).
fn syntax_error(pos: usize, msg: &str) -> Result<ParsedFormula, ParseError> {
    Err(ParseError::Syntax {
        pos,
        msg: msg.to_string(),
    })
}

#[test]
fn a_formula_ending_in_plus_is_a_syntax_error() {
    let msg = "the formula ends with '+': a term is missing after it";
    for (f, pos) in [
        ("y ~ x + ", 6),
        ("y ~ x + (1 | g) + ", 16),
        ("y ~ x + offset(z) +", 18),
        ("y ~ ł + ", 6),
    ] {
        assert_eq!(parse(f), syntax_error(pos, msg), "{f}");
    }
    // R accepts a leading and a doubled `+`.
    assert_eq!(parse("y ~ + x").unwrap(), parse("y ~ x").unwrap());
    assert_eq!(parse("y ~ x + + z").unwrap(), parse("y ~ x + z").unwrap());
}

/// `^` crosses terms as R does: `(a + b + c)^2` is every interaction of the
/// base's terms up to order 2, `a^2` is `a`, and `I(a^2)` stays a power. The
/// labels are `attr(terms(f), "term.labels")` from R 4.5.3, the random term
/// left out as lme4's `nobars` does.
#[test]
fn crossing_operator_follows_r_terms() {
    for (f, r_labels) in [
        (
            "y ~ (a + b + c)^2",
            &["a", "b", "c", "a:b", "a:c", "b:c"][..],
        ),
        ("y ~ (a + b)^3", &["a", "b", "a:b"]),
        ("y ~ a^2", &["a"]),
        ("y ~ (a + b)^2 + (1 | g)", &["a", "b", "a:b"]),
        (
            "y ~ x + (a + b + c)^3",
            &["x", "a", "b", "c", "a:b", "a:c", "b:c", "a:b:c"],
        ),
        ("y ~ (a + b)^2:c", &["a:c", "b:c", "a:b:c"]),
        (
            "y ~ (a*b + c)^2",
            &["a", "b", "c", "a:b", "a:c", "b:c", "a:b:c"],
        ),
        ("y ~ (ł + b)^2", &["ł", "b", "ł:b"]),
        ("y ~ a*b:c", &["a", "b:c", "a:b:c"]),
    ] {
        let p = parse(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        assert_eq!(canonical(&p).1, r_labels, "{f}");
    }
    let (_, fixed, _) = canonical(&parse("y ~ I(a^2)").unwrap());
    assert_eq!(fixed, ["I(a^2)"]);
    // R refuses a power below 2 ("invalid power in formula").
    for f in ["y ~ (a + b)^1", "y ~ (a + b)^0", "y ~ (a + b)^x", "y ~ a^"] {
        let msg = parse(f).expect_err(f).to_string();
        assert!(msg.contains("power"), "{f}: {msg}");
    }
}

// ── Grouping parentheses in the fixed part ──────────────────────────────────

/// A grouped formula parses to its written-out form, terms in R's order:
/// the term labels are `attr(terms(f), "term.labels")` from R 4.5.
#[test]
fn a_grouped_formula_parses_like_its_written_out_form() {
    for (grouped, written, r_labels) in [
        (
            "y ~ a*(b + c)",
            "y ~ a + b + c + a:b + a:c",
            &["a", "b", "c", "a:b", "a:c"][..],
        ),
        ("y ~ a:(b + c)", "y ~ a:b + a:c", &["a:b", "a:c"]),
        (
            "y ~ (a + b)*(c + d)",
            "y ~ a + b + c + d + a:c + a:d + b:c + b:d",
            &["a", "b", "c", "d", "a:c", "a:d", "b:c", "b:d"],
        ),
        (
            "y ~ (a + b)*c*d",
            "y ~ a + b + c + d + a:c + b:c + a:d + b:d + c:d + a:c:d + b:c:d",
            &[
                "a", "b", "c", "d", "a:c", "b:c", "a:d", "b:d", "c:d", "a:c:d", "b:c:d",
            ],
        ),
        ("y ~ (a + b)", "y ~ a + b", &["a", "b"]),
        (
            "y ~ a*(b + c*d)",
            "y ~ a + b + c + d + c:d + a:b + a:c + a:d + a:c:d",
            &["a", "b", "c", "d", "c:d", "a:b", "a:c", "a:d", "a:c:d"],
        ),
        ("y ~ c:(a + b)", "y ~ c:a + c:b", &["c:a", "c:b"]),
        (
            "y ~ x + a*(b + c) + a:b",
            "y ~ x + a + b + c + a:b + a:c",
            &["x", "a", "b", "c", "a:b", "a:c"],
        ),
        (
            "y ~ a*(log(x) + z)",
            "y ~ a + log(x) + z + a:log(x) + a:z",
            &["a", "log(x)", "z", "a:log(x)", "a:z"],
        ),
        (
            "y ~ (a*b*c)",
            "y ~ a*b*c",
            &["a", "b", "c", "a:b", "a:c", "b:c", "a:b:c"],
        ),
        (
            "y ~ a*((b + c))",
            "y ~ a*(b + c)",
            &["a", "b", "c", "a:b", "a:c"],
        ),
        (
            "y ~ a*(b + c) - 1",
            "y ~ a + b + c + a:b + a:c - 1",
            &["a", "b", "c", "a:b", "a:c"],
        ),
        (
            "y ~ 0 + a*(b + c)",
            "y ~ 0 + a + b + c + a:b + a:c",
            &["a", "b", "c", "a:b", "a:c"],
        ),
        (
            "y ~ a*(b + c) + (1 + b | g)",
            "y ~ a + b + c + a:b + a:c + (1 + b | g)",
            &["a", "b", "c", "a:b", "a:c"],
        ),
    ] {
        let p = parse(grouped).unwrap_or_else(|e| panic!("{grouped}: {e}"));
        assert_eq!(p, parse(written).unwrap(), "{grouped}");
        assert_eq!(canonical(&p).1, r_labels, "{grouped}");
    }
}

/// R numbers the variables by first appearance as written, where no
/// written-out form of the terms can: `a:c` would number `c` before `b`.
/// A term lists its variables in that order even where the degree sort
/// moves it ahead of one written before it: in `(a:b + c)*d` the term
/// `a:b:d` keeps `a` and `b` first, as R labels it.
#[test]
fn a_grouped_terms_variables_keep_their_written_order() {
    for (f, r_labels) in [
        ("y ~ (a + b):(c + d)", &["a:c", "a:d", "b:c", "b:d"][..]),
        ("y ~ (a:b + c)*d", &["c", "d", "a:b", "c:d", "a:b:d"]),
    ] {
        let p = parse(f).unwrap();
        assert_eq!(p.predictors, ["a", "b", "c", "d"], "{f}");
        assert_eq!(canonical(&p).1, r_labels, "{f}");
    }
}

#[test]
fn an_unbalanced_or_empty_group_is_a_syntax_error() {
    for (f, msg) in [
        ("y ~ a*(b + c", "unbalanced parentheses in term 'a*(b+c'"),
        (
            "y ~ a*(b + c))",
            "unbalanced parentheses in term 'a*(b+c))'",
        ),
        ("y ~ a*()", "empty parentheses in term 'a*()'"),
        ("y ~ a*(b + ())", "empty parentheses in term 'a*(b+())'"),
        ("y ~ x)", "unbalanced parentheses in term 'x)'"),
        ("y ~ log(x", "unbalanced parentheses in term 'log(x'"),
    ] {
        assert_eq!(parse(f), syntax_error(0, msg), "{f}");
    }
}

#[test]
fn a_group_refuses_what_the_fixed_part_refuses() {
    for f in ["y ~ a*(b - c)", "y ~ (a + b - c):d"] {
        assert_eq!(parse(f), Err(ParseError::TermRemovalUnsupported), "{f}");
    }
    let msg = "the intercept (`1`, `0` or `- 1`) cannot be written inside parentheses";
    for f in [
        "y ~ a*(b + 1)",
        "y ~ a*(0 + b)",
        "y ~ a*(b - 1 + c)",
        "y ~ (1 + a)*b",
    ] {
        assert_eq!(parse(f), syntax_error(0, msg), "{f}");
    }
    for (f, needle) in [
        (
            "y ~ a*(b + poly(x, 2))",
            "expected identifier, got 'poly(x,2)'",
        ),
        ("y ~ a*(b + 2c)", "expected identifier, got '2c'"),
        ("y ~ a*(b + c:)", "missing variable name in term 'a*(b+c:)'"),
    ] {
        let msg = parse(f).expect_err(f).to_string();
        assert!(msg.contains(needle), "{f}: {msg}");
    }
}

// ── Random-effect terms the grammar refuses ─────────────────────────────────

/// A `( … | g)` written right after a name would otherwise parse as that name
/// plus the term: `zerocor(1 + x | g)` would become a fixed term `zerocor` and
/// a correlated slope.
#[test]
fn a_random_effect_term_after_a_name_is_a_syntax_error() {
    let msg = |term: &str| {
        format!("'{term}': a random-effect term `( … | g)` must stand alone, not after a name")
    };
    for (f, term) in [
        ("y ~ x + foo(1 | g)", "foo(1|g)"),
        ("y ~ x + foo(x | g)", "foo(x|g)"),
        ("y ~ x + foo(0 + x | g)", "foo(0+x|g)"),
        ("y ~ x + foo(1 + x || g)", "foo(1+x||g)"),
        ("y ~ x + foo(1 | a/b)", "foo(1|a/b)"),
        ("y ~ x + foo(1 | a:b)", "foo(1|a:b)"),
        ("y ~ x*foo(1 + x | g)", "foo(1+x|g)"),
        ("y ~ x + zerocor(1 + x | g)", "zerocor(1+x|g)"),
        ("y ~ zerocor(1 + x | g)", "zerocor(1+x|g)"),
        ("y ~ x + x😀(1 | g)", "x😀(1|g)"),
    ] {
        assert_eq!(parse(f), syntax_error(0, &msg(term)), "{f}");
    }
    for f in [
        "y ~ x + zerocorr(1 + x | g)",
        "y ~ zerocorr(1 + x | g) + x",
        "y ~ log(x) + (1 | g)",
        "y ~ (1 | g) - 1",
    ] {
        assert!(parse(f).is_ok(), "{f}: {:?}", parse(f));
    }
}

/// A piece's term count and nesting depth are bounded: `*` and `^` double the
/// terms per variable, and each `(` is one level of recursion.
#[test]
fn huge_expansions_and_deep_nesting_are_syntax_errors() {
    let vars: Vec<String> = (0..16).map(|i| format!("x{i}")).collect();
    for f in [
        format!("y ~ {}", vars.join("*")),
        format!("y ~ ({})^16", vars.join("+")),
        format!("y ~ ({})", vars.join("*")),
    ] {
        let msg = parse(&f).expect_err(&f).to_string();
        assert!(
            msg.contains("expands to more than 10000 terms"),
            "{f}: {msg}"
        );
    }
    let deep = format!("y ~ {}x{}", "(".repeat(20_000), ")".repeat(20_000));
    let msg = parse(&deep).expect_err("deep").to_string();
    assert!(msg.contains("more than 200 nested parentheses"), "{msg}");
    let ok = format!("y ~ {}x{}", "(".repeat(100), ")".repeat(100));
    assert!(parse(&ok).is_ok(), "{:?}", parse(&ok));
}

/// Fourteen variables give 16,383 terms: refused in parentheses as without.
#[test]
fn a_parenthesised_product_has_the_plain_products_term_cap() {
    let product = (0..14)
        .map(|i| format!("x{i}"))
        .collect::<Vec<_>>()
        .join("*");
    for piece in [product.clone(), format!("({product})")] {
        let msg = format!("'{piece}' expands to more than 10000 terms");
        assert_eq!(
            parse(&format!("y ~ {piece}")),
            syntax_error(0, &msg),
            "{piece}"
        );
    }
}

/// Refusals name their problem: a term removal other than the intercept's,
/// an explicit `1` beside an intercept removal, a call outside the whitelist
/// (in the formula or inside `offset()`), a misplaced or malformed `offset()`
/// or `cbind()`, a second offset, and a random-effect term glued to the term
/// after it (`(1|g)x` would parse as `x + (1|g)`).
#[test]
fn refusals_name_their_problem() {
    let syntax = "formula syntax error";
    let glued = "must stand alone, not before another term";
    for (f, needle) in [
        ("y ~ x - z", "term removal"),
        ("y ~ x - 10", "term removal"),
        ("y ~ x - 1 - z", "term removal"),
        ("y ~ 1 + x - 1", "intercept"),
        ("y ~ 0 + 1 + x", "intercept"),
        ("y ~ 1 + x + 0", "intercept"),
        ("y ~ poly(x, 2)", syntax),
        ("y ~ log(x, 10)", syntax),
        ("y ~ log(sqrt(x))", syntax),
        ("y ~ I(x^2 + z)", syntax),
        ("y ~ I(x^1)", syntax),
        ("y ~ I(x^2.5)", syntax),
        ("y ~ log(x + z)", syntax),
        ("y ~ abs(x)", syntax),
        ("y ~ x + offset(a) + offset(b)", "one offset"),
        ("y ~ x + offset(a + b)", syntax),
        ("y ~ x + offset(poly(a, 2))", syntax),
        ("y ~ x + offset()", syntax),
        ("y ~ foffset(e) + x", syntax),
        ("y ~ x*offset(e)", syntax),
        ("y ~ a:offset(e)", syntax),
        ("cbind(a) ~ x", syntax),
        ("cbind(a, b, c) ~ x", syntax),
        ("cbind(a, log(b)) ~ x", syntax),
        ("y ~ cbind(a, b)", syntax),
        ("y ~ (1 | g)x", glued),
        ("y ~ x + (1 | g)(1 | h)", glued),
        ("y ~ x + (1 | g) x", glued),
    ] {
        let msg = parse(f).expect_err(f).to_string();
        assert!(msg.contains(needle), "{f}: {msg}");
    }
}

fn intercept(group: &str) -> RandomEffect {
    RandomEffect::Intercept {
        group: group.into(),
        parent: None,
    }
}

fn slope(group: &str, vars: &[&str]) -> RandomEffect {
    RandomEffect::Slope {
        group: group.into(),
        vars: vars.iter().map(|v| v.to_string()).collect(),
    }
}

fn no_intercept(group: &str, vars: &[&str]) -> RandomEffect {
    RandomEffect::NoIntercept {
        group: group.into(),
        vars: vars.iter().map(|v| v.to_string()).collect(),
    }
}

/// lme4's reading of a grouping spelling: `:` binds before `/`, and each `/`
/// adds the next piece to the grouping before it, for any terms and any
/// depth. Only the exact `(1 | a/b)` keeps a declared nest (`parent`).
#[test]
fn groupings_of_several_factors_expand_as_lme4() {
    for (f, want) in [
        (
            "y ~ x + (x | a/b)",
            vec![slope("a", &["x"]), slope("a:b", &["x"])],
        ),
        (
            "y ~ x + (1 + x | a/b)",
            vec![slope("a", &["x"]), slope("a:b", &["x"])],
        ),
        (
            "y ~ x + (0 + x | a/b)",
            vec![no_intercept("a", &["x"]), no_intercept("a:b", &["x"])],
        ),
        ("y ~ x + (1 + x | a:b)", vec![slope("a:b", &["x"])]),
        (
            "y ~ x + (1 | a/b/c)",
            vec![intercept("a"), intercept("a:b"), intercept("a:b:c")],
        ),
        (
            "y ~ x + (1 | a/b/c/d)",
            vec![
                intercept("a"),
                intercept("a:b"),
                intercept("a:b:c"),
                intercept("a:b:c:d"),
            ],
        ),
        ("y ~ x + (1 | a:b:c)", vec![intercept("a:b:c")]),
        (
            "y ~ x + (1 | a:b/c)",
            vec![intercept("a:b"), intercept("a:b:c")],
        ),
        (
            "y ~ x + (1 | a/b:c)",
            vec![intercept("a"), intercept("a:b:c")],
        ),
        (
            "y ~ x + (1 | a/b)",
            vec![
                intercept("a"),
                RandomEffect::Intercept {
                    group: "a:b".into(),
                    parent: Some("a".into()),
                },
            ],
        ),
    ] {
        assert_eq!(parse(f).unwrap().random_effects, want, "{f}");
    }
}

/// The declared nest of `(1 | a/b)` sorts first, wherever it is written; any
/// other chain keeps formula order.
#[test]
fn the_declared_nest_stays_first_and_other_chains_keep_formula_order() {
    let groups = |f: &str| -> Vec<String> {
        parse(f)
            .unwrap()
            .random_effects
            .iter()
            .map(|re| match re {
                RandomEffect::Intercept { group, .. }
                | RandomEffect::Slope { group, .. }
                | RandomEffect::NoIntercept { group, .. }
                | RandomEffect::ZeroCorr { group, .. } => group.clone(),
            })
            .collect()
    };
    assert_eq!(groups("y ~ (1|g) + (1|a/b)"), ["a", "a:b", "g"]);
    assert_eq!(groups("y ~ (1|g) + (1|a/b/c)"), ["g", "a", "a:b", "a:b:c"]);
}

/// The response as a term on the right-hand side is refused: as a main
/// effect, in an interaction and as a random slope. A transform of it is a
/// different term, and a `cbind()` response names no single column.
#[test]
fn the_response_on_the_right_hand_side_is_a_syntax_error() {
    for f in [
        "y ~ y",
        "y ~ x + y + (1 | g)",
        "y ~ x:y",
        "y ~ x + (y | g)",
        "y ~ x + (0 + y | g)",
    ] {
        assert!(
            matches!(parse(f), Err(ParseError::Syntax { ref msg, .. }) if msg.contains("response 'y'")),
            "{f}: {:?}",
            parse(f)
        );
    }
    for f in ["y ~ log(y)", "cbind(s, f) ~ s"] {
        assert!(parse(f).is_ok(), "{f}");
    }
}

/// A grouping is column names joined by `:` or `/`; an empty piece is a
/// syntax error in every random-effect form.
#[test]
fn malformed_groupings_are_syntax_errors() {
    for f in [
        "y ~ x + (1 | a//b)",
        "y ~ x + (1 | a/)",
        "y ~ x + (1 | /a)",
        "y ~ x + (1 | a:)",
        "y ~ x + (x || a/)",
    ] {
        assert!(
            matches!(parse(f), Err(ParseError::Syntax { .. })),
            "{f}: {:?}",
            parse(f)
        );
    }
}

/// An interaction as a random slope, in every random-effect form, is refused
/// naming the term rather than read as a column called `a:b`.
#[test]
fn interaction_random_slope_is_refused() {
    for (f, token) in [
        ("y ~ Days + (Days:z | Subject)", "Days:z"),
        ("y ~ Days + (Days*z | Subject)", "Days*z"),
        ("y ~ x + (0 + a:b || g)", "a:b"),
        ("y ~ x + zerocorr(1 + a:b | g)", "a:b"),
    ] {
        assert_eq!(
            parse(f),
            Err(ParseError::Syntax {
                pos: 0,
                msg: format!(
                    "'{token}': a random slope on an interaction is not supported; compute it \
                     as a column and use that column as the slope"
                ),
            }),
            "{f}"
        );
    }
}
