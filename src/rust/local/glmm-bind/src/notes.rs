//! The text of every warning a fit or a prediction raises: each kind's tier
//! and title, the message of each kernel note, a stored note's `detail`, and
//! the one severe warning that says why a fit did not converge. Both ports raise
//! these as given; each keeps only its own warning class per kind and words
//! only `rows_dropped_na` (its own data preparation).
//! `documentation/warnings.md` documents the same table and text — change
//! together.

use glmm::limits::MAX_NAGQ;
use glmm::orchestrate::{NoteInfo, StopReason, MAX_AGQ_Q, THETA_HI};

use crate::error::BindError;
use crate::inputs::Inputs;
use crate::records::text;
use crate::value::{Record, Value};

/// `(kind, tier, title)`, one fixed pair per kind.
const KINDS: &[(&str, &str, &str)] = &[
    ("search_limit", "severe", "Search stopped at its step limit"),
    ("fit_failed", "severe", "Fit failed"),
    ("glm_diverged", "severe", "Fit diverged"),
    (
        "design_unsolvable",
        "severe",
        "Predictors could not be separated",
    ),
    ("constant_response", "severe", "Response does not vary"),
    ("too_few_rows", "severe", "Too few rows"),
    ("no_coefficients", "severe", "Nothing to estimate"),
    ("separated", "severe", "Separation"),
    (
        "dispersion_at_limit",
        "severe",
        "Dispersion at its search limit",
    ),
    (
        "random_effects_implausible",
        "severe",
        "Implausibly large random effects",
    ),
    (
        "pirls_exhausted",
        "caution",
        "Last fitting step did not finish",
    ),
    (
        "nb_shape_unsettled",
        "caution",
        "Shape search did not settle",
    ),
    ("singular", "caution", "Singular fit"),
    ("ill_conditioned", "caution", "Nearly collinear columns"),
    (
        "hessian_se_fallback",
        "caution",
        "Simpler standard errors used",
    ),
    ("se_unavailable", "caution", "Standard errors not computed"),
    (
        "exact_profile_fallback",
        "caution",
        "Search retried with a different method",
    ),
    (
        "gradient_search_fallback",
        "caution",
        "Search finished by another method",
    ),
    (
        "precision_limited",
        "caution",
        "Numbers too large for full precision",
    ),
    ("agq_fallback", "caution", "Adaptive quadrature not used"),
    ("non_integer_response", "caution", "Non-integer response"),
    (
        "rows_dropped_na",
        "caution",
        "Rows dropped for missing values",
    ),
    (
        "satterthwaite_curvature",
        "caution",
        "Satterthwaite df uncertain",
    ),
    (
        "few_rows_for_random_effects",
        "caution",
        "Too few rows for the random effects",
    ),
    (
        "repeated_grouping",
        "caution",
        "Same groups under two names",
    ),
    (
        "slope_constant_within_levels",
        "caution",
        "Random slope constant within groups",
    ),
    (
        "separated_by_grouping",
        "caution",
        "Response constant within groups",
    ),
    ("one_trial_per_level", "caution", "Variance not identified"),
    (
        "variance_at_limit",
        "caution",
        "Variance at its search limit",
    ),
    ("nb_shape_at_limit", "caution", "Shape at its search limit"),
    (
        "weight_power_at_bound",
        "caution",
        "Weight power at its search limit",
    ),
    (
        "weight_power_search_failures",
        "caution",
        "Weight power search had failed fits",
    ),
    (
        "weight_power_implausible",
        "caution",
        "Implausible weight power",
    ),
    (
        "robust_with_random_slope",
        "caution",
        "Robust standard errors with a random slope",
    ),
    (
        "robust_se_unidentified",
        "caution",
        "Robust standard error not identified",
    ),
    ("robust_df_small", "caution", "Robust df below 4"),
    (
        "sandwich_information_not_pd",
        "caution",
        "Sandwich standard errors not computed",
    ),
    ("argument_ignored", "note", "Argument ignored"),
    (
        "single_level_grouping_dropped",
        "note",
        "Random effect dropped (single level)",
    ),
    (
        "weight_power_outside_unit",
        "note",
        "Weight power outside [0, 1]",
    ),
    (
        "weight_power_not_estimated",
        "note",
        "Weights used as given",
    ),
];

/// The tier and title of a kind this table has no entry for.
const UNKNOWN: (&str, &str) = ("caution", "Unrecognized solver message");

/// `kind`'s `(tier, title)`.
pub(crate) fn tier_title(kind: &str) -> (&'static str, &'static str) {
    KINDS
        .iter()
        .find(|k| k.0 == kind)
        .map_or(UNKNOWN, |&(_, tier, title)| (tier, title))
}

/// One warning as the ports store it: `tier`, `kind`, `title`, `message`.
pub(crate) fn warning_record(kind: &str, message: String) -> Value {
    let (tier, title) = tier_title(kind);
    Value::Record(
        Record::new()
            .with("tier", text(tier))
            .with("kind", text(kind))
            .with("title", text(title))
            .with("message", Value::Str(message)),
    )
}

/// `note_kinds`: every kind of the table, in its order.
pub(crate) fn note_kinds(_: &mut Inputs) -> Result<Value, BindError> {
    Ok(Value::StrVec(
        KINDS.iter().map(|&(kind, _, _)| kind.to_owned()).collect(),
    ))
}

/// `warning_kind`: the `tier` and `title` of `kind`, for a warning the port
/// words itself.
pub(crate) fn warning_kind(inp: &mut Inputs) -> Result<Value, BindError> {
    let (tier, title) = tier_title(&inp.string("kind")?);
    Ok(Value::Record(
        Record::new()
            .with("tier", text(tier))
            .with("title", text(title)),
    ))
}

/// C printf's `%.{prec}g` (Python's `{:.{prec}g}`): `prec` significant
/// digits, exponent form below 1e-4 or from 10^prec on, trailing zeros
/// dropped; `nan`, `inf` and `-inf` as Python spells them.
pub(crate) fn fmt_g(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    let p = prec.max(1);
    // The decimal exponent after rounding to `p` digits, as %e reports it.
    let e = format!("{x:.*e}", p - 1);
    let (mantissa, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let trim = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if (-4..p as i32).contains(&exp) {
        let decimals = (p as i32 - 1 - exp) as usize;
        trim(&format!("{x:.decimals$}"))
    } else {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exp.abs())
    }
}

fn count(n: usize, word: &str) -> String {
    if n == 1 {
        format!("{n} {word}")
    } else {
        format!("{n} {word}s")
    }
}

/// What a note's message reads besides the note: the coefficient names, the
/// fit's convergence and row count, and how a column index past `names`
/// prints (`row_base` 0 from Python, 1 from R).
pub(crate) struct FitText<'a> {
    pub names: &'a [String],
    pub converged: bool,
    pub nobs: usize,
    pub row_base: usize,
    /// The fit's standard errors are robust (`se_type` `"robust"`).
    pub robust: bool,
}

impl FitText<'_> {
    /// `x` as [`fmt_g`] prints it, except that the R port (`row_base` 1)
    /// gets R's `NaN`, `Inf` and `-Inf`.
    fn num(&self, x: f64, prec: usize) -> String {
        match x {
            _ if self.row_base == 1 && x.is_nan() => "NaN".to_owned(),
            _ if self.row_base == 1 && x.is_infinite() => {
                if x > 0.0 { "Inf" } else { "-Inf" }.to_owned()
            }
            _ => fmt_g(x, prec),
        }
    }

    /// The names of 0-based `columns`, joined by ", ".
    fn columns(&self, columns: &[u32]) -> String {
        columns
            .iter()
            .map(|&i| {
                let i = i as usize;
                self.names
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("column {}", i + self.row_base))
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// The message of each of a fit's notes, `None` for a note that raises
/// nothing. A fit with both `se_unavailable` and `ill_conditioned`, whose
/// named estimates are NaN (the GLM's breakdown), prints one warning: the
/// `se_unavailable` text naming the `ill_conditioned` note's columns. A GLMM
/// keeps that estimate, so it prints the two notes as they are.
pub(crate) fn note_messages(notes: &[NoteInfo], beta: &[f64], cx: &FitText) -> Vec<Option<String>> {
    let ill = notes.iter().find(|n| n.kind == "ill_conditioned");
    let paired = ill.is_some_and(|ill| {
        notes.iter().any(|n| n.kind == "se_unavailable")
            && ill
                .columns
                .iter()
                .all(|&i| beta.get(i as usize).is_some_and(|b| b.is_nan()))
    });
    notes
        .iter()
        .map(|n| match (paired, n.kind, ill) {
            (true, "ill_conditioned", _) => None,
            (true, "se_unavailable", Some(ill)) => note_message(n, &ill.columns, cx),
            _ => note_message(n, &n.columns, cx),
        })
        .collect()
}

/// One note's message, `columns` standing for its own; `None` to raise
/// nothing. The `kind`, not this text, is the stable identifier.
fn note_message(n: &NoteInfo, columns: &[u32], cx: &FitText) -> Option<String> {
    let s = match n.kind {
        // Only on a non-converged fit, whose one warning (`failure`) names it.
        "separated" => return None,
        // Only on a non-converged fit, whose one warning (`failure`) carries
        // the message.
        "dispersion_at_limit" => return None,
        "ill_conditioned" => format!(
            "{} is almost a combination of other columns in the model, so its standard error \
             is large. Its estimate is still correct, but imprecise. The other columns involved \
             are not named. Consider dropping or combining predictors that carry the same \
             information.",
            cx.columns(columns)
        ),
        // Raised only when the final re-evaluation of a converged fit hit the
        // cap. A rejected trial point changes no reported number and stays in
        // the notes; on a non-converged fit the cap-out is one sentence of the
        // failure warning instead.
        "pirls_exhausted" if n.final_eval && cx.converged => {
            "The final step that computes the reported results ran out of iterations. The \
             estimates and their standard errors may be less accurate than usual. Try \
             simplifying the random effects."
                .to_owned()
        }
        "pirls_exhausted" => return None,
        "nb_shape_unsettled" => format!(
            "The search for the negative binomial shape parameter stopped at its limit of {} \
             rounds before it settled. The coefficients and standard errors are computed at the \
             last value it reached, which may not be the best one.",
            n.evals
        ),
        "single_level_grouping_dropped" => format!(
            "Grouping factor '{}' has only one level, so no variance between groups can be \
             estimated from it. Its random effect was dropped; the rest of the model was fitted \
             without it.",
            n.names[0]
        ),
        // `evals` is the term's random-effect count; the rows are the fit's
        // own.
        "few_rows_for_random_effects" => format!(
            "The term ({}) has {} random effects for {}, so its variance parameters probably \
             cannot be estimated from these data; lme4 stops on such a model by default. The \
             estimates are shown; read the variance components with care, or simplify the \
             random-effects structure.",
            detail(n),
            n.evals,
            count(cx.nobs, "row")
        ),
        "repeated_grouping" => {
            let (a, b) = (&n.names[0], &n.names[1]);
            format!(
                "Grouping factors '{a}' and '{b}' put the rows into exactly the same groups and \
                 share a random effect, so the data cannot tell their variances apart. How the \
                 variance is split between them is arbitrary. Remove one of the two from the \
                 model."
            )
        }
        "slope_constant_within_levels" => {
            let (labels, g) = labels_and_grouping(&n.names);
            format!(
                "The random slope on {labels} does not vary within any group of '{g}', so \
                 within each group it cannot be told apart from the random intercept. Its \
                 variance and correlations probably cannot be estimated from these data. \
                 Consider removing it from the random-effects term."
            )
        }
        "separated_by_grouping" => format!(
            "The response is all 0 or all 1 within every group of '{}', so the likelihood keeps \
             rising as this grouping's variance grows, and the variance has no finite estimate. \
             Any reported variance is a stopping point, not an estimate, and the fixed effects \
             depend on it. Consider dropping this grouping, or a model with a prior on the \
             variance.",
            n.names[0]
        ),
        "one_trial_per_level" => format!(
            "Every level of '{}' has one binary trial, so its variance is not identified: it \
             trades against the fixed effects. Drop this grouping, or aggregate rows.",
            n.names[0]
        ),
        "random_effects_implausible" => {
            let nagq = if cx.row_base == 1 { "nAGQ = " } else { "nagq=" };
            format!(
                "The random effects of this fit have a standard deviation of {:.1} on the link \
                 scale. At that size most groups have a predicted probability below 1% or above \
                 99%. On 0/1 data with few rows or few events per group, the Laplace \
                 approximation can end at such a point even when the true variance is small. Do \
                 not use the estimates, standard errors or p-values. With one grouping factor \
                 and at most {MAX_AGQ_Q} random effects, refit with {nagq}{MAX_NAGQ}. For other \
                 models glmm has no better method yet.",
                n.factor
            )
        }
        "variance_at_limit" => format!(
            "A random-effect parameter reached the upper limit of the search ({THETA_HI} on \
             glmm's internal scale). On a Gaussian model this usually means the residual \
             variance is estimated at or near zero; on other families the random-effect variance \
             has no finite estimate. The estimates are at that limit, not at an optimum. Check \
             for a response that the predictors and groups explain exactly."
        ),
        // The upper limit (`lower` NaN) is a near-Poisson fit: stored, no warning.
        "nb_shape_at_limit" if n.lower.is_nan() => return None,
        "nb_shape_at_limit" => format!(
            "The negative binomial shape parameter reached the lower limit of its search, {}. \
             The data are more overdispersed than this limit allows, so the shape is at that \
             limit, not at an optimum, and the coefficients and standard errors are computed at \
             it.",
            cx.num(n.lower, 4)
        ),
        "hessian_se_fallback" => "The usual standard errors could not be computed, so a simpler \
             method was used. Its standard errors tend to be too small, so p-values and \
             confidence intervals may look more precise than they are. Standard errors for the \
             random-effect standard deviations are not available."
            .to_owned(),
        "se_unavailable" if !columns.is_empty() => format!(
            "Standard errors could not be computed: {} cannot be separated from the other \
             columns in the model. Its estimate is not reported. The other estimates and the \
             deviance can be used; standard errors, p-values and confidence intervals are not \
             reported. Check for predictors that are copies or near-copies of each other.",
            cx.columns(columns)
        ),
        "se_unavailable" if cx.robust => "Robust standard errors could not be formed: the \
             residuals are all zero, or their pieces left f64's range. The estimates are usable; \
             standard errors, p-values and confidence intervals are not reported."
            .to_owned(),
        "se_unavailable" => "Standard errors could not be computed at the fit's end point: the \
             fixed effects carry too little separate information. The estimates are usable; \
             standard errors, p-values and confidence intervals are not reported. Check for \
             predictors that are copies or near-copies of each other."
            .to_owned(),
        "gradient_search_fallback" => "The fast search for this model did not settle on an \
             answer, so the fit finished with the standard search from the best point it had \
             reached. The reported estimates come from that search."
            .to_owned(),
        "exact_profile_fallback" => "The default search method for this model did not settle on \
             an answer, so the fit tried a different search method from the same starting point. \
             The reported estimates come from whichever method reached the better answer."
            .to_owned(),
        "precision_limited" => "The numbers in this fit are so large that rounding in the \
             computer's arithmetic hides small changes in its deviance. The random-effect \
             estimates, and the fixed effects that depend on them, may be off by a tenth of a \
             standard error or more. This happens with counts in the billions or more, or when a \
             model misses a large effect in such data; on a Gaussian model, with a response far \
             from zero next to its residual spread (subtract a constant from it), or with \
             weights spanning many orders of magnitude."
            .to_owned(),
        // `evals` carries the affected row count.
        "non_integer_response" => format!(
            "The response is not a whole number in {}. This family expects integer counts \
             (binomial: the number of successes, y * weights). The fit still ran, but check \
             whether this is the right family for the data.",
            count(n.evals as usize, "row")
        ),
        "satterthwaite_curvature" => satterthwaite_message(n),
        "weight_power_at_bound" => format!(
            "The fitted weight power, {}, is not a maximum: the log-likelihood rises, or stays \
             flat, toward the end of the search range [{}, {}]. This happens when at most as \
             many rows as there are coefficients differ from the common weight, when the weights \
             vary little, or when they are so large or small (beyond about 1e8 or 1e-8) that the \
             range stops a larger power from overflowing. Weights that large or small can be \
             divided by their mean and the model refitted: the weight power does not depend on \
             their scale. Otherwise consider weight_power = 1 (the weights as given) or \
             weight_power = 0 (the weights ignored).",
            cx.num(n.delta, 4),
            cx.num(n.lower, 4),
            cx.num(n.upper, 4)
        ),
        "weight_power_search_failures" => format!(
            "In the search for the weight power, {} failed and {} did not converge. A failed \
             fit counts as the worst value there, which steers the search toward 0 (the weights \
             ignored). The reported fit is the one at the power found; check it, or use \
             weight_power = 1.",
            count(n.failed as usize, "fit"),
            count(n.not_converged as usize, "fit")
        ),
        "weight_power_outside_unit" => format!(
            "The fitted weight power, {}, is outside [0, 1] (0: the weights carry no information \
             on the variance; 1: the weights as given). With few rows or a weak fit (low R\u{b2}) \
             this happens by chance and is not by itself a problem.",
            cx.num(n.delta, 4)
        ),
        "weight_power_implausible" => format!(
            "The fitted weight power, {}, is outside [-1, 2], the range the simulations behind \
             it covered, and the fitted variances differ from the weights by up to {} times \
             across the data. Check the weights, or fix the power with weight_power = 1 (the \
             weights as given).",
            cx.num(n.delta, 4),
            cx.num(n.factor, 4)
        ),
        "weight_power_not_estimated" => "The weights are used as given: the weight power is \
             estimated only on models with one grouping factor."
            .to_owned(),
        "robust_with_random_slope" => "Robust standard errors were asked for on a model with a \
             random slope. Their arithmetic is checked there, but in simulations with 10 groups \
             their Type I error ran at .056 to .066; the model-based standard errors (se_type = \
             \"model\") are the default on this model."
            .to_owned(),
        "robust_se_unidentified" => format!(
            "{}: one group alone carries the information on this coefficient, so its robust \
             standard error and df are not computed (NaN). That group has no residual left to \
             measure it with. More groups are needed; se_type = \"model\" assumes the groups \
             share one variance.",
            cx.columns(columns)
        ),
        "robust_df_small" => {
            let cols = columns
                .iter()
                .zip(&n.df)
                .map(|(&c, &d)| format!("{} ({})", cx.columns(&[c]), cx.num(d, 3)))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "The robust degrees of freedom of {cols} are below 4, where the robust test \
                 gives no assurance on its error rate. If such a predictor is constant within \
                 groups, se_type = \"model\" is the better route."
            )
        }
        "sandwich_information_not_pd" => "The curvature of the pseudo-log-likelihood at the \
             estimates is not that of a maximum (its information matrix is not positive \
             definite), or the pseudo-log-likelihood could not be computed at a point near the \
             estimates, so the sandwich standard errors are not computed (NaN). In the first \
             case the estimates may not be at a maximum."
            .to_owned(),
        // The kernel's `agq_fallback` (a survey fit with an automatic node
        // count); `evals` carries the model's random effects. The ports'
        // own `agq_fallback`, an explicit node count, is worded in
        // `options::argument_notes`.
        "agq_fallback" => format!(
            "This survey model has {} random effects over all levels, more than the \
             {MAX_AGQ_Q} adaptive quadrature takes, so it was fitted with the Laplace \
             approximation instead of the default {MAX_NAGQ} quadrature nodes.",
            n.evals
        ),
        other => format!(
            "The solver reported something ('{other}') that this installed version does not \
             recognize. Please report it at https://github.com/pawlenartowicz/glmm/issues."
        ),
    };
    Some(s)
}

/// The `satterthwaite_curvature` message.
fn satterthwaite_message(n: &NoteInfo) -> String {
    if n.nonfinite {
        return "The Satterthwaite degrees of freedom could not be computed: the fit has no \
                finite end point, or the deviance near it was not finite. Every coefficient is \
                tested with z, and its confidence interval uses the normal distribution."
            .to_owned();
    }
    let mut parts = Vec::new();
    if n.dropped > 0 {
        parts.push(format!(
            "the curvature of the deviance in the variance parameters has {}, left out",
            count(n.dropped as usize, "flat direction")
        ));
    }
    if n.negative > 0 {
        parts.push(format!(
            "it has {}, so the fit may not be at a minimum",
            count(n.negative as usize, "negative direction")
        ));
    }
    if !n.converged {
        parts.push(
            "the variance search stopped at its step limit, so they are computed at its last \
             point"
                .to_owned(),
        );
    }
    format!(
        "The Satterthwaite degrees of freedom are approximate: {}. The t tests and confidence \
         intervals use them as computed.",
        parts.join("; ")
    )
}

/// `names` with its last entry, the grouping, apart: the labels before it
/// joined by ", ".
fn labels_and_grouping(names: &[String]) -> (String, &str) {
    match names.split_last() {
        Some((g, labels)) => (labels.join(", "), g),
        None => (String::new(), ""),
    }
}

/// A stored note's `detail`, the published text of its payload: the
/// grouping name of a note on one grouping; `"<terms> | <grouping>"` for
/// `few_rows_for_random_effects`; `"<first>, <second>"` for
/// `repeated_grouping`; `"<slope label>, <slope label> | <grouping>"` for
/// `slope_constant_within_levels`; `"dropped <n>, negative <n>, converged
/// <bool>, nonfinite <bool>"` for `satterthwaite_curvature`; empty on every
/// other kind.
pub(crate) fn detail(n: &NoteInfo) -> String {
    match n.kind {
        "few_rows_for_random_effects" | "slope_constant_within_levels" => {
            let (labels, g) = labels_and_grouping(&n.names);
            format!("{labels} | {g}")
        }
        "satterthwaite_curvature" => format!(
            "dropped {}, negative {}, converged {}, nonfinite {}",
            n.dropped, n.negative, n.converged, n.nonfinite
        ),
        _ => n.names.join(", "),
    }
}

/// The message of a predict note, its rows counted from `row_base` (0 from
/// Python, 1 from R); `None` on a kind that is not one.
pub(crate) fn predict_message(n: &NoteInfo, row_base: usize) -> Option<String> {
    // The first ten rows, then how many more.
    let shown = || {
        let mut s = n
            .rows
            .iter()
            .take(10)
            .map(|&r| (r as usize + row_base).to_string())
            .collect::<Vec<_>>()
            .join(", ");
        if n.rows.len() > 10 {
            s.push_str(&format!(", and {} more", n.rows.len() - 10));
        }
        s
    };
    let one = n.rows.len() == 1;
    Some(match n.kind {
        "predict_se_model_based" => "The standard errors and intervals are model-based, not \
             robust: their formula holds only with the model's covariance."
            .to_owned(),
        "new_grouping_levels" => {
            let g = &n.names[0];
            format!(
                "{} of newdata {} a level of {g} the fit did not see (rows {}). Their random \
                 effect for {g} is 0.",
                count(n.rows.len(), "row"),
                if one { "has" } else { "have" },
                shown()
            )
        }
        "rows_not_estimable" if one => format!(
            "Row {} is not estimable from this rank-deficient fit, so its prediction is NaN.",
            shown()
        ),
        "rows_not_estimable" => format!(
            "Rows {} are not estimable from this rank-deficient fit, so their predictions are \
             NaN.",
            shown()
        ),
        _ => return None,
    })
}

const INNER_STEPS: &str = "Some of its inner steps ran out of iterations.";

// glm_diverged messages by family: separation only means something for a
// binomial response, and the Gamma and inverse-Gaussian fits skip the
// linear-predictor check (glmm-rs/src/glm.rs), so theirs cannot be called a
// divergence to an extreme.
const DIVERGED_BINOMIAL: &str = "The fit did not converge. This usually means a predictor, or a \
    combination of predictors, predicts the outcome perfectly (separation), so some fitted \
    probabilities go to 0 or 1. The coefficients are from the last step; standard errors are not \
    reported. Check the data for separation.";
const DIVERGED_COUNTS: &str = "The fit did not converge. This usually means that some category \
    of a predictor, or some combination of predictors, has only zero counts, so some fitted \
    counts go to 0. The coefficients are from the last step; standard errors are not reported. \
    Check for categories whose counts are all zero.";
const DIVERGED_CONTINUOUS: &str = "The fit did not settle on an answer: the fitting steps \
    stopped before converging. The coefficients are from the last step; standard errors are not \
    reported. Check predictors with extreme values; with a link other than log, the log link is \
    usually more stable.";

/// The message of the `singular` warning: lme4's advice, then the variance
/// components the optimizer pinned at 0, as `"<term> in <group>"`, read off
/// `pinned` (`FitResult::pinned`, one row per grouping of `re_groups`).
/// Never rebuilt from `varcorr`: on a grouping with q >= 2 the pin fixes a
/// diagonal of the Cholesky factor, while the reported stddev is
/// `sqrt(offdiag^2 + diag^2)` and lands near 1e-9 rather than at 0. A
/// singular fit can have nothing pinned (the negligible-stddev check is
/// separate from the pin), and then the message has no Affected list.
pub(crate) fn singular_message(
    pinned: &[Vec<bool>],
    re_groups: &[(String, Vec<String>)],
) -> String {
    let affected: Vec<String> = pinned
        .iter()
        .zip(re_groups)
        .flat_map(|(flags, (group, terms))| {
            flags
                .iter()
                .enumerate()
                .filter(|(_, &p)| p)
                .map(move |(i, _)| {
                    let term = terms
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("component {i}"));
                    format!("{term} in {group}")
                })
        })
        .collect();
    let mut message = "The random effects are too complex for the data: a variance is estimated \
                       at or near zero, or a correlation at or near \u{2212}1 or 1. Consider \
                       removing the affected random effect."
        .to_owned();
    if !affected.is_empty() {
        message.push_str(&format!(" Affected: {}.", affected.join(", ")));
    }
    message
}

/// What [`failure`] reads off a fit that did not converge.
pub(crate) struct Failed<'a> {
    pub family: &'a str,
    /// Whether the fitted model kept a random effect.
    pub mixed: bool,
    pub notes: &'a [NoteInfo],
    pub aliased: &'a [bool],
    pub y: &'a [f64],
    /// The kernel's stop reason (`FitResult::stop`).
    pub stop: Option<StopReason>,
}

/// The one warning that says why a fit did not converge, severe, as `(kind,
/// message)`, most specific first: no coefficient (on a mixed model, only
/// when columns were dropped as aliased, which means every fixed-effect
/// column is all zero, since the alias check never drops the first column
/// that is not), too few rows (a one-row response is trivially constant, so
/// this comes first), a constant response, a Gamma dispersion refused on an
/// edge of its search range (the `dispersion_at_limit` note, which names the
/// edge), then the stop reason the kernel recorded. A model with random
/// effects whose fixed-effects-only GLM stopped on separation (the
/// `separated` note) never ran its search; the kernel records that stop as
/// the GLM's divergence, so it gets the GLM's message. A GLMM inner cap-out
/// during the search is one extra sentence rather than a second warning.
pub(crate) fn failure(f: &Failed) -> (&'static str, String) {
    let n_est = f.aliased.iter().filter(|&&a| !a).count();
    if !f.mixed && n_est == 0 {
        return (
            "no_coefficients",
            "The model has no coefficients and no random effects, so there is nothing to \
             estimate. Add an intercept or a predictor."
                .to_owned(),
        );
    }
    if n_est == 0 && !f.aliased.is_empty() {
        return (
            "no_coefficients",
            "The model has no fixed-effect coefficients: every fixed-effect column is all zero. \
             glmm needs at least one fixed effect in a mixed model. Add an intercept or a \
             predictor."
                .to_owned(),
        );
    }
    if f.y.len() <= n_est {
        return (
            "too_few_rows",
            format!(
                "The model has {} to estimate but only {}, so no estimates were computed. Use \
                 more rows or fewer predictors.",
                count(n_est, "coefficient"),
                count(f.y.len(), "row")
            ),
        );
    }
    if let Some(&y0) = f.y.first() {
        if f.y.iter().all(|&v| v == y0) {
            return (
                "constant_response",
                format!(
                    "Every value of the response is {}, so there is nothing to estimate. Check \
                     the response column.",
                    fmt_g(y0, 6)
                ),
            );
        }
    }
    if let Some(n) = f.notes.iter().find(|n| n.kind == "dispersion_at_limit") {
        // A Gamma coefficient of variation is about √φ; on a weighted fit a
        // typical row's is √ of the internal edge (`factor`), not of `lower`.
        let message = if n.lower.is_nan() {
            format!(
                "The Gamma dispersion rose above {}, the largest value the fit searches, so no \
                 estimates were computed. The response is far more spread out around the \
                 fitted means than a Gamma model can describe.",
                fmt_g(n.upper, 4)
            )
        } else {
            format!(
                "The Gamma dispersion fell below {}, the smallest value the fit searches, so no \
                 estimates were computed. The response varies less than about {}% around the \
                 fitted means.",
                fmt_g(n.lower, 4),
                fmt_g(100.0 * n.factor.sqrt(), 1)
            )
        };
        return ("dispersion_at_limit", message);
    }
    let advice = "Try a simpler random-effects structure or check for nearly collinear predictors.";
    let inner = if f.notes.iter().any(|n| n.kind == "pirls_exhausted") {
        format!(" {INNER_STEPS}")
    } else {
        String::new()
    };
    match f.stop {
        Some(StopReason::FirstSolveFailed) => (
            "design_unsolvable",
            "The predictors could not be separated numerically, so no estimates were \
             computed. Check for predictors that are copies or near-copies of each other."
                .to_owned(),
        ),
        Some(StopReason::IrlsDiverged) => {
            let message = match f.family {
                "binomial" => DIVERGED_BINOMIAL,
                "poisson" | "negativebinomial" => DIVERGED_COUNTS,
                _ => DIVERGED_CONTINUOUS,
            };
            ("glm_diverged", message.to_owned())
        }
        Some(StopReason::SearchBudget) => (
            "search_limit",
            format!(
                "The search for the variance estimates reached its step limit before it \
                 settled.{inner} The estimates shown are the best point found; they are often \
                 close, but this is not checked. Do not use them until the fit converges. {advice}"
            ),
        ),
        // `None` only on a converged fit, which has no failure to word.
        Some(StopReason::NoEndPoint) | None => (
            "fit_failed",
            format!("The fitting algorithm failed and returned no estimates.{inner} {advice}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_g_matches_python() {
        // Expected values are Python's format(x, ".{p}g").
        let cases: &[(f64, usize, &str)] = &[
            (0.0, 4, "0"),
            (-0.0, 6, "-0"),
            (1.0, 4, "1"),
            (0.5, 4, "0.5"),
            (1234.5, 4, "1234"),
            (12345.0, 4, "1.234e+04"),
            (0.00012345, 4, "0.0001234"),
            (0.000012345, 4, "1.234e-05"),
            (1e-5, 3, "1e-05"),
            (123456.0, 6, "123456"),
            (1234567.0, 6, "1.23457e+06"),
            (2.5, 1, "2"),
            (0.125, 2, "0.12"),
            (-1.23456e-7, 3, "-1.23e-07"),
            (1e100, 4, "1e+100"),
            (9.9999, 4, "10"),
            (99999.5, 4, "1e+05"),
            (f64::NAN, 4, "nan"),
            (f64::INFINITY, 4, "inf"),
            (f64::NEG_INFINITY, 4, "-inf"),
        ];
        for &(x, p, want) in cases {
            assert_eq!(fmt_g(x, p), want, "{x:e} at {p}");
        }
    }

    fn note(kind: &'static str) -> NoteInfo {
        NoteInfo {
            kind,
            columns: Vec::new(),
            pivot: f64::NAN,
            evals: 0,
            final_eval: false,
            names: Vec::new(),
            rows: Vec::new(),
            dropped: 0,
            negative: 0,
            converged: false,
            nonfinite: false,
            delta: f64::NAN,
            factor: f64::NAN,
            lower: f64::NAN,
            upper: f64::NAN,
            failed: 0,
            not_converged: 0,
            df: Vec::new(),
        }
    }

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn stored_detail_keeps_its_published_format() {
        let cases = [
            (
                NoteInfo {
                    names: names(&["Subject"]),
                    ..note("single_level_grouping_dropped")
                },
                "Subject",
            ),
            (
                NoteInfo {
                    names: names(&["1 + x", "g"]),
                    evals: 6,
                    ..note("few_rows_for_random_effects")
                },
                "1 + x | g",
            ),
            (
                NoteInfo {
                    names: names(&["g2"]),
                    ..note("single_level_grouping")
                },
                "g2",
            ),
            (
                NoteInfo {
                    names: names(&["word", "g2"]),
                    ..note("repeated_grouping")
                },
                "word, g2",
            ),
            (
                NoteInfo {
                    names: names(&["catB", "catC", "word"]),
                    ..note("slope_constant_within_levels")
                },
                "catB, catC | word",
            ),
            (
                NoteInfo {
                    names: names(&["word"]),
                    ..note("separated_by_grouping")
                },
                "word",
            ),
            (
                NoteInfo {
                    names: names(&["herd"]),
                    ..note("one_trial_per_level")
                },
                "herd",
            ),
            (
                NoteInfo {
                    dropped: 1,
                    negative: 2,
                    nonfinite: true,
                    ..note("satterthwaite_curvature")
                },
                "dropped 1, negative 2, converged false, nonfinite true",
            ),
            (
                NoteInfo {
                    columns: vec![1],
                    pivot: 1e-9,
                    ..note("ill_conditioned")
                },
                "",
            ),
        ];
        for (n, want) in &cases {
            assert_eq!(detail(n), *want, "{}", n.kind);
        }
    }

    #[test]
    fn predict_notes_count_rows_from_the_port_base() {
        let new = NoteInfo {
            names: names(&["plate"]),
            rows: vec![0, 4],
            ..note("new_grouping_levels")
        };
        assert_eq!(
            predict_message(&new, 1).as_deref(),
            Some(
                "2 rows of newdata have a level of plate the fit did not see (rows 1, 5). Their \
                 random effect for plate is 0."
            )
        );
        let one = NoteInfo {
            rows: vec![3],
            ..note("rows_not_estimable")
        };
        assert_eq!(
            predict_message(&one, 0).as_deref(),
            Some("Row 3 is not estimable from this rank-deficient fit, so its prediction is NaN.")
        );
        let many = NoteInfo {
            rows: (0..12).collect(),
            ..note("rows_not_estimable")
        };
        assert_eq!(
            predict_message(&many, 1).as_deref(),
            Some(
                "Rows 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, and 2 more are not estimable from this \
                 rank-deficient fit, so their predictions are NaN."
            )
        );
        assert_eq!(predict_message(&note("separated"), 0), None);
    }

    const NO_NAMES: FitText = FitText {
        names: &[],
        converged: true,
        nobs: 0,
        row_base: 0,
        robust: false,
    };

    fn message(n: &NoteInfo, cx: &FitText) -> Option<String> {
        note_messages(std::slice::from_ref(n), &[], cx).remove(0)
    }

    #[test]
    fn weights_as_given_note_names_the_one_grouping_rule() {
        assert_eq!(
            message(&note("weight_power_not_estimated"), &NO_NAMES).as_deref(),
            Some(
                "The weights are used as given: the weight power is estimated only on models \
                 with one grouping factor."
            )
        );
    }

    #[test]
    fn r_spells_a_non_finite_number_as_r_does() {
        let n = NoteInfo {
            delta: f64::NAN,
            ..note("weight_power_outside_unit")
        };
        let r = FitText {
            row_base: 1,
            ..NO_NAMES
        };
        let (py, r) = (message(&n, &NO_NAMES).unwrap(), message(&n, &r).unwrap());
        assert!(py.starts_with("The fitted weight power, nan, "), "{py}");
        assert!(r.starts_with("The fitted weight power, NaN, "), "{r}");
    }

    #[test]
    fn constructed_notes_print_their_text() {
        let cases = [
            (
                NoteInfo {
                    names: names(&["g", "g2"]),
                    ..note("repeated_grouping")
                },
                "Grouping factors 'g' and 'g2' put the rows into exactly the same groups and \
                 share a random effect, so the data cannot tell their variances apart. How the \
                 variance is split between them is arbitrary. Remove one of the two from the \
                 model.",
            ),
            (
                NoteInfo {
                    names: names(&["catB", "word"]),
                    ..note("slope_constant_within_levels")
                },
                "The random slope on catB does not vary within any group of 'word', so within \
                 each group it cannot be told apart from the random intercept. Its variance and \
                 correlations probably cannot be estimated from these data. Consider removing it \
                 from the random-effects term.",
            ),
            (
                NoteInfo {
                    names: names(&["g"]),
                    ..note("separated_by_grouping")
                },
                "The response is all 0 or all 1 within every group of 'g', so the likelihood \
                 keeps rising as this grouping's variance grows, and the variance has no finite \
                 estimate. Any reported variance is a stopping point, not an estimate, and the \
                 fixed effects depend on it. Consider dropping this grouping, or a model with a \
                 prior on the variance.",
            ),
            (
                NoteInfo {
                    names: names(&["onegroup"]),
                    ..note("single_level_grouping_dropped")
                },
                "Grouping factor 'onegroup' has only one level, so no variance between groups \
                 can be estimated from it. Its random effect was dropped; the rest of the model \
                 was fitted without it.",
            ),
            (
                note("hessian_se_fallback"),
                "The usual standard errors could not be computed, so a simpler method was used. \
                 Its standard errors tend to be too small, so p-values and confidence intervals \
                 may look more precise than they are. Standard errors for the random-effect \
                 standard deviations are not available.",
            ),
            (
                note("se_unavailable"),
                "Standard errors could not be computed at the fit's end point: the fixed effects \
                 carry too little separate information. The estimates are usable; standard \
                 errors, p-values and confidence intervals are not reported. Check for \
                 predictors that are copies or near-copies of each other.",
            ),
            (
                note("precision_limited"),
                "The numbers in this fit are so large that rounding in the computer's arithmetic \
                 hides small changes in its deviance. The random-effect estimates, and the fixed \
                 effects that depend on them, may be off by a tenth of a standard error or more. \
                 This happens with counts in the billions or more, or when a model misses a \
                 large effect in such data; on a Gaussian model, with a response far from zero \
                 next to its residual spread (subtract a constant from it), or with weights \
                 spanning many orders of magnitude.",
            ),
            (
                note("gradient_search_fallback"),
                "The fast search for this model did not settle on an answer, so the fit finished \
                 with the standard search from the best point it had reached. The reported \
                 estimates come from that search.",
            ),
            (
                note("exact_profile_fallback"),
                "The default search method for this model did not settle on an answer, so the \
                 fit tried a different search method from the same starting point. The reported \
                 estimates come from whichever method reached the better answer.",
            ),
            (
                NoteInfo {
                    final_eval: true,
                    ..note("pirls_exhausted")
                },
                "The final step that computes the reported results ran out of iterations. The \
                 estimates and their standard errors may be less accurate than usual. Try \
                 simplifying the random effects.",
            ),
            (
                NoteInfo {
                    evals: 25,
                    ..note("nb_shape_unsettled")
                },
                "The search for the negative binomial shape parameter stopped at its limit of 25 \
                 rounds before it settled. The coefficients and standard errors are computed at \
                 the last value it reached, which may not be the best one.",
            ),
            (
                NoteInfo {
                    nonfinite: true,
                    ..note("satterthwaite_curvature")
                },
                "The Satterthwaite degrees of freedom could not be computed: the fit has no \
                 finite end point, or the deviance near it was not finite. Every coefficient is \
                 tested with z, and its confidence interval uses the normal distribution.",
            ),
            (
                NoteInfo {
                    dropped: 1,
                    negative: 2,
                    ..note("satterthwaite_curvature")
                },
                "The Satterthwaite degrees of freedom are approximate: the curvature of the \
                 deviance in the variance parameters has 1 flat direction, left out; it has 2 \
                 negative directions, so the fit may not be at a minimum; the variance search \
                 stopped at its step limit, so they are computed at its last point. The t tests \
                 and confidence intervals use them as computed.",
            ),
            // Left to fits in the weight-power search that do not converge.
            (
                NoteInfo {
                    not_converged: 2,
                    ..note("weight_power_search_failures")
                },
                "In the search for the weight power, 0 fits failed and 2 fits did not converge. \
                 A failed fit counts as the worst value there, which steers the search toward 0 \
                 (the weights ignored). The reported fit is the one at the power found; check \
                 it, or use weight_power = 1.",
            ),
            (
                note("from_the_future"),
                "The solver reported something ('from_the_future') that this installed version \
                 does not recognize. Please report it at \
                 https://github.com/pawlenartowicz/glmm/issues.",
            ),
        ];
        for (n, want) in &cases {
            assert_eq!(message(n, &NO_NAMES).as_deref(), Some(*want), "{}", n.kind);
        }
        assert_eq!(tier_title("from_the_future"), UNKNOWN);
    }

    #[test]
    fn se_unavailable_with_ill_conditioned_prints_one_warning() {
        let names = ["(Intercept)".to_owned(), "x".to_owned(), "x2".to_owned()];
        let cx = FitText {
            names: &names,
            ..NO_NAMES
        };
        let ill = NoteInfo {
            columns: vec![2],
            ..note("ill_conditioned")
        };
        let pair = [ill, note("se_unavailable")];
        let nan_x2 = [1.0, 2.0, f64::NAN];
        assert_eq!(
            note_messages(&pair, &nan_x2, &cx),
            [
                None,
                Some(
                    "Standard errors could not be computed: x2 cannot be separated from the \
                     other columns in the model. Its estimate is not reported. The other \
                     estimates and the deviance can be used; standard errors, p-values and \
                     confidence intervals are not reported. Check for predictors that are \
                     copies or near-copies of each other."
                        .to_owned()
                )
            ]
        );
        // A GLMM keeps the estimate: both notes print as they are.
        let kept = note_messages(&pair, &[1.0, 2.0, 3.0], &cx);
        assert!(kept[0].as_deref().unwrap().starts_with("x2 is almost"));
        assert!(kept[1]
            .as_deref()
            .unwrap()
            .starts_with("Standard errors could not be computed at the fit's end point:"));
    }

    /// A robust fit with no CR2 or HC2 pieces names the robust standard errors,
    /// not the fixed effects' information.
    #[test]
    fn se_unavailable_on_a_robust_fit_has_its_own_wording() {
        let robust = FitText {
            robust: true,
            ..NO_NAMES
        };
        let m = message(&note("se_unavailable"), &robust).unwrap();
        assert!(
            m.starts_with("Robust standard errors could not be formed:"),
            "{m}"
        );
    }

    #[test]
    fn pirls_exhausted_prints_only_on_a_converged_final_eval() {
        let trial = NoteInfo {
            evals: 3,
            ..note("pirls_exhausted")
        };
        let last = NoteInfo {
            final_eval: true,
            ..note("pirls_exhausted")
        };
        let failed = FitText {
            converged: false,
            ..NO_NAMES
        };
        assert_eq!(message(&trial, &NO_NAMES), None);
        assert_eq!(message(&trial, &failed), None);
        assert_eq!(message(&last, &failed), None);
        assert!(message(&last, &NO_NAMES).is_some());
    }

    #[test]
    fn failure_picks_one_kind_in_the_documented_order() {
        // The 20-row response of the ports' warning tests: 0.3x + noise.
        let xs = (-10..=10).filter(|&v| v != 0).map(f64::from);
        let yy: Vec<f64> = xs
            .enumerate()
            .map(|(i, x)| 0.3 * x + (((i * 7) % 5) as f64 - 2.0) * 0.4)
            .collect();
        let pirls = [NoteInfo {
            evals: 3,
            ..note("pirls_exhausted")
        }];
        let separated = [note("separated")];
        // A weighted fit whose weights were divided by 8: the limit prints on
        // the reported scale, the percentage from the internal edge.
        let phi_lower = [NoteInfo {
            lower: 8e-6,
            factor: 1e-6,
            ..note("dispersion_at_limit")
        }];
        let phi_upper = [NoteInfo {
            upper: 1e6,
            factor: 1e6,
            ..note("dispersion_at_limit")
        }];
        let none = [false; 2];
        let advice =
            "Try a simpler random-effects structure or check for nearly collinear predictors.";
        let inner = " Some of its inner steps ran out of iterations.";
        let search = |inner: &str| {
            format!(
                "The search for the variance estimates reached its step limit before it \
                 settled.{inner} The estimates shown are the best point found; they are often \
                 close, but this is not checked. Do not use them until the fit converges. {advice}"
            )
        };
        let failed = |inner: &str| {
            format!("The fitting algorithm failed and returned no estimates.{inner} {advice}")
        };
        let unsolvable = "The predictors could not be separated numerically, so no estimates \
            were computed. Check for predictors that are copies or near-copies of each other.";
        let too_few = |p: &str, n: &str| {
            format!(
                "The model has {p} to estimate but only {n}, so no estimates were computed. Use \
                 more rows or fewer predictors."
            )
        };
        let constant = |v: &str| {
            format!(
                "Every value of the response is {v}, so there is nothing to estimate. Check the \
                 response column."
            )
        };
        let base = Failed {
            family: "gaussian",
            mixed: false,
            notes: &[],
            aliased: &none,
            y: &yy,
            stop: Some(StopReason::FirstSolveFailed),
        };
        let diverged = Some(StopReason::IrlsDiverged);
        let budget = Some(StopReason::SearchBudget);
        let no_end = Some(StopReason::NoEndPoint);
        let one_aliased = [false, true];
        let first_aliased = [true, false];
        let cases: Vec<(Failed, &str, String)> =
            vec![
            (Failed { ..base }, "design_unsolvable", unsolvable.to_owned()),
            (
                Failed {
                    family: "gamma",
                    ..base
                },
                "design_unsolvable",
                unsolvable.to_owned(),
            ),
            (
                Failed {
                    family: "binomial",
                    stop: diverged,
                    ..base
                },
                "glm_diverged",
                DIVERGED_BINOMIAL.to_owned(),
            ),
            (
                Failed {
                    family: "poisson",
                    stop: diverged,
                    ..base
                },
                "glm_diverged",
                DIVERGED_COUNTS.to_owned(),
            ),
            // No inner-steps sentence on a divergence.
            (
                Failed {
                    family: "negativebinomial",
                    notes: &pirls,
                    stop: diverged,
                    ..base
                },
                "glm_diverged",
                DIVERGED_COUNTS.to_owned(),
            ),
            (
                Failed {
                    family: "gamma",
                    stop: diverged,
                    ..base
                },
                "glm_diverged",
                DIVERGED_CONTINUOUS.to_owned(),
            ),
            (
                Failed {
                    family: "inversegaussian",
                    stop: diverged,
                    ..base
                },
                "glm_diverged",
                DIVERGED_CONTINUOUS.to_owned(),
            ),
            // A mixed model whose fixed-effects-only GLM stopped on separation.
            (
                Failed {
                    family: "binomial",
                    mixed: true,
                    notes: &separated,
                    stop: diverged,
                    ..base
                },
                "glm_diverged",
                DIVERGED_BINOMIAL.to_owned(),
            ),
            (
                Failed {
                    mixed: true,
                    stop: budget,
                    ..base
                },
                "search_limit",
                search(""),
            ),
            (
                Failed {
                    family: "binomial",
                    mixed: true,
                    notes: &pirls,
                    stop: budget,
                    ..base
                },
                "search_limit",
                search(inner),
            ),
            // No fixed effects at all (y ~ 0 + (1 | g)): the stop decides.
            (
                Failed {
                    mixed: true,
                    aliased: &[],
                    stop: budget,
                    ..base
                },
                "search_limit",
                search(""),
            ),
            (
                Failed {
                    mixed: true,
                    aliased: &one_aliased,
                    stop: budget,
                    ..base
                },
                "search_limit",
                search(""),
            ),
            (
                Failed {
                    family: "poisson",
                    mixed: true,
                    stop: no_end,
                    ..base
                },
                "fit_failed",
                failed(""),
            ),
            (
                Failed {
                    family: "poisson",
                    mixed: true,
                    notes: &pirls,
                    stop: no_end,
                    ..base
                },
                "fit_failed",
                failed(inner),
            ),
            (
                Failed {
                    mixed: true,
                    aliased: &[],
                    stop: no_end,
                    ..base
                },
                "fit_failed",
                failed(""),
            ),
            // A constant response wins over every stop reason.
            (
                Failed {
                    family: "binomial",
                    y: &[0.0; 20],
                    ..base
                },
                "constant_response",
                constant("0"),
            ),
            (
                Failed {
                    family: "poisson",
                    mixed: true,
                    notes: &pirls,
                    y: &[3.0; 20],
                    stop: no_end,
                    ..base
                },
                "constant_response",
                constant("3"),
            ),
            (
                Failed {
                    aliased: &[],
                    ..base
                },
                "no_coefficients",
                "The model has no coefficients and no random effects, so there is nothing to \
                 estimate. Add an intercept or a predictor."
                    .to_owned(),
            ),
            (
                Failed {
                    mixed: true,
                    aliased: &[true],
                    stop: no_end,
                    ..base
                },
                "no_coefficients",
                "The model has no fixed-effect coefficients: every fixed-effect column is all \
                 zero. glmm needs at least one fixed effect in a mixed model. Add an intercept \
                 or a predictor."
                    .to_owned(),
            ),
            (
                Failed {
                    y: &[1.0, 2.0],
                    ..base
                },
                "too_few_rows",
                too_few("2 coefficients", "2 rows"),
            ),
            (
                Failed {
                    family: "binomial",
                    mixed: true,
                    y: &[1.0],
                    stop: no_end,
                    ..base
                },
                "too_few_rows",
                too_few("2 coefficients", "1 row"),
            ),
            (
                Failed {
                    aliased: &first_aliased,
                    y: &[4.0],
                    ..base
                },
                "too_few_rows",
                too_few("1 coefficient", "1 row"),
            ),
            // A dispersion on an edge of its search range names the edge.
            (
                Failed {
                    family: "gamma",
                    mixed: true,
                    notes: &phi_lower,
                    stop: no_end,
                    ..base
                },
                "dispersion_at_limit",
                "The Gamma dispersion fell below 8e-06, the smallest value the fit searches, so \
                 no estimates were computed. The response varies less than about 0.1% around the \
                 fitted means."
                    .to_owned(),
            ),
            (
                Failed {
                    family: "gamma",
                    mixed: true,
                    notes: &phi_upper,
                    stop: no_end,
                    ..base
                },
                "dispersion_at_limit",
                "The Gamma dispersion rose above 1e+06, the largest value the fit searches, so no \
                 estimates were computed. The response is far more spread out around the fitted \
                 means than a Gamma model can describe."
                    .to_owned(),
            ),
        ];
        assert_eq!(cases.len(), 24);
        for (f, kind, message) in &cases {
            assert_eq!(failure(f), (*kind, message.clone()), "{kind}");
            assert_eq!(tier_title(kind).0, "severe");
        }
    }

    #[test]
    fn each_stop_reason_maps_to_its_kind() {
        let y = [1.0, 2.0, 4.0];
        let kind = |stop| {
            failure(&Failed {
                family: "binomial",
                mixed: true,
                notes: &[],
                aliased: &[false],
                y: &y,
                stop,
            })
            .0
        };
        let reasons = [
            (StopReason::SearchBudget, "search_limit"),
            (StopReason::NoEndPoint, "fit_failed"),
            (StopReason::IrlsDiverged, "glm_diverged"),
            (StopReason::FirstSolveFailed, "design_unsolvable"),
        ];
        for (reason, expected) in reasons {
            assert_eq!(kind(Some(reason)), expected, "{reason:?}");
        }
    }

    #[test]
    fn dispersion_at_limit_raises_only_through_failure() {
        let n = NoteInfo {
            lower: 1e-6,
            factor: 1e-6,
            ..note("dispersion_at_limit")
        };
        let failed = FitText {
            converged: false,
            ..NO_NAMES
        };
        assert_eq!(message(&n, &failed), None);
    }

    #[test]
    fn random_effects_implausible_spells_nagq_per_port() {
        let n = NoteInfo {
            factor: 85.94,
            ..note("random_effects_implausible")
        };
        let r = FitText {
            row_base: 1,
            ..NO_NAMES
        };
        let py = message(&n, &NO_NAMES).unwrap();
        assert!(
            py.starts_with(
                "The random effects of this fit have a standard deviation of 85.9 on the link \
                 scale."
            ),
            "{py}"
        );
        assert!(
            py.contains("at most 3 random effects, refit with nagq=25."),
            "{py}"
        );
        assert_eq!(message(&n, &r).unwrap(), py.replace("nagq=25", "nAGQ = 25"));
    }

    #[test]
    fn note_infos_kinds_have_a_kinds_row_or_a_reason() {
        // Kinds the ports never raise through this table, with the reason.
        const SKIP: &[(&str, &str)] = &[
            (
                "new_grouping_levels",
                "a predict note, worded by predict_message",
            ),
            (
                "rows_not_estimable",
                "a predict note, worded by predict_message",
            ),
            (
                "predict_se_model_based",
                "a predict note, worded by predict_message",
            ),
            (
                "single_level_grouping",
                "matrix door only: the formula door drops the grouping first and raises \
                 single_level_grouping_dropped",
            ),
        ];
        let src = include_str!("../../glmm-rs/src/orchestrate/fit.rs");
        let body: Vec<&str> = src
            .lines()
            .skip_while(|l| !l.contains("fn note_infos("))
            .take_while(|&l| l != "}")
            .collect();
        let found: Vec<&str> = body
            .iter()
            .filter_map(|l| l.split_once("kind: \"").map(|(_, rest)| rest))
            .filter_map(|rest| rest.split_once('"').map(|(k, _)| k))
            .filter(|k| !k.is_empty())
            .collect();
        assert!(found.len() >= 25, "{found:?}");
        for kind in &found {
            assert!(
                KINDS.iter().any(|k| k.0 == *kind) || SKIP.iter().any(|s| s.0 == *kind),
                "{kind} has no KINDS row and no skip reason"
            );
        }
        for (kind, _) in SKIP {
            assert!(found.contains(kind), "stale skip entry {kind}");
        }
    }

    #[test]
    fn note_kinds_lists_every_kinds_row() {
        let got = crate::registry::call(crate::Port::Python, "note_kinds", Record::new()).unwrap();
        let want: Vec<String> = KINDS.iter().map(|k| k.0.to_owned()).collect();
        assert_eq!(got, Value::StrVec(want));
    }

    #[test]
    fn nb_shape_at_limit_warns_only_at_the_lower_limit() {
        let upper = NoteInfo {
            upper: 1e4,
            ..note("nb_shape_at_limit")
        };
        assert_eq!(message(&upper, &NO_NAMES), None);
        let lower = NoteInfo {
            lower: 1e-6,
            ..note("nb_shape_at_limit")
        };
        assert_eq!(
            message(&lower, &NO_NAMES).unwrap(),
            "The negative binomial shape parameter reached the lower limit of its search, 1e-06. \
             The data are more overdispersed than this limit allows, so the shape is at that \
             limit, not at an optimum, and the coefficients and standard errors are computed at \
             it."
        );
    }

    #[test]
    fn kind_table_matches_warnings_md() {
        // The rows of the "## Warnings" table: `kind`, tier, title.
        let md = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../documentation/warnings.md"
        ))
        .unwrap();
        let mut rows: Vec<(String, String, String)> = md
            .lines()
            .skip_while(|l| !l.starts_with("## Warnings"))
            .skip(1)
            .take_while(|l| !l.starts_with("## "))
            .filter(|l| l.starts_with("| ") && !l.starts_with("| Kind"))
            .map(|l| {
                let c: Vec<&str> = l.split('|').map(str::trim).collect();
                (
                    c[1].trim_matches('`').to_owned(),
                    c[2].to_lowercase(),
                    c[3].to_owned(),
                )
            })
            .collect();
        let mut want: Vec<(String, String, String)> = KINDS
            .iter()
            .chain([&("any other kind", UNKNOWN.0, UNKNOWN.1)])
            .map(|&(k, t, ti)| (k.to_owned(), t.to_owned(), ti.to_owned()))
            .collect();
        // A kind with more than one message has a row per message.
        rows.sort();
        rows.dedup();
        want.sort();
        assert_eq!(rows, want);
    }
}
