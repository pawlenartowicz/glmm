//! Marginal and conditional R² and the intraclass correlation of a mixed
//! model: [`Fit::r2`] and [`Fit::icc`], from one split of the variance into
//! a fixed, a random and a residual part, as `performance::r2_nakagawa` and
//! `performance::icc` compute it (performance 0.18.2 over insight 1.5.4's
//! `compute_variances`).

use std::f64::consts::PI;
use std::num::NonZeroUsize;

use faer::MatRef;

use super::Objective;
use crate::fit::{vech_quad_into, StopFlag};
use crate::ids::dense_ids;
use crate::lmm::slope_value;
use crate::predict::reported_columns;
use crate::spec::set_term_slopes;
use crate::{
    BinomialLink, ColumnId, Data, Design, Family, Fit, FitError, FitOptions, GammaLink, ModelSpec,
    SeFor,
};

/// Marginal and conditional R² of a mixed model ([`Fit::r2`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct R2 {
    /// The share of the fixed effects: `σ²_f / (σ²_f + σ²_r + σ²_e)`.
    pub marginal: f64,
    /// The share of the fixed and the random effects:
    /// `(σ²_f + σ²_r) / (σ²_f + σ²_r + σ²_e)`.
    pub conditional: f64,
}

/// The intraclass correlation of a mixed model, over all its groupings
/// ([`Fit::icc`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Icc {
    /// `σ²_r / (σ²_r + σ²_e)`.
    pub adjusted: f64,
    /// `σ²_r / (σ²_f + σ²_r + σ²_e)`. NaN on a survey fit
    /// ([`crate::Data::survey_weights`]): `σ²_f` counts every sampled row once.
    pub unadjusted: f64,
}

/// The three variances R² and the ICC are ratios of, on the link scale.
pub(crate) struct VarianceParts {
    /// `σ²_f`.
    pub(crate) fixed: f64,
    /// `σ²_r`, summed over the groupings.
    pub(crate) random: f64,
    /// `σ²_e`.
    pub(crate) residual: f64,
}

impl VarianceParts {
    pub(crate) const NAN: VarianceParts = VarianceParts {
        fixed: f64::NAN,
        random: f64::NAN,
        residual: f64::NAN,
    };

    pub(crate) fn r2(&self) -> R2 {
        let total = self.fixed + self.random + self.residual;
        R2 {
            marginal: self.fixed / total,
            conditional: (self.fixed + self.random) / total,
        }
    }

    pub(crate) fn icc(&self) -> Icc {
        let total = self.fixed + self.random + self.residual;
        Icc {
            adjusted: self.random / (self.random + self.residual),
            unadjusted: self.random / total,
        }
    }

    /// [`VarianceParts::icc`], with `unadjusted` NaN on a survey fit
    /// (`survey`): its `fixed` counts every sampled row once.
    pub(crate) fn icc_of(&self, survey: bool) -> Icc {
        let mut icc = self.icc();
        if survey {
            icc.unadjusted = f64::NAN;
        }
        icc
    }
}

impl Fit {
    /// Marginal and conditional R² of a mixed model (Nakagawa & Schielzeth
    /// 2013; Nakagawa, Johnson & Schielzeth 2017), as
    /// `performance::r2_nakagawa` computes them. `data` and `spec` are the
    /// ones the fit was made with.
    ///
    /// The fixed variance is `var(Xβ̂)` over the rows (denominator `n − 1`,
    /// aliased columns left out, no offset). The random variance is, per
    /// grouping, the mean over the rows of `zᵢᵀ D̂ zᵢ` (Johnson 2014), with
    /// `D̂` the grouping's [`Fit::varcorr`] block and `zᵢ` the row's values of
    /// its columns, summed over the groupings. A grouping with one level per
    /// row (an observation-level random effect) is left out of it: on a GLMM
    /// its variance joins the residual, on a Gaussian model it is dropped, as
    /// insight does. The residual variance is `σ̂²` on a Gaussian model and
    /// the distribution-specific variance on a GLMM,
    /// by the lognormal approximation only: binomial `π²/(3w̄)` (logit),
    /// `1/w̄` (probit), `π²/(6w̄)` (cloglog), `w̄` the mean prior weight (on
    /// trial counts these are performance's values for a `cbind()` response;
    /// a `glmer` fitted with `weights =` gets other values there);
    /// Poisson `ln(1 + 1/μ)`; negative binomial `ln(1 + 1/μ + 1/θ̂)`; Gamma
    /// with the log link `ln(1 + φ̂)`. On Poisson and negative binomial fits
    /// `μ = exp(β̂₀ + ½ Σ D̂₀₀)` comes from a refit of the null model (the
    /// intercept, the same random terms, weights, offset and ids; the sum over
    /// the groupings with a random intercept that are not observation-level),
    /// with the fit's node count and no standard errors.
    ///
    /// On Poisson and negative-binomial fits each call refits the null model,
    /// and so does [`Fit::icc`]: asking for both costs two refits.
    ///
    /// Zero random variance gives a conditional R² equal to the marginal one,
    /// singular or not. On a fit that did not converge, or whose null refit
    /// did not, both fields are NaN.
    ///
    /// # Errors
    ///
    /// [`FitError::Unsupported`] on a survey fit ([`crate::Data::survey_weights`]:
    /// the variances count every sampled row once), on a model without
    /// random effects and on a family and link outside the list above;
    /// [`FitError::Shape`] when
    /// `data` has another `n` or `p` than the fit, or `spec` another set of
    /// random-effect blocks; any error of [`crate::fit`] on `data` and
    /// `spec`, and of the null refit.
    pub fn r2(&self, data: &Data<'_>, spec: &ModelSpec) -> Result<R2, FitError> {
        if self.survey.is_some() {
            return Err(FitError::Unsupported(crate::survey::R2_REFUSED.into()));
        }
        Ok(self.variance_parts(data, spec)?.r2())
    }

    /// The adjusted and the unadjusted intraclass correlation of a mixed
    /// model, over all its groupings (Nakagawa, Johnson & Schielzeth 2017),
    /// as `performance::icc` computes them, from the variances of
    /// [`Fit::r2`] (Johnson 2014 for random slopes; the lognormal
    /// approximation of the distribution-specific variance on a GLMM).
    ///
    /// On Poisson and negative-binomial fits each call refits the null model,
    /// and so does [`Fit::r2`]: asking for both costs two refits.
    ///
    /// Zero random variance gives 0, singular or not. On a fit that did not
    /// converge, or whose null refit did not, both fields are NaN.
    ///
    /// # Errors
    ///
    /// As [`Fit::r2`], except that a survey fit is refused only with random
    /// slopes or on Poisson. Where a survey fit is
    /// not refused, only the adjusted ICC is given and `unadjusted` is NaN:
    /// its divisor holds `σ²_f`, which counts every sampled row once.
    pub fn icc(&self, data: &Data<'_>, spec: &ModelSpec) -> Result<Icc, FitError> {
        if let Some(m) = self.survey.as_ref().and(survey_icc_refusal(spec)) {
            return Err(FitError::Unsupported(m.into()));
        }
        Ok(self
            .variance_parts(data, spec)?
            .icc_of(self.survey.is_some()))
    }

    /// [`variance_parts`] of this fit, made on `data` and `spec`.
    pub(crate) fn variance_parts(
        &self,
        data: &Data<'_>,
        spec: &ModelSpec,
    ) -> Result<VarianceParts, FitError> {
        variance_parts(
            self.nobs,
            &self.beta,
            &self.varcorr,
            self.aliased(),
            self.converged(),
            self.dispersion,
            self.objective,
            data,
            spec,
            None,
            None,
        )
    }
}

/// Why the ICC of a survey fit of `spec` is refused, or `None` where it is
/// given. A random-slope ICC averages `zᵢᵀ D̂ zᵢ` over the rows, each counted
/// once, and a Poisson ICC reads a null refit made without the survey
/// weights. A random-intercept ICC on Gaussian or binomial is a ratio of
/// variances that reads no row.
pub(crate) fn survey_icc_refusal(spec: &ModelSpec) -> Option<&'static str> {
    let re = spec.re.as_ref()?;
    let slopes = std::iter::once(&re.slopes)
        .chain(re.extra_groupings.iter().map(|g| &g.slopes))
        .any(|s| !s.is_empty());
    if slopes {
        Some("the ICC of a random-slope model is not available on a survey-weighted fit")
    } else if matches!(spec.family, Family::Poisson { .. }) {
        Some("the ICC is not available on a Poisson survey-weighted fit")
    } else {
        None
    }
}

/// The mean over the rows of `zᵢᵀ D zᵢ` (Johnson 2014), the variance one
/// grouping adds to a row's linear predictor: `D` the grouping's block as the
/// column-major `vech`, `zᵢ` the row's values of `cols`, its columns in
/// [`reported_columns`]' form.
pub(crate) fn mean_row_variance(design: &Design<'_>, cols: &[Option<usize>], vech: &[f64]) -> f64 {
    let Design { x, n, p, re, s, .. } = *design;
    let x_mat = MatRef::from_row_major_slice(x, n, p);
    let z_mat = MatRef::from_row_major_slice(re.unwrap_or(&[]), n, s);
    let mut sum = 0.0;
    let mut z = Vec::with_capacity(cols.len());
    for i in 0..n {
        z.clear();
        z.extend(cols.iter().map(|&c| match c {
            None => 1.0,
            Some(c) => slope_value(x_mat, z_mat, p, i, c),
        }));
        vech_quad_into(&mut sum, vech, &z);
    }
    sum / n as f64
}

/// The fixed, random and residual variances of a fit made on `data` and
/// `spec`, that [`Fit::r2`] and [`Fit::icc`] report the ratios of. The other
/// arguments are the fit's fields of the same names, so a port can pass the
/// ones it stored, and `max_cores`, the null refit's
/// [`FitOptions::max_cores`], and `stop`, its [`FitOptions::stop`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn variance_parts(
    nobs: usize,
    beta: &[f64],
    varcorr: &[Vec<f64>],
    aliased: &[bool],
    converged: bool,
    dispersion: f64,
    objective: Objective,
    data: &Data<'_>,
    spec: &ModelSpec,
    max_cores: Option<NonZeroUsize>,
    stop: StopFlag,
) -> Result<VarianceParts, FitError> {
    if spec.re.is_none() {
        return Err(FitError::Unsupported(
            "R2 and the ICC need a model with random effects".into(),
        ));
    }
    let supported = match spec.family {
        Family::Gaussian
        | Family::Binomial { .. }
        | Family::Poisson { .. }
        | Family::NegativeBinomial { .. } => true,
        Family::Gamma { link } => link == GammaLink::Log,
        Family::InverseGaussian { .. } => false,
    };
    if !supported {
        return Err(FitError::Unsupported(
            format!(
                "R2 and the ICC have no distribution-specific variance for {:?}",
                spec.family
            )
            .into(),
        ));
    }
    let Design {
        x,
        n,
        p,
        re,
        s,
        weights,
        ..
    } = data.design;
    if n != nobs || p != beta.len() {
        return Err(FitError::Shape(
            format!(
                "the data have n = {n}, p = {p}; the fit was made on n = {}, p = {}",
                nobs,
                beta.len()
            )
            .into(),
        ));
    }
    let nagq = match objective {
        Objective::Agq { nodes } => nodes,
        _ => 1,
    };
    let opts = FitOptions {
        nagq,
        max_cores,
        stop,
        se_for: SeFor::Only(vec![]),
        ..FitOptions::default()
    };
    crate::fit::validate(data, spec, None, &opts)?;
    if !converged {
        return Ok(VarianceParts::NAN);
    }
    let ids = data
        .design
        .ids
        .expect("validate requires ids on a mixed model");
    let blocks = reported_columns(spec.re.as_ref().expect("a mixed model"), ids);
    let width_ok = |((_, cols), vech): (&(_, Vec<_>), &Vec<f64>)| {
        let q = cols.len();
        vech.len() == q * (q + 1) / 2
    };
    if blocks.len() != varcorr.len() || !blocks.iter().zip(varcorr).all(width_ok) {
        return Err(FitError::Shape(
            "the spec's random-effect blocks are not the fit's".into(),
        ));
    }

    let x_mat = MatRef::from_row_major_slice(x, n, p);
    let z_mat = MatRef::from_row_major_slice(re.unwrap_or(&[]), n, s);
    let eta: Vec<f64> = (0..n)
        .map(|i| {
            (0..p)
                .filter(|&j| !aliased[j])
                .map(|j| x_mat[(i, j)] * beta[j])
                .sum()
        })
        .collect();
    let eta_mean = eta.iter().sum::<f64>() / n as f64;
    let fixed = eta.iter().map(|e| (e - eta_mean).powi(2)).sum::<f64>() / (n - 1) as f64;

    // A grouping with one level per row is an observation-level random
    // effect: insight counts its variance as residual (dispersion) on a GLMM
    // and leaves it out on an LMM, whose σ̂² already holds that variation.
    let observation_level: Vec<bool> = std::iter::once(&ids.primary)
        .chain(&ids.extra)
        .map(|g| dense_ids(g).1 == n)
        .collect();

    let mut random = 0.0;
    let mut obs_variance = 0.0;
    for (((_, cols), vech), &obs) in blocks.iter().zip(varcorr).zip(&observation_level) {
        let mean = mean_row_variance(&data.design, cols, vech);
        if obs {
            obs_variance += mean;
        } else {
            random += mean;
        }
    }

    let w_bar = weights.map_or(1.0, |w| w.iter().sum::<f64>() / n as f64);
    let null_mu = || -> Result<f64, FitError> {
        // The slopes of the null model read every slope column as a
        // random-effect-only column, since its design is the intercept alone.
        let mut sources: Vec<usize> = Vec::new();
        let mut moved = |cols: &[ColumnId]| -> Vec<ColumnId> {
            cols.iter()
                .map(|&c| {
                    let c = c as usize;
                    let at = sources.iter().position(|&s| s == c).unwrap_or_else(|| {
                        sources.push(c);
                        sources.len() - 1
                    });
                    (1 + at) as ColumnId
                })
                .collect()
        };
        let mut null_spec = spec.clone();
        let null_re = null_spec.re.as_mut().expect("a mixed model");
        null_re.slopes = moved(&null_re.slopes);
        set_term_slopes(&mut null_re.terms, &null_re.slopes);
        for g in &mut null_re.extra_groupings {
            g.slopes = moved(&g.slopes);
            set_term_slopes(&mut g.terms, &g.slopes);
        }
        let null_z: Vec<f64> = (0..n)
            .flat_map(|i| {
                sources
                    .iter()
                    .map(move |&c| slope_value(x_mat, z_mat, p, i, c))
            })
            .collect();
        let ones = vec![1.0; n];
        let mut null_data = Data {
            design: Design {
                x: &ones,
                p: 1,
                re: None,
                s: 0,
                ..data.design
            },
            ..*data
        };
        if !sources.is_empty() {
            null_data = null_data.re_columns(&null_z, sources.len());
        }
        let null = crate::fit(&null_data, &null_spec, &opts)?;
        if !null.converged() {
            return Ok(f64::NAN);
        }
        // insight sums the intercept variances only: the null design has no
        // slope column to weight the others by.
        let d00: f64 = blocks
            .iter()
            .zip(&null.varcorr)
            .zip(&observation_level)
            .filter(|(((_, cols), _), &obs)| cols.first() == Some(&None) && !obs)
            .map(|((_, vech), _)| vech[0])
            .sum();
        Ok((null.beta[0] + 0.5 * d00).exp())
    };
    // Poisson and negative binomial are the families that refit the null
    // model; `orchestrate::effect_sizes` names the same two - change together.
    let distribution = match spec.family {
        Family::Gaussian => dispersion,
        Family::Binomial { link } => match link {
            BinomialLink::Logit => PI * PI / (3.0 * w_bar),
            BinomialLink::Probit => 1.0 / w_bar,
            BinomialLink::Cloglog => PI * PI / (6.0 * w_bar),
        },
        Family::Poisson { .. } => (1.0 / null_mu()?).ln_1p(),
        Family::NegativeBinomial { .. } => (1.0 / null_mu()? + 1.0 / dispersion).ln_1p(),
        Family::Gamma { .. } => dispersion.ln_1p(),
        Family::InverseGaussian { .. } => unreachable!("refused above"),
    };
    let residual = match spec.family {
        Family::Gaussian => distribution,
        _ => distribution + obs_variance,
    };
    Ok(VarianceParts {
        fixed,
        random,
        residual,
    })
}

#[cfg(all(test, feature = "formula"))]
#[path = "effect_size_tests.rs"]
mod effect_size_tests;
