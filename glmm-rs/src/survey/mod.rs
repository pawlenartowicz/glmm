//! Fits with sampling weights at every level ([`crate::Data::survey_weights`]):
//! the pseudo-log-likelihood of Rabe-Hesketh & Skrondal (2006), WeMix's
//! objective, maximized by BOBYQA. A fit without survey weights never enters
//! this module, and it reuses no fit kernel: the ordinary fit only gives the
//! search its start.
//!
//! Rabe-Hesketh, S. & Skrondal, A. (2006). Multilevel modelling of complex
//! survey data. Journal of the Royal Statistical Society A 169(4), 805–827.

use crate::consts::MAX_DATA_ABS;
use crate::data::Survey;
use crate::family::link_inv;
use crate::fit::{
    alias_gate, assemble_varcorr, check_nagq, fit_checked, glmm_objective, model_df, nan_theta,
    note_theta_at_limit, pinned_flags, re_slope_columns, re_uncentered_columns, sized_as_declared,
    stopped, validate, vech_at, StopFlag, StopReason,
};
use crate::glmm::BetaScale;
use crate::inference::Objective;
use crate::lmm::re_map::{semidef_lower_chol, PivotFloor};
use crate::lmm::{
    apply_shipped_schedule, fix_column_signs, pin_endpoint, pin_kept, theta_npt, LmmGroupings,
    GLMM_RHO_BEGIN, GLMM_RHO_END, RHO_BEGIN, RHO_END, THETA_HI,
};
use crate::optim::{bobyqa_minimize, ValueFn};
use crate::scalar::Scalar;
use crate::standardize::ColumnScaling;
use crate::{
    BinomialLink, Boundary, Data, Diagnostics, ErrorMessage, Family, Fit, FitError, FitOptions,
    GroupIds, ModelSpec, Note, PoissonLink, SeFor, SeType, WaldSe,
};
use bobyqa::{Bobyqa, Config, Outcome, Status};
use counts::{count_terms, count_terms_dual, CountWork, LIFT_STEPS};
use faer::{Mat, MatRef};
use gaussian::{gaussian_ranef, gaussian_terms, gaussian_terms_at, Factors};
use sandwich::{block_valid, names, sandwich, ParamKind, Sandwich, Terms};

pub(crate) mod counts;
pub(crate) mod gaussian;
pub(crate) mod levels;
pub(crate) mod sandwich;

/// The refusal of a method that needs a true likelihood on a survey fit.
pub(crate) const PSEUDO_LIKELIHOOD: &str = "a survey-weighted fit has a pseudo-likelihood, so \
     likelihood-ratio tests do not apply; use the Wald tests";

/// The refusal of a binomial or Poisson Type II table on a survey fit: it
/// would be built on the model covariance.
pub(crate) const TYPE2_REFUSED: &str =
    "Type II tests are not available on a binomial or Poisson survey-weighted fit; use Type III";

/// The refusal of R² on a survey fit: its variances are averages over the
/// sampled rows, each counted once.
pub(crate) const R2_REFUSED: &str = "R2 is not available on a survey-weighted fit";

/// The refusal of `simulate` on a survey fit.
pub(crate) const SIMULATE_REFUSED: &str = "simulate is not available on a survey-weighted fit: \
     a draw from the fitted model ignores the sampling design";

/// The refusal of [`crate::Data::survey_scaling`] without survey weights.
pub(crate) const SCALING_REFUSED: &str = "survey_scaling needs survey_weights";

/// How a survey fit rescales the row weights within each unit of the lowest
/// grouping before it fits ([`crate::Data::survey_scaling`]). Stata's
/// `mixed` offers the two scalings as `pwscale(size)` and
/// `pwscale(effective)`; WeMix does not scale.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SurveyScaling {
    /// The weights as given, as WeMix takes them.
    #[default]
    None,
    /// The row weights of each unit sum to its number of rows.
    Size,
    /// The row weights of each unit sum to its effective sample size
    /// `(Σ a_i)² / Σ a_i²`.
    Effective,
}

/// What a fit with [`crate::Data::survey_weights`] reports about its design,
/// read through [`Fit::survey`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SurveyInfo {
    n_groups: Vec<usize>,
    levels: Vec<usize>,
    sum_weights: f64,
    scaling: SurveyScaling,
    vcov: Vec<f64>,
    estimate: Vec<f64>,
    names: Vec<String>,
    kinds: Vec<ParamKind>,
}

impl SurveyInfo {
    /// The number of units (levels with rows) of each grouping factor, in
    /// declaration order.
    pub fn n_groups(&self) -> &[usize] {
        &self.n_groups
    }

    /// The grouping factor of each level above the rows, lowest level first,
    /// as indices in declaration order: `[1, 0]` when grouping 1 is level 2
    /// and grouping 0 is level 3. The levels come from the group ids: a
    /// grouping nested in another is the lower level.
    pub fn levels(&self) -> &[usize] {
        &self.levels
    }

    /// The sum of the level-1 weights, `N_w = Σ_ij w_ij`. Under a
    /// [`SurveyInfo::scaling`] other than [`SurveyScaling::None`] it sums the
    /// scaled weights, `Σ_ij a_ij·w_j` with `a_ij` scaled.
    pub fn sum_weights(&self) -> f64 {
        self.sum_weights
    }

    /// The scaling of the row weights the fit used
    /// ([`crate::Data::survey_scaling`]).
    pub fn scaling(&self) -> SurveyScaling {
        self.scaling
    }

    /// The sandwich covariance `V = I⁻¹JI⁻¹` of every parameter
    /// (Rabe-Hesketh & Skrondal 2006; WeMix's `SE` on binomial and Poisson
    /// fits, whose Gaussian SEs drop the β–variance blocks), row-major and
    /// `names().len()` square, over `ψ = (β, vech Σ_g, σ²)`: the fixed
    /// effects, each grouping's random-effect covariance on the variance
    /// scale in declaration order, each in the order of [`Fit::varcorr`]
    /// without its structural zeros, and σ² on a Gaussian fit. `I` is the
    /// negative Hessian of the pseudo-log-likelihood
    /// `Σ_j T_j`, `J = n/(n − 1)·Σ_j s_j s_jᵀ` over the scores
    /// `s_j = ∂T_j/∂ψ` of the `n` top-level units, both from one hyper-dual
    /// pass (exact up to rounding) up to 12 free coordinates, by central
    /// finite differences above. Its β block is
    /// [`Fit::vcov`] when [`crate::FitOptions::se_for`] selects every
    /// column; outside a restricted `se_for` `Fit::vcov` is NaN, while this
    /// keeps every entry. A variance at 0 is held fixed, with every covariance in
    /// its row and column; a correlation at ±1 holds every entry of that
    /// grouping's Σ. A held
    /// entry's row and column are NaN, and every entry is NaN when `I` is not
    /// positive definite ([`Note::SandwichInformationNotPd`]) or the fit has
    /// no endpoint.
    pub fn vcov(&self) -> &[f64] {
        &self.vcov
    }

    /// The estimates `ψ̂ = (β̂, vech Σ̂, σ̂²)` the sandwich [`SurveyInfo::vcov`]
    /// covers, in its order: [`Fit::beta`], the entries of [`Fit::varcorr`]
    /// it keeps, and [`Fit::dispersion`] on a Gaussian fit. NaN when the fit
    /// has no endpoint.
    pub fn estimate(&self) -> &[f64] {
        &self.estimate
    }

    /// Which coordinates of [`SurveyInfo::vcov`] are variances (a diagonal
    /// entry of the random-effect covariance, or σ²), in its order.
    pub fn variance(&self) -> Vec<bool> {
        self.kinds
            .iter()
            .map(|k| matches!(k, ParamKind::Var(..) | ParamKind::Sigma2))
            .collect()
    }

    /// The parameter names of [`SurveyInfo::vcov`], in its order: `beta[k]`
    /// for column `k` of `x`, `cov[g][r,c]` for entry `(r, c)` of grouping
    /// `g`'s random-effect covariance over the columns `Fit::varcorr(g)`
    /// reports (`r == c` a variance, `g` in declaration order), and `sigma2`.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// What each coordinate of [`SurveyInfo::vcov`] is, in its order.
    #[cfg_attr(not(feature = "orchestrate"), allow(dead_code))]
    pub(crate) fn kinds(&self) -> &[ParamKind] {
        &self.kinds
    }
}

/// The rows of a survey fit sorted into the units of every level, with each
/// row's random-effect columns and weights. Rows are sorted by their ids
/// from the top level down, stably, so within a level-2 unit they keep the
/// caller's order. Built once per fit, on the design a [`ColumnScaling`]
/// standardized: the search runs on `x̃` and `z̃`, as the LMM and GLMM
/// searches do.
pub(crate) struct Groups {
    pub(crate) p: usize,
    /// Random-effect columns per row over all levels, `Σ_ℓ q_ℓ`.
    pub(crate) qt: usize,
    /// Row-major `n × p`, standardized.
    pub(crate) x: Vec<f64>,
    /// Row-major `n × qt`, standardized like `x`; level `ℓ`'s `q_ℓ` columns
    /// start at its [`Level::z_off`]: 1, then its grouping's slopes in
    /// declaration order. The 1 is there also when the grouping has no
    /// random intercept: [`Layout`] then holds its column of Λ at 0.
    pub(crate) z: Vec<f64>,
    pub(crate) y: Vec<f64>,
    /// The offset, 0 without one.
    pub(crate) o: Vec<f64>,
    /// `a_i = w_i / w_j`, the row weight conditional on its level-2 unit `j`,
    /// scaled within `j` when the fit asks for it ([`SurveyScaling`]).
    pub(crate) a: Vec<f64>,
    /// The unconditional row weight `w_i`; after a scaling, `a_i·w_j`.
    pub(crate) w: Vec<f64>,
    /// The caller's row of each row here.
    pub(crate) row: Vec<usize>,
    /// The levels above the rows, lowest first: index 0 is level 2.
    pub(crate) levels: Vec<Level>,
    /// `N_w = Σ_i w_i`, over [`Groups::w`].
    pub(crate) n_w: f64,
    /// The Gaussian terms' factors of the rows; empty on the other families.
    pub(crate) factors: Factors,
}

/// One level of a survey fit above the rows.
pub(crate) struct Level {
    /// The grouping of this level, in declaration order.
    pub(crate) grouping: usize,
    /// Random effects per unit: the intercept, then the grouping's slopes.
    pub(crate) q: usize,
    /// Where this level's columns start in a row of [`Groups::z`].
    pub(crate) z_off: usize,
    /// Where this grouping's `q × q` block starts in [`Layout::lambda`].
    pub(crate) lam_off: usize,
    /// Unit `u` holds `start[u]..start[u + 1]`: rows at level 2, units of
    /// the level below above it. One entry more than the units.
    pub(crate) start: Vec<usize>,
    /// `c_u = w_u / w_parent(u)`, or `w_u` at the top level.
    pub(crate) weight: Vec<f64>,
    /// Unit `u`'s id in its grouping.
    pub(crate) id: Vec<u32>,
}

impl Groups {
    /// The groups of `data`, which passed `check` and `validate`, on `spec`,
    /// with every column of `x` and every slope standardized by `map`
    /// (slope index `c` as [`ColumnScaling::scale`] reads it).
    pub(crate) fn new(data: &Data<'_>, spec: &ModelSpec, map: &ColumnScaling) -> Groups {
        let d = &data.design;
        let Survey { levels: w, scaling } = d.survey.expect("a survey design");
        let re = spec.re.as_ref().expect("a survey model has random effects");
        let ids = d.ids.expect("a survey design has ids");
        let (n, p) = (d.n, d.p);
        let chain = levels::chain(ids, 1 + re.extra_groupings.len(), n)
            .expect("`check` refuses groupings that are not nested");
        let slopes = |g: usize| {
            if g == 0 {
                &re.slopes
            } else {
                &re.extra_groupings[g - 1].slopes
            }
        };
        let q_of = |g: usize| 1 + slopes(g).len();
        let top = chain.len() - 1;
        let mut lv: Vec<Level> = Vec::with_capacity(chain.len());
        let mut qt = 0;
        for &grouping in &chain {
            lv.push(Level {
                grouping,
                q: q_of(grouping),
                z_off: qt,
                lam_off: (0..grouping).map(|b| q_of(b) * q_of(b)).sum(),
                start: Vec::new(),
                weight: Vec::new(),
                id: Vec::new(),
            });
            qt += q_of(grouping);
        }
        let id = |k: usize, i: usize| levels::grouping_ids(ids, chain[k])[i];
        let std = |j: usize, mut v: f64| {
            map.standardize_column(j, std::slice::from_mut(&mut v));
            v
        };
        let mut row: Vec<usize> = (0..n).collect();
        row.sort_by(|&i, &j| {
            (0..=top)
                .rev()
                .map(|k| id(k, i).cmp(&id(k, j)))
                .find(|o| o.is_ne())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut g = Groups {
            p,
            qt,
            x: Vec::with_capacity(n * p),
            z: Vec::with_capacity(n * qt),
            y: Vec::with_capacity(n),
            o: Vec::with_capacity(n),
            a: Vec::with_capacity(n),
            w: Vec::with_capacity(n),
            row: Vec::new(),
            levels: Vec::new(),
            n_w: w[0].iter().sum(),
            factors: Factors::default(),
        };
        for (at, &i) in row.iter().enumerate() {
            // The highest level whose unit changes here: every level at or
            // below it starts a unit, the first child of the one above.
            let fresh = match at {
                0 => Some(top),
                _ => (0..=top).rev().find(|&k| id(k, i) != id(k, row[at - 1])),
            };
            for k in fresh.map_or(0..0, |f| 0..f + 1).rev() {
                let first = if k == 0 { at } else { lv[k - 1].id.len() };
                let level = &mut lv[k];
                level.start.push(first);
                level.id.push(id(k, i));
                level.weight.push(if k == top {
                    w[k + 1][i]
                } else {
                    w[k + 1][i] / w[k + 2][i]
                });
            }
            g.x.extend((0..p).map(|l| std(l, d.x[i * p + l])));
            for level in &lv {
                g.z.push(1.0);
                for &c in slopes(level.grouping) {
                    let c = c as usize;
                    let v = match d.re {
                        Some(r) if c >= p => r[i * d.s + c - p],
                        _ => d.x[i * p + c],
                    };
                    g.z.push(std(c, v));
                }
            }
            g.y.push(data.y[i]);
            g.o.push(d.offset.map_or(0.0, |o| o[i]));
            g.a.push(w[0][i] / w[1][i]);
            g.w.push(w[0][i]);
        }
        for k in 0..=top {
            let end = if k == 0 { n } else { lv[k - 1].id.len() };
            lv[k].start.push(end);
        }
        g.levels = lv;
        g.row = row;
        if scaling != SurveyScaling::None {
            g.scale_rows(scaling, &w[1]);
        }
        if spec.family == Family::Gaussian {
            g.factors = Factors::new(&g);
        }
        g
    }

    /// Rescales the row weights `a_i` within each level-2 unit `j` (its
    /// `n_j` rows), as Pfeffermann, Skinner, Holmes, Goldstein & Rasbash
    /// (1998) and Rabe-Hesketh & Skrondal (2006) advise, and Stata's `mixed`
    /// does with `pwscale(size)` and `pwscale(effective)`:
    ///
    /// - size: `a_i ← a_i · n_j / Σ_{i∈j} a_i`, so they sum to `n_j`;
    /// - effective: `a_i ← a_i · Σ_{i∈j} a_i / Σ_{i∈j} a_i²`, so they sum to
    ///   the unit's effective sample size `(Σ a_i)² / Σ a_i²`.
    ///
    /// Both are idempotent. The unconditional row weights and `N_w` follow
    /// from the scaled `a_i` and the level-2 weights `w2` (per caller row),
    /// so the fit is the unscaled fit of weights `a_i·w_j`.
    ///
    /// Pfeffermann, D., Skinner, C. J., Holmes, D. J., Goldstein, H. &
    /// Rasbash, J. (1998). Weighting for unequal selection probabilities in
    /// multilevel models. JRSS B 60(1), 23–40.
    fn scale_rows(&mut self, scaling: SurveyScaling, w2: &[f64]) {
        let start = &self.levels[0].start;
        for j in 0..start.len() - 1 {
            let a = &mut self.a[start[j]..start[j + 1]];
            let sum: f64 = a.iter().sum();
            let factor = match scaling {
                SurveyScaling::Size => a.len() as f64 / sum,
                SurveyScaling::Effective => sum / a.iter().map(|v| v * v).sum::<f64>(),
                SurveyScaling::None => 1.0,
            };
            a.iter_mut().for_each(|v| *v *= factor);
        }
        for ((w, a), &i) in self.w.iter_mut().zip(&self.a).zip(&self.row) {
            *w = a * w2[i];
        }
        self.n_w = self.w.iter().sum();
    }

    /// The number of top-level units.
    pub(crate) fn n_groups(&self) -> usize {
        self.levels.last().map_or(0, |l| l.id.len())
    }

    /// The length of a level-major mode vector: every unit's `q_ℓ` effects.
    pub(crate) fn n_modes(&self) -> usize {
        self.levels.iter().map(|l| l.id.len() * l.q).sum()
    }

    /// The rows of unit `u` of level index `k`.
    pub(crate) fn rows_of(&self, k: usize, u: usize) -> std::ops::Range<usize> {
        let (mut a, mut b) = (u, u + 1);
        for level in self.levels[..=k].iter().rev() {
            (a, b) = (level.start[a], level.start[b]);
        }
        a..b
    }

    /// `U = z_iᵀΛ_ℓ` of row `i` at level index `k` into `u[..q_ℓ]`, `lam`
    /// every block of Λ ([`Layout::lambda`]).
    pub(crate) fn u_row<T: Scalar>(&self, k: usize, i: usize, lam: &[T], u: &mut [T]) {
        let level = &self.levels[k];
        let q = level.q;
        let z = &self.z[i * self.qt + level.z_off..][..q];
        let lam = &lam[level.lam_off..];
        for (c, uc) in u[..q].iter_mut().enumerate() {
            *uc = (c..q).fold(T::ZERO, |s, r| s + lam[r * q + c].scale(z[r]));
        }
    }
}

/// The parameters of the random-effect covariance, `Σ_g = σ²Λ_gΛ_gᵀ` on
/// Gaussian and `Λ_gΛ_gᵀ` on binomial and Poisson, one block per grouping in
/// declaration order, in the LMM kernel's layout: θ is the column-major vech
/// of each lower triangular `q_g × q_g` Λ_g, block after block, on the
/// standardized design. Column 0 of a block belongs to the intercept and is
/// held at 0 (structural) when no term holds it; `Fit::varcorr` leaves that
/// column out.
pub(crate) struct Layout {
    /// The LMM groupings of the model, which own the layout's structural
    /// entries, its pin pass and its maps to the caller's units.
    pub(crate) groupings: LmmGroupings,
}

impl Layout {
    pub(crate) fn new(spec: &ModelSpec, ids: &GroupIds) -> Layout {
        let re = spec.re.as_ref().expect("a survey model has random effects");
        let cols = |s: &[u32]| s.iter().map(|&c| c as usize).collect::<Vec<usize>>();
        let extra: Vec<Vec<usize>> = re.extra_groupings.iter().map(|e| cols(&e.slopes)).collect();
        let groupings = LmmGroupings::from_cluster_spec_ext(
            &sized_as_declared(spec, ids),
            &cols(&re.slopes),
            &extra,
        );
        Layout { groupings }
    }

    pub(crate) fn n_theta(&self) -> usize {
        self.groupings.n_theta()
    }

    /// Where block `b`'s `q_b × q_b` Λ starts in [`Layout::lambda`].
    pub(crate) fn lam_off(&self, b: usize) -> usize {
        (0..b).map(|i| self.groupings.block_q(i).pow(2)).sum()
    }

    /// Λ of `theta`: each block's row-major `q_b × q_b` lower triangle, zero
    /// above the diagonal, in declaration order.
    pub(crate) fn lambda(&self, theta: &[f64]) -> Vec<f64> {
        let gr = &self.groupings;
        let mut lam = vec![0.0; self.lam_off(gr.n_blocks())];
        for b in 0..gr.n_blocks() {
            let (q, off, vs) = (gr.block_q(b), self.lam_off(b), gr.vech_start(b));
            for c in 0..q {
                for r in c..q {
                    lam[off + r * q + c] = theta[vs + vech_at(q, r, c)];
                }
            }
        }
        lam
    }
}

/// The survey fit of `data` (which carries survey weights) on `spec`.
pub(crate) fn fit(data: &Data<'_>, spec: &ModelSpec, opts: &FitOptions) -> Result<Fit, FitError> {
    check(data, spec, opts)?;
    // `validate` refuses a named robust standard error off its own models, and
    // a survey fit has no model standard error to name. It also refuses
    // `nagq > 1` with more than one grouping; `check` applies the survey
    // fit's own node check and cap.
    let ordinary = FitOptions {
        nagq: 1,
        se_type: None,
        ..opts.clone()
    };
    validate(data, spec, None, &ordinary)?;
    if let Some(j) = alias_gate(&data.design).iter().position(|&a| a) {
        return Err(FitError::Shape(ErrorMessage::at_column(
            "survey_weights: design column ".into(),
            j,
            " is aliased on earlier columns; a survey fit does not drop it, so remove it \
             before the fit",
        )));
    }
    // The start: the ordinary ML fit of the same model without the weights.
    // Only its β, covariance and σ̂² are read, so it computes no SEs: no
    // coefficient SEs, and the cheap Rx covariance instead of the Hessian. It
    // runs on one core, as the rest of a survey fit does.
    let mut plain = *data;
    plain.design.survey = None;
    // The ordinary fit refuses `nagq > 1` with more than one grouping, so a
    // nested start is a Laplace fit; the search keeps the caller's `nagq`.
    // An automatic `nagq` starts from the Laplace fit too.
    let nested = spec
        .re
        .as_ref()
        .is_some_and(|re| !re.extra_groupings.is_empty());
    let start_opts = FitOptions {
        nagq: if nested || opts.nagq == 0 {
            1
        } else {
            opts.nagq
        },
        reml: Some(false),
        se_type: None,
        se_for: SeFor::Only(Vec::new()),
        wald_se: WaldSe::Rx,
        weight_power: None,
        satterthwaite: false,
        condvar: false,
        max_cores: std::num::NonZeroUsize::new(1),
        ..opts.clone()
    };
    let start = fit_checked(&plain, spec, None, &start_opts)?;
    let lay = Layout::new(spec, data.design.ids.expect("validated: ids"));
    let map = column_scaling(data, spec);
    let g = Groups::new(data, spec, &map);
    debug_assert!(
        g.levels
            .iter()
            .all(|l| l.q == lay.groupings.block_q(l.grouping)
                && l.lam_off == lay.lam_off(l.grouping)),
        "the groups and the layout size the blocks alike"
    );
    match spec.family {
        Family::Gaussian => Ok(gaussian_fit(data, spec, &g, &lay, &map, &start, opts)),
        _ => {
            // Automatic `nagq`: the largest node count up to the cap, Laplace
            // with a note past it.
            let q = random_effect_count(spec);
            let over_cap = opts.nagq == 0 && q > crate::consts::MAX_AGQ_Q;
            let nagq = match opts.nagq {
                0 if over_cap => 1,
                0 => crate::consts::SURVEY_AUTO_NAGQ,
                n => n,
            };
            if start
                .diagnostics
                .notes
                .iter()
                .any(|n| matches!(n, Note::Separated))
            {
                return Ok(separated_fit(data, spec, &g, &lay, &map, &start, nagq));
            }
            let mut fit = count_fit(data, spec, &g, &lay, &map, &start, nagq, opts);
            if over_cap {
                fit.diagnostics.notes.push(Note::SurveyAgqNotUsed {
                    random_effects: q as u32,
                });
            }
            Ok(fit)
        }
    }
}

/// The column standardization of `data` on `spec`, as `fit_on` computes it
/// for a design without prior weights: the search runs on `x̃`, so
/// `PIN_THETA`, `RHO_END` and `THETA_HI` act on θ of a unit-scale design
/// whatever the caller's units.
fn column_scaling(data: &Data<'_>, spec: &ModelSpec) -> ColumnScaling {
    let d = &data.design;
    let mut map = ColumnScaling::with_re_slopes(
        d.p,
        re_slope_columns(spec).filter(|&c| c < d.p),
        re_uncentered_columns(spec).filter(|&c| c < d.p),
    );
    map.compute(d.x, d.n, d.p, None, true);
    map.compute_re_only(d.re.unwrap_or(&[]), d.n, d.s, None);
    map
}

/// The Gaussian survey fit: BOBYQA over θ, β and σ² profiled out.
fn gaussian_fit(
    data: &Data<'_>,
    spec: &ModelSpec,
    g: &Groups,
    lay: &Layout,
    map: &ColumnScaling,
    start: &Fit,
    opts: &FitOptions,
) -> Fit {
    let mut theta = start_theta(start, lay, start.dispersion(), map);
    let div = search_div(g);
    let mut objective = |th: &[f64]| gaussian_terms(g, lay, th).neg2ll / div;
    let n_free = lay.groupings.n_free_theta();
    let mut config = Config::new(n_free);
    config.rho_begin = RHO_BEGIN;
    config.rho_end = RHO_END;
    config.npt = theta_npt(n_free);
    apply_shipped_schedule(&mut config, n_free);
    let outcome = search(lay, config, &mut theta, &mut objective, &opts.stop);
    let pinned = if matches!(outcome.status, Status::Converged | Status::MaxFunReached) {
        pin_pass(lay, &mut theta, outcome.f, objective)
    } else {
        0
    };
    let prof = gaussian_terms(g, lay, &theta);
    let mut out = vec![0.0; g.n_groups()];
    gaussian_terms_at(g, &lay.lambda(&theta), &prof.beta, prof.sigma2, &mut out);
    let modes = gaussian_ranef(g, lay, &theta, &prof.beta);
    let end = Endpoint {
        loglik: out.iter().sum(),
        theta: theta.clone(),
        beta: prof.beta,
        dispersion: prof.sigma2,
        modes,
        pinned,
        status: outcome.status,
        n_eval: outcome.n_eval,
    };
    let mut fit = assemble(
        data,
        spec,
        g,
        lay,
        map,
        end,
        Objective::MaximumLikelihood,
        start.ranef_levels(),
    );
    let (sw, estimate) = fit_sandwich(
        &fit,
        g,
        lay,
        map,
        &theta,
        Family::Gaussian,
        1,
        Vec::new(),
        &opts.stop,
    );
    apply_sandwich(&mut fit, sw, estimate, &opts.se_for);
    fit
}

/// The binomial or Poisson survey fit at `nagq` nodes: BOBYQA over `(θ, β)`
/// configured as the GLMM's joint route, with β searched in that route's
/// coordinates `β̃ = Lᵀβ` (`BetaScale`, here on the level-1 weights).
#[allow(clippy::too_many_arguments)]
fn count_fit(
    data: &Data<'_>,
    spec: &ModelSpec,
    g: &Groups,
    lay: &Layout,
    map: &ColumnScaling,
    start: &Fit,
    nagq: u8,
    opts: &FitOptions,
) -> Fit {
    let (n, p, n_theta) = (g.y.len(), g.p, lay.n_theta());
    let mut scale = BetaScale::new(p, n_theta + p);
    scale.set(MatRef::from_row_major_slice(&g.x, n, p), &g.w, n);
    let mut params = start_theta(start, lay, 1.0, map);
    let mut beta = start.beta().to_vec();
    map.beta_to_internal(&mut beta);
    scale.to_search(&mut beta);
    // A start fit with no endpoint has NaN β; start that search at 0, as
    // `start_theta` does for θ.
    for b in &mut beta {
        if !b.is_finite() {
            *b = 0.0;
        }
    }
    params.extend(beta);
    let (mut modes, mut out) = (vec![0.0; g.n_modes()], vec![0.0; g.n_groups()]);
    let div = search_div(g);
    let mut work = CountWork::new(g, lay, spec.family, nagq);
    // Each call starts the groups' mode searches at the previous call's modes.
    let mut objective = |pt: &[f64]| {
        let (th, be) = scale.caller_point(pt, n_theta, p).split_at(n_theta);
        if count_terms(g, &mut work, &lay.lambda(th), be, &mut modes, &mut out) {
            -2.0 * out.iter().sum::<f64>() / div
        } else {
            f64::INFINITY
        }
    };
    let n_search = lay.groupings.n_free_theta() + p;
    let mut config = Config::new(n_search);
    config.rho_begin = GLMM_RHO_BEGIN;
    config.rho_end = GLMM_RHO_END;
    apply_shipped_schedule(&mut config, n_search);
    let outcome = search(lay, config, &mut params, &mut objective, &opts.stop);
    let pinned = if matches!(outcome.status, Status::Converged | Status::MaxFunReached) {
        let (th, bt) = params.split_at_mut(n_theta);
        let bt = bt.to_vec();
        pin_pass(lay, th, outcome.f, |t: &[f64]| {
            objective(&[t, &bt].concat())
        })
    } else {
        0
    };
    // The terms and modes at the endpoint.
    objective(&params);
    let beta = scale.caller_point(&params, n_theta, p)[n_theta..].to_vec();
    let theta = params[..n_theta].to_vec();
    let lam = lay.lambda(&theta);
    let mut b = vec![0.0; modes.len()];
    let mut at = 0;
    for lv in &g.levels {
        let (q, lam) = (lv.q, &lam[lv.lam_off..]);
        let len = lv.id.len() * q;
        let (bl, vl) = (&mut b[at..at + len], &modes[at..at + len]);
        for (bj, vj) in bl.chunks_exact_mut(q).zip(vl.chunks_exact(q)) {
            for (r, br) in bj.iter_mut().enumerate() {
                *br = (0..=r).map(|k| lam[r * q + k] * vj[k]).sum();
            }
        }
        at += len;
    }
    let end = Endpoint {
        loglik: out.iter().sum(),
        theta: theta.clone(),
        beta,
        dispersion: 1.0,
        modes: b,
        pinned,
        status: outcome.status,
        n_eval: outcome.n_eval,
    };
    let mut fit = assemble(
        data,
        spec,
        g,
        lay,
        map,
        end,
        glmm_objective(nagq),
        start.ranef_levels(),
    );
    let (sw, estimate) = fit_sandwich(
        &fit,
        g,
        lay,
        map,
        &theta,
        spec.family,
        nagq,
        modes,
        &opts.stop,
    );
    apply_sandwich(&mut fit, sw, estimate, &opts.se_for);
    fit
}

/// The survey fit when its start, the unweighted fit, stopped on separation.
/// Positive weights do not change which rows a direction separates, so the
/// pseudo-likelihood has no finite maximum either and the search does not
/// run. Reported as the ordinary GLMM reports separation
/// (`glmm::separated_fit`): not converged, the start's `beta` kept, every
/// other estimate NaN, and [`Note::Separated`].
fn separated_fit(
    data: &Data<'_>,
    spec: &ModelSpec,
    g: &Groups,
    lay: &Layout,
    map: &ColumnScaling,
    start: &Fit,
    nagq: u8,
) -> Fit {
    let end = Endpoint {
        theta: vec![f64::NAN; lay.groupings.n_free_theta()],
        beta: vec![f64::NAN; g.p],
        dispersion: 1.0,
        loglik: f64::NAN,
        modes: Vec::new(),
        pinned: 0,
        status: Status::MaxFunReached,
        n_eval: 0,
    };
    let mut fit = assemble(
        data,
        spec,
        g,
        lay,
        map,
        end,
        glmm_objective(nagq),
        start.ranef_levels(),
    );
    fit.beta = start.beta().to_vec();
    fit.diagnostics.stop = Some(StopReason::IrlsDiverged);
    fit.diagnostics.notes.push(Note::Separated);
    fit
}

/// The LMM's pin pass at the search's endpoint `theta` (`lmm::pin_endpoint`:
/// sign fix, every diagonal at or below `PIN_THETA` set to exactly 0, the
/// canonical fold), then its incumbent check (`lmm::pin_kept`) against the
/// search's best `best` on `objective`. A pin that leaves the objective not
/// finite or above the check's slack is undone: `theta` goes back to the
/// sign-fixed search endpoint and nothing is pinned. Returns the pin mask,
/// bit `k` for the `k`-th entry of `LmmGroupings::diagonal_theta`.
fn pin_pass(
    lay: &Layout,
    theta: &mut [f64],
    best: f64,
    mut objective: impl FnMut(&[f64]) -> f64,
) -> u64 {
    let gr = &lay.groupings;
    let mut endpoint = theta.to_vec();
    fix_column_signs(gr, &mut endpoint);
    gr.zero_structural(&mut endpoint);
    let (pinned, mask) = pin_endpoint(gr, theta, None);
    if pinned && !pin_kept(objective(theta), best) {
        theta.copy_from_slice(&endpoint);
        return 0;
    }
    mask
}

/// BOBYQA with `config` from `x = [θ | β̃]` (cold radii: the unweighted
/// optimum is only a start; β̃ empty on Gaussian), θ in the LMM's box
/// `[−THETA_HI, THETA_HI]` and β̃ unbounded, on `objective` (`+∞` where it is
/// not finite), with the layout's structural entries held at 0. `x` ends at
/// the endpoint.
fn search(
    lay: &Layout,
    config: Config,
    x: &mut [f64],
    mut objective: impl FnMut(&[f64]) -> f64,
    stop: &StopFlag,
) -> Outcome {
    let n_theta = lay.n_theta();
    let n_search = lay.groupings.n_free_theta() + x.len() - n_theta;
    let mut solver = Bobyqa::new(n_search, config).expect("BOBYQA config is valid by construction");
    let mut lower = vec![-THETA_HI; n_theta];
    let mut upper = vec![THETA_HI; n_theta];
    lower.resize(x.len(), f64::NEG_INFINITY);
    upper.resize(x.len(), f64::INFINITY);
    let mut obj = ValueFn(|th: &[f64], _: f64| {
        let v = objective(th);
        if v.is_finite() {
            v
        } else {
            f64::INFINITY
        }
    });
    bobyqa_minimize(
        &mut solver,
        &mut obj,
        x,
        &lower,
        &upper,
        lay.groupings.structural_theta(),
        stop,
    )
}

/// The divisor of the search's objective: the mean level-1 weight `N_w / n`
/// to the nearest power of two, so the division is exact. Unlike
/// `GlmmWorkspace::search_div` it is not capped at 1: survey weights scale the
/// whole objective, and BOBYQA's stopping tests and `pin_kept`'s absolute
/// slack are sized for unit weights. Weights times a power of two then give
/// the same searched objective bit for bit, and the same pins.
fn search_div(g: &Groups) -> f64 {
    (g.n_w / g.y.len() as f64).log2().round().exp2()
}

/// The search's θ start from the ordinary fit `start`: [`theta_of_cov`] of
/// each grouping's `varcorr(g) / scale` under the trace floor, so a pivot at
/// rounding level leaves its column 0 and a singular start starts at 0,
/// inside the box; a value that is not finite (a start fit with no endpoint)
/// starts at 0 too.
fn start_theta(start: &Fit, lay: &Layout, scale: f64, map: &ColumnScaling) -> Vec<f64> {
    let sig: Vec<Vec<f64>> = (0..lay.groupings.n_blocks())
        .map(|b| start.varcorr(b).iter().map(|v| v / scale).collect())
        .collect();
    let mut theta = theta_of_cov(&sig, lay, map, |_| PivotFloor::Trace);
    for t in &mut theta {
        *t = if t.is_finite() {
            t.clamp(-THETA_HI, THETA_HI)
        } else {
            0.0
        };
    }
    theta
}

/// θ on the standardized design of `sig`, each grouping's random-effect
/// covariance of the reported columns in the caller's units divided by the
/// fit's scale (lower triangle read, row-major `qr × qr`, declaration
/// order): each block's lower factor (`lmm::re_map::semidef_lower_chol`
/// under `floor(block)`), mapped onto the standardized design
/// (`LmmGroupings::theta_caller_to_design`), structural entries 0.
fn theta_of_cov(
    sig: &[Vec<f64>],
    lay: &Layout,
    map: &ColumnScaling,
    floor: impl Fn(usize) -> PivotFloor,
) -> Vec<f64> {
    let gr = &lay.groupings;
    let mut theta = vec![0.0; lay.n_theta()];
    for (b, sig) in sig.iter().enumerate() {
        let (q, vs) = (gr.block_q(b), gr.vech_start(b));
        // `varcorr(b)` covers the reported columns, which skip a hidden column 0.
        let h = usize::from(gr.hidden[b]);
        let qr = q - h;
        let mut lr = vec![0.0_f64; qr * qr];
        semidef_lower_chol(sig, qr, &mut lr, floor(b));
        let mut l = vec![0.0_f64; q * q];
        for r in 0..qr {
            for c in 0..=r {
                l[(r + h) * q + c + h] = lr[r * qr + c];
            }
        }
        for c in 0..q {
            for r in c..q {
                theta[vs + vech_at(q, r, c)] = l[r * q + c];
            }
        }
    }
    let mut scratch = vec![0.0; lay.groupings.re_map_scratch_len()];
    lay.groupings
        .theta_caller_to_design(&mut theta, &mut scratch, map);
    lay.groupings.zero_structural(&mut theta);
    theta
}

/// The coordinates of the sandwich on a survey fit: `ψ̂`, each coordinate's
/// kind, which are held, and the grouping and index in `Fit::varcorr[g]` of
/// each Σ coordinate. `theta` is the fit's endpoint on the standardized
/// design.
pub(crate) struct Psi {
    pub(crate) hat: Vec<f64>,
    pub(crate) kinds: Vec<ParamKind>,
    pub(crate) held: Vec<bool>,
    /// The size below which a β's finite-difference step stops shrinking
    /// with `|β̂_k|` (`sandwich::steps`), one per β: `σ̂/rms(x_k)` (σ̂ = 1 on
    /// binomial and Poisson), the change in `β_k` that moves `x_kβ_k` by
    /// about one residual SD on Gaussian or one unit of η on the counts,
    /// whatever the units of `y` and `x_k`. A column the standardization
    /// leaves as it is (the intercept, a 0/1 column) takes `rms(x_k) = 1`.
    pub(crate) beta_unit: Vec<f64>,
    at: Vec<(usize, usize)>,
    /// The rank of each grouping's Σ in the fit, which every evaluation's
    /// factor keeps.
    rank: Vec<usize>,
}

impl Psi {
    pub(crate) fn new(fit: &Fit, lay: &Layout, map: &ColumnScaling, theta: &[f64]) -> Psi {
        let gr = &lay.groupings;
        let p = fit.beta.len();
        let (mut hat, mut kinds, mut at) = (fit.beta.clone(), vec![ParamKind::Beta; p], vec![]);
        for b in 0..gr.n_blocks() {
            let (q, vs) = (gr.block_q(b), gr.vech_start(b));
            let h = usize::from(gr.hidden[b]);
            let qr = q - h;
            for c in 0..qr {
                for r in c..qr {
                    if !gr
                        .structural_theta()
                        .contains(&(vs + vech_at(q, r + h, c + h)))
                    {
                        hat.push(fit.varcorr[b][vech_at(qr, r, c)]);
                        kinds.push(if r == c {
                            ParamKind::Var(b, r)
                        } else {
                            ParamKind::Cov(b, r, c)
                        });
                        at.push((b, vech_at(qr, r, c)));
                    }
                }
            }
        }
        if fit.objective == Objective::MaximumLikelihood {
            hat.push(fit.dispersion);
            kinds.push(ParamKind::Sigma2);
        }
        // The caller's Λ of each grouping: a zero diagonal is a pin. Under an
        // all-zero row its variance is 0; under a non-zero entry of its row
        // it is a correlation at ±1 with a positive variance, which holds all
        // of that grouping's Σ.
        let lam = lay.lambda(&gr.theta_to_caller_vec(theta, true, map).0);
        let mut zero: Vec<Vec<bool>> = Vec::new();
        let mut all = vec![false; gr.n_blocks()];
        let mut rank = Vec::new();
        for (b, all) in all.iter_mut().enumerate() {
            let (q, off) = (gr.block_q(b), lay.lam_off(b));
            let h = usize::from(gr.hidden[b]);
            let qr = q - h;
            let lam = |r: usize, c: usize| lam[off + (r + h) * q + c + h];
            let mut z = vec![false; qr];
            for d in (0..qr).filter(|&d| lam(d, d) == 0.0) {
                if (0..d).all(|c| lam(d, c) == 0.0) {
                    z[d] = true;
                } else {
                    *all = true;
                }
            }
            zero.push(z);
            rank.push((0..qr).filter(|&d| lam(d, d) != 0.0).count());
        }
        let mut held: Vec<bool> = kinds
            .iter()
            .map(|kind| match *kind {
                ParamKind::Var(b, r) => all[b] || zero[b][r],
                ParamKind::Cov(b, r, c) => all[b] || zero[b][r] || zero[b][c],
                _ => false,
            })
            .collect();
        // When the free part of a grouping's Σ is not positive definite,
        // every entry of that Σ is held: no entry can then move both ways
        // inside the positive-definite set.
        let sigma2_ok = kinds
            .iter()
            .zip(&hat)
            .all(|(kind, &v)| *kind != ParamKind::Sigma2 || v > 0.0);
        for b in 0..gr.n_blocks() {
            if !(sigma2_ok && block_valid(b, &hat, &held, &kinds)) {
                for (h, kind) in held.iter_mut().zip(&kinds) {
                    *h |= matches!(*kind, ParamKind::Var(g, _) | ParamKind::Cov(g, ..) if g == b);
                }
            }
        }
        // `scale(k)·√(1 + shift(k)²)` is the root mean square of column k:
        // a step in the caller's β_k holds the intercept, so it moves η by
        // `x_ik·h`, not by `(x_ik − m_k)·h`.
        let beta_unit = (0..p)
            .map(|k| fit.dispersion.sqrt() / (map.scale(k) * map.shift(k).hypot(1.0)))
            .collect();
        Psi {
            hat,
            kinds,
            held,
            beta_unit,
            at,
            rank,
        }
    }

    /// The kernel's point of `psi`: θ̃ and β̃ on the standardized design, and
    /// σ² (1 on binomial and Poisson). Each grouping's Λ is the factor of
    /// `Σ/σ²` on Gaussian and of `Σ` on the counts.
    pub(crate) fn to_kernel(
        &self,
        psi: &[f64],
        lay: &Layout,
        map: &ColumnScaling,
    ) -> (Vec<f64>, Vec<f64>, f64) {
        let gr = &lay.groupings;
        let p = self.kinds.iter().filter(|k| **k == ParamKind::Beta).count();
        let mut beta = psi[..p].to_vec();
        map.beta_to_internal(&mut beta);
        let s2 = match self.kinds.last() {
            Some(ParamKind::Sigma2) => psi[psi.len() - 1],
            _ => 1.0,
        };
        let qr: Vec<usize> = (0..gr.n_blocks())
            .map(|b| gr.block_q(b) - usize::from(gr.hidden[b]))
            .collect();
        let mut vech: Vec<Vec<f64>> = qr.iter().map(|&q| vec![0.0; q * (q + 1) / 2]).collect();
        for (k, &(b, i)) in self.at.iter().enumerate() {
            vech[b][i] = psi[p + k] / s2;
        }
        let sig: Vec<Vec<f64>> = qr
            .iter()
            .zip(&vech)
            .map(|(&qr, vech)| {
                let mut sig = vec![0.0; qr * qr];
                for c in 0..qr {
                    for r in c..qr {
                        sig[r * qr + c] = vech[vech_at(qr, r, c)];
                    }
                }
                sig
            })
            .collect();
        let floor = |b: usize| PivotFloor::Column {
            max_rank: self.rank[b],
        };
        (theta_of_cov(&sig, lay, map, floor), beta, s2)
    }
}

/// [`Psi::to_kernel`] over any scalar: `ψ` to the kernel's Λ̃ (every
/// grouping's row-major `q × q` block, as [`Layout::lambda`] lays them out),
/// β̃ and σ², with the derivatives a dual `ψ` carries. Both maps are linear
/// in Σ and in β, so each grouping's `Σ̃ = N⁻¹ΣN⁻ᵀ` (Σ divided by σ² on
/// Gaussian) and `β̃ = Bβ` take `f64` coefficients, and its Λ̃ is Σ̃'s
/// Cholesky factor with the pivot pattern of the `f64` route's factor at
/// `ψ̂`: the columns it dropped stay zero in every lane. That is exact,
/// because a held variance stays at 0 in every free direction, so its pivot
/// stays at 0. When all of a grouping's Σ is held, its Λ̃ is the `f64`
/// factor at `ψ̂`, divided by the dual σ on Gaussian.
pub(crate) struct KernelMap {
    p: usize,
    /// Each grouping's block width and offset in [`Layout::lambda`].
    q: Vec<usize>,
    off: Vec<usize>,
    /// Each grouping's `N⁻¹`, row-major `q × q`: Λ̃ = N⁻¹Λ before the refactor.
    n_inv: Vec<Vec<f64>>,
    /// `B`, row-major `p × p`.
    b: Vec<f64>,
    /// Each grouping's zero diagonals of the `f64` route's Λ̃ at `ψ̂`.
    dropped: Vec<Vec<bool>>,
    /// `σ̂·Λ̃(ψ̂)` of each grouping whose Σ is all held.
    constant: Vec<Option<Vec<f64>>>,
    /// The grouping and the entry `(r, c)` of its Λ block that each Σ
    /// coordinate of ψ sets, in ψ's order.
    cells: Vec<(usize, usize, usize)>,
}

impl KernelMap {
    /// The map of `psi` (whose `held` is final), at `psi.hat`.
    pub(crate) fn new(psi: &Psi, lay: &Layout, map: &ColumnScaling) -> KernelMap {
        let gr = &lay.groupings;
        let p = psi.kinds.iter().filter(|k| **k == ParamKind::Beta).count();
        let nb = gr.n_blocks();
        let q: Vec<usize> = (0..nb).map(|g| gr.block_q(g)).collect();
        let off: Vec<usize> = (0..nb).map(|g| lay.lam_off(g)).collect();
        let n_inv = (0..nb)
            .map(|g| {
                let q = q[g];
                let mut nv: Vec<f64> = (0..q * q)
                    .map(|i| f64::from(u8::from(i % (q + 1) == 0)))
                    .collect();
                gr.kernel_rows_to_caller(g, q, q, &mut nv, map);
                let n = Mat::from_fn(q, q, |r, c| nv[r * q + c]);
                let inv =
                    crate::inference::cr2::solve(n.as_ref(), Mat::<f64>::identity(q, q).as_ref());
                (0..q * q).map(|i| inv[(i / q, i % q)]).collect()
            })
            .collect();
        let mut b = vec![0.0; p * p];
        for l in 0..p {
            let mut e = vec![0.0; p];
            e[l] = 1.0;
            map.beta_to_internal(&mut e);
            for (k, v) in e.into_iter().enumerate() {
                b[k * p + l] = v;
            }
        }
        let (theta, _, s2) = psi.to_kernel(&psi.hat, lay, map);
        let lam = lay.lambda(&theta);
        let constant = (0..nb)
            .map(|g| {
                let all_held = psi.kinds.iter().zip(&psi.held).all(|(k, &h)| {
                    h || !matches!(*k, ParamKind::Var(b, _) | ParamKind::Cov(b, ..) if b == g)
                });
                let block = &lam[off[g]..off[g] + q[g] * q[g]];
                all_held.then(|| block.iter().map(|v| v * s2.sqrt()).collect())
            })
            .collect();
        let cells = psi
            .at
            .iter()
            .map(|&(g, i)| {
                let h = usize::from(gr.hidden[g]);
                let qr = q[g] - h;
                (0..qr)
                    .flat_map(|c| (c..qr).map(move |r| (r + h, c + h)))
                    .find(|&(r, c)| vech_at(qr, r - h, c - h) == i)
                    .map(|(r, c)| (g, r, c))
                    .expect("a vech index of the reported block")
            })
            .collect();
        let dropped = (0..nb)
            .map(|g| {
                (0..q[g])
                    .map(|d| lam[off[g] + d * q[g] + d] == 0.0)
                    .collect()
            })
            .collect();
        KernelMap {
            p,
            q,
            off,
            cells,
            n_inv,
            b,
            dropped,
            constant,
        }
    }

    /// Λ̃, β̃ and σ² at `x` (laid out as `psi.hat`); `None` when a kept pivot
    /// is not positive.
    pub(crate) fn at<T: Scalar>(&self, psi: &Psi, x: &[T]) -> Option<(Vec<T>, Vec<T>, T)> {
        let p = self.p;
        let beta = (0..p)
            .map(|k| (0..p).fold(T::ZERO, |s, l| s + x[l].scale(self.b[k * p + l])))
            .collect();
        let s2 = match psi.kinds.last() {
            Some(ParamKind::Sigma2) => x[x.len() - 1],
            _ => T::ONE,
        };
        let total = self
            .off
            .last()
            .map_or(0, |o| o + self.q[self.q.len() - 1].pow(2));
        let mut lam = vec![T::ZERO; total];
        for (g, (&q, &off)) in self.q.iter().zip(&self.off).enumerate() {
            let block = &mut lam[off..off + q * q];
            if let Some(c) = &self.constant[g] {
                let sd = s2.sqrt();
                for (l, &v) in block.iter_mut().zip(c) {
                    *l = T::from_f64(v) / sd;
                }
                continue;
            }
            // Σ/σ² of the reported columns, placed after the hidden ones.
            let mut sig = vec![T::ZERO; q * q];
            for (k, &(_, r, c)) in self.cells.iter().enumerate().filter(|(_, c)| c.0 == g) {
                let v = x[p + k] / s2;
                sig[r * q + c] = v;
                sig[c * q + r] = v;
            }
            // Σ̃ = N⁻¹ Σ N⁻ᵀ.
            let n_inv = &self.n_inv[g];
            let ns: Vec<T> = (0..q * q)
                .map(|i| {
                    (0..q).fold(T::ZERO, |s, k| {
                        s + sig[k * q + i % q].scale(n_inv[(i / q) * q + k])
                    })
                })
                .collect();
            let st: Vec<T> = (0..q * q)
                .map(|i| {
                    (0..q).fold(T::ZERO, |s, k| {
                        s + ns[(i / q) * q + k].scale(n_inv[(i % q) * q + k])
                    })
                })
                .collect();
            if !pattern_chol(&st, q, &self.dropped[g], block) {
                return None;
            }
        }
        Some((lam, beta, s2))
    }

    /// Whether `lam` and `beta`, the value parts of [`KernelMap::at`] at
    /// `x`, are the `f64` route's ([`Psi::to_kernel`]) there, in the EXACT
    /// class: β̃ (linear in β) within 1e-10 of `max(|β̃_k|, 1)`, and each
    /// grouping's Λ̃ within `10·ε·κ` of its `max |Λ̃|`, rounded up to 1, 2 or
    /// 5 times a power of ten and never below 1e-10. `κ = (max L_ii / min
    /// L_ii)²` over the block's kept pivots of the `f64` factor estimates the
    /// condition number of its Σ̃: the two routes factor Σ̃ in different
    /// orders of operations, and a small pivot carries their rounding
    /// magnified by κ (a stress fit with pivots 0.30 and 4.8e-8 differs by
    /// 1.4e-7 of `max |Λ̃|`).
    pub(crate) fn matches(
        &self,
        psi: &Psi,
        lay: &Layout,
        map: &ColumnScaling,
        x: &[f64],
        lam: &[f64],
        beta: &[f64],
    ) -> bool {
        const EXACT: f64 = 1e-10;
        let (theta, want_beta, _) = psi.to_kernel(x, lay, map);
        let want = lay.lambda(&theta);
        let block_ok = |q: usize, off: usize| {
            let (want, lam) = (&want[off..off + q * q], &lam[off..off + q * q]);
            let pivots = (0..q).map(|d| want[d * q + d].abs()).filter(|&d| d > 0.0);
            let (lo, hi) = pivots.fold((f64::INFINITY, 0.0_f64), |(lo, hi), d| {
                (lo.min(d), hi.max(d))
            });
            let kappa = if hi > 0.0 { (hi / lo).powi(2) } else { 1.0 };
            let raw = 10.0 * f64::EPSILON * kappa;
            let decade = 10f64.powf(raw.log10().floor());
            let rounded = [1.0, 2.0, 5.0, 10.0]
                .iter()
                .map(|m| m * decade)
                .find(|&b| b >= raw)
                .unwrap_or(raw);
            let lam_band = EXACT.max(rounded);
            let lam_scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            want.iter()
                .zip(lam)
                .all(|(a, b)| (a - b).abs() <= lam_band * lam_scale)
        };
        let beta_scale = want_beta.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        self.q
            .iter()
            .zip(&self.off)
            .all(|(&q, &off)| block_ok(q, off))
            && want_beta
                .iter()
                .zip(beta)
                .all(|(a, b)| (a - b).abs() <= EXACT * beta_scale)
    }
}

/// The lower Cholesky factor of the row-major `q × q` `sig` into `l`, with
/// the columns `dropped` names skipped: they stay zero in every lane and
/// their pivots are not formed. False when a kept pivot is not positive or
/// not finite.
pub(crate) fn pattern_chol<T: Scalar>(sig: &[T], q: usize, dropped: &[bool], l: &mut [T]) -> bool {
    l.fill(T::ZERO);
    for c in (0..q).filter(|&c| !dropped[c]) {
        let d = (0..c).fold(sig[c * q + c], |s, k| s - l[c * q + k] * l[c * q + k]);
        if !(d.value().is_finite() && d.value() > 0.0) {
            return false;
        }
        let lcc = d.sqrt();
        l[c * q + c] = lcc;
        for r in c + 1..q {
            l[r * q + c] =
                (0..c).fold(sig[r * q + c], |s, k| s - l[r * q + k] * l[c * q + k]) / lcc;
        }
    }
    true
}

/// The survey terms of `g` on `family` at `nagq` nodes as a function of
/// `ψ`. On `f64` (the finite differences) through [`Psi::to_kernel`]; on a
/// dual scalar (the exact pass) through [`KernelMap`], after checking that
/// the two maps agree at the point. On binomial and Poisson every evaluation
/// starts the mode searches at `modes` (`q` per group), so a term does not
/// depend on the order of the evaluations.
pub(crate) struct KernelTerms<'a> {
    g: &'a Groups,
    lay: &'a Layout,
    map: &'a ColumnScaling,
    psi: &'a Psi,
    kmap: KernelMap,
    family: Family,
    modes: Vec<f64>,
    v: Vec<f64>,
    work: CountWork,
    /// Once set, every evaluation fails, which ends the sandwich's passes.
    stop: StopFlag,
}

impl<'a> KernelTerms<'a> {
    pub(crate) fn new(
        g: &'a Groups,
        lay: &'a Layout,
        map: &'a ColumnScaling,
        psi: &'a Psi,
        family: Family,
        nagq: u8,
        modes: Vec<f64>,
    ) -> KernelTerms<'a> {
        KernelTerms {
            g,
            lay,
            map,
            psi,
            kmap: KernelMap::new(psi, lay, map),
            family,
            v: modes.clone(),
            modes,
            work: CountWork::new(g, lay, family, nagq),
            stop: None,
        }
    }
}

impl Terms for KernelTerms<'_> {
    fn eval<T: Scalar>(&mut self, psi: &[T], out: &mut [T]) -> bool {
        if stopped(&self.stop) {
            return false;
        }
        let gaussian = self.family == Family::Gaussian;
        if let (Some(at), Some(out)) = (T::as_f64s(psi), T::as_f64s_mut(out)) {
            let (th, be, s2) = self.psi.to_kernel(at, self.lay, self.map);
            let lam = self.lay.lambda(&th);
            if gaussian {
                gaussian_terms_at(self.g, &lam, &be, s2, out);
                return out.iter().all(|t| t.is_finite());
            }
            self.v.copy_from_slice(&self.modes);
            return count_terms(self.g, &mut self.work, &lam, &be, &mut self.v, out);
        }
        let Some((lam, beta, s2)) = self.kmap.at(self.psi, psi) else {
            return false;
        };
        let value = |v: &[T]| v.iter().map(|t| t.value()).collect::<Vec<f64>>();
        if !self.kmap.matches(
            self.psi,
            self.lay,
            self.map,
            &value(psi),
            &value(&lam),
            &value(&beta),
        ) {
            return false;
        }
        if gaussian {
            gaussian_terms_at(self.g, &lam, &beta, s2, out);
            return out.iter().all(|t| t.value().is_finite());
        }
        self.v.copy_from_slice(&self.modes);
        count_terms_dual(
            self.g,
            &mut self.work,
            &lam,
            &beta,
            &mut self.v,
            out,
            LIFT_STEPS,
        )
    }
}

/// The sandwich of `fit`, a survey fit of `g` on `family` at `nagq` nodes
/// with endpoint `theta` on the standardized design and modes `modes`
/// (empty on Gaussian), and the estimates `ψ̂` it is taken at. All NaN when
/// the fit has no endpoint or was stopped.
#[allow(clippy::too_many_arguments)]
fn fit_sandwich(
    fit: &Fit,
    g: &Groups,
    lay: &Layout,
    map: &ColumnScaling,
    theta: &[f64],
    family: Family,
    nagq: u8,
    modes: Vec<f64>,
    stop: &StopFlag,
) -> (Sandwich, Vec<f64>) {
    let psi = Psi::new(fit, lay, map, theta);
    if !fit.loglik.is_finite() || stopped(stop) {
        let k = psi.hat.len();
        let sw = Sandwich {
            v: vec![f64::NAN; k * k],
            kinds: psi.kinds.clone(),
            information_pd: true,
        };
        return (sw, psi.hat);
    }
    let mut terms = KernelTerms::new(g, lay, map, &psi, family, nagq, modes);
    terms.stop.clone_from(stop);
    let sw = sandwich(
        &mut terms,
        &psi.hat,
        &psi.held,
        &psi.kinds,
        &psi.beta_unit,
        g.n_groups(),
    );
    (sw, psi.hat)
}

/// `sw` on `fit`: its β block is `Fit::vcov` and its diagonal there `Fit::se`
/// (NaN outside `se_for`, as on every other fit), and the whole of it
/// `SurveyInfo::vcov`, whose coordinates take the values `estimate`.
pub(crate) fn apply_sandwich(fit: &mut Fit, sw: Sandwich, estimate: Vec<f64>, se_for: &SeFor) {
    let (p, k) = (fit.beta.len(), sw.kinds.len());
    let on = se_for.columns(p);
    let sel = |a: usize| on.contains(&(a as u32));
    for a in 0..p {
        fit.se[a] = if sel(a) {
            sw.v[a * k + a].sqrt()
        } else {
            f64::NAN
        };
        for b in 0..p {
            fit.vcov[a * p + b] = if sel(a) && sel(b) {
                sw.v[a * k + b]
            } else {
                f64::NAN
            };
        }
    }
    if !sw.information_pd {
        fit.diagnostics.notes.push(Note::SandwichInformationNotPd);
    }
    if let Some(info) = fit.survey.as_mut() {
        info.vcov = sw.v;
        info.estimate = estimate;
        info.names = names(&sw.kinds);
        info.kinds = sw.kinds;
    }
}

/// A survey search's endpoint on the standardized design (θ, β and the
/// modes in its coordinates), which [`assemble`] turns into a `Fit`.
struct Endpoint {
    theta: Vec<f64>,
    beta: Vec<f64>,
    /// σ̂² on Gaussian, 1 on binomial and Poisson.
    dispersion: f64,
    /// `ℓ = Σ_j T_j` at the endpoint.
    loglik: f64,
    /// Every unit's random effects on the standardized design, level-major:
    /// level 2's units × `q_2`, then level 3's, each level in the order of
    /// [`Level::id`].
    modes: Vec<f64>,
    /// [`pin_pass`]'s mask.
    pinned: u64,
    status: Status,
    n_eval: usize,
}

/// The `Fit` of a survey search's endpoint `end`, in the caller's units: the
/// column standardization `map` is mapped out as the LMM maps it, `β = Bβ̃`,
/// `Σ = σ̂²·NΛ̃Λ̃ᵀNᵀ` and each unit's `b = N·b̃` (`lmm::re_map`); the
/// fitted values, which add every level's `z·b̃` on each row, and the
/// log-likelihood do not move under it. `ranef_levels` is the start fit's
/// [`Fit::ranef_levels`].
#[allow(clippy::too_many_arguments)]
fn assemble(
    data: &Data<'_>,
    spec: &ModelSpec,
    g: &Groups,
    lay: &Layout,
    map: &ColumnScaling,
    end: Endpoint,
    objective: Objective,
    ranef_levels: &[usize],
) -> Fit {
    let (n, p) = (data.design.n, g.p);
    let gr = &lay.groupings;
    let ids = data.design.ids.expect("a survey design has ids");
    let has_endpoint =
        matches!(end.status, Status::Converged | Status::MaxFunReached) && end.loglik.is_finite();
    let converged = has_endpoint && end.status == Status::Converged;
    let nan_if = |ok: bool, v: f64| if ok { v } else { f64::NAN };
    let s2 = nan_if(has_endpoint, end.dispersion);
    let theta: Vec<f64> = end.theta.iter().map(|&t| nan_if(has_endpoint, t)).collect();
    let varcorr = assemble_varcorr(&theta, gr, s2, map);
    let (theta_caller, caller_pins) = gr.theta_to_caller_vec(&theta, converged, map);
    let mut tau2: Vec<f64> = theta_caller.iter().map(|t| t * t * s2).collect();
    gr.drop_hidden(&mut tau2);
    // A pin latches on a converged fit only; with a centered slope the
    // caller's zero pattern decides it, as on the LMM.
    let mask = caller_pins.unwrap_or(if converged { end.pinned } else { 0 });
    let mut beta = end.beta.clone();
    map.beta_to_caller(&mut beta);
    // `ranef` is laid out as the ordinary fit lays it out: per grouping in
    // declaration order, `ranef_levels[g]` slots (padded nested ids
    // included) of its reported columns, a hidden column 0 left out.
    let width = |b: usize| gr.block_q(b) - usize::from(gr.hidden[b]);
    let ranef_at: Vec<usize> = (0..gr.n_blocks())
        .scan(0, |at, b| {
            let here = *at;
            *at += ranef_levels[b] * width(b);
            Some(here)
        })
        .collect();
    let ranef_len = (0..gr.n_blocks()).map(|b| ranef_levels[b] * width(b)).sum();
    let (mut ranef, mut fitted) = (vec![f64::NAN; ranef_len], vec![f64::NAN; n]);
    if converged {
        ranef.fill(0.0);
        let mut eta: Vec<f64> = (0..g.y.len())
            .map(|i| {
                let x = &g.x[i * p..(i + 1) * p];
                g.o[i] + (0..p).map(|l| x[l] * end.beta[l]).sum::<f64>()
            })
            .collect();
        let mut at = 0;
        for (k, lv) in g.levels.iter().enumerate() {
            let (q, gb) = (lv.q, lv.grouping);
            let h = usize::from(gr.hidden[gb]);
            let mut b = vec![0.0; q];
            for (u, &id) in lv.id.iter().enumerate() {
                let bt = &end.modes[at + u * q..at + (u + 1) * q];
                for i in g.rows_of(k, u) {
                    let z = &g.z[i * g.qt + lv.z_off..][..q];
                    eta[i] += (0..q).map(|r| z[r] * bt[r]).sum::<f64>();
                }
                b.copy_from_slice(bt);
                gr.kernel_rows_to_caller(gb, q, 1, &mut b, map);
                debug_assert!((id as usize) < ranef_levels[gb], "a unit inside its block");
                let at = ranef_at[gb] + id as usize * (q - h);
                ranef[at..at + q - h].copy_from_slice(&b[h..]);
            }
            at += lv.id.len() * q;
        }
        for (i, eta) in eta.into_iter().enumerate() {
            fitted[g.row[i]] = link_inv(spec.family, eta);
        }
    }
    let boundary = match (converged, has_endpoint) {
        (true, _) if mask != 0 => Boundary::AtBoundary,
        (false, true) => Boundary::NoOptimum,
        _ => Boundary::Interior,
    };
    let stop = match (converged, has_endpoint) {
        (true, _) => None,
        (false, true) => Some(StopReason::SearchBudget),
        (false, false) => Some(StopReason::NoEndPoint),
    };
    let mut fit = Fit {
        beta: beta.iter().map(|&b| nan_if(has_endpoint, b)).collect(),
        se: vec![f64::NAN; p],
        vcov: vec![f64::NAN; p * p],
        tau2,
        dispersion: s2,
        diagnostics: Diagnostics {
            converged,
            singular: false,
            aliased: vec![false; p],
            boundary,
            pinned: pinned_flags(mask, &varcorr),
            notes: Vec::new(),
            n_grad: 0,
            outer_stop: None,
            outer_decrement: f64::NAN,
            cores_used: 1,
            stop,
        },
        varcorr,
        stddev_se: nan_theta(gr),
        n_eval: end.n_eval,
        #[cfg(feature = "counters")]
        counters: crate::counters::EvalCounters::new(),
        deviance: nan_if(has_endpoint, -2.0 * end.loglik),
        loglik: nan_if(has_endpoint, end.loglik),
        df: if has_endpoint {
            model_df(spec.family, p, gr.n_free_theta(), false)
        } else {
            0
        },
        reml: false,
        weight_power: f64::NAN,
        weight_power_estimated: false,
        se_type: SeType::Robust,
        model_vcov: Vec::new(),
        robust: None,
        nobs: n,
        objective,
        fitted,
        ranef,
        ranef_levels: ranef_levels.to_vec(),
        condvar: Vec::new(),
        condvar_x: Vec::new(),
        condvar_cross: None,
        coef_df: vec![f64::NAN; p],
        satterthwaite: None,
        design_summary: None,
        null_basis: Vec::new(),
        survey: Some(SurveyInfo {
            n_groups: (0..gr.n_blocks())
                .map(|b| levels::n_units(&levels::grouping_ids(ids, b)[..n]))
                .collect(),
            levels: g.levels.iter().map(|l| l.grouping).collect(),
            sum_weights: g.n_w,
            scaling: data.design.survey.expect("a survey design").scaling,
            vcov: Vec::new(),
            estimate: Vec::new(),
            names: Vec::new(),
            kinds: Vec::new(),
        }),
    };
    fit.diagnostics.singular =
        converged && (mask != 0 || fit.has_negligible_component(&gr.kernel_stddevs(&theta)));
    if has_endpoint {
        note_theta_at_limit(&mut fit.diagnostics, &theta, 1.0);
    }
    fit
}

/// The refusal of a start on a survey fit.
pub(crate) const START_REFUSED: &str = "survey_weights fits take no start values; fit without one";

/// The refusal of survey weights on the loop tier's workspace (`fit_on`).
pub(crate) const WORKSPACE_REFUSED: &str =
    "survey_weights fits do not run on a FitWorkspace; use glmm::fit";

/// The refusal of `columns` weight vectors on a model with `groupings`
/// grouping factors, which needs one vector per level.
fn count_refusal(columns: usize, groupings: usize) -> String {
    if columns == 0 {
        return "survey_weights has no columns; give one per level, lowest first".into();
    }
    let needs = columns - 1;
    format!(
        "survey_weights has {columns} column{}, so the model needs {needs} nested grouping \
         factor{}; it has {groupings}",
        if columns == 1 { "" } else { "s" },
        if needs == 1 { "" } else { "s" },
    )
}

/// The refusals of a survey fit that `validate` does not make, in this order:
/// a scaling without weights, the weights and their count, the number of groupings, their chain of
/// levels ([`levels::chain`]), each weight's constancy within its unit and
/// the count of top-level units, the family and its response, prior weights,
/// the options, and the node count with the AGQ cap over all levels
/// (`validate` then runs at one node).
fn check(data: &Data<'_>, spec: &ModelSpec, opts: &FitOptions) -> Result<(), FitError> {
    let Survey { levels, scaling } = data.design.survey.expect("a survey design");
    if levels.is_empty() && scaling != SurveyScaling::None {
        return Err(FitError::Weights(SCALING_REFUSED.into()));
    }
    let n = data.design.n;
    for (l, w) in levels.iter().enumerate() {
        let name = format!("level{}", l + 1);
        if w.len() != n {
            return Err(FitError::Weights(
                format!(
                    "survey_weights {name} must have n = {n} elements, not {}",
                    w.len()
                )
                .into(),
            ));
        }
        let lo = 1.0 / MAX_DATA_ABS;
        if let Some(m) = crate::fit::out_of_range(
            w,
            |v| (lo..=MAX_DATA_ABS).contains(&v),
            &format!("survey_weights {name} must be within [{lo:e}, {MAX_DATA_ABS:e}]"),
            "MAX_DATA_ABS",
        ) {
            return Err(FitError::Weights(m));
        }
    }
    let groupings = spec
        .re
        .as_ref()
        .map_or(0, |re| 1 + re.extra_groupings.len());
    if levels.len() != groupings + 1 {
        return Err(FitError::Weights(
            count_refusal(levels.len(), groupings).into(),
        ));
    }
    if groupings == 0 {
        return Err(FitError::Unsupported(
            "survey_weights need at least one grouping factor; the model has 0".into(),
        ));
    }
    let counts = matches!(
        spec.family,
        Family::Binomial { .. } | Family::Poisson { .. }
    );
    if counts && groupings > 2 {
        return Err(FitError::Unsupported(
            format!(
                "survey_weights on a binomial or Poisson model take at most three levels (two \
                 grouping factors), as in WeMix; this model has {}",
                groupings + 1
            )
            .into(),
        ));
    }
    // Without ids, or with ids of the wrong length, `validate` refuses. The
    // ports run the chain and constancy checks of `levels.rs` first, naming
    // groupings and units by their labels
    // (`orchestrate::fit::survey_design_refusal`) - change together.
    let sized = |ids: &&GroupIds| {
        ids.extra.len() + 1 >= groupings
            && (0..groupings).all(|g| levels::grouping_ids(ids, g).len() == n)
    };
    if let Some(ids) = data.design.ids.filter(sized) {
        let refuse = |e: levels::DesignError| e.refusal(levels);
        let chain = levels::chain(ids, groupings, n).map_err(refuse)?;
        levels::constant_within(ids, &chain, levels).map_err(refuse)?;
        // `J`'s factor `n/(n − 1)` needs two top-level units.
        let top = levels::grouping_ids(ids, chain[chain.len() - 1]);
        if levels::n_units(top) < 2 {
            return Err(FitError::Unsupported(
                "survey weights need at least two groups".into(),
            ));
        }
    }
    match spec.family {
        Family::Gaussian
        | Family::Binomial {
            link: BinomialLink::Logit,
        }
        | Family::Poisson {
            link: PoissonLink::Log,
        } => {}
        other => {
            return Err(FitError::Unsupported(
                format!(
                    "survey_weights fit gaussian with identity link, binomial with logit link \
                     and poisson with log link, not {}",
                    other.words()
                )
                .into(),
            ))
        }
    }
    if let Family::Binomial { .. } = spec.family {
        if let Some(i) = data.y.iter().position(|&v| v != 0.0 && v != 1.0) {
            return Err(FitError::ResponseOutOfSupport(ErrorMessage::at_row(
                "survey_weights: a binomial response must be 0 or 1 (row ".into(),
                i,
                &format!(", value {:e})", data.y[i]),
            )));
        }
    }
    if data.design.weights.is_some() {
        return Err(FitError::Weights(
            "survey_weights cannot be combined with weights (prior weights or binomial \
             trial counts)"
                .into(),
        ));
    }
    if opts.reml == Some(true) {
        return Err(FitError::Unsupported(
            "survey_weights fits are maximum likelihood only: fit without REML".into(),
        ));
    }
    if opts.weight_power.is_some() {
        return Err(FitError::Unsupported(
            "survey_weights fits take no weight_power: drop weight_power".into(),
        ));
    }
    if opts.se_type == Some(SeType::Model) {
        return Err(FitError::Unsupported(
            r#"survey_weights fits use the sandwich SE only: drop se_type = "model""#.into(),
        ));
    }
    check_nagq(opts.nagq)?;
    // The nested rule evaluates each row at `nagq^q` nodes, `q` the count
    // below; the ordinary fit's `agq_shape` counts a hidden intercept, as its
    // grid keeps that column.
    let q = random_effect_count(spec);
    if counts && opts.nagq > 1 && q > crate::consts::MAX_AGQ_Q {
        return Err(FitError::Unsupported(
            format!(
                "nagq>1 on a survey-weighted binomial or Poisson model takes at most {} random \
                 effects over all levels; this model has {q}",
                crate::consts::MAX_AGQ_Q
            )
            .into(),
        ));
    }
    Ok(())
}

/// The random effects of `spec` over all levels, `Σ_ℓ q_ℓ`: the dimensions
/// of the nested quadrature grid, which skips the intercept column a
/// `(0 + x | g)` block hides.
pub(super) fn random_effect_count(spec: &ModelSpec) -> usize {
    let q = |slopes: &[crate::ColumnId], terms: &[crate::ReTerm]| {
        1 + slopes.len() - usize::from(crate::lmm::block_hidden(terms))
    };
    spec.re.as_ref().map_or(0, |re| {
        q(&re.slopes, &re.terms)
            + re.extra_groupings
                .iter()
                .map(|e| q(&e.slopes, &e.terms))
                .sum::<usize>()
    })
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_levels;
