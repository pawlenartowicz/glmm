//! Unified fit core: one dispatch body shared by `fit`/`fit_with_start` and the
//! `loop_advanced` hot path, so a change to glmm's model/routing lands in every
//! caller identically and no caller can re-implement the routing and drift.
//!
//! Two reusable pieces: [`build_workspace`] classifies the design once
//! (family × RE × solver) and allocates the per-shape [`FitWorkspace`];
//! [`fit_on`] accumulates + solves on that workspace and returns a lean borrowed [`FitView`]. `fit_checked` is
//! re-expressed over these (build a throwaway ws, `fit_on`, `FitView::into_fit`);
//! the loop tier builds once per shape and calls `fit_on` per draw.
//!
//! Always compiled (the stable entry is re-expressed over it); only the
//! re-exports through `crate::loop_advanced` are feature-gated.

use faer::Mat;

use crate::glmm::agq_blocks::AgqCores;
use crate::glmm::GlmmWorkspace;
use crate::lmm::profile::ProfileKernel;
use crate::lmm::{Criterion, LmmGroupings, LmmWorkspace};
use crate::ols::{contrast_t_sq_of, pair_contrast_norm_sq};
use crate::standardize::{ColumnScaling, Units};
use crate::{BinomialLink, Data, Design, Family, GroupIds, ModelSpec, Note, StartValues};

use super::common::{
    check_group_ids, check_model_shape, fill_col_major_std, re_only_count, resolve_criterion,
    spec_sized_from_ids, start_to_design, theta_width, unpermute_fit, warm_theta, FitDiagnostics,
    Perm, SizedSpec,
};
use super::glm::GlmScratchBuf;
use super::lmm::LmmResultView;
use super::ols::OlsWorkspace;
use super::{classify_design, Fit, FitError, FitOptions, SeFor, Solver};
use crate::optim::CurvatureHint;
use std::num::NonZeroUsize;

// ---------------------------------------------------------------------------
// FitView — the lean, caller-owned result
// ---------------------------------------------------------------------------

/// Borrowed result of [`fit_on`]. Reads (`t_sq`/`converged`/`betas`/`var_diag`)
/// come straight off the workspace slots the fit wrote — no `Fit` allocation on
/// the hot path. Call [`FitView::into_fit`] for the full stable `Fit` (vcov,
/// loglik, varcorr, fitted, ranef).
pub struct FitView<'a> {
    kind: FitViewKind<'a>,
    /// Grouping reorder the workspace was built under.
    perm: &'a Perm,
    /// The workspace's slot-order ids ([`FitWorkspace::ids`]), for `into_fit`.
    ids: &'a GroupIds,
    /// θ̂ mapped back to the caller's declaration order AND out of the column
    /// standardization. Filled only when `perm` reorders something or a slope
    /// column is standardized; empty otherwise, and then [`FitView::theta`]
    /// hands back the kernel's own slice with no copy.
    ///
    /// Borrowed from [`FitWorkspace::theta_declared_buf`] rather than owned: the
    /// maps are a function of the DRAW's design (recomputed per call), so they
    /// cannot be frozen at build — but the storage can, and that is what keeps a
    /// warm random-slope loop off the heap.
    theta_declared: &'a [f64],
    /// The caller's β̂ on the OLS/GLM routes, whose kernels keep β̃ on the
    /// fitted design; borrowed from [`FitWorkspace::beta_caller`]. Empty on
    /// the other routes, whose kernels report the caller's β̂ themselves.
    betas_caller: &'a [f64],
    /// `pinned` in the caller's coordinates, when a centered slope moved the
    /// zero pattern of Λ away from the kernel's.
    pinned_override: Option<u64>,
    /// [`Self::dispersion`] on the GLM route, which the kernel does not compute,
    /// on the internal scale (`φ_int`, [`super::glm::glm_dispersion`]).
    glm_dispersion: f64,
    /// The fitted design's column map (`β = B·β̃`), for `into_fit`.
    map: &'a ColumnScaling,
    /// The draw's units of the response and the weights, for `into_fit` and
    /// the GLM variance.
    units: &'a Units,
}

// The `Prebuilt` arm is ~2× the next-largest variant because it owns a whole
// assembled `Fit` — which is the arm's entire reason to exist. Clippy's fix is
// to box it, and that is the wrong trade here: the enum lives for one call frame,
// while `Box::new` would add a heap block PER DRAW on the loop tier, and that
// per-draw allocation is the one cost this crate keeps off the loop tier.
#[allow(clippy::large_enum_variant)]
enum FitViewKind<'a> {
    Ols(crate::ols::OlsFitView<'a>),
    Glm(crate::glm::GlmFitView<'a>),
    Lmm(LmmResultView<'a>),
    Glmm(super::glmm::GlmmResultView<'a>),
    /// The GLM-NB route, whose kernel searches `ln θ_NB` as an outer
    /// coordinate and hands back an assembled `Fit`, and the degenerate GLMM
    /// fits. `t_sq`/`var_diag` are reconstructed
    /// predictor-indexed from β̂/se for the accessor surface (Wald t²_j =
    /// (β̂_j/se_j)², Var = se_j²) — a best-effort convenience; `into_fit` returns
    /// the kernel's `Fit` verbatim.
    Prebuilt {
        fit: Fit,
        // Loop-tier read surface (see the accessor impl) — dead in a default
        // single-fit build, live under `loop_advanced`/tests.
        #[allow(dead_code)]
        t_sq: Vec<f64>,
        #[allow(dead_code)]
        var_diag: Vec<f64>,
    },
}

// `t_sq`/`converged`/`betas`/`var_diag` are the loop-tier hot-path reads
// (a batch caller's warm loop, via the `loop_advanced` re-export). Unused by
// the stable single-fit path (which calls `into_fit`), so they read as dead
// code in a default build; `into_fit` in the same surface stays live.
#[allow(dead_code)]
impl FitView<'_> {
    /// Per-target Wald statistic — the hot-loop significance read. Layout follows
    /// each estimator's native convention (OLS/GLM target-compact `[0..t]`;
    /// LMM/GLMM/Prebuilt predictor-indexed `[0..p]`), as elsewhere in the crate.
    pub fn t_sq(&self) -> &[f64] {
        match &self.kind {
            FitViewKind::Ols(v) => v.t_sq,
            FitViewKind::Glm(v) => v.t_sq,
            FitViewKind::Lmm(v) => v.t_sq(),
            FitViewKind::Glmm(v) => v.t_sq(),
            FitViewKind::Prebuilt { t_sq, .. } => t_sq,
        }
    }

    /// Every diagnostic this fit produced, in one carrier — the single channel
    /// each route fills and everything downstream reads (see [`FitDiagnostics`]
    /// for what each field means per route, and for the two placeholder fields).
    /// Allocation-free, so a warm loop can read it per draw.
    ///
    /// This is the loop tier's ONLY window onto rank state, and reading it every
    /// draw is the tier's price of admission. The warm-loop entry points skip
    /// the pre-dispatch alias gate `fit`/`fit_with_start` run — the ONLY place a
    /// column is ever dropped — deliberately, to buy the speed the tier exists
    /// for. The design therefore reaches the solver as-is, and one of two things
    /// comes back: refusal (NaN β̂, `converged: false`, no pivot recorded), or
    /// acceptance (`converged: true`, a finite β̂, an enormous standard error,
    /// `ill_conditioned` set).
    ///
    /// Which one is settled by the arithmetic on that draw. It is not
    /// predictable from the design or from the route: one route, handed the same
    /// kind of duplicated column at different sample sizes, has been measured
    /// landing on opposite sides.
    ///
    /// A third outcome sits between them on the GLM routes: `converged: true`
    /// with `se_unavailable` and `ill_conditioned` set, a finite deviance and
    /// NaN `t_sq` (the QR of the design broke down at a column under the
    /// fit's weights).
    ///
    /// So the obligation transfers to the caller. Read `converged`,
    /// `ill_conditioned` AND `se_unavailable` on every draw and decide what the
    /// draw is worth — a returned number is not evidence of a good fit, and
    /// counting only non-converged draws misses every draw that fit through
    /// badly conditioned.
    pub fn diagnostics(&self) -> FitDiagnostics {
        let mut diag = self.kernel_diagnostics();
        if let Some(mask) = self.pinned_override {
            diag.pinned_components = mask;
        }
        diag
    }

    /// [`Self::diagnostics`] as the kernel reported them, in its coordinates.
    fn kernel_diagnostics(&self) -> FitDiagnostics {
        match &self.kind {
            FitViewKind::Ols(v) => v.diagnostics(),
            FitViewKind::Glm(v) => v.diagnostics(),
            FitViewKind::Lmm(v) => v.diagnostics(),
            FitViewKind::Glmm(v) => v.diagnostics(),
            // The GLM-NB kernel already assembled a `Fit`, so the carrier is read
            // back off it. `boundary_hit` is back-derived from `singular`, which
            // is lossy in the documented way: this arm cannot report a cap-out
            // (2), and the carrier holds no `Vec`, so the per-component detail
            // stays on the assembled `Fit` (`Diagnostics::pinned`, which the
            // kernel's own view mapper filled) and does not reach here. Its
            // `singular` also carries the negligible-component check `into_fit`
            // applies to the other arms afterwards, so it is at least as
            // inclusive.
            FitViewKind::Prebuilt { fit, .. } => {
                let mut d = FitDiagnostics {
                    boundary_hit: fit.singular() as u8,
                    n_grad: fit.diagnostics.n_grad as u32,
                    outer_stop: fit.diagnostics.outer_stop,
                    outer_decrement: fit.diagnostics.outer_decrement,
                    cores_used: fit.diagnostics.cores_used,
                    stop: fit.diagnostics.stop,
                    ..FitDiagnostics::fixed_only(fit.converged())
                };
                // The inverse of `common::materialize_diagnostics` and of the
                // at-limit notes the view mappers push: every note raised off a
                // carrier field sets that field back — change together.
                // Walking the notes reads the `Vec`, it allocates nothing.
                for note in &fit.diagnostics.notes {
                    match note {
                        Note::IllConditioned { columns, pivot } => {
                            d.ill_conditioned = true;
                            d.pivot = *pivot;
                            d.pivot_col = columns[0];
                        }
                        Note::PirlsExhausted { evals, final_eval } => {
                            d.pirls_exhausted = *evals;
                            d.final_pirls_exhausted = *final_eval;
                        }
                        Note::HessianSeFallback => d.hessian_fallback = true,
                        Note::ExactProfileFallback => d.exact_profile_fallback = true,
                        Note::GradientSearchFallback => d.gradient_search_fallback = true,
                        Note::SeUnavailable => d.se_unavailable = true,
                        Note::PrecisionLimited => d.precision_limited = true,
                        Note::Separated => d.separated = true,
                        Note::VarianceAtLimit => d.theta_at_limit = true,
                        Note::NbShapeAtLimit { .. } => d.nb_shape_at_limit = true,
                        Note::DispersionAtLimit { .. } => d.dispersion_at_limit = true,
                        // No carrier field.
                        Note::NbShapeUnsettled { .. }
                        | Note::NonIntegerResponse { .. }
                        | Note::SingleLevelGroupingDropped { .. }
                        | Note::FewRowsForRandomEffects { .. }
                        | Note::SingleLevelGrouping { .. }
                        | Note::RepeatedGrouping { .. }
                        | Note::SlopeConstantWithinLevels { .. }
                        | Note::SeparatedByGrouping { .. }
                        | Note::OneTrialPerLevel { .. }
                        | Note::RandomEffectsImplausible { .. }
                        | Note::SatterthwaiteCurvature { .. }
                        | Note::NewGroupingLevels { .. }
                        | Note::RowsNotEstimable { .. }
                        | Note::WeightPowerAtBound { .. }
                        | Note::WeightPowerSearchFailures { .. }
                        | Note::WeightPowerOutsideUnit { .. }
                        | Note::WeightPowerImplausible { .. }
                        | Note::RobustWithRandomSlope
                        | Note::WeightPowerNotEstimated
                        | Note::RobustSeUnidentified { .. }
                        | Note::RobustDfSmall { .. }
                        | Note::PredictSeModelBased
                        | Note::SandwichInformationNotPd
                        | Note::SurveyAgqNotUsed { .. } => {}
                    }
                }
                d
            }
        }
    }

    /// Whether the fit reached its convergence criterion. Forwards to
    /// [`FitView::diagnostics`] — the most-read diagnostic keeps its one-hop
    /// accessor rather than a five-arm match of its own.
    pub fn converged(&self) -> bool {
        self.diagnostics().converged
    }

    /// Fixed-effect estimates β̂ (length `p`).
    pub fn betas(&self) -> &[f64] {
        match &self.kind {
            FitViewKind::Ols(_) | FitViewKind::Glm(_) => self.betas_caller,
            FitViewKind::Lmm(v) => v.betas(),
            FitViewKind::Glmm(v) => v.betas(),
            FitViewKind::Prebuilt { fit, .. } => &fit.beta,
        }
    }

    /// Per-coefficient Var(β̂). Same compact/indexed layout split as `t_sq`. On
    /// a Gamma or inverse-Gaussian GLM the kernel holds φ = 1: this is Var(β̂)
    /// divided by φ̂ ([`Self::dispersion`]), and `t_sq` is the Wald statistic
    /// times φ̂.
    pub fn var_diag(&self) -> &[f64] {
        match &self.kind {
            FitViewKind::Ols(v) => v.var_diag,
            FitViewKind::Glm(v) => v.var_diag,
            FitViewKind::Lmm(v) => v.var_diag(),
            FitViewKind::Glmm(v) => v.var_diag(),
            FitViewKind::Prebuilt { var_diag, .. } => var_diag,
        }
    }

    /// Wald statistic t² of the pairwise contrast `β_p − β_n`, in the caller's
    /// units on every route (the draw's column map is read into the
    /// contrast). The pair need not be among the columns `se_for` selects,
    /// except on the GLM-NB route, whose assembled `Fit` holds a
    /// covariance on those columns only: a pair outside them is NaN there.
    ///
    /// The variance is on [`Self::var_diag`]'s scale: σ̂²-scaled on OLS and the
    /// LMM, the `wald_se` arm's on the GLMM, and φ = 1 on the GLM route, so on
    /// a Gamma or inverse-Gaussian GLM a caller divides the value by φ̂
    /// ([`Self::dispersion`]).
    ///
    /// NaN on a fit that did not converge, an index ≥ p, `p_col == n_col` (a
    /// zero contrast has no test), `scratch` shorter than p, a GLM fit with
    /// `se_unavailable`, or a variance that is not finite and positive.
    /// `scratch` is overwritten and not read on output.
    pub fn contrast_t_sq(&self, p_col: u32, n_col: u32, scratch: &mut [f64]) -> f64 {
        let betas = self.betas();
        let p = betas.len();
        let (pc, nc) = (p_col as usize, n_col as usize);
        if !self.converged() || pc >= p || nc >= p || pc == nc || scratch.len() < p {
            return f64::NAN;
        }
        let var = match &self.kind {
            FitViewKind::Ols(v) => {
                self.units.var_scale()
                    * (v.sigma_sq
                        * pair_contrast_norm_sq(v.factor, self.map, p, p_col, n_col, scratch))
            }
            FitViewKind::Glm(v) if v.se_unavailable => f64::NAN,
            FitViewKind::Glm(v) => {
                self.units.glm_var_scale()
                    * pair_contrast_norm_sq(v.l, self.map, p, p_col, n_col, scratch)
            }
            FitViewKind::Lmm(v) => v.contrast_var(p_col, n_col, scratch),
            FitViewKind::Glmm(v) => v.contrast_var(pc, nc),
            FitViewKind::Prebuilt { fit, .. } => {
                let c = fit.vcov();
                c[pc * p + pc] + c[nc * p + nc] - 2.0 * c[pc * p + nc]
            }
        };
        contrast_t_sq_of(betas[pc] - betas[nc], var)
    }

    /// Joint Wald-χ² over the target set (the omnibus significance read). Only
    /// the mixed arms compute it; OLS/GLM (never read here) and the `Prebuilt`
    /// arm (`Fit` carries no joint statistic) report NaN.
    pub fn joint_t_sq(&self) -> f64 {
        match &self.kind {
            FitViewKind::Ols(_) | FitViewKind::Glm(_) => f64::NAN,
            FitViewKind::Lmm(v) => v.joint_t_sq(),
            FitViewKind::Glmm(v) => v.joint_t_sq(),
            FitViewKind::Prebuilt { .. } => f64::NAN,
        }
    }

    /// Objective evaluations the solve spent. OLS is closed-form (0); the
    /// `Prebuilt` arm forwards the kernel's `Fit::n_eval()`. GLM reports 0 by
    /// choice, not by omission — it has no objective to evaluate, and its
    /// `GlmFitView::n_iter` counts IRLS steps, which is a different quantity
    /// from the θ-search evaluation count every other arm reports here.
    pub fn n_eval(&self) -> usize {
        match &self.kind {
            FitViewKind::Ols(_) | FitViewKind::Glm(_) => 0,
            FitViewKind::Lmm(v) => v.n_eval(),
            FitViewKind::Glmm(v) => v.n_eval(),
            FitViewKind::Prebuilt { fit, .. } => fit.n_eval,
        }
    }

    /// Estimator dispersion: LMM σ̂², GLMM `D̂[0][0]` (θ̂_NB on the
    /// negative-binomial GLMM), `Prebuilt` and GLM `Fit::dispersion()` (NaN on
    /// a GLM that did not converge). OLS reports NaN.
    ///
    /// The GLMM's `D̂[0][0]` is the primary grouping's random-intercept
    /// variance in the caller's units, `Λ₀₀²` of the caller's lower factor `Λ`
    /// ([`Self::theta`]'s first entry): with a centered slope the kernel's own
    /// `Λ₀₀` is the intercept at the column mean, not at `x = 0`. NaN when the
    /// search ended without an endpoint.
    pub fn dispersion(&self) -> f64 {
        match &self.kind {
            FitViewKind::Ols(_) => f64::NAN,
            FitViewKind::Glm(_) => self.units.dispersion_scale() * self.glm_dispersion,
            FitViewKind::Lmm(v) => v.dispersion(),
            FitViewKind::Glmm(v) if v.is_nb() => v.dispersion_estimate().unwrap_or(f64::NAN),
            FitViewKind::Glmm(v) if v.has_endpoint() => self.theta()[0].powi(2),
            FitViewKind::Glmm(_) => f64::NAN,
            FitViewKind::Prebuilt { fit, .. } => fit.dispersion,
        }
    }

    /// The estimated dispersion to carry into the next draw's
    /// [`crate::StartValues::dispersion`]: θ̂_NB on the negative-binomial routes,
    /// φ̂ on a Gamma GLMM (both in [`Fit::dispersion`]'s units). `None` where
    /// no dispersion is estimated (every other family, a held Gamma φ) and on a
    /// fit with no endpoint. Not [`Self::dispersion`], which on the GLMM arm is
    /// `D̂[0][0]`.
    pub fn dispersion_start(&self) -> Option<f64> {
        let d = match &self.kind {
            FitViewKind::Glmm(v) => v.dispersion_estimate(),
            FitViewKind::Prebuilt { fit, .. } => Some(fit.dispersion),
            FitViewKind::Ols(_) | FitViewKind::Glm(_) | FitViewKind::Lmm(_) => None,
        };
        d.filter(|v| v.is_finite() && *v > 0.0)
    }

    /// Fitted θ̂ vech (primary block then extras, column-major lower-triangular) —
    /// feeds the grid-sequential warm-start carry. Empty for the `Prebuilt` arm
    /// (GLM-NB has no θ, and a degenerate GLMM fit reports none) and for
    /// OLS/GLM.
    ///
    /// In the caller's DECLARATION order, matching what [`crate::StartValues`]
    /// is read in, so carrying θ̂ from one fit into the next needs no mapping.
    /// On a Gaussian mixed fit that moved its internal weight scale (the
    /// rescale retry of `Note::VarianceAtLimit`), θ̂ is reported at the draw's
    /// own scale, the one the next draw starts at.
    pub fn theta(&self) -> &[f64] {
        if self.theta_declared.is_empty() {
            self.kernel_theta()
        } else {
            self.theta_declared
        }
    }

    /// The θ-carrying routes' grouping structure — the only thing that knows the
    /// internal RE column scales θ̂ has to be divided by. `None` where there is no
    /// θ (OLS/GLM) or none exposed (`Prebuilt`).
    fn kernel_groupings(&self) -> Option<&crate::lmm::LmmGroupings> {
        match &self.kind {
            FitViewKind::Lmm(v) => Some(v.groupings()),
            FitViewKind::Glmm(v) => Some(v.groupings()),
            FitViewKind::Ols(_) | FitViewKind::Glm(_) | FitViewKind::Prebuilt { .. } => None,
        }
    }

    /// θ̂ as the kernel holds it — in `perm`'s slot order, which is declaration
    /// order only when `perm` is the identity.
    fn kernel_theta(&self) -> &[f64] {
        match &self.kind {
            FitViewKind::Ols(_) | FitViewKind::Glm(_) => &[],
            FitViewKind::Lmm(v) => v.theta(),
            FitViewKind::Glmm(v) => v.theta(),
            FitViewKind::Prebuilt { .. } => &[],
        }
    }

    /// Build the full stable `Fit` (vcov, loglik, varcorr, fitted, ranef). This
    /// is the allocating stable-API path; the hot loop reads the accessors above
    /// instead. `data` is the one the view was fitted on, and `model` selects
    /// the family for the GLM/GLMM mappers; the ids are the workspace's.
    pub fn into_fit(self, data: &Data<'_>, model: &ModelSpec, opts: &FitOptions) -> Fit {
        let Design {
            x,
            n,
            p,
            re,
            s,
            weights,
            offset,
            ..
        } = data.design;
        let y = data.y;
        let perm = self.perm;
        let map = self.map;
        let units = self.units;
        let ids = self.ids;
        // OLS / GLM: the caller's β̂ `FitView::new` already mapped, cut to `p`:
        // at `p == 0` the kernels fit the workspace's one-column minimum and
        // return one NaN coefficient.
        let beta = || self.betas_caller[..p].to_vec();
        let mut fit = match self.kind {
            FitViewKind::Ols(v) => super::ols::ols_view_to_fit(
                &v,
                beta(),
                x,
                y,
                weights,
                offset,
                n,
                p,
                opts,
                map,
                units,
            ),
            FitViewKind::Glm(v) => super::glm::glm_view_to_fit(
                &v,
                beta(),
                y,
                weights,
                model.family,
                f64::NAN,
                self.glm_dispersion,
                n,
                p,
                opts,
                map,
                units,
            ),
            FitViewKind::Lmm(v) => {
                let z = re.unwrap_or(&[]);
                super::lmm::lmm_view_to_fit(&v, x, y, z, s, weights, offset, ids, n, p, opts)
            }
            FitViewKind::Glmm(mut v) => super::glmm::glmm_view_to_fit(&mut v, y, n, p, model, opts),
            FitViewKind::Prebuilt { fit, .. } => fit,
        };
        // `ids` above is the workspace's SLOT-order copy (`fitted` sums over
        // all groupings, so it is order-blind), while `model` is the
        // caller's own declaration-order spec — which is the order every
        // grouping-indexed field of the returned `Fit` is expected in.
        unpermute_fit(perm, &mut fit);
        // The view fitted `weights` as given, whatever `opts` names: only
        // `fit_checked` raises them to a power, and `fit_resolved` overwrites this.
        fit.weight_power = if weights.is_some() { 1.0 } else { f64::NAN };
        #[cfg(debug_assertions)]
        super::check_shape(&fit);
        fit
    }
}

impl<'a> FitView<'a> {
    /// Wrap a solver's borrowed result under the workspace's grouping reorder
    /// and the draw's column map, materializing the caller's β̂ and the
    /// declaration-order θ̂ once here so the hot-path accessors stay plain slice
    /// reads.
    #[allow(clippy::too_many_arguments)]
    fn new(
        kind: FitViewKind<'a>,
        perm: &'a Perm,
        ids: &'a GroupIds,
        theta_buf: &'a mut [f64],
        beta_buf: &'a mut [f64],
        re_scratch: &mut [f64],
        map: &'a ColumnScaling,
        units: &'a Units,
    ) -> Self {
        let mut view = FitView {
            kind,
            perm,
            ids,
            theta_declared: &[],
            betas_caller: &[],
            pinned_override: None,
            glm_dispersion: f64::NAN,
            map,
            units,
        };
        // OLS / GLM kernels keep β̃ on the fitted design and in the internal
        // units (the NB alternation and the GLMM seed reuse it); the caller's β
        // goes into a workspace buffer.
        let kernel_betas = match &view.kind {
            FitViewKind::Ols(v) => Some(v.betas),
            FitViewKind::Glm(v) => Some(v.betas),
            _ => None,
        };
        if let Some(bt) = kernel_betas {
            let p = bt.len();
            beta_buf[..p].copy_from_slice(bt);
            units.beta_to_caller(map, &mut beta_buf[..p]);
            view.betas_caller = &beta_buf[..p];
        }
        // θ̂ out of the column standardization, then into declaration order: a
        // caller carries θ̂ forward as a warm start, which is read in the
        // design's own units. Nothing is materialized when no slope column is
        // standardized and the reorder is the identity — the intercept-only
        // case, which is most of them — and then `theta()` hands back the
        // kernel's own slice.
        let mapped = view
            .kernel_groupings()
            .is_some_and(|g| g.any_column_std(map));
        // A rescaled Gaussian mixed fit reports θ̂ at the plain weight scale,
        // so a carry into the next draw (which starts at that scale) keeps
        // its meaning. The kernel θ the box note reads stays as it is.
        let theta_scale = match &view.kind {
            FitViewKind::Lmm(v) => v.theta_scale(),
            _ => 1.0,
        };
        if mapped || !perm.is_identity() || theta_scale != 1.0 {
            let n_theta = view.kernel_theta().len();
            // Sized off this workspace's own θ width, so an over-envelope vech (a
            // primary block past `MAX_PRIMARY_Q`, say) is as bounded as an
            // intercept-only one, and the map costs the warm loop no heap block.
            let theta = &mut theta_buf[..n_theta];
            view.pinned_override = match view.kernel_groupings() {
                // The mask is read in slot order; both θ and the mask are
                // reordered below.
                Some(g) if mapped => {
                    let converged = view.kernel_diagnostics().converged;
                    g.theta_to_caller(view.kernel_theta(), converged, theta, re_scratch, map)
                }
                _ => {
                    theta.copy_from_slice(view.kernel_theta());
                    None
                }
            };
            // The maps are in kernel slot order, so they apply before the reorder.
            // A `Prebuilt` view (the degenerate GLMM guards) has no groupings, an
            // empty θ and a zero mask: nothing to move.
            if let Some(g) = view.kernel_groupings().filter(|_| !perm.is_identity()) {
                perm.swap_blocks(theta, |b| slot_vech(g, b));
                // One bit per non-structural diagonal (`diagonal_theta` order):
                // q per block, less the hidden intercept's structural one. On a
                // stack array, so the move allocates nothing.
                let m = view
                    .pinned_override
                    .unwrap_or_else(|| view.kernel_diagnostics().pinned_components);
                let mut bits = [false; 64];
                for (i, bit) in bits.iter_mut().enumerate() {
                    *bit = (m >> i) & 1 == 1;
                }
                let n_bits = g.diagonal_theta().len();
                perm.swap_blocks(&mut bits[..n_bits], |b| {
                    slot_q(g, b) - usize::from(g.hidden[b])
                });
                let out = (0..n_bits).fold(0u64, |acc, i| acc | (u64::from(bits[i]) << i));
                view.pinned_override = Some(out);
            }
            if theta_scale != 1.0 {
                theta.iter_mut().for_each(|t| *t *= theta_scale);
            }
            view.theta_declared = &theta_buf[..n_theta];
        }
        view
    }
}

/// The kernel's width of slot `b`'s block, hidden intercept included.
fn slot_q(g: &LmmGroupings, b: usize) -> usize {
    if b == 0 {
        g.primary_q
    } else {
        g.extra_q[b - 1]
    }
}

/// The θ (vech) length of slot `b`'s block.
fn slot_vech(g: &LmmGroupings, b: usize) -> usize {
    let q = slot_q(g, b);
    q * (q + 1) / 2
}

/// An assembled `Fit` as a [`FitViewKind::Prebuilt`], with the predictor-indexed
/// Wald t² and Var(β̂_j) of its accessor surface reconstructed from it. Slots
/// whose `se` is not finite (non-target, non-converged) stay NaN.
fn prebuilt_kind(fit: Fit) -> FitViewKind<'static> {
    let p = fit.beta.len();
    let mut t_sq = vec![f64::NAN; p];
    let mut var_diag = vec![f64::NAN; p];
    for j in 0..p {
        let se = fit.se[j];
        if se.is_finite() {
            var_diag[j] = se * se;
            t_sq[j] = (fit.beta[j] / se).powi(2);
        }
    }
    FitViewKind::Prebuilt {
        fit,
        t_sq,
        var_diag,
    }
}

// ---------------------------------------------------------------------------
// FitWorkspace — classify once, allocate the variant
// ---------------------------------------------------------------------------

/// Per-shape fit workspace produced by [`build_workspace`]. The route is pinned
/// to the build shape (spec, ids, `n_max`, `p`) and the frozen options below,
/// and `fit_on` hard-panics on any per-call mismatch. A mixed workspace owns
/// its ids, so its level counts are those of the build: the accumulators index
/// the RE buffers by GLOBALIZED level id (`extra_offsets[g] + id·q_g`), and ids
/// whose counts outgrew the build shape would scatter into a neighbouring
/// grouping's column block — a silently wrong answer, not a bounds panic.
pub struct FitWorkspace {
    n_max: usize,
    p: usize,
    /// The random-effect-only column count the spec's slopes read
    /// ([`re_only_count`]); every `fit_on` call's `Data` carries this many.
    s: usize,
    /// The spec sized from the build's ids (`spec_sized_from_ids`); fixed by
    /// the build.
    sized: SizedSpec,
    /// The build's ids in slot order (the order `sized` describes), read by
    /// every `fit_on` call. Empty on a fixed-only workspace.
    ids: GroupIds,
    /// The grouping reorder `sized` carries, so every result read off this
    /// workspace can be reported in the caller's declaration order. Frozen at
    /// build like the spec itself — the two are one unit, and pairing them here
    /// is what stops a caller sizing a spec and then reading θ̂ as if it had not
    /// been reordered.
    perm: Perm,
    // Frozen options — a per-call `opts` must match these (buffer presence / grid
    // size are baked into the allocated workspace).
    nagq: u8,
    /// `opts.reml` resolved on `sized` ([`resolve_criterion`]): the LMM
    /// kernel's criterion, `None` off the LMM path.
    criterion: Option<Criterion>,
    /// The number of columns `opts.se_for` selects: the OLS/GLM result slots
    /// are sized off it, so a later call asking for more would overrun them.
    n_targets: usize,
    /// The columns the last `fit_on` call's `opts.se_for` selects, refilled in
    /// place (the count is frozen at build): [`satterthwaite`] fills these.
    targets: Vec<u32>,
    max_cores: Option<NonZeroUsize>,
    /// `opts.condvar` at build: on a Gaussian crossed design it picked the
    /// kernel (`classify_design`).
    condvar: bool,
    /// Storage for [`FitView::theta_declared`], `n_theta` long. Sized once at
    /// build off the built kernel's own θ width, so the widest vech a design can
    /// carry is the widest this holds. Sibling of `kind` for the same borrow
    /// reason `x_mat` is (a slice of the solver workspace could not also be
    /// handed out alongside `&mut` to it).
    theta_declared_buf: Vec<f64>,
    /// This draw's column statistics (`x̃ = (x − m)/s`), recomputed by every
    /// `fit_on` call; sized `p` at build.
    scaling: ColumnScaling,
    /// This draw's units of the response and the weights, recomputed by every
    /// `fit_on` call with the column statistics; buffers sized `n_max` at build.
    units: Units,
    /// The Gaussian response shift's factor and buffers (`ols::ShiftBuf`);
    /// `None` off the Gaussian routes.
    shift_ws: Option<super::ols::ShiftBuf>,
    /// Skip the per-draw standardization ([`FitWorkspace::set_prestandardized`]).
    prestandardized: bool,
    /// The caller's fixed-design promise ([`FitWorkspace::set_fixed_design`]).
    fixed_design: bool,
    /// Row count of the design the workspace holds the setup of (column
    /// statistics, `x_mat`, the response shift's factor, the LMM design
    /// statistics), set by a full setup
    /// while `fixed_design` is on; `None` when there is none to reuse.
    design_rows: Option<usize>,
    /// Debug builds: a hash of the `x` and weights of the last full setup
    /// under the fixed-design promise ([`FitWorkspace::check_fixed_design`]).
    #[cfg(debug_assertions)]
    design_hash: u64,
    /// Storage for [`FitView::betas_caller`], as long as the OLS/GLM kernels'
    /// β slices (`p.max(1)`).
    beta_caller: Vec<f64>,
    /// Scratch of the random-effect maps (`LmmGroupings::re_map_scratch_len`;
    /// empty without θ): the start's forward map and `FitView::new`'s back-map.
    re_map_scratch: Vec<f64>,
    /// Column-major `x̃`, `n_max × p`, refilled by every `fit_on` call and read
    /// by every route. A sibling of `kind`, not a field of a route's workspace:
    /// `fit_ols_prebuilt`/`fit_glm_prebuilt` take `&mut Ols/GlmScratchBuf` and
    /// return a view borrowing from it, so a `MatRef` sourced from a field of
    /// that same workspace would be a second mutable borrow for the whole call.
    x_mat: Mat<f64>,
    /// Column-major standardized random-effect-only columns, `n_max × s`,
    /// filled next to `x_mat` and a sibling of `kind` for the same reason.
    z_mat: Mat<f64>,
    /// Slot-order copy of a caller's warm start, refilled per call on a
    /// reordering workspace. Its capacities are the only reason permuting a
    /// start costs no heap block, so never shrink or reallocate them.
    start_permuted: StartValues,
    kind: FitKind,
}

// The variants hold build-once per-shape solver workspaces (real buffer state),
// so their sizes differ by design; a `FitWorkspace` is held singly per shape,
// never in a `Vec`, so boxing the large arms would add a hot-path deref for no
// memory win.
#[allow(clippy::large_enum_variant)]
enum FitKind {
    Ols {
        ws: OlsWorkspace,
    },
    Glm {
        buf: GlmScratchBuf,
    },
    Lmm {
        ws: LmmWorkspace,
    },
    Glmm {
        ws: GlmmWorkspace,
    },
    /// The negative-binomial GLMM: the `Glmm` kernel on [`super::glmm::nb_spec`],
    /// searching `ln θ_NB` as one more outer coordinate
    /// (`fit::glmm::run_glmm_nb_on`).
    GlmmNb {
        ws: Box<GlmmWorkspace>,
    },
    /// GLM-NB, whose kernel returns an assembled `Fit` and allocates its
    /// buffers per call inside `fit_on`.
    GlmNb,
}

impl FitKind {
    /// The θ routes' grouping structure, where the random-effect maps live.
    fn groupings(&self) -> Option<&LmmGroupings> {
        match self {
            FitKind::Lmm { ws, .. } => Some(ws.kernel.groupings()),
            FitKind::Glmm { ws, .. } => Some(&ws.groupings),
            FitKind::GlmmNb { ws } => Some(&ws.groupings),
            FitKind::Ols { .. } | FitKind::Glm { .. } | FitKind::GlmNb => None,
        }
    }

    /// Set the cores of a GLMM's AGQ evaluations; a no-op on every other kind.
    fn set_cores(&mut self, cores: AgqCores) {
        match self {
            FitKind::Glmm { ws } => ws.cores = cores,
            FitKind::GlmmNb { ws } => ws.cores = cores,
            _ => {}
        }
    }
}

impl FitWorkspace {
    /// Skip the per-draw column standardization: the design is fitted as given,
    /// except that a random-slope column is divided by its prior-weighted root
    /// mean square (as a 0/1 slope column is when standardizing), so the
    /// random-effect search is not sensitive to its units. Same model; on
    /// data far from standardized the fit is otherwise as sensitive to units
    /// as the raw design makes it. Default `false`. Loop tier only;
    /// `fit`/`fit_with_start` always standardize.
    pub fn set_prestandardized(&mut self, on: bool) {
        self.prestandardized = on;
        self.design_rows = None;
    }

    /// Promise that every following [`fit_on`] call passes the same design
    /// `x`, the same random-effect-only columns ([`Data::re_columns`]) and
    /// the same weights as the call that ran the last full setup,
    /// with only `y` (and an offset) changing: the per-draw
    /// setup that depends on the design alone (column statistics, the
    /// standardized copy of `x`, and on the dense LMM route the fixed-effect
    /// factor and the design part of the sufficient statistics) is then
    /// computed once and reused. The first call after this one runs the full
    /// setup, and so does a call with another row count `n`, which then
    /// becomes the new reference. The answer is bit-identical to a fit
    /// without the promise. A release build does not check it: a caller that
    /// changes `x`, those columns or the weights at the same `n` while it is
    /// on gets a wrong fit (the old column statistics and design factor mixed
    /// with the new rows). A debug build hashes them on every call and panics on a
    /// change. `false` (the default) drops the cached setup. Loop tier only.
    pub fn set_fixed_design(&mut self, on: bool) {
        self.fixed_design = on;
        self.design_rows = None;
    }

    /// Whiten the fixed effects of a GLMM's gradient search by their
    /// information at the start instead of by the design, which is far off
    /// for coefficients the random effects absorb (the intercept). It costs
    /// one PQL mode solve per fit, shared with the start guard's when the
    /// guard keeps a warm start. Measured in evaluations against the default
    /// (2026-10-21): about 2% to 6% fewer on warm fits, up to a third fewer on
    /// crossed and nested shapes, but about 21% more on cold fits of data
    /// built unlike the accuracy grid. Binomial, Poisson and Gamma Laplace
    /// fits that search with BFGS and get no curvature hint; no effect on
    /// other routes (an AGQ fit always does this). Default `false`. Loop tier only; `fit`/`fit_with_start`
    /// never use it.
    pub fn set_beta_info_scaling(&mut self, on: bool) {
        if let FitKind::Glmm { ws } = &mut self.kind {
            ws.beta_info_scaling = on;
        }
    }

    /// Check a GLMM's β start for separation before using it
    /// (`GlmmWorkspace::check_start_separation`). A no-op on every other route.
    pub(crate) fn check_start_separation(&mut self) {
        match &mut self.kind {
            FitKind::Glmm { ws } => ws.check_start_separation = true,
            FitKind::GlmmNb { ws } => ws.check_start_separation = true,
            _ => {}
        }
    }

    /// Read `max_cores: None` as the caller's rayon pool instead of one core.
    pub(crate) fn use_caller_pool(&mut self) {
        if self.max_cores.is_none() && self.nagq > 1 {
            self.kind.set_cores(AgqCores::caller_pool());
        }
    }

    /// Debug builds: under the fixed-design promise, panics when this call's
    /// `x`, random-effect-only columns `z` or weights differ from those of the
    /// last full setup, compared by a hash (no copy of the design is kept).
    #[cfg(debug_assertions)]
    fn check_fixed_design(&mut self, x: &[f64], z: &[f64], weights: Option<&[f64]>, n: usize) {
        use std::hash::{Hash, Hasher};
        if !self.fixed_design {
            return;
        }
        let mut h = std::hash::DefaultHasher::new();
        x.iter().for_each(|v| v.to_bits().hash(&mut h));
        z.iter().for_each(|v| v.to_bits().hash(&mut h));
        if let Some(w) = weights {
            w.iter().for_each(|v| v.to_bits().hash(&mut h));
        }
        let h = h.finish();
        if self.design_rows == Some(n) {
            assert_eq!(
                h, self.design_hash,
                "fit_on: set_fixed_design(true) promises the x, re_columns and weights of the last full setup, and this call's differ"
            );
        }
        self.design_hash = h;
    }
}

impl FitWorkspace {
    /// The profile kernel over the workspace an ML fit left, its coordinates
    /// labelled in declaration order. `None` off the LMM path.
    pub(crate) fn profile_kernel(&mut self) -> Option<ProfileKernel<'_>> {
        let FitKind::Lmm { ws, .. } = &mut self.kind else {
            return None;
        };
        let n_slots = 1 + ws.kernel.groupings().extra_q.len();
        let group_of_slot: Vec<usize> = (0..n_slots).map(|b| self.perm.map_index(b)).collect();
        Some(ProfileKernel::new(
            ws,
            &self.scaling,
            &self.units,
            &group_of_slot,
        ))
    }
}

#[cfg(test)]
impl FitWorkspace {
    /// The LMM workspace and this draw's column map and units, as a fit left
    /// them (the profile intervals search there). `None` on every non-LMM
    /// workspace.
    pub(crate) fn lmm_parts(&mut self) -> Option<(&mut LmmWorkspace, &ColumnScaling, &Units)> {
        match &mut self.kind {
            FitKind::Lmm { ws, .. } => Some((ws, &self.scaling, &self.units)),
            _ => None,
        }
    }

    /// Start the LMM's QR kernel on the rows of the last draw (`data` is that
    /// draw's), and return whether the design is one it covers; nothing is
    /// started when it is not.
    pub(crate) fn lmm_start_qr(&mut self, data: &Data<'_>) -> bool {
        let FitKind::Lmm { ws } = &mut self.kind else {
            panic!("lmm_start_qr: not an LMM workspace");
        };
        if !ws.kernel.qr_covers() {
            return false;
        }
        let n = data.design.n;
        ws.kernel.start_qr(
            self.x_mat.as_ref().subrows(0, n),
            self.z_mat.as_ref().subrows(0, n),
            self.units.y(data.y),
            &self.ids.primary,
            &self.ids.extra,
            self.units.weights(data.design.weights),
        );
        true
    }

    /// Re-accumulate the last draw's rows (`data` is that draw's) on the
    /// weights `w_hat` in place of ŵ, a full accumulation.
    pub(crate) fn lmm_accumulate(
        &mut self,
        data: &Data<'_>,
        w_hat: Option<&[f64]>,
    ) -> Result<(), FitError> {
        let FitKind::Lmm { ws } = &mut self.kind else {
            panic!("lmm_accumulate: not an LMM workspace");
        };
        let (n, p) = (data.design.n, self.p);
        super::lmm::accumulate_lmm_rows(
            ws,
            self.x_mat.as_ref().subrows(0, n),
            self.z_mat.as_ref().subrows(0, n),
            self.units.y(data.y),
            n,
            p,
            &self.ids.primary,
            &self.ids.extra,
            w_hat,
            false,
            self.criterion.expect("an LMM workspace has a criterion"),
        )
    }

    /// The current kernel's rounding estimate of the deviance at the fit's
    /// θ̂, in deviance units: `r_sq_floor/σ̂² + pivot_noise`, read right after
    /// a deviance evaluation there (the `precision_limited` check divided by
    /// σ̂²).
    pub(crate) fn lmm_endpoint_precision(&mut self) -> f64 {
        let FitKind::Lmm { ws } = &mut self.kind else {
            panic!("lmm_endpoint_precision: not an LMM workspace");
        };
        let theta = ws.theta.clone();
        ws.kernel.deviance(&theta);
        ws.kernel.r_sq_floor() / ws.kernel.sigma_sq() + ws.kernel.pivot_noise()
    }

    /// The grouping reorder this workspace was built under.
    pub(crate) fn perm(&self) -> &Perm {
        &self.perm
    }

    pub(crate) fn is_ols(&self) -> bool {
        matches!(self.kind, FitKind::Ols { .. })
    }
    pub(crate) fn is_glm(&self) -> bool {
        matches!(self.kind, FitKind::Glm { .. })
    }
    pub(crate) fn is_lmm(&self) -> bool {
        matches!(self.kind, FitKind::Lmm { .. })
    }
    /// Which LMM kernel the LMM arm built: the routing bit `classify_design`
    /// handed [`build_workspace`], readable again after the fact. Both are
    /// `false` on every non-LMM workspace.
    pub(crate) fn is_lmm_dense(&self) -> bool {
        matches!(
            self.kind,
            FitKind::Lmm {
                ws: LmmWorkspace {
                    kernel: crate::lmm::LmmKernel::Dense { .. },
                    ..
                },
                ..
            }
        )
    }
    pub(crate) fn is_lmm_sparse(&self) -> bool {
        matches!(
            self.kind,
            FitKind::Lmm {
                ws: LmmWorkspace {
                    kernel: crate::lmm::LmmKernel::Sparse { .. },
                    ..
                },
                ..
            }
        )
    }
    pub(crate) fn is_glmm(&self) -> bool {
        matches!(self.kind, FitKind::Glmm { .. })
    }
    /// The criterion the LMM kernel carries: `None` on every non-LMM
    /// workspace, and on a sparse one no `fit_on` has built the kernel of.
    pub(crate) fn kernel_criterion(&self) -> Option<Criterion> {
        let FitKind::Lmm { ws, .. } = &self.kind else {
            return None;
        };
        match &ws.kernel {
            crate::lmm::LmmKernel::Dense { fit, .. } => Some(fit.criterion),
            crate::lmm::LmmKernel::Sparse { ws, .. } => ws.as_ref().map(|s| s.criterion),
        }
    }
    /// The GLMM workspace and this draw's column map, as [`Self::lmm_parts`].
    /// `None` on every non-GLMM workspace and on the negative-binomial GLMM's.
    pub(crate) fn glmm_parts(&self) -> Option<(&GlmmWorkspace, &ColumnScaling)> {
        match &self.kind {
            FitKind::Glmm { ws } => Some((ws, &self.scaling)),
            _ => None,
        }
    }
    pub(crate) fn is_prebuilt(&self) -> bool {
        matches!(self.kind, FitKind::GlmNb)
    }
    pub(crate) fn is_glmm_nb(&self) -> bool {
        matches!(self.kind, FitKind::GlmmNb { .. })
    }
    /// Whether a GLMM fit on this workspace had its warm θ₀ kept by the start
    /// guard: only then does `fit_glmm` build the warm stage-1 solver
    /// (`GlmmWorkspace::solver_stage1_warm`). `false` on every non-GLMM
    /// workspace.
    pub(crate) fn glmm_guard_kept_warm_start(&self) -> bool {
        match &self.kind {
            FitKind::Glmm { ws } => ws.solver_stage1_warm.is_some(),
            FitKind::GlmmNb { ws } => ws.solver_stage1_warm.is_some(),
            _ => false,
        }
    }
}

/// Every slope index a random-effect block of `model` reads (none on a
/// fixed-only spec): [`ColumnScaling::with_re_slopes`] takes those below `p`,
/// [`re_only_count`] the rest.
pub(crate) fn re_slope_columns(model: &ModelSpec) -> impl Iterator<Item = usize> + '_ {
    model
        .re
        .iter()
        .flat_map(|re| {
            let extra = re.extra_groupings.iter().flat_map(|g| g.slopes.iter());
            re.slopes.iter().chain(extra)
        })
        .map(|&c| c as usize)
}

/// The slope indices of `model` that must not be centered, for
/// [`ColumnScaling::with_re_slopes`] (which takes those below `p`; a
/// random-effect-only column is never centered): those in a term without the
/// random intercept (every slope of a grouping that has none). Centering such a
/// column puts `−mⱼ·bⱼ` on an intercept outside its term's covariance, or on
/// no intercept at all, which is another model. Empty `terms` is one
/// unstructured term over the intercept and every slope: none.
pub(crate) fn re_uncentered_columns(model: &ModelSpec) -> impl Iterator<Item = usize> + '_ {
    model
        .re
        .iter()
        .flat_map(|re| {
            let extra = re.extra_groupings.iter().flat_map(|g| g.terms.iter());
            re.terms.iter().chain(extra)
        })
        .filter(|t| !t.intercept)
        .flat_map(|t| t.slopes.iter())
        .map(|&c| c as usize)
}

/// Size `spec` from `ids` (each grouping's level count), classify the design
/// once and allocate its workspace for `n_max` rows. On a mixed spec the ids
/// must have `n_max` rows; the workspace keeps them, in the slot order the
/// sizing may have reordered them into, and every [`fit_on`] call fits those
/// rows. A caller with other ids builds another workspace. A fixed-only spec
/// ignores `ids`, and `n_max` is then a row capacity. Fixed-only (`re: None`)
/// bypasses `classify_design`.
///
/// # Panics
///
/// With the message of the [`crate::FitError`] the stable entry would return,
/// on a spec the kernels do not support or an option value no model takes
/// (the entry's model-shape check), and on a mixed spec whose `ids` do not
/// match it (`n_max` rows per vector, one vector per extra grouping).
pub fn build_workspace(
    spec: &ModelSpec,
    ids: &GroupIds,
    n_max: usize,
    p: usize,
    opts: &FitOptions,
) -> FitWorkspace {
    // The same spec-shape check the stable entry runs, so the loop tier
    // cannot build a workspace for a shape the kernels do not support. The
    // load-bearing one here is the ≤1 `NestedWithin` rule: `classify_design` does
    // not count nestings, so without this a second nested grouping would route
    // `NoZ` and silently share the first one's RE-column block.
    // The loop tier refuses survey weights, so an automatic `nagq` is Laplace.
    let nagq = opts.nagq.max(1);
    if let Err(e) = check_model_shape(spec, nagq) {
        panic!("{e}");
    }
    let (sized, ids, perm) = match spec.re.as_ref() {
        Some(re) => {
            if let Err(e) = check_group_ids(re, ids, n_max) {
                panic!("{e}");
            }
            let (sized, ids, perm) = spec_sized_from_ids(spec, ids, opts.condvar);
            (sized, ids.into_owned(), perm)
        }
        None => (
            spec_sized_from_ids(spec, ids, opts.condvar).0,
            GroupIds::default(),
            Perm::IDENTITY,
        ),
    };
    let sized = &sized;
    let criterion = resolve_criterion(&sized.spec, opts);
    let targets = opts.se_for.columns(p).into_owned();
    let t = targets.len();
    let mut kind = match (&sized.spec.family, sized.spec.re.as_ref()) {
        (Family::Gaussian, None) => FitKind::Ols {
            ws: OlsWorkspace::new(n_max, p, t),
        },
        (Family::NegativeBinomial { .. }, None) => FitKind::GlmNb,
        // Spelled out rather than `(_, None)` so adding a family (or a binomial
        // link) is a compile error here instead of silently routing to IRLS.
        (
            Family::Poisson { .. }
            | Family::Gamma { .. }
            | Family::InverseGaussian { .. }
            | Family::Binomial {
                link: BinomialLink::Probit | BinomialLink::Logit | BinomialLink::Cloglog,
            },
            None,
        ) => FitKind::Glm {
            buf: GlmScratchBuf::new(n_max, p, t),
        },
        (family, Some(_)) => {
            let (slope_cols, extra_slope_cols) = super::glmm::re_slope_cols(&sized.spec);
            let solver = classify_design(sized, opts.condvar);
            match family {
                // Every mixed design reaches one entry point per family and
                // picks its kernel behind it: `fit_lmm` over the dense or the
                // sparse-Z profiled objective, `fit_glmm` over its three
                // `A`-layouts.
                Family::Gaussian => {
                    let mut ws = LmmWorkspace::for_cluster_spec_ext(
                        p,
                        sized,
                        &slope_cols,
                        &extra_slope_cols,
                        solver == Solver::Sparse,
                    );
                    // The sparse kernel takes it when `accumulate_lmm_rows`
                    // builds it.
                    if let crate::lmm::LmmKernel::Dense { fit, .. } = &mut ws.kernel {
                        fit.criterion = criterion.expect("a Gaussian mixed model has a criterion");
                    }
                    FitKind::Lmm { ws }
                }
                Family::NegativeBinomial { .. } => FitKind::GlmmNb {
                    ws: Box::new(GlmmWorkspace::for_cluster_spec_ext(
                        p,
                        &SizedSpec {
                            spec: super::glmm::nb_spec(&sized.spec),
                            ..sized.clone()
                        },
                        n_max,
                        &slope_cols,
                        &extra_slope_cols,
                        nagq,
                    )),
                },
                _ => {
                    let ws = GlmmWorkspace::for_cluster_spec_ext(
                        p,
                        sized,
                        n_max,
                        &slope_cols,
                        &extra_slope_cols,
                        nagq,
                    );
                    FitKind::Glmm { ws }
                }
            }
        }
    };
    if nagq > 1 {
        kind.set_cores(AgqCores::new(opts.max_cores));
    }
    // θ width of the kernel this build picked — read off the built groupings, not
    // off the spec, so it is the length the solver will actually hand back. The
    // fixed-only and GLM-NB routes carry no θ and get an empty buffer.
    let n_theta = match &kind {
        FitKind::Lmm { ws, .. } => ws.kernel.groupings().n_theta(),
        FitKind::Glmm { ws, .. } => ws.n_theta,
        FitKind::GlmmNb { ws } => ws.n_theta,
        FitKind::Ols { .. } | FitKind::Glm { .. } | FitKind::GlmNb => 0,
    };
    let re_len = kind.groupings().map_or(0, |g| g.re_map_scratch_len());
    let s = re_only_count(re_slope_columns(&sized.spec), p);
    FitWorkspace {
        n_max,
        p,
        s,
        sized: sized.clone(),
        ids,
        perm,
        nagq,
        criterion,
        n_targets: t,
        targets,
        max_cores: opts.max_cores,
        condvar: opts.condvar,
        theta_declared_buf: vec![0.0; n_theta],
        scaling: ColumnScaling::with_re_slopes(
            p,
            re_slope_columns(&sized.spec).filter(|&c| c < p),
            re_uncentered_columns(&sized.spec).filter(|&c| c < p),
        ),
        units: Units::new(sized.spec.family, n_max, p),
        shift_ws: (sized.spec.family == Family::Gaussian).then(|| super::ols::ShiftBuf::new(p)),
        prestandardized: false,
        fixed_design: false,
        design_rows: None,
        #[cfg(debug_assertions)]
        design_hash: 0,
        beta_caller: vec![0.0; p.max(1)],
        re_map_scratch: vec![0.0; re_len],
        x_mat: Mat::<f64>::zeros(n_max.max(1), p.max(1)),
        z_mat: Mat::<f64>::zeros(n_max, s),
        start_permuted: StartValues {
            beta: Vec::with_capacity(p),
            theta: Vec::with_capacity(crate::consts::MAX_THETA),
            dispersion: None,
        },
        kind,
    }
}

/// This draw's [`Units`] on rows `0..n`, the sequence [`fit_on`] runs and
/// the test baselines that fit outside it share: the weight scale and, with
/// `shift` (Gaussian), the shift's factor when `new_weights` (a fixed design
/// keeps the last draw's), the response scale and offset centre, and with
/// `shift` the response shift on x̃ = `x_mat`, standardized through `map`. `x` is the caller's row-major
/// design; `weights` and `offset` are the caller's.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_units(
    units: &mut Units,
    shift: Option<&mut super::ols::ShiftBuf>,
    new_weights: bool,
    x: &[f64],
    x_mat: faer::MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    n: usize,
    p: usize,
    map: &ColumnScaling,
) {
    let mut shift = shift;
    if new_weights {
        units.compute(weights, n);
        if let Some(sw) = shift.as_deref_mut() {
            sw.factor(x_mat, units.weights(weights), n, p);
        }
    }
    units.compute_response(x, y, weights, offset, n, p);
    if let Some(sw) = shift {
        units.compute_gaussian(x_mat, y, weights, offset, sw, n, map);
    }
}

// ---------------------------------------------------------------------------
// fit_on — shape pin, option check, dispatch, return FitView
// ---------------------------------------------------------------------------

/// Fit `data` on a prebuilt workspace, with the ids it was built with, and
/// return the lean [`FitView`]. `data` carries no ids (the workspace owns
/// them); its weights and offset may change from call to call. The route is
/// pinned by the build shape: `fit_on` hard-panics on any per-call shape (n,
/// p, the random-effect-only column count `s` the spec's slopes read; on a
/// mixed workspace `n` must be the build's) or frozen-option (nagq,
/// the criterion `reml` resolves to, the number of SE columns,
/// max_cores, condvar) mismatch, and on a `data` with ids. The solver is the one
/// the stable entry runs; only the workspace lifecycle differs by caller.
///
/// The data, however, is the caller's responsibility — the stable entry
/// validates and salvages where `fit_on` trusts:
/// - **Start values.** A `start.beta` or `start.theta` of the wrong width or
///   with a non-finite entry, or a dispersion that is not finite and > 0, is
///   dropped: that component cold-starts. The OLS and GLM routes read neither,
///   as [`crate::fit_with_start`] says; a warm GLM loop calls `glm_irls_fit`.
/// - **Weights and offsets.** A weights vector longer than `n` is accepted, but
///   `lmm_view_to_fit`'s `−Σ log wᵢ` correction sums the whole vector, so the LMM
///   deviance and loglik come out wrong. Non-finite weights or offsets propagate
///   as NaN; the GLMM route panics on a length mismatch instead.
/// - **Rank deficiency.** The stable entry drops aliased fixed-effect columns
///   and refits (lme4 behaviour); `fit_on` hands the design to the solver whole,
///   and whether it comes back NaN-filled or fitted-and-flagged is settled by
///   the arithmetic on that draw. Checking is the caller's job, per draw: read
///   `converged`, `ill_conditioned` and `se_unavailable` off
///   [`FitView::diagnostics`].
/// - **Separation.** A GLMM β start is used as given; the stable entry first
///   fits the fixed-effects GLM and stops as `separated` when that GLM has no
///   finite maximum, as a cold start does.
///
/// # Errors
///
/// [`FitError::Envelope`] when the random-effect pattern of a sparse LMM or
/// GLMM is too large for the sparse factorization (an index overflow or an
/// allocation failure in faer's symbolic Cholesky), on the draw that builds
/// the factor. [`FitError::Unsupported`] on a `data` with
/// [`Data::survey_weights`]: survey fits run through [`crate::fit`] only.
pub fn fit_on<'a>(
    ws: &'a mut FitWorkspace,
    data: &Data<'_>,
    start: Option<&StartValues>,
    opts: &FitOptions,
) -> Result<FitView<'a>, FitError> {
    fit_on_hinted(ws, data, start, None, opts)
}

/// Test-only: route a GLMM workspace's outer search to BOBYQA (the gradient
/// route off), so a test of a BOBYQA-route property runs
/// on that route whatever the shape. A no-op on every other workspace kind.
#[cfg(test)]
pub(crate) fn force_bobyqa_route(ws: &mut FitWorkspace) {
    if let FitKind::Glmm { ws, .. } = &mut ws.kind {
        ws.route_plan = crate::optim::OuterOptimizer::Bobyqa;
    }
}

/// The [`CurvatureHint`] at the optimum of the last fit on `ws`, for passing
/// to [`fit_on_hinted`] on later draws. `None` when that fit did not search
/// with BFGS, or when the curvature there is not positive definite. BFGS
/// searches LMMs whose random slopes are all on one grouping (the hint then
/// costs `n_θ + 1` deviance and gradient evaluations), and binomial,
/// Poisson and Gamma Laplace GLMMs with at least two θ on the blocked or
/// structured layout (the hint is the pilot search's own final estimate and
/// costs nothing). Call it once, on a pilot fit, right after it.
pub fn curvature_hint(ws: &mut FitWorkspace) -> Option<CurvatureHint> {
    match &mut ws.kind {
        FitKind::Lmm { ws, .. } => crate::lmm::lmm_curvature_hint(ws),
        FitKind::Glmm { ws } => crate::glmm::glmm_curvature_hint(ws),
        _ => None,
    }
}

/// The Satterthwaite df of each target coefficient of the last fit on `ws`,
/// into `df_out` (length `p`, NaN off the columns the last `fit_on` call's
/// `se_for` selects): the stable path's [`Fit::coef_df`], run on demand (equal
/// to round-off, not bit for bit, when the fit reorders the groupings). Call
/// it after [`fit_on`] or [`fit_on_hinted`], with the view dropped; nothing
/// runs it otherwise. It reads θ̂ and never writes it, and it can leave the
/// kernel's factor and `σ̂²` off θ̂ (the finite-difference route of a wide
/// crossed tail ends at its last point), as [`curvature_hint`] does, so the
/// two give the same answers in either order and the next `fit_on` refits
/// from scratch. The pass's buffers live on the
/// workspace, built on the first call, so each later call allocates only the
/// pseudo-inverse's blocks: the same count whichever variance parameters the
/// draw pins at zero while at least one stays free, and none when the draw
/// pins them all (its df is then ν). On a rank-deficient draw the df are as
/// untrustworthy as β̂ (they can be finite on aliased columns, where the
/// stable path refits the reduced design and gives NaN): read
/// `ill_conditioned` off [`FitView::diagnostics`] first, as for [`fit_on`].
/// [`satterthwaite_with_contrasts`] runs the same pass and also gives the df
/// of pairwise contrasts.
///
/// # Errors
///
/// As [`satterthwaite_with_contrasts`]'s, with `df_out` all NaN.
///
/// # Panics
///
/// When `df_out.len()` is not the workspace's `p`, or when `ws` is a sparse
/// Gaussian LMM's and no `fit_on` has run on it. A dense one no `fit_on` has
/// filled gives [`NoDfReason::Failed`], as a fit with no endpoint does.
///
/// [`NoDfReason::Failed`]: crate::inference::NoDfReason::Failed
pub fn satterthwaite(
    ws: &mut FitWorkspace,
    df_out: &mut [f64],
) -> Result<(), crate::inference::contrast::ContrastError> {
    satterthwaite_with_contrasts(ws, df_out, &[], &mut [])
}

/// [`satterthwaite`]'s pass, also writing the df of each pair's contrast
/// `e_p − e_n` (`β_p − β_n`, in the caller's units, as
/// [`FitView::contrast_t_sq`] tests it) into `contrast_df_out`: the stable
/// path's `Fit::contrast_t` df of that contrast, capped at ν as the
/// per-target df are. A pair with an index at least the workspace's `p`, or
/// with its two indices equal, gets NaN. Neither column need be a target, and the pairs add
/// no deviance evaluation to the pass, so `df_out` is [`satterthwaite`]'s bit
/// for bit.
///
/// # Errors
///
/// `df_out` and `contrast_df_out` are then all NaN:
/// [`NoDfReason::NotGaussianMixed`] on any workspace but a Gaussian LMM's
/// (OLS included); [`NoDfReason::Failed`] when the pass failed (the
/// deviance, its derivatives, `C` or `σ̂²` not finite) or the fit had no
/// finite endpoint to run it at.
///
/// # Panics
///
/// When `df_out.len()` is not the workspace's `p` or `contrast_df_out.len()`
/// is not `contrasts.len()`, or when `ws` is a sparse Gaussian LMM's and no
/// `fit_on` has run on it. A dense one no `fit_on` has filled gives
/// [`NoDfReason::Failed`], as a fit with no endpoint does.
///
/// [`NoDfReason::NotGaussianMixed`]: crate::inference::NoDfReason::NotGaussianMixed
/// [`NoDfReason::Failed`]: crate::inference::NoDfReason::Failed
pub fn satterthwaite_with_contrasts(
    ws: &mut FitWorkspace,
    df_out: &mut [f64],
    contrasts: &[(u32, u32)],
    contrast_df_out: &mut [f64],
) -> Result<(), crate::inference::contrast::ContrastError> {
    use crate::inference::contrast::{ContrastError, NoDfReason};
    assert_eq!(
        df_out.len(),
        ws.p,
        "satterthwaite: df_out.len() must be the workspace's p"
    );
    assert_eq!(
        contrast_df_out.len(),
        contrasts.len(),
        "satterthwaite: contrast_df_out.len() must be contrasts.len()"
    );
    df_out.fill(f64::NAN);
    contrast_df_out.fill(f64::NAN);
    let FitKind::Lmm { ws: lmm, .. } = &mut ws.kind else {
        return Err(ContrastError::NoDf(NoDfReason::NotGaussianMixed));
    };
    // β̂ holds a NaN whenever `fit_lmm` found no finite endpoint (it NaN-fills
    // β̂ there), the case the stable path records as a failed pass without
    // running one. `n_rows ≤ p` (a dense `p = 0` design accumulates no rows,
    // and neither does a workspace no `fit_on` has filled) has no endpoint
    // either (no pass can run there).
    if lmm.recovery.betas.iter().any(|b| b.is_nan())
        || lmm.kernel.n_rows() <= lmm.recovery.betas.len()
    {
        return Err(ContrastError::NoDf(NoDfReason::Failed));
    }
    if !crate::lmm::satterthwaite::pass_targets(
        lmm,
        &ws.scaling,
        &ws.units,
        &ws.targets,
        df_out,
        contrasts,
        contrast_df_out,
    ) {
        return Err(ContrastError::NoDf(NoDfReason::Failed));
    }
    Ok(())
}

/// The stable path's Satterthwaite step, run by `fit_checked` right after
/// [`FitView::into_fit`] while `ws` still holds the fit's kernel: on a
/// Gaussian LMM workspace it stores the switched-off record when
/// `opts.satterthwaite` is `false`; otherwise, when the fit has a finite
/// deviance, it runs the pass at θ̂, fills [`Fit::coef_df`] on the target
/// columns, stores the state with its free θ coordinates in declaration order
/// and pushes [`Note::SatterthwaiteCurvature`] when [`curvature_note`] says
/// so; without one, it records a failed pass
/// ([`record_failed_pass`]). A no-op on every other workspace kind. It
/// writes no other field of `fit`.
pub(crate) fn attach_satterthwaite(ws: &mut FitWorkspace, fit: &mut Fit, opts: &FitOptions) {
    use crate::lmm::satterthwaite::{free_coordinates, pass, SatterthwaiteState};
    let FitKind::Lmm { ws: lmm, .. } = &mut ws.kind else {
        return;
    };
    if !opts.satterthwaite {
        fit.satterthwaite = Some(SatterthwaiteState::switched_off());
        return;
    }
    // No fixed coefficients means no df to compute; the ports' `no_coefficients`
    // warning on such a fit already says why it failed.
    if ws.p == 0 {
        fit.satterthwaite = Some(SatterthwaiteState::failed_record());
        return;
    }
    // A finite deviance is the fit's re-evaluation at `ws.theta`, the θ̂ the
    // pass runs at (a `MaxFunReached` endpoint included), and the one place
    // `beta_tilde` is written, so the pass's response shift uses this fit's
    // β̂. A NaN-filled fit (no endpoint, or a non-finite re-evaluation there)
    // has neither: no pass runs, and the fit records a failed one.
    if !fit.deviance.is_finite() {
        record_failed_pass(fit);
        return;
    }
    let mut state = pass(lmm, &ws.scaling, &ws.units);
    // Before `coef_df`, so the df here and every later reader of the stored
    // state sum over the coordinates in the same order.
    if !ws.perm.is_identity() {
        let g = lmm.kernel.groupings();
        let free = free_coordinates(g, &lmm.theta);
        free_coordinates_to_declared(&mut state, &free, &ws.perm, g);
    }
    let df = state.coef_df();
    for &t in opts.se_for.columns(ws.p).iter() {
        fit.coef_df[t as usize] = df[t as usize];
    }
    if let Some(note) = curvature_note(&state, fit.converged()) {
        fit.diagnostics.notes.push(note);
    }
    fit.satterthwaite = Some(state);
}

/// Puts a pass's free θ coordinates into the caller's declaration order.
/// `free` holds their θ indices in slot order; they are sorted by their
/// position in the declaration-order θ, i.e. by (declared grouping, position
/// inside its block).
fn free_coordinates_to_declared(
    st: &mut crate::lmm::satterthwaite::SatterthwaiteState,
    free: &[usize],
    perm: &Perm,
    g: &LmmGroupings,
) {
    let n = free.len();
    debug_assert_eq!(st.jac_theta.len(), n);
    debug_assert_eq!((st.a_eff.nrows(), st.a_eff.ncols()), (n + 1, n + 1));
    // `at[d]`: the slot θ index at declared position d; `pos` inverts it.
    let mut at: Vec<usize> = (0..g.n_theta()).collect();
    perm.swap_blocks(&mut at, |b| slot_vech(g, b));
    let mut pos = vec![0; at.len()];
    for (d, &i) in at.iter().enumerate() {
        pos[i] = d;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| pos[free[i]]);
    order.push(n); // τ stays last
    st.jac_theta = order[..n]
        .iter()
        .map(|&k| st.jac_theta[k].clone())
        .collect();
    st.a_eff = Mat::from_fn(n + 1, n + 1, |r, c| st.a_eff[(order[r], order[c])]);
}

/// Record on a Gaussian LMM fit with no finite endpoint (a non-finite
/// endpoint, in the note's terms) a failed pass without running one: the
/// failed record and its note, `nonfinite` set.
pub(crate) fn record_failed_pass(fit: &mut Fit) {
    let record = crate::lmm::satterthwaite::SatterthwaiteState::failed_record();
    if let Some(note) = curvature_note(&record, fit.converged()) {
        fit.diagnostics.notes.push(note);
    }
    fit.satterthwaite = Some(record);
}

/// The note a pass's state raises at an endpoint that did or did not
/// converge: when a direction of `H_p` was dropped or negative, when the
/// endpoint did not converge, or when the pass failed; `None` otherwise.
pub(crate) fn curvature_note(
    state: &crate::lmm::satterthwaite::SatterthwaiteState,
    converged: bool,
) -> Option<Note> {
    let raise = state.dropped > 0 || state.negative > 0 || !converged || state.is_failed();
    raise.then_some(Note::SatterthwaiteCurvature {
        dropped: state.dropped as u32,
        negative: state.negative as u32,
        converged,
        nonfinite: state.is_failed(),
    })
}

/// [`fit_on`] with a [`CurvatureHint`] for the gradient search, taken from a
/// pilot fit by [`curvature_hint`] and passed with every draw. The fit only
/// reads it, so results depend on (data, start, hint) and not on the order of
/// the calls. It is used where the fit searches with BFGS (LMMs whose random
/// slopes are all on one grouping, when the per-group route is armed for the
/// draw; binomial, Poisson and Gamma Laplace GLMMs with at least two θ on the
/// blocked or structured layout) and ignored where it searches with BOBYQA.
///
/// # Panics
///
/// As [`fit_on`], and when `hint` was taken on a workspace of another kind or
/// search dimension (a hint applies to LMM workspaces of its own `n_θ`, and
/// to GLMM workspaces of its own `n_θ + p`, + 1 on a Gamma fit whose
/// dispersion is not held; `n_θ` without the θ entries a grouping's terms hold
/// at zero).
///
/// # Errors
///
/// As [`fit_on`].
pub fn fit_on_hinted<'a>(
    ws: &'a mut FitWorkspace,
    data: &Data<'_>,
    start: Option<&StartValues>,
    hint: Option<&CurvatureHint>,
    opts: &FitOptions,
) -> Result<FitView<'a>, FitError> {
    if data.design.survey.is_some() {
        return Err(FitError::Unsupported(
            crate::survey::WORKSPACE_REFUSED.into(),
        ));
    }
    if let Some(h) = hint {
        let dim = match &ws.kind {
            FitKind::Lmm { ws, .. } => ws.kernel.groupings().n_free_theta(),
            // `opts.dispersion`: the workspace's held φ is set later, by the fit.
            FitKind::Glmm { ws } => {
                let n_free = ws.groupings.n_free_theta();
                crate::glmm::grad_search_dim(
                    ws.family,
                    n_free,
                    ws.p,
                    opts.dispersion.held().is_some(),
                )
            }
            _ => panic!("fit_on_hinted: a curvature hint applies to LMM and GLMM workspaces only"),
        };
        assert_eq!(
            h.dim(),
            dim,
            "fit_on_hinted: curvature hint dimension {} != the workspace's search dimension {dim}",
            h.dim()
        );
    }
    let Design {
        x,
        n,
        p: data_p,
        re,
        s,
        ids: data_ids,
        weights,
        offset,
        survey: _,
    } = data.design;
    let z = re.unwrap_or(&[]);
    let y = data.y;
    let p = ws.p;
    assert!(
        data_ids.is_none(),
        "fit_on: the workspace owns its ids, so the data must carry none"
    );
    assert_eq!(
        data_p, p,
        "fit_on: shape mismatch — p={data_p} vs build p={p}"
    );
    assert!(
        n <= ws.n_max,
        "fit_on: shape mismatch — n={n} exceeds build n_max={}",
        ws.n_max
    );
    assert_eq!(
        y.len(),
        n,
        "fit_on: shape mismatch — y.len()={} vs n={n}",
        y.len()
    );
    assert_eq!(
        x.len(),
        n * p,
        "fit_on: shape mismatch — x.len()={} vs n*p={}",
        x.len(),
        n * p
    );
    assert_eq!(
        s, ws.s,
        "fit_on: shape mismatch — re_columns s={s} vs the spec's s={}",
        ws.s
    );
    assert_eq!(
        z.len(),
        n * s,
        "fit_on: shape mismatch — re_columns len={} vs n*s={}",
        z.len(),
        n * s
    );
    assert_eq!(opts.nagq.max(1), ws.nagq, "fit_on: nagq is frozen at build");
    assert_eq!(
        resolve_criterion(&ws.sized.spec, opts),
        ws.criterion,
        "fit_on: reml is frozen at build"
    );
    // Filled in place: `SeFor::columns` builds the `All` list fresh, one heap
    // block per draw.
    ws.targets.clear();
    match &opts.se_for {
        SeFor::All => ws.targets.extend(0..p as u32),
        SeFor::Only(cols) => ws.targets.extend_from_slice(cols),
    }
    assert_eq!(
        ws.targets.len(),
        ws.n_targets,
        "fit_on: target count is frozen at build"
    );
    assert_eq!(
        opts.max_cores, ws.max_cores,
        "fit_on: max_cores is frozen at build"
    );
    assert_eq!(
        opts.condvar, ws.condvar,
        "fit_on: condvar is frozen at build"
    );

    // A mixed workspace fits the rows of the ids it owns.
    if ws.sized.spec.re.is_some() {
        assert_eq!(
            n, ws.n_max,
            "fit_on: shape mismatch — n={n} but a mixed workspace fits the n={} rows of its ids",
            ws.n_max
        );
    }

    #[cfg(debug_assertions)]
    ws.check_fixed_design(x, z, weights, n);
    let FitWorkspace {
        kind,
        scaling,
        units,
        shift_ws,
        prestandardized,
        fixed_design,
        design_rows,
        theta_declared_buf,
        beta_caller,
        re_map_scratch,
        x_mat,
        z_mat,
        start_permuted,
        perm,
        sized,
        ids,
        criterion,
        targets,
        ..
    } = ws;
    let perm: &'a Perm = perm;
    let sized: &SizedSpec = sized;
    let ids: &'a GroupIds = ids;

    // Column statistics for this draw, once, before any route reads X: the fit
    // runs on x̃ = (x − m)/s and reports through B and N (`standardize`).
    // Under the fixed-design promise both, and the LMM design statistics
    // below, are the previous call's, unless the previous LMM fit retried:
    // its statistics and weight scale are then not the plain ones.
    let same_design = *fixed_design
        && *design_rows == Some(n)
        && !matches!(&*kind, FitKind::Lmm { ws } if ws.retried());
    if !same_design {
        scaling.compute(x, n, p, weights, !*prestandardized);
        scaling.compute_re_only(z, n, s, weights);
        fill_col_major_std(x_mat, x, n, p, 0, scaling);
        fill_col_major_std(z_mat, z, n, s, p, scaling);
        *design_rows = fixed_design.then_some(n);
    }
    let x_mat = x_mat.as_ref().subrows(0, n);
    let z_mat = z_mat.as_ref().subrows(0, n);
    draw_units(
        units,
        shift_ws.as_mut(),
        !same_design,
        x,
        x_mat,
        y,
        weights,
        offset,
        n,
        p,
        scaling,
    );
    let scaling: &'a ColumnScaling = scaling;

    // Starts arrive in the caller's units and DECLARATION order — the order
    // `FitView::theta` reports θ̂ in, so a warm-start carry round-trips — while
    // the kernels index θ by slot and fit the standardized design. A component
    // of the wrong width or with a non-finite entry (a failed draw's NaN carry)
    // is dropped, a cold start for it, as is a dispersion that is not finite
    // and > 0; θ is moved to slot order, and on the θ routes both are mapped
    // onto the standardized design
    // (`start_to_design`). This is
    // the input side of the pair; `unpermute_fit`/`FitView::theta` are the
    // output side.
    let n_theta = theta_width(sized.spec.re.as_ref());
    let maps_start = kind.groupings().filter(|_| !scaling.is_identity());
    let usable = |v: &[f64], width: usize| v.len() == width && v.iter().all(|x| x.is_finite());
    let usable_dispersion = |d: &f64| d.is_finite() && *d > 0.0;
    let as_given = |s: &StartValues| {
        (s.beta.is_empty() || usable(&s.beta, p))
            && (s.theta.is_empty() || (usable(&s.theta, n_theta) && perm.is_identity()))
            && s.dispersion.is_none_or(|d| usable_dispersion(&d))
    };
    let start = match start {
        Some(s) if maps_start.is_some() || !as_given(s) => {
            // Refilled in place rather than cloned: on a reordering or
            // standardizing workspace this runs on every draw of a warm loop.
            let dst = start_permuted;
            dst.beta.clear();
            if usable(&s.beta, p) {
                dst.beta.extend_from_slice(&s.beta);
            }
            dst.theta.clear();
            if usable(&s.theta, n_theta) {
                dst.theta.extend_from_slice(&s.theta);
                // Block d of the declaration-order θ is slot `map_index(d)`'s.
                if let Some(re) = sized.spec.re.as_ref() {
                    perm.swap_blocks(&mut dst.theta, |d| {
                        let q = 1 + match perm.map_index(d) {
                            0 => re.slopes.len(),
                            s => re.extra_groupings[s - 1].slopes.len(),
                        };
                        q * (q + 1) / 2
                    });
                }
            }
            dst.dispersion = s.dispersion.filter(usable_dispersion);
            if let Some(g) = maps_start {
                start_to_design(dst, scaling, g, re_map_scratch);
            }
            Some(&*dst)
        }
        unchanged => unchanged,
    };

    // Set on every call, so a reused workspace never keeps an earlier flag.
    match &mut *kind {
        FitKind::Lmm { ws } => ws.stop.clone_from(&opts.stop),
        FitKind::Glmm { ws } => ws.stop.clone_from(&opts.stop),
        FitKind::GlmmNb { ws } => ws.stop.clone_from(&opts.stop),
        FitKind::Ols { .. } | FitKind::Glm { .. } | FitKind::GlmNb => {}
    }
    // The Gaussian mixed fit runs its retries here, while `units` is still
    // mutable: the rescale retry moves the weight scale `s` it holds.
    let mut lmm_fit = match &mut *kind {
        FitKind::Lmm { ws: lmm_ws } => Some(super::lmm::lmm_fit_with_retries(
            lmm_ws,
            units,
            x_mat,
            z_mat,
            y,
            weights,
            n,
            p,
            ids,
            same_design,
            criterion.expect("an LMM workspace has a criterion"),
            targets,
            warm_theta(start),
            hint,
            scaling,
        )?),
        _ => None,
    };
    let units: &'a Units = units;
    // The weights, response and offset every route fits on (`Units`; the
    // Gaussian routes' response holds the offset); the map back reads `units`.
    let fit_weights = units.weights(weights);
    let (fit_y, fit_offset) = (units.y(y), units.offset(offset));

    let kind = match kind {
        FitKind::Ols { ws: ols_ws } => FitViewKind::Ols(super::ols::fit_ols_prebuilt(
            ols_ws,
            x_mat,
            fit_y,
            fit_weights,
            None,
            n,
            p,
            targets.as_slice(),
            scaling,
            units,
        )),
        FitKind::Glm { buf } => FitViewKind::Glm(super::glm::fit_glm_prebuilt(
            sized.spec.family,
            f64::NAN,
            x_mat,
            fit_y,
            fit_weights,
            fit_offset,
            targets.as_slice(),
            buf,
            scaling,
            units,
            None,
        )),
        FitKind::Lmm { ws: lmm_ws } => FitViewKind::Lmm(super::lmm::lmm_view(
            lmm_ws,
            lmm_fit.take().expect("the LMM arm ran its fit above"),
            scaling,
            units,
        )),
        // Degenerate guard, the twin of `build_on_workspace`'s: the PIRLS
        // kernels take no width-0 fixed block, and at `n <= p` the fixed
        // effects are not estimable.
        FitKind::Glmm { ws: glmm_ws } if n <= p || p == 0 => prebuilt_kind(
            super::glmm::degenerate_glmm_fit(n, p, &glmm_ws.groupings, glmm_ws.nagq),
        ),
        FitKind::Glmm { ws: glmm_ws } => {
            // Per-draw option state, packed M columns and crossed-Schur
            // symbolic factors — what `accumulate_lmm_rows` does
            // for the LMM arm above.
            super::glmm::prep_glmm_design(
                glmm_ws,
                &ids.primary,
                &ids.extra,
                fit_weights,
                offset,
                n,
            )?;
            glmm_ws.grad_hint_in = hint.cloned();
            FitViewKind::Glmm(super::glmm::run_glmm_on(
                glmm_ws,
                x_mat,
                z_mat,
                y,
                offset,
                n,
                p,
                &sized.spec,
                &ids.primary,
                &ids.extra,
                f64::NAN,
                start,
                targets,
                opts,
                scaling,
                units,
            ))
        }
        FitKind::GlmmNb { ws: nb_ws } if n <= p || p == 0 => prebuilt_kind(
            super::glmm::degenerate_glmm_fit(n, p, &nb_ws.groupings, nb_ws.nagq),
        ),
        FitKind::GlmmNb { ws: nb_ws } => FitViewKind::Glmm(super::glmm::run_glmm_nb_on(
            nb_ws,
            x_mat,
            z_mat,
            y,
            weights,
            offset,
            n,
            p,
            &sized.spec,
            &ids.primary,
            &ids.extra,
            start,
            targets,
            opts,
            scaling,
            units,
        )?),
        FitKind::GlmNb => {
            let seed = start.and_then(|s| s.dispersion);
            let (mut fit, _) =
                super::glm::fit_glm_nb(x_mat, y, weights, fit_offset, n, p, seed, opts, scaling);
            // The fit ran on the centred offset `o − m`: its intercept takes `δ̃`.
            if let Some(i) = units.intercept() {
                fit.beta[i] += units.shift_caller(i);
            }
            prebuilt_kind(fit)
        }
    };
    let glm_dispersion = match &kind {
        FitViewKind::Glm(v) => {
            super::glm::glm_dispersion(v, y, weights, sized.spec.family, n, opts, units)
        }
        _ => f64::NAN,
    };
    let mut view = FitView::new(
        kind,
        perm,
        ids,
        theta_declared_buf,
        beta_caller,
        re_map_scratch,
        scaling,
        units,
    );
    view.glm_dispersion = glm_dispersion;
    super::check_stop(&opts.stop)?;
    Ok(view)
}

#[cfg(test)]
#[path = "core_tests.rs"]
pub(super) mod core_tests;

#[cfg(test)]
#[path = "agq_blocks_tests.rs"]
mod agq_blocks_tests;
