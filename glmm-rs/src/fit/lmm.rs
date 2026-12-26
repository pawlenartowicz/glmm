//! LMM (`Family::Gaussian`, `re: Some`) dispatch — marshals the fit entry's
//! inputs into the LMM workspace and calls `fit_lmm`. The numerical kernels
//! live in `src/lmm/mod.rs` and `src/sparse/mod.rs`; this module only builds
//! the workspace, accumulates the design, and maps `LmmFit` back to `Fit`.

use crate::inference::Objective;
use crate::lmm::{
    fit_lmm, Criterion, LmmFit, LmmGroupings, LmmKernel, LmmSuffStats, LmmWorkspace, PIN_THETA,
};
use crate::ols::pair_contrast_norm_sq;
use crate::standardize::{ColumnScaling, Units};
// Used only by the test-only `fit_mle`/`fit_lmm_into` baselines. The stable core
// reaches the LMM path via `lmm_fit_with_retries`/`lmm_view`, which take neither.
#[cfg(test)]
use crate::StartValues;

use super::common::{
    assemble_varcorr, at_theta_limit, fill_se_by_predictor, nan_vcov, vcov_from_chol,
    FitDiagnostics,
};
// Used only by the test-only `fit_mle` baseline, which builds its own throwaway
// `Mat` — the stable core reaches the LMM path via `accumulate_lmm_rows`, which
// takes a caller-filled `x_mat` directly.
#[cfg(test)]
use super::common::{as_given_design, start_to_design, warm_theta};
#[cfg(test)]
use super::SizedSpec;
use super::{DesignSummary, Fit, FitError, FitOptions, SeType};

// ---------------------------------------------------------------------------
// LMM dispatch (Estimator::Mle)
// ---------------------------------------------------------------------------

/// Accumulates the θ-independent state of the design into whichever kernel the
/// workspace holds: the dense sufficient statistics (reset + add_rows_multi),
/// or a freshly built sparse-Z Gram workspace. Takes `x_mat` rather than row-major `x` so the `fit_on` hot
/// path can fill a build-once `n_max`-sized buffer and pass a `subrows(0, n)`
/// view in, instead of allocating a fresh `Mat` every call; the test-only
/// `fit_mle` baseline builds its own throwaway `Mat` via `as_given_design`.
/// `criterion` is the workspace's frozen one: a sparse kernel built here
/// takes it (the dense scratch has carried it since the build). `z_mat` is
/// the `n × s` random-effect-only columns, standardized like `x_mat`.
/// `weights` are the ones the fit runs on, `ŵ = w/s` (`Units::weights`): the
/// θ-search runs on them, which keeps θ's internal box (`PIN_THETA`/
/// `THETA_HI`) meaningful whatever the raw scale of `w`. Errs only when the
/// sparse kernel is built and its pattern is too large to factor
/// ([`crate::sparse::pattern_too_large`]).
#[allow(clippy::too_many_arguments)] // marshals the kernel's (x_mat, y, n, p, ids…) surface
pub(super) fn accumulate_lmm_rows(
    ws: &mut LmmWorkspace,
    x_mat: faer::MatRef<'_, f64>,
    z_mat: faer::MatRef<'_, f64>,
    y: &[f64],
    n: usize,
    p: usize,
    cluster_ids: &[u32],
    extra_ids: &[Vec<u32>],
    weights: Option<&[f64]>,
    same_design: bool,
    criterion: Criterion,
) -> Result<(), FitError> {
    let w_for_rows = weights.map(|w| &w[..n]);

    // The kernel carries the criterion the workspace froze: set at build on the
    // dense kernel, taken from `criterion` below when the sparse one is built.
    debug_assert!(
        match &ws.kernel {
            LmmKernel::Dense { fit, .. } => fit.criterion == criterion,
            LmmKernel::Sparse { ws: sw, .. } => {
                sw.as_ref().is_none_or(|sw| sw.criterion == criterion)
            }
        },
        "accumulate_lmm_rows: the kernel's criterion is not the frozen {criterion:?}"
    );
    match &mut ws.kernel {
        // Fixed-design opt-in: the design part of the statistics is the last
        // call's (same x, ids, weights), only the response part is rebuilt.
        LmmKernel::Dense { suff, fit } if same_design && n > 0 && p > 0 => {
            // The QR rows hold the design and the response together: a draw
            // on the QR kernel always takes the full accumulation.
            debug_assert!(!fit.qr_on(), "the design shortcut on the QR kernel");
            suff.update_response(x_mat, z_mat, y, cluster_ids, extra_ids, w_for_rows);
        }
        LmmKernel::Dense { suff, fit } => {
            suff.reset();
            if n > 0 && p > 0 {
                // The fixed-effect factor U (`lmm::DesignQr`): on a
                // well-conditioned design read off the Gram of this one pass
                // and mapped onto what it accumulated
                // (`orthogonalize_from_gram`); otherwise the Givens pass, which
                // must run before any row is accumulated, and a second
                // accumulation through it.
                // The sparse arm computes its U inside its constructor.
                suff.add_rows_multi(x_mat, z_mat, y, cluster_ids, extra_ids, w_for_rows);
                if !suff.orthogonalize_from_gram() {
                    suff.reset();
                    suff.set_design_qr(x_mat, w_for_rows);
                    suff.add_rows_multi(x_mat, z_mat, y, cluster_ids, extra_ids, w_for_rows);
                }
                // The QR kernel, while on, is rebuilt from the same rows
                // through the `U` just set.
                if let Some(qr) = fit.qr.as_deref_mut().filter(|q| q.on) {
                    qr.fill(suff, x_mat, z_mat, y, cluster_ids, extra_ids, w_for_rows);
                }
            }
        }
        LmmKernel::Sparse { g, ws: sparse_ws } => {
            // WLS-style √ŵᵢ pre-scaling, the same convention `add_rows_multi`
            // applies on the dense arm: threaded through every z-emission and
            // raw x/y read in the constructor, so every packed Gram carries
            // exactly `ŵᵢ` per row. Refilled in place: a weighted draw
            // allocates here only while the buffer grows to the largest `n`
            // it sees.
            if let Some(w) = w_for_rows {
                ws.w_sqrt.clear();
                ws.w_sqrt.extend(w.iter().map(|v| v.sqrt()));
            }
            let sqrt_w = weights.map(|_| ws.w_sqrt.as_slice());
            // The Gram scatter IS the constructor on this kernel: one pass over
            // the rows builds `Z'Z`, `Z'[X y]` and `[X y]'[X y]` and sizes every
            // per-eval buffer. The workspace owns its ids, so every later draw
            // has the same pattern and refills the values in place.
            match sparse_ws {
                Some(sw) => sw.fill_values(x_mat, z_mat, cluster_ids, extra_ids, y, sqrt_w),
                None => {
                    *sparse_ws = Some(Box::new(crate::sparse::SparseLmmWorkspace::new(
                        g,
                        x_mat,
                        z_mat,
                        cluster_ids,
                        extra_ids,
                        y,
                        n,
                        p,
                        sqrt_w,
                        criterion,
                    )?));
                }
            }
        }
    }
    Ok(())
}

/// Borrowed result of [`lmm_view`]: the [`LmmFit`] summary plus the workspace
/// result slots the `Fit` assembly reads (β̂, per-predictor Var/z², the augmented
/// factor, θ̂, groupings, row count). Lifetime ties back to the [`LmmWorkspace`]
/// that owns the storage.
pub(crate) struct LmmResultView<'a> {
    fit: LmmFit,
    betas: &'a [f64],
    var_diag: &'a [f64],
    // Read only by the loop-tier `t_sq` accessor below (dead in a default build).
    #[allow(dead_code)]
    t_sq: &'a [f64],
    factor: faer::MatRef<'a, f64>,
    theta: &'a [f64],
    groupings: &'a LmmGroupings,
    n_rows: usize,
    /// Spherical conditional modes û at θ̂, or empty when the recovery did not
    /// run or did not succeed.
    ranef_u: &'a [f64],
    /// The units the rows were accumulated in: `fit.sigma_sq` is σ̂²/d
    /// (`Units::dispersion_scale`).
    units: &'a Units,
    /// The criterion the kernel minimized. `Fit::reml`, the standardization
    /// shift and the log-likelihood's `ν` follow it, not `FitOptions::reml`,
    /// so a fit cannot report one criterion and have minimized the other.
    criterion: Criterion,
    /// The column standardization the rows were accumulated under
    /// (`β = B·β̃`): `factor` is on the standardized design, so `vcov` is read
    /// through it, and so are θ̂, `varcorr` and the conditional modes.
    map: &'a ColumnScaling,
    /// The dense kernel's accumulated statistics, which `lmm_view_to_fit`
    /// copies the design summary out of; `None` on the sparse kernel.
    suff: Option<&'a LmmSuffStats>,
    /// The kernel at θ̂, for the conditional variances
    /// (`LmmKernel::condvar_blocks`).
    kernel: &'a LmmKernel,
    /// `2^rescale_exp`: the kernel θ̂ times this is θ̂ at the plain weight
    /// scale (`LmmWorkspace::rescale_exp`).
    theta_scale: f64,
}

// Loop-tier read accessors (via the `FitView`/`loop_advanced` surface); the
// stable path reads these slots through `lmm_view_to_fit` instead.
#[allow(dead_code)]
impl LmmResultView<'_> {
    /// Per-target Wald z², predictor-indexed length p — only the
    /// `target_indices` slots are written; a non-target slot reads 0.0 on a
    /// fresh workspace or a previous fit's value on a reused one.
    pub(crate) fn t_sq(&self) -> &[f64] {
        self.t_sq
    }
    /// Fixed-effect estimates β̂, predictor-indexed.
    pub(crate) fn betas(&self) -> &[f64] {
        self.betas
    }
    /// Per-predictor Var(β̂_j), predictor-indexed length p — only the
    /// `target_indices` slots are written; a non-target slot reads 0.0 on a
    /// fresh workspace or a previous fit's value on a reused one.
    pub(crate) fn var_diag(&self) -> &[f64] {
        self.var_diag
    }
    /// Var(β̂_p − β̂_n) on any column pair: k²·σ̂²·‖L_XX⁻¹Bᵀ(e_p − e_n)‖², off
    /// the same `L_XX` block, σ̂² and column-map right-hand sides
    /// `lmm_view_to_fit` forms `vcov` from. NaN when an index is ≥ p, the
    /// indices are equal, or `scratch` is shorter than p.
    pub(crate) fn contrast_var(&self, p_col: u32, n_col: u32, scratch: &mut [f64]) -> f64 {
        let p = self.betas.len();
        self.fit.sigma_sq
            * self.units.var_scale()
            * pair_contrast_norm_sq(self.factor, self.map, p, p_col, n_col, scratch)
    }
    /// This route's [`FitDiagnostics`] — every field is real here: θ boundary
    /// state, per-component pins and a recorded pivot, on both of its kernels.
    /// The pivot floor is [`crate::lmm::PIVOT_MIN`], shared with the GLMM,
    /// which sits at the same 1e-12 as OLS/GLM but was calibrated separately
    /// and stays a separate constant for that reason.
    pub(crate) fn diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            converged: self.fit.converged,
            boundary_hit: self.fit.boundary_hit,
            pinned_components: self.fit.pinned_components,
            pivot: self.fit.pivot,
            pivot_col: self.fit.pivot_col,
            ill_conditioned: self.fit.pivot < crate::lmm::PIVOT_MIN,
            // No PIRLS on the Gaussian LMM path (profiled REML or ML, no IRLS
            // inner loop): always 0/false.
            pirls_exhausted: 0,
            final_pirls_exhausted: false,
            // No FD-Hessian SE pass on the Gaussian LMM path (no PIRLS to
            // perturb) — always false.
            hessian_fallback: false,
            // No ExactProfile route on the Gaussian LMM path (GLMM-only) —
            // always false.
            exact_profile_fallback: false,
            // The LMM's SEs come off the factor its criterion is evaluated on,
            // so an endpoint always has them.
            se_unavailable: false,
            // On the kernel and scale the fit ended on.
            precision_limited: precision_limited(self.kernel, &self.fit),
            // No IRLS on the Gaussian LMM path.
            separated: false,
            gradient_search_fallback: self.fit.gradient_search_fallback,
            n_grad: self.fit.grad_report.map_or(0, |r| r.1 as u32),
            outer_stop: self.fit.grad_report.map(|r| r.0.into()),
            outer_decrement: self.fit.grad_report.map_or(f64::NAN, |r| r.2),
            cores_used: 1,
            // `lmm_view_to_fit` notes it on the same condition.
            theta_at_limit: self.fit.deviance.is_finite()
                && super::common::theta_at_limit(self.theta, 1.0),
            nb_shape_at_limit: false,
            dispersion_at_limit: false,
            stop: self.fit.stop,
        }
    }
    /// Joint Wald-χ² over the target set (the omnibus significance read).
    pub(crate) fn joint_t_sq(&self) -> f64 {
        self.fit.joint_t_sq
    }
    /// Objective evaluations the θ-solve spent.
    pub(crate) fn n_eval(&self) -> usize {
        self.fit.n_eval
    }
    /// Residual variance σ̂² (the LMM dispersion) in the caller's units.
    /// Mirrors `lmm_view_to_fit`'s `dispersion` — change together.
    pub(crate) fn dispersion(&self) -> f64 {
        self.fit.sigma_sq * self.units.dispersion_scale()
    }
    /// Fitted θ̂ vech (primary block then extras, column-major lower-triangular),
    /// in the kernel's coordinates: the internal RE column scale on the
    /// standardized design. `FitView::theta` maps it to the caller's units for
    /// the warm-start carry (`LmmGroupings::theta_kernel_to_caller`).
    pub(crate) fn theta(&self) -> &[f64] {
        self.theta
    }
    /// The factor that takes [`Self::theta`] to θ̂ at the plain weight scale,
    /// a power of two (1 unless the rescale retry moved the scale).
    pub(crate) fn theta_scale(&self) -> f64 {
        self.theta_scale
    }
    /// Grouping structure, for the random-effect maps θ̂ is read through.
    pub(crate) fn groupings(&self) -> &LmmGroupings {
        self.groupings
    }
}

/// Runs the θ-solve on a pre-accumulated workspace and returns a borrowed view
/// of the results. Caller contract: `ws.suff` holds the accumulated rows
/// ([`accumulate_lmm_rows`]), on the design `map` standardized. Warm start
/// threads `theta` only — the LMM β is solved exactly given θ, so a β start is
/// irrelevant; `None` (cold) uses the kernel's THETA0 blind start. `units` are
/// the units the rows were accumulated in. One search, no retry: the test
/// baselines' route; the fit core runs [`lmm_fit_with_retries`].
#[cfg(test)]
pub(crate) fn lmm_run_on<'a>(
    ws: &'a mut LmmWorkspace,
    target_indices: &[u32],
    theta_start: Option<&[f64]>,
    hint: Option<&crate::optim::CurvatureHint>,
    map: &'a ColumnScaling,
    units: &'a Units,
) -> LmmResultView<'a> {
    let fit = fit_lmm(ws, target_indices, theta_start, false, hint, map, units);
    lmm_view(ws, fit, map, units)
}

/// The view of a finished [`fit_lmm`] (or [`lmm_fit_with_retries`]) on `ws`.
pub(crate) fn lmm_view<'a>(
    ws: &'a LmmWorkspace,
    fit: LmmFit,
    map: &'a ColumnScaling,
    units: &'a Units,
) -> LmmResultView<'a> {
    LmmResultView {
        units,
        criterion: ws.kernel.criterion(),
        map,
        ranef_u: ws.kernel.ranef_u(),
        fit,
        betas: &ws.recovery.betas,
        var_diag: &ws.recovery.var_diag,
        t_sq: &ws.recovery.t_sq,
        factor: ws.kernel.factor(),
        theta: &ws.theta,
        groupings: ws.kernel.groupings(),
        n_rows: ws.kernel.n_rows(),
        suff: match &ws.kernel {
            LmmKernel::Dense { suff, .. } => Some(&**suff),
            LmmKernel::Sparse { .. } => None,
        },
        kernel: &ws.kernel,
        theta_scale: 2f64.powi(ws.rescale_exp),
    }
}

/// Whether the deviance at the fit's endpoint is known only to worse than
/// `DEVIANCE_FLOOR_MAX`. r² is known to about the kernel's exact-fit floor,
/// so `ν·ln σ̂²` to about floor/σ̂²: past the bound when the residuals are tiny
/// against y′Wy (weights spanning ~1e16, or a near-exact fit), where θ̂ stops
/// wherever the search meets the floor. REML adds the X̃′V⁻¹X̃ pivots'
/// rounding (`pivot_noise`), a Gram difference too, which r² alone misses (a
/// random intercept at large θ, where the intercept's pivot cancels). On the
/// QR kernel the floor is 0 and `pivot_noise` is the whole estimate. Read by
/// the note and by the QR switch of [`lmm_fit_with_retries`].
fn precision_limited(kernel: &LmmKernel, fit: &LmmFit) -> bool {
    fit.sigma_sq.is_finite()
        && kernel.r_sq_floor() + fit.pivot_noise * fit.sigma_sq
            > crate::glmm::DEVIANCE_FLOOR_MAX * fit.sigma_sq
}

/// The diagonal θ̂ (kernel units) that starts a rescale round: the largest
/// `|θ̂ᵢ|` on the box, or else, when the incumbent check undid a pin, the
/// smallest nonzero `|θ̂ᵢ|`. A kept pin leaves no diagonal in (0,
/// `PIN_THETA`] (`lmm::pin_endpoint`), so a diagonal there is a pin that was
/// tried and undone. `None` when neither holds.
fn rescale_trigger(g: &LmmGroupings, theta: &[f64]) -> Option<f64> {
    let diag = || g.diagonal_theta().iter().map(|&i| theta[i].abs());
    let hi = diag()
        .filter(|&t| at_theta_limit(t))
        .fold(f64::NAN, f64::max);
    if !hi.is_nan() {
        return Some(hi);
    }
    diag()
        .any(|t| t > 0.0 && t <= PIN_THETA)
        .then(|| diag().filter(|&t| t > 0.0).fold(f64::INFINITY, f64::min))
}

/// Rescale rounds at most: one common `s` moves every θ together, so a design
/// whose components sit decades apart is not settled by more of them.
const MAX_RESCALES: usize = 4;

/// One Gaussian mixed fit with its two retries, on the rows `x_mat`, `z_mat`,
/// the caller's `y` and `weights` (the fit reads `units.y(y)` and
/// `units.weights(weights)`), the start and hint as [`fit_lmm`] takes them.
///
/// 1. Accumulate at the plain weight scale on the Gram kernel and search.
/// 2. QR switch: on a finite endpoint whose deviance is known only to worse
///    than `DEVIANCE_FLOOR_MAX` (`precision_limited`), on a shape the QR kernel
///    covers, build the QR kernel from the rows and search again warm from
///    exactly θ̂, with no `THETA_TRUTH_FLOOR`. Accepted as it ends: the Gram
///    deviance it would be compared with is not known to that precision.
/// 3. Rescale: while a diagonal θ̂ is on the box or a pin was undone
///    ([`rescale_trigger`], `t`), at most [`MAX_RESCALES`] times, move `s` to
///    `s·4^−k`, `k = round(log₂ t)`, so ŵ becomes `ŵ·4^k` and θ̂ `θ̂·2^−k`
///    exactly, re-accumulate and search warm from exactly `θ̂·2^−k`, with no
///    `THETA_TRUTH_FLOOR`, so the round starts at the last round's criterion.
///    θ's search constants are absolute on the kernel θ, whose scale follows
///    `s`; this brings the triggering θ̂ near 1. Keep-lower: a round whose
///    criterion in caller units, `deviance + n·ln s`, is above the round
///    before it by more than both endpoints' rounding estimates
///    (`r_sq_floor/σ̂² + pivot_noise` each), or is not finite, is undone (that
///    round's `s` restored, re-accumulated and searched again from exactly its
///    θ̂), and the loop stops. The restored search starts at that θ̂ and pins
///    again, so "never worse" holds to `PIN_DEVIANCE_SLACK`. After each kept
///    round on the Gram kernel, step 2 runs again.
///
/// `n_eval` is the sum over every search; the `counters` feature reports the
/// last search's counts. `ws.rescale_exp` and the QR switch are left as the
/// fit ended, for the view and the next draw (`LmmWorkspace::retried`).
#[allow(clippy::too_many_arguments)] // the accumulator's surface plus fit_lmm's
pub(super) fn lmm_fit_with_retries(
    ws: &mut LmmWorkspace,
    units: &mut Units,
    x_mat: faer::MatRef<'_, f64>,
    z_mat: faer::MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    n: usize,
    p: usize,
    ids: &crate::GroupIds,
    same_design: bool,
    criterion: Criterion,
    targets: &[u32],
    theta_start: Option<&[f64]>,
    hint: Option<&crate::optim::CurvatureHint>,
    map: &ColumnScaling,
) -> Result<LmmFit, FitError> {
    let accumulate = |ws: &mut LmmWorkspace, units: &Units, same: bool| {
        accumulate_lmm_rows(
            ws,
            x_mat,
            z_mat,
            units.y(y),
            n,
            p,
            &ids.primary,
            &ids.extra,
            units.weights(weights),
            same,
            criterion,
        )
    };
    // The criterion in caller units, up to the constant −Σ ln w.
    let caller_dev = |fit: &LmmFit, units: &Units| fit.deviance + n as f64 * units.s().ln();
    // The deviance's rounding at the fit's endpoint (`precision_limited` over σ̂²).
    let rounding =
        |ws: &LmmWorkspace, fit: &LmmFit| ws.kernel.r_sq_floor() / fit.sigma_sq + fit.pivot_noise;
    // A warm search from `ws.theta_warm`, moved out so `fit_lmm` can borrow
    // the workspace and put back after, so no round allocates; `exact` as
    // `fit_lmm` takes it.
    let search_warm = |ws: &mut LmmWorkspace, units: &Units, spent: &mut usize, exact: bool| {
        let warm = std::mem::take(&mut ws.theta_warm);
        let fit = fit_lmm(ws, targets, Some(&warm), exact, None, map, units);
        ws.theta_warm = warm;
        *spent += fit.n_eval;
        fit
    };
    let qr_switch = |ws: &mut LmmWorkspace, units: &Units, fit: &mut LmmFit, spent: &mut usize| {
        if fit.deviance.is_finite()
            && !ws.kernel.qr_on()
            && ws.kernel.qr_covers()
            && precision_limited(&ws.kernel, fit)
        {
            ws.kernel.start_qr(
                x_mat,
                z_mat,
                units.y(y),
                &ids.primary,
                &ids.extra,
                units.weights(weights),
            );
            ws.theta_warm.copy_from_slice(&ws.theta);
            *fit = search_warm(ws, units, spent, true);
        }
    };

    ws.kernel.stop_qr();
    ws.rescale_exp = 0;
    accumulate(ws, units, same_design)?;
    let mut fit = fit_lmm(ws, targets, theta_start, false, hint, map, units);
    let mut spent = fit.n_eval;
    qr_switch(ws, units, &mut fit, &mut spent);
    for _ in 0..MAX_RESCALES {
        if !fit.deviance.is_finite() {
            break;
        }
        let Some(t) = rescale_trigger(ws.kernel.groupings(), &ws.theta) else {
            break;
        };
        let k = t.log2().round() as i32;
        // A step that puts the largest component past the box searches only
        // a corner of it that excludes θ̂; such a round moves the deviance by
        // round-off at most.
        let top = (ws.kernel.groupings().diagonal_theta().iter())
            .map(|&i| ws.theta[i].abs())
            .fold(0.0, f64::max);
        if k == 0 || top * 2f64.powi(-k) > crate::lmm::THETA_HI {
            break;
        }
        let (prev_dev, prev_s, prev_exp) = (caller_dev(&fit, units), units.s(), ws.rescale_exp);
        let prev_e = rounding(ws, &fit);
        ws.theta_prev.copy_from_slice(&ws.theta);
        units.set_weight_scale(weights, n, prev_s * 4f64.powi(-k));
        ws.rescale_exp += k;
        accumulate(ws, units, false)?;
        let theta_step = 2f64.powi(-k);
        for (w, &t) in ws.theta_warm.iter_mut().zip(&ws.theta) {
            *w = t * theta_step;
        }
        fit = search_warm(ws, units, &mut spent, true);
        let now = caller_dev(&fit, units);
        // The round starts at the last criterion, so a difference inside the
        // rounding is round-off and must not decide it. False on a NaN `now`.
        let no_worse = now <= prev_dev + prev_e + rounding(ws, &fit);
        if !no_worse {
            units.set_weight_scale(weights, n, prev_s);
            ws.rescale_exp = prev_exp;
            accumulate(ws, units, false)?;
            std::mem::swap(&mut ws.theta_warm, &mut ws.theta_prev);
            fit = search_warm(ws, units, &mut spent, true);
            break;
        }
        qr_switch(ws, units, &mut fit, &mut spent);
    }
    fit.n_eval = spent;
    Ok(fit)
}

/// The design summary of [`Fit::design_summary`], copied out of the dense
/// accumulator: `counts` and the `x` rows of `s` over the `n_clusters` levels
/// seen (both are sized for the workspace's level capacity, which can be
/// larger), and the leading `p × p` block of `c` with its upper triangle
/// mirrored from the lower one the accumulator fills.
fn design_summary(suff: &LmmSuffStats) -> DesignSummary {
    let (p, k) = (suff.m - 1, suff.n_clusters);
    DesignSummary {
        counts: suff.counts[..k].to_vec(),
        s: (0..k)
            .flat_map(|a| suff.s.col_as_slice(a)[..p].iter().copied())
            .collect(),
        c: (0..p)
            .flat_map(|j| (0..p).map(move |i| suff.c[(i.max(j), i.min(j))]))
            .collect(),
    }
}

/// Maps an [`LmmResultView`] to the full stable `Fit`: SE from `var_diag`, tau2
/// from θ̂, varcorr, vcov from the augmented factor, the deviance and loglik of
/// the kernel's criterion (REML or ML), the conditional modes + per-row means,
/// and, when the fit ran on weights ŵ, the −Σlog ŵᵢ weighted-deviance
/// correction. On a fit that ran on no weights, whose only random term is one
/// random intercept and which has a fixed-effect column, it also copies the
/// design summary out of the accumulator.
///
/// `x`/`z`/`offset`/`ids` are here for `fitted` (`o + Xβ̂ + Zb̂` needs the
/// design rows, the row-major `n × s` random-effect-only columns `z` and the
/// per-row levels), the same way `ols_view_to_fit` already takes `x`/`y`, and
/// with `y` for the robust pieces of [`SeType::Robust`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn lmm_view_to_fit(
    view: &LmmResultView<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    s: usize,
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    ids: &crate::GroupIds,
    n: usize,
    p: usize,
    opts: &FitOptions,
) -> Fit {
    let lmm_fit = &view.fit;
    let diag = view.diagnostics();
    // view.betas: length p, all fixed effects.
    // view.var_diag: length p, predictor-indexed (LME/LMM are predictor-indexed, unlike OLS).
    let beta = view.betas.to_vec();
    // σ̂² as every variance below reads it: the kernel's σ̂²_int times k² =
    // c² (the internal θ̂ carries √s, so the weight scale needs no factor).
    let sigma_sq = lmm_fit.sigma_sq * view.units.var_scale();

    let mut se = vec![f64::NAN; p];
    fill_se_by_predictor(view.var_diag, &opts.se_for.columns(p), &mut se);

    // `tau2` is gated on the finite endpoint (`deviance`), not `converged` —
    // the plateau policy: a `MaxFunReached` cap-out reports an honest θ̂ (its
    // finite endpoint) with `converged == false` rather than NaN-filling.
    let has_endpoint = lmm_fit.deviance.is_finite();
    // θ̂ in the caller's coordinates (slot order): the column standardization
    // mapped out (`LmmGroupings::theta_kernel_to_caller`), so `tau2` is in the
    // user's scale.
    let (theta_caller, caller_pins) =
        view.groupings
            .theta_to_caller_vec(view.theta, diag.converged, view.map);
    let mut tau2: Vec<f64> = if has_endpoint {
        theta_caller.iter().map(|&t| t * t * sigma_sq).collect()
    } else {
        view.theta.iter().map(|_| f64::NAN).collect()
    };
    view.groupings.drop_hidden(&mut tau2);

    // varcorr[g] = vech(σ̂²·Λ̂_gΛ̂_g') per grouping — the q≥2-valid
    // covariance; equals tau2's diagonal only at the (0,0) primary entry.
    let varcorr = if has_endpoint {
        assemble_varcorr(view.theta, view.groupings, sigma_sq, view.map)
    } else {
        super::common::nan_varcorr(view.groupings)
    };

    // Var(β̂) = σ̂²·B(X̃'V⁻¹X̃)⁻¹Bᵀ from the top-left p×p block of the
    // augmented factor, read through the column map B — the same `L_XX`, the
    // same σ̂² and the same right-hand sides the `var_diag` forward solve uses,
    // so `vcov`'s diagonal is `var_diag`. Gated on the finite
    // endpoint like `tau2`/`varcorr`: the degenerate return NaN-fills
    // `var_diag` and `sigma_sq` together, so `se` and `vcov` go NaN together.
    let vcov = if has_endpoint {
        vcov_from_chol(view.factor, p, &opts.se_for.columns(p), sigma_sq, view.map)
    } else {
        nan_vcov(p)
    };

    // Equal to `n` on every real path; diverges only in the degenerate
    // n > 0 && p == 0 case, where `accumulate_lmm_rows` skips `add_rows_multi`
    // (and so never increments `n_rows`) while `n` still reflects the caller's
    // row count.
    let n_rows = view.n_rows;
    // The θ entries a grouping's terms hold at zero are not parameters.
    let n_free = view.groupings.n_free_theta();

    // Level counts depend only on the design, so they are reported on every
    // fit; a header line ("Number of obs: …, groups: …") prints on non-converged
    // fits too. `fitted`/`ranef` stay gated on `converged`: a conditional mode
    // at a non-converged θ̂ is not a BLUP of anything (the same rule the GLMM
    // paths apply). `ranef_u` is empty when the recovery did not run.
    let ranef_levels = super::common::ranef_level_counts(view.groupings);
    let (fitted, ranef, condvar, condvar_x, condvar_cross) = if lmm_fit.converged
        && !view.ranef_u.is_empty()
    {
        let mut ranef = super::common::assemble_ranef_sparse(
            view.theta,
            view.groupings,
            view.ranef_u,
            view.map,
        );
        let k = view.units.beta_scale();
        if k != 1.0 {
            ranef.iter_mut().for_each(|b| *b *= k);
        }
        let fitted = super::common::lmm_fitted(
            x,
            z,
            s,
            n,
            p,
            view.betas,
            &ranef,
            view.groupings,
            &ids.primary,
            &ids.extra,
            offset,
        );
        // σ̂² on the kernel's weight scale, as `varcorr` takes it: the factors
        // carry the compensating `s`.
        let blocks = if opts.condvar {
            view.kernel.condvar_blocks(view.theta)
        } else {
            None
        };
        let (condvar, condvar_x, condvar_cross) = match blocks {
            Some((blocks, rows, cross)) => (
                super::common::assemble_condvar(
                    view.theta,
                    view.groupings,
                    &blocks,
                    sigma_sq,
                    view.map,
                ),
                super::common::assemble_condvar_x(view.theta, view.groupings, &rows, p, view.map),
                cross.map(|c| {
                    super::common::assemble_condvar_cross(
                        view.theta,
                        view.groupings,
                        c,
                        sigma_sq,
                        view.map,
                    )
                }),
            ),
            None => (vec![], vec![], None),
        };
        (fitted, ranef, condvar, condvar_x, condvar_cross)
    } else {
        (
            vec![f64::NAN; n],
            super::common::nan_ranef(view.groupings),
            vec![],
            vec![],
            None,
        )
    };

    // `pinned` in the caller's coordinates, where they differ from the kernel's.
    let mut diag = diag;
    if let Some(mask) = caller_pins {
        diag.pinned_components = mask;
    }
    let mut diagnostics = super::common::materialize_diagnostics(&diag, p, &varcorr);
    if has_endpoint {
        super::common::note_theta_at_limit(&mut diagnostics, view.theta, 1.0);
    }
    let criterion = view.criterion;
    // The kernel's deviance on the caller's design. The REML criterion contains
    // ln|X̃ᵀV⁻¹X̃| on the standardized design, which is the caller's ln|XᵀV⁻¹X|
    // minus 2·Σ ln sⱼ (a shift has determinant 1); the shift puts it back. The
    // ML criterion has no such term, and r² and |V| depend on X only through
    // its column space (and on the RE slope scaling through the exact Z̃Λ̃ = ZΛ
    // identity), so it needs none. The response scale `c` adds `2ν·ln c`, ν
    // the criterion's (`Units`). The weighted correction below then applies
    // to the caller's value.
    let response_shift = 2.0 * criterion.nu(n_rows, p) as f64 * view.units.c().ln();
    let deviance = match criterion {
        Criterion::Reml => lmm_fit.deviance + view.map.reml_deviance_shift() + response_shift,
        Criterion::Ml => lmm_fit.deviance + response_shift,
    };
    let mut fit = Fit {
        beta,
        se,
        vcov,
        tau2,
        // The criterion's σ̂², r²/(n − p) under REML and r²/n under ML, in the
        // caller's units (NaN-filled by the kernel alongside var_diag on the
        // degenerate path, so this stays honest without an endpoint gate).
        // Mirrors `LmmResultView::dispersion` — change together.
        dispersion: lmm_fit.sigma_sq * view.units.dispersion_scale(),
        diagnostics,
        varcorr,
        // No Hessian machinery on the LMM, so no SE of the standard deviations.
        stddev_se: super::common::nan_theta(view.groupings),
        n_eval: lmm_fit.n_eval,
        #[cfg(feature = "counters")]
        counters: lmm_fit.counters,
        deviance,
        // The criterion on the logLik scale, from the base (unweighted)
        // deviance; the weighted correction below rewrites both together
        // (using `n`, not `n_rows`: see the note above `n_rows`).
        loglik: super::common::lmm_loglik(deviance, criterion.nu(n_rows, p)),
        // Gated on the endpoint, where the GLMM's `glmm_view_to_fit` gates on
        // `converged`; `Fit::df`'s doc records the difference.
        df: if has_endpoint {
            super::common::model_df(crate::Family::Gaussian, p, n_free, false)
        } else {
            0
        },
        reml: criterion == Criterion::Reml,
        weight_power: f64::NAN,
        weight_power_estimated: false,
        se_type: SeType::Model,
        model_vcov: Vec::new(),
        robust: None,
        nobs: n,
        objective: match criterion {
            Criterion::Reml => Objective::Reml,
            Criterion::Ml => Objective::MaximumLikelihood,
        },
        fitted,
        ranef,
        ranef_levels,
        condvar,
        condvar_x,
        condvar_cross,
        coef_df: vec![f64::NAN; p],
        // No pass has run: the stable path's `attach_satterthwaite` replaces
        // the record; a loop-tier `Fit` keeps it.
        satterthwaite: Some(crate::lmm::satterthwaite::SatterthwaiteState::not_run()),
        // The family is Gaussian on this path; the rest of the envelope is one
        // random intercept, no prior weights and at least one fixed-effect
        // column (with none, the accumulator holds nothing). A `(1 | g)`
        // design always routes to the dense kernel.
        design_summary: match view.suff {
            Some(suff)
                if suff.m > 1
                    && view.units.weights(weights).is_none()
                    && view.groupings.primary_q == 1
                    && view.groupings.nested.is_none()
                    && view.groupings.crossed.is_empty() =>
            {
                Some(design_summary(suff))
            }
            _ => None,
        },
        null_basis: Vec::new(),
        survey: None,
    };
    // A capped (`MaxFunReached`) endpoint is reported as a point, not an
    // accepted optimum, even though `varcorr` is finite there — so the
    // post-hoc negligible-component check only runs on a converged fit
    // (mirrors `fit/glmm.rs`, same gate).
    fit.diagnostics.singular = fit.diagnostics.singular
        || (lmm_fit.converged
            && fit.has_negligible_component(&view.groupings.kernel_stddevs(view.theta)));

    // Weighted Gaussian log-density carries +½Σlog wᵢ per row; on the −2ℓ scale
    // the deviance gains −Σlog wᵢ on both criteria (θ-independent: added
    // post-optimization, argmin unchanged), and the loglik is recomputed from
    // the corrected deviance with the criterion's ν. Matches lme4's weighted
    // REMLcrit (REML) and deviance (ML) up to the additive constant the engine
    // strips from its deviance convention (documented on `lmm::reml_deviance`).
    // This is the single site every caller reaches, so no caller applies the
    // correction itself.
    //
    // The kernel was accumulated on ŵ = w/s (`accumulate_lmm_rows`), so its
    // deviance is already stripped of −Σlog ŵᵢ, not −Σlog wᵢ; the two differ
    // by n·ln(s), which exactly cancels the n·ln(s) that `s` introduces into
    // the kernel's criterion (its θ̂ carries √s, so ln|L_ZZ|² does not move).
    // Under ML the cancellation is direct: n·ln σ̂²_int = n·ln σ̂²_raw − n·ln s.
    // Under REML, (n − p)·ln σ̂²_int gives −(n − p)·ln s and ln|L_XX|² (the
    // relative X̃ᵀV⁻¹X̃, scaled by 1/s) the other −p·ln s. So no additional
    // correction is needed beyond using ŵ here; using raw `w` instead would
    // leave a spurious n·ln(s) in `deviance` and `loglik`.
    //
    // `fit.dispersion` (σ̂²_int off the ŵ-accumulated kernel) takes `s`
    // above — every other field (β, se, vcov, tau2, varcorr) is correct on
    // σ̂²_int without it, since their formulas cancel the compensating factor
    // of `s` (the internal θ̂ carries √s: θ̂²·σ̂² = τ², σ̂²·(X'ŴX)⁻¹ = Var(β̂), …).
    // ŵ is in use whenever `Units::weights` returns it, which includes an
    // unweighted fit the rescale retry moved onto the constant ŵ = 1/s.
    if let Some(w) = view.units.weights(weights) {
        fit.deviance -= w.iter().map(|v| v.ln()).sum::<f64>();
        fit.loglik = super::common::lmm_loglik(fit.deviance, criterion.nu(n, p));
    }
    if opts.se_type == Some(SeType::Robust) && has_endpoint {
        let all: Vec<u32> = (0..p as u32).collect();
        fit.model_vcov = vcov_from_chol(view.factor, p, &all, sigma_sq, view.map);
        let g = view.groupings;
        let groups = (fit.n_groupings() > 0).then(|| {
            let q = fit.n_re(0);
            let z = (0..n)
                .flat_map(|i| {
                    let intercept = (!g.hidden[0]).then_some(1.0);
                    let slopes = g.primary_slope_cols.iter().map(move |&c| {
                        if c < p {
                            x[i * p + c]
                        } else {
                            z[i * s + c - p]
                        }
                    });
                    intercept.into_iter().chain(slopes)
                })
                .collect::<Vec<f64>>();
            debug_assert_eq!(z.len(), n * q);
            super::robust::Groups {
                ids: &ids.primary,
                z,
                d: fit.varcorr(0),
            }
        });
        let rows = super::robust::Rows {
            x,
            y,
            offset,
            weights,
            beta: &fit.beta,
            sigma2: fit.dispersion,
        };
        fit.robust = super::robust::pieces(&rows, groups.as_ref(), view.factor, sigma_sq, view.map);
    }
    fit
}

/// θ-solve + `Fit` assembly from a pre-built, already-accumulated workspace.
/// Composes [`lmm_run_on`] + [`lmm_view_to_fit`]. Caller contract: `ws.suff`
/// holds the accumulated rows (`accumulate_lmm_rows`, reset + add_rows_multi per
/// dataset) of the design `map` scaled; `start` is in the caller's units. The
/// weighted-deviance correction is inside `lmm_view_to_fit`, so callers must
/// NOT re-apply it. Only the test-gated `fit_mle` baseline composes through
/// this, with no retry; the core calls `lmm_fit_with_retries`, `lmm_view` and
/// `lmm_view_to_fit`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)] // marshals the kernel's (ws, x, ids, n, p, opts, start, map) surface
fn fit_lmm_into(
    ws: &mut LmmWorkspace,
    x: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    ids: &crate::GroupIds,
    n: usize,
    p: usize,
    opts: &FitOptions,
    start: Option<&StartValues>,
    map: &ColumnScaling,
    units: &Units,
) -> Fit {
    let start = start.map(|s| {
        let mut s = s.clone();
        let g = ws.kernel.groupings();
        start_to_design(&mut s, map, g, &mut vec![0.0; g.re_map_scratch_len()]);
        s
    });
    let view = lmm_run_on(
        ws,
        &opts.se_for.columns(p),
        warm_theta(start.as_ref()),
        None,
        map,
        units,
    );
    lmm_view_to_fit(&view, x, &[], &[], 0, weights, offset, ids, n, p, opts)
}
/// LMM dispatch adapter. `cluster_ids`/`extra_ids` are the per-row level ids from
/// the entry's [`GroupIds`]; `sized` is the spec sized from those ids. Slope
/// x-columns come from its `re`. Mirrors `fit_glmm`.
/// `sparse` picks the kernel outright instead of asking `classify_design`, which
/// is what makes this a forced baseline on either side of the router.
/// Test-only baseline since the stable path dispatches through the unified core
/// ([`super::core::fit_on`]) over `lmm_fit_with_retries`/`lmm_view`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)] // marshals the kernel's (x, y, n, p, spec, ids…) surface
fn fit_mle(
    x: &[f64],
    y: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    n: usize,
    p: usize,
    sized: &SizedSpec,
    cluster_ids: &[u32],
    extra_ids: &[Vec<u32>],
    start: Option<&StartValues>,
    opts: &FitOptions,
    sparse: bool,
) -> Fit {
    let model = &sized.spec;
    let re = model
        .re
        .as_ref()
        .expect("fit_mle requires a mixed model (re: Some)");
    // slope_cols: x column indices for the primary RE slopes (empty = intercept-only)
    let slope_cols: Vec<usize> = re.slopes.iter().map(|&c| c as usize).collect();
    // Extra-grouping slope x-columns, declaration order. On the standalone path the
    // ModelSpec's slope columns ARE x-matrix indices, so they are read directly
    // here.
    let extra_slope_cols: Vec<Vec<usize>> = re
        .extra_groupings
        .iter()
        .map(|g| g.slopes.iter().map(|&c| c as usize).collect())
        .collect();

    let criterion = super::common::resolve_criterion(model, opts)
        .expect("fit_mle requires a Gaussian mixed model");
    // Build workspace — allocates solver, suff-stats, fit scratch for this model shape
    let mut ws =
        LmmWorkspace::for_cluster_spec_ext(p, sized, &slope_cols, &extra_slope_cols, sparse);
    // As `fit::core::build_workspace` sets it; the sparse kernel takes it from
    // `accumulate_lmm_rows`.
    if let LmmKernel::Dense { fit, .. } = &mut ws.kernel {
        fit.criterion = criterion;
    }
    // The units `fit::core::fit_on` computes: the weight scale, then the
    // response shift and scale, which fold the offset into the response.
    let (map, x_mat) = as_given_design(x, n, p, ws.kernel.groupings(), weights);
    let x_mat = x_mat.as_ref().subrows(0, n);
    let mut units = Units::new(model.family, n, p);
    let mut shift = super::ols::ShiftBuf::new(p);
    super::core::draw_units(
        &mut units,
        Some(&mut shift),
        true,
        x,
        x_mat,
        y,
        weights,
        offset,
        n,
        p,
        &map,
    );
    accumulate_lmm_rows(
        &mut ws,
        x_mat,
        x_mat.subcols(0, 0),
        units.y(y),
        n,
        p,
        cluster_ids,
        extra_ids,
        units.weights(weights),
        false,
        criterion,
    )
    .expect("the test design's pattern factorizes");

    let ids = crate::GroupIds {
        primary: cluster_ids.to_vec(),
        extra: extra_ids.to_vec(),
    };
    fit_lmm_into(
        &mut ws, x, weights, offset, &ids, n, p, opts, start, &map, &units,
    )
}
/// Test-only forced-NoZ entry: the NoZ↔Sparse cross-checks and timed sweeps
/// must reach the dense kernel regardless of where `classify_design`'s
/// performance boundary sits — going through the fit entry would compare Sparse
/// against itself on any cell the router sends to Sparse. Takes the sized
/// spec, like `fit_mle`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)] // marshals the same surface as fit_mle
pub(crate) fn fit_mle_noz_pub(
    x: &[f64],
    y: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    n: usize,
    p: usize,
    sized: &SizedSpec,
    cluster_ids: &[u32],
    extra_ids: &[Vec<u32>],
    start: Option<&StartValues>,
    opts: &FitOptions,
) -> Fit {
    fit_mle(
        x,
        y,
        weights,
        offset,
        n,
        p,
        sized,
        cluster_ids,
        extra_ids,
        start,
        opts,
        false,
    )
}

/// Test-only forced-sparse entry, the twin of [`fit_mle_noz_pub`]: the sparse
/// kernel is a superset of the dense one, so the cross-checks drive it on
/// in-envelope designs the router would otherwise send to the dense kernel.
#[cfg(test)]
#[allow(clippy::too_many_arguments)] // marshals the same surface as fit_mle
pub(crate) fn fit_mle_sparse_pub(
    x: &[f64],
    y: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    n: usize,
    p: usize,
    sized: &SizedSpec,
    cluster_ids: &[u32],
    extra_ids: &[Vec<u32>],
    start: Option<&StartValues>,
    opts: &FitOptions,
) -> Fit {
    fit_mle(
        x,
        y,
        weights,
        offset,
        n,
        p,
        sized,
        cluster_ids,
        extra_ids,
        start,
        opts,
        true,
    )
}
