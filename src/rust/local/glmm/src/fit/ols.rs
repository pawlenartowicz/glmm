//! OLS (`Family::Gaussian`, `re: None`) dispatch — estimator dispatch, the
//! numerical kernel lives in `src/ols.rs`. Owns the `OlsScratch`/`OlsSuffStats`
//! allocation, applies √wᵢ row weighting, and maps `OlsFitView` to `Fit`.

use faer::Mat;

use crate::inference::Objective;
use crate::ols::{OlsFitView, OlsScratch, OlsSuffStats, PANEL_ROWS};
use crate::standardize::{ColumnScaling, Units};

use super::common::{
    fill_se_compact, lmm_loglik, nan_vcov, residual_df, vcov_from_chol, FitDiagnostics, StopReason,
};
use super::{Fit, FitOptions, SeType};

impl OlsFitView<'_> {
    /// This route's [`FitDiagnostics`]. No θ, so no boundary or pin state; the
    /// recorded pivot is measured on the **weighted** Gram, which is the whole
    /// reason it is worth reporting — the pre-dispatch alias gate tests the raw
    /// `x` and a design full-rank unweighted can be near-singular once weighted.
    pub(crate) fn diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            pivot: self.pivot,
            pivot_col: self.pivot_col,
            ill_conditioned: self.pivot < crate::ols::PIVOT_MIN,
            // The kernel's one non-converged exit, `nonconverged_view`, is a
            // factorization that failed before any estimate (or `n ≤ p`).
            stop: (!self.converged).then_some(StopReason::FirstSolveFailed),
            ..FitDiagnostics::fixed_only(self.converged)
        }
    }
}

// ---------------------------------------------------------------------------
// OLS dispatch
// ---------------------------------------------------------------------------

/// Owned OLS scratch for [`fit_ols_prebuilt`], sized off n/p/t. Hoistable across
/// repeated fixed-shape fits (the loop tier): `fit_ols_prebuilt` re-seeds every
/// populated slot at entry, so a reused buffer is near-identical to a fresh
/// allocation (mirrors [`super::glm`]'s `GlmScratchBuf` contract). Unlike the
/// OLS *kernel*, which takes no weights, the √wᵢ row scaling + identity offset
/// shift happen here — the scaled copies live in `scaled_x`/`scaled_y` (sized to
/// `n_max`) so a weighted loop refit reuses them instead of reallocating.
pub(crate) struct OlsWorkspace {
    fit_betas: Vec<f64>,
    fit_var_diag: Vec<f64>,
    fit_t_sq: Vec<f64>,
    fit_u_scratch: Vec<f64>,
    fit_factor: Mat<f64>,
    fit_rhs: Mat<f64>,
    suff_xtx: Mat<f64>,
    suff_xty: Vec<f64>,
    suff_xtx_work: Mat<f64>,
    panel_x: Vec<f64>,
    panel_y: Vec<f64>,
    // √wᵢ-scaled design / offset-shifted-and-scaled response, n_max-sized.
    // `scaled_x` is read only on the weighted branch of `fit_ols_prebuilt`,
    // which sizes it on its first weighted call, so an unweighted loop never
    // allocates it. 0×0 until then rather than `.max(1)`, deliberately: a read
    // on a route that is supposed to have none must panic on the bounds check,
    // not silently return a zero.
    scaled_x: Mat<f64>,
    scaled_y: Vec<f64>,
    /// The fixed-effect factor `U` of an ill-conditioned design
    /// ([`fit_ols_prebuilt`]); unread on a well-conditioned one.
    design_qr: crate::lmm::DesignQr,
}

impl OlsWorkspace {
    pub(crate) fn new(n_max: usize, p: usize, t: usize) -> Self {
        let n1 = n_max.max(1);
        let p1 = p.max(1); // guard zero-column degenerate call
        let t1 = t.max(1);
        Self {
            fit_betas: vec![0.0f64; p1],
            fit_var_diag: vec![0.0f64; t1],
            fit_t_sq: vec![0.0f64; t1],
            fit_u_scratch: vec![0.0f64; p1],
            fit_factor: Mat::<f64>::zeros(p1, p1),
            fit_rhs: Mat::<f64>::zeros(p1, 1),
            suff_xtx: Mat::<f64>::zeros(p1, p1),
            suff_xty: vec![0.0f64; p1],
            suff_xtx_work: Mat::<f64>::zeros(p1, p1),
            // panel buffers: PANEL_ROWS * p1 is always sufficient (see PANEL_ROWS).
            panel_x: vec![0.0f64; PANEL_ROWS * p1],
            panel_y: vec![0.0f64; PANEL_ROWS],
            scaled_x: Mat::<f64>::zeros(0, 0),
            scaled_y: vec![0.0f64; n1],
            design_qr: crate::lmm::DesignQr::identity(p1),
        }
    }
}

/// The accumulate + solve half of an OLS fit over a prebuilt column-major (raw,
/// unscaled) `x_mat` and reusable scratch. `weights` are the ones the fit runs
/// on (`Units::weights`), so `sigma_sq` is on their scale. Applies WLS by √wᵢ row scaling and
/// the identity-link offset y-shift internally (the OLS kernel takes neither),
/// then accumulates X'WX / X'Wy / y'Wy and runs the sufficient-statistics solve,
/// whose RSS is summed from these √wᵢ-scaled, offset-shifted rows.
/// `sst` is NOT weight-consistent under this scaling but is never
/// mapped into `Fit` (see [`ols_view_to_fit`]). `map` is the column map `x_mat`
/// was fitted through and `units` those of `y`: the view's `betas` stay on
/// `x_mat`'s design and in `y`'s units, its `var_diag`/`t_sq` are the
/// caller's (`crate::ols::fit_suff_stats_t_sq_mapped`).
///
/// The Gram `X'WX` squares `X`'s condition number. When it is too ill
/// conditioned to factor directly (a pivot ratio below
/// `lmm::GRAM_PIVOT_MIN`, the test `DesignQr::set_from_gram` makes), the
/// statistics are accumulated again on `X·U⁻¹` (`lmm::DesignQr`, a QR of
/// `√W·X`), as the LMM kernels do; a well-conditioned design keeps the direct
/// path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_ols_prebuilt<'a>(
    ws: &'a mut OlsWorkspace,
    x_mat: faer::MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    n: usize,
    p: usize,
    targets: &[u32],
    map: &ColumnScaling,
    units: &Units,
) -> OlsFitView<'a> {
    // Reset accumulators — a reused ws must not carry the prior fit's sums.
    ws.suff_xtx.fill(0.0);
    ws.suff_xty.iter_mut().for_each(|z| *z = 0.0);
    let mut suff_yty = 0.0f64;
    let mut suff_sum_y = 0.0f64;
    let mut suff_n_rows = 0usize;

    // Offset applied to y BEFORE √wᵢ scaling so weighting composes; x is scaled
    // only when weighted. Effective x/y point at ws.scaled_* (weighted/offset) or
    // straight at the caller's buffers (unweighted, no offset → bit-identical to
    // passing x_mat/y directly).
    let weighted = weights.is_some();
    let has_offset = offset.is_some();
    let x_eff = if weighted {
        let w = weights.unwrap();
        if ws.scaled_x.nrows() == 0 {
            // `scaled_y` is `n_max` long, the row capacity of the workspace.
            ws.scaled_x = Mat::<f64>::zeros(ws.scaled_y.len(), p.max(1));
        }
        for i in 0..n {
            let s = w[i].sqrt();
            for j in 0..p {
                ws.scaled_x[(i, j)] = s * x_mat[(i, j)];
            }
        }
        ws.scaled_x.as_ref().subrows(0, n)
    } else {
        x_mat
    };
    let y_eff: &[f64] = if weighted || has_offset {
        for i in 0..n {
            let yi = y[i] - offset.map_or(0.0, |o| o[i]);
            ws.scaled_y[i] = if weighted {
                yi * weights.unwrap()[i].sqrt()
            } else {
                yi
            };
        }
        &ws.scaled_y[..n]
    } else {
        y
    };

    {
        let mut suff = OlsSuffStats {
            xtx: ws.suff_xtx.as_mut(),
            xty: &mut ws.suff_xty,
            yty: &mut suff_yty,
            sum_y: &mut suff_sum_y,
            n_rows: &mut suff_n_rows,
            panel_x: &mut ws.panel_x,
            panel_y: &mut ws.panel_y,
        };
        if n > 0 && p > 0 {
            suff.add_rows(x_eff, y_eff);
        }
    }

    let mut qr = None;
    if n > p && p > 0 && !ws.design_qr.set_from_gram(ws.suff_xtx.as_ref()) {
        let ok = ws
            .design_qr
            .set_from_rows(x_eff, |_| 1.0, &mut ws.fit_u_scratch);
        if ok {
            // X̃ = X·U⁻¹, one row at a time. Allocated here only: a design
            // this ill-conditioned is rare, and the direct path stays as lean.
            let mut xt = Mat::<f64>::zeros(n, p);
            for i in 0..n {
                let row = &mut ws.fit_u_scratch[..p];
                for (j, v) in row.iter_mut().enumerate() {
                    *v = x_eff[(i, j)];
                }
                ws.design_qr.solve_row(row);
                for (j, &v) in row.iter().enumerate() {
                    xt[(i, j)] = v;
                }
            }
            ws.suff_xtx.fill(0.0);
            ws.suff_xty.iter_mut().for_each(|z| *z = 0.0);
            suff_yty = 0.0;
            suff_sum_y = 0.0;
            suff_n_rows = 0;
            OlsSuffStats {
                xtx: ws.suff_xtx.as_mut(),
                xty: &mut ws.suff_xty,
                yty: &mut suff_yty,
                sum_y: &mut suff_sum_y,
                n_rows: &mut suff_n_rows,
                panel_x: &mut ws.panel_x,
                panel_y: &mut ws.panel_y,
            }
            .add_rows(xt.as_ref(), y_eff);
            qr = Some(&ws.design_qr);
        }
    }

    let scratch = OlsScratch {
        fit_betas: &mut ws.fit_betas,
        fit_var_diag: &mut ws.fit_var_diag,
        fit_t_sq: &mut ws.fit_t_sq,
        fit_u_scratch: &mut ws.fit_u_scratch,
        fit_factor: ws.fit_factor.as_mut(),
        fit_rhs: ws.fit_rhs.as_mut(),
    };
    crate::ols::fit_suff_stats_t_sq_mapped(
        ws.suff_xtx.as_ref(),
        &ws.suff_xty,
        suff_yty,
        suff_sum_y,
        suff_n_rows,
        targets,
        ws.suff_xtx_work.as_mut(),
        scratch,
        map,
        units,
        qr,
        Some((x_eff, y_eff)),
    )
}

/// The Gaussian response shift's least-squares fit (`Units::compute_gaussian`):
/// [`Self::factor`] once per design, [`Self::solve`] per draw. Buffers sized
/// `p` at build.
pub(crate) struct ShiftBuf {
    sums: Mat<f64>,
    gram: Vec<f64>,
    l: Vec<f64>,
    beta: Vec<f64>,
    /// `l` holds the factor of the current design's X̃ᵀŴX̃.
    factored: bool,
}

impl ShiftBuf {
    pub(crate) fn new(p: usize) -> Self {
        ShiftBuf {
            sums: Mat::zeros(p, p),
            gram: vec![0.0; p * p],
            l: vec![0.0; p * p],
            beta: vec![0.0; p],
            factored: false,
        }
    }

    /// Factor X̃ᵀŴX̃ (`x_mat` = x̃, `n` rows; `weights` = ŵ) by the GLMM
    /// border's tiled column sums. It depends on the design and the weights
    /// only, so a fixed design keeps it across draws. No factor at `n ≤ p`,
    /// `p == 0` or a failed Cholesky: then [`Self::solve`] gives no shift.
    pub(crate) fn factor(
        &mut self,
        x_mat: faer::MatRef<'_, f64>,
        weights: Option<&[f64]>,
        n: usize,
        p: usize,
    ) {
        self.factored = false;
        if n <= p || p == 0 {
            return;
        }
        crate::glmm::residual_border(
            |i| weights.map_or(1.0, |w| w[i]),
            |_| 0.0,
            x_mat,
            faer::MatRef::from_column_major_slice(&[], 0, p),
            |_| 0.0,
            &mut self.sums,
            &mut self.beta,
        );
        for j in 0..p {
            for k in j..p {
                self.gram[j * p + k] = self.sums[(k, j)];
            }
        }
        self.factored = crate::linalg::chol_lower(&self.gram, p, &mut self.l);
    }

    /// `β̃₀`, the weighted least-squares fit of `y − o` on x̃, from
    /// `wv = ŵ(y − o)` and the factor of [`Self::factor`]; the right-hand
    /// side summed as the border sums it. Not through
    /// [`fit_ols_prebuilt`], whose factor allocates: this runs on every warm
    /// draw. Any `β̃₀` keeps the shift exact, so a rough one costs nothing but
    /// digits. `None` without a factor or with a coefficient that is not finite.
    pub(crate) fn solve(&mut self, x_mat: faer::MatRef<'_, f64>, wv: &[f64]) -> Option<&[f64]> {
        if !self.factored {
            return None;
        }
        let p = self.beta.len();
        let (l, beta) = (&self.l, &mut self.beta);
        crate::glmm::residual_rhs(wv, x_mat, beta);
        for j in 0..p {
            let acc = beta[j] - (0..j).map(|k| l[k * p + j] * beta[k]).sum::<f64>();
            beta[j] = acc / l[j * p + j];
        }
        for j in (0..p).rev() {
            let acc = beta[j] - (j + 1..p).map(|k| l[j * p + k] * beta[k]).sum::<f64>();
            beta[j] = acc / l[j * p + j];
        }
        beta.iter().all(|b| b.is_finite()).then_some(&beta[..])
    }
}

/// Maps an [`OlsFitView`] to the full stable `Fit`. Needs the raw `x`/`n`
/// because `fitted = o + Xβ̂` is formed on the caller's rows, and `y` for the
/// robust pieces. `beta` is the caller's β̂, `B·k·(β̃ + δ̃)` of the view's,
/// with `map` the column map the view was fitted through: `x` is the
/// caller's design, so `fitted` is formed with the caller's β. `weights` are
/// the caller's; the view was fitted on `units`' `ŵ = w/s` and internal
/// response, so its σ̂² is the caller's over `d = s·c²` and its factor is
/// that of `XᵀŴX = XᵀWX/s`: σ̂²·c² times it gives the SEs, `vcov` and the df
/// in the caller's units. The log-likelihood is read off the view's
/// `Σŵr²`, whose caller value is `s·c²` times it.
///
/// `opts.reml` is read here and nowhere else on this route: `Some(true)`
/// reports the REML log-likelihood and `Fit::reml`, every other value the ML
/// one. The solve does not depend on it, so a `FitWorkspace` does not freeze
/// it: the value of the `opts` this receives is the one reported.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ols_view_to_fit(
    view: &OlsFitView<'_>,
    beta: Vec<f64>,
    x: &[f64],
    y: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    n: usize,
    p: usize,
    opts: &FitOptions,
    map: &ColumnScaling,
    units: &Units,
) -> Fit {
    // view.var_diag is compact [0..t] at target rank (OLS/GLM are
    // target-compact; LME/LMM are predictor-indexed)
    let diag = view.diagnostics();
    let converged = diag.converged;
    let mut se = vec![f64::NAN; p];
    fill_se_compact(view.var_diag, &opts.se_for.columns(p), &mut se);
    // `view.factor` is stale-or-zero unless `converged` (its documented
    // contract) — a non-converged fit reports an all-NaN vcov, as `se` does.
    // σ̂² on the scale of the factor's caller variance (`Units::var_scale`).
    let sigma_var = view.sigma_sq * units.var_scale();
    let vcov = if converged {
        vcov_from_chol(view.factor, p, &opts.se_for.columns(p), sigma_var, map)
    } else {
        nan_vcov(p)
    };

    // Fitted means Xβ̂ (raw rows — the √wᵢ scaling above is a solver device,
    // not part of the mean) and the ML Gaussian log-likelihood off the weighted
    // RSS, R `logLik.lm`: ½(Σlog wᵢ − n(ln 2π + 1 − ln n + ln Σwᵢrᵢ²)); under
    // `reml = Some(true)` the REML one, R `logLik(lm, REML = TRUE)`. The
    // caller's `Σwᵢrᵢ²` is `s·c²·view.rss`, taken in logs so that it needs
    // to be representable in neither.
    let reml = opts.reml == Some(true);
    let (fitted, loglik) = if converged && n > 0 {
        let fitted: Vec<f64> = (0..n)
            .map(|i| {
                let o = offset.map_or(0.0, |o| o[i]);
                o + (0..p).map(|j| x[i * p + j] * beta[j]).sum::<f64>()
            })
            .collect();
        let rss = view.rss;
        let ln_rss_scale = units.s().ln() + 2.0 * units.c().ln();
        let sum_log_w = weights.map_or(0.0, |w| w.iter().map(|v| v.ln()).sum());
        let ll = if reml {
            // `ln|XᵀWX| + (n − p)·ln(RSS_w/(n − p)) − Σ ln wᵢ` on the caller's
            // X: the deviance a REML Gaussian LMM with this fixed part reports
            // when pinned at θ = 0, put through the LMM's own `lmm_loglik`, so
            // the two share one scale (the ML branch below is likewise an ML
            // LMM's logLik at θ = 0).
            // `view.factor` is the Cholesky factor of the ŵ-weighted Gram of
            // the standardized X̃ (on the `DesignQr` route mapped back from
            // `X̃·U⁻¹`, and `det U = 1`), so its log-determinant gets the
            // standardization shift, as the LMM deviance does, and
            // `p·ln s` for `XᵀWX = s·XᵀŴX`. `−Σ ln wᵢ` is
            // the term the ML branch carries as `+½Σ ln wᵢ`. `converged`
            // implies `n > p`.
            let nu = (n - p) as f64;
            let log_det = (0..p).map(|j| 2.0 * view.factor[(j, j)].ln()).sum::<f64>()
                + map.reml_deviance_shift()
                + p as f64 * units.s().ln();
            // An exact fit (`RSS_w = 0`) has deviance −∞ and log-likelihood +∞,
            // as R's `logLik(lm, REML = TRUE)` and the ML branch below report;
            // `lmm_loglik` would turn the non-finite deviance into NaN.
            if rss == 0.0 {
                f64::INFINITY
            } else {
                lmm_loglik(
                    log_det + nu * ((rss / nu).ln() + ln_rss_scale) - sum_log_w,
                    n - p,
                )
            }
        } else {
            let nf = n as f64;
            let ln_rss = rss.ln() + ln_rss_scale;
            0.5 * (sum_log_w - nf * ((2.0 * std::f64::consts::PI).ln() + 1.0 - nf.ln() + ln_rss))
        };
        (fitted, ll)
    } else {
        (vec![f64::NAN; n], f64::NAN)
    };

    // t on the residual df `n − p`, whatever `opts.satterthwaite` says.
    let (coef_df, satterthwaite) = residual_df(
        view.factor,
        &beta,
        n as f64 - p as f64,
        p,
        sigma_var,
        map,
        &opts.se_for.columns(p),
        converged,
    );

    let mut fit = Fit {
        beta,
        se,
        vcov,
        tau2: vec![],
        // σ̂² = RSS/(n−p); NaN when not converged (nonconverged_view's fill).
        dispersion: view.sigma_sq * units.dispersion_scale(),
        // `singular` comes out of `boundary_hit == 1`, and this route has no θ
        // to pin: the carrier documents `boundary_hit` as meaningless here and
        // fixes it at 0, so `singular` is constant false on OLS. That is the
        // right report — "no variance component collapsed" is trivially true
        // where there are none — but it means nothing on this route can ever
        // make it true, and a test comparing against it is comparing constants.
        // Mirrors `glm.rs` — change together.
        diagnostics: super::common::materialize_diagnostics(&diag, p, &[]),
        varcorr: vec![],
        stddev_se: vec![],
        n_eval: 0,
        #[cfg(feature = "counters")]
        counters: crate::counters::EvalCounters::new(),
        deviance: f64::NAN,
        loglik,
        // p fixed effects + σ² (R logLik.lm's df).
        df: if converged {
            super::common::model_df(crate::Family::Gaussian, p, 0, false)
        } else {
            0
        },
        reml,
        weight_power: f64::NAN,
        weight_power_estimated: false,
        se_type: SeType::Model,
        model_vcov: Vec::new(),
        robust: None,
        nobs: n,
        objective: Objective::LeastSquares,
        fitted,
        ranef: vec![],
        ranef_levels: vec![],
        condvar: vec![],
        condvar_x: vec![],
        condvar_cross: None,
        coef_df,
        satterthwaite: Some(satterthwaite),
        design_summary: None,
        null_basis: Vec::new(),
        survey: None,
    };
    if opts.se_type == Some(SeType::Robust) && converged {
        let all: Vec<u32> = (0..p as u32).collect();
        fit.model_vcov = vcov_from_chol(view.factor, p, &all, sigma_var, map);
        let rows = super::robust::Rows {
            x,
            y,
            offset,
            weights,
            beta: &fit.beta,
            sigma2: fit.dispersion,
        };
        fit.robust = super::robust::pieces(&rows, None, view.factor, sigma_var, map);
    }
    fit
}
