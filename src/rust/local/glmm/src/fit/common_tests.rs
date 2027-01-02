//! Dispatch-level tests shared across estimators: entry checks and
//! marshalling (`FitError` variants, ignored `nagq`, rank-deficiency salvage),
//! θ-width/varcorr bookkeeping, `spec_sized_from_ids` sizing, and
//! `classify_design` routing. Also hosts the golden-data generators
//! (`lcg`, `lmm_hand_dataset`, `dense_ids`, `dense_str`, `sim_clustered`)
//! shared by 2+ estimator test files.

use super::common::check_model_shape;
use super::*;
use crate::limits::{
    GAMMA_PHI_HI, GAMMA_PHI_LO, MAX_DATA_ABS, MAX_LOG_OFFSET_ABS, MAX_TRIALS, NB_THETA_HI,
    NB_THETA_LO,
};
use crate::standardize::ColumnScaling;
use crate::test_support::{fit_cold, fit_warm_wo, ids_from_sizing, Sizing};
use crate::{
    BinomialLink, Family, GammaLink, GroupIds, Grouping, GroupingRelation, InverseGaussianLink,
    ModelSpec, NegBinomialLink, PoissonLink, ReStructure, StartValues,
};

// The class bands. A test picks its band by the kind of comparison, never by a
// measured gap. A measurement only checks that a test fits its class with 2x
// margin on every CI target (x86_64, plain wasm32, wasm32 with simd128).
// `every_copy_of_the_class_bands_equals_tol_r` in `tests/grid_reference.rs`
// fails when a value here differs from its entry in `validation/grid/tol.R`.

/// Same math through different code, wiring, port or platform: any real gap is
/// a bug. 1e-10 is about 140x the worst round-off measured (7.2e-13,
/// `g7_rank_of_u_matches_dense` on wasm32 with simd128), and still catches a
/// missing term or a rescaled input.
/// Mirrors `port_rel` in `validation/grid/tol.R`; change together.
pub(crate) const EXACT_REL: f64 = 1e-10;

/// A searched estimate (an iterative fit, another engine, a frozen pin of an
/// iterative fit) against another, in units of its SE. 0.01 SE moves a z or t
/// by 0.01, which changes no conclusion; an optimizer that stops short or a
/// wrong default moves it further.
/// Mirrors `beta_se` in `validation/grid/tol.R`; change together.
pub(crate) const SE_FRAC: f64 = 0.01;

/// A searched estimate of glmm against another glmm fit of the same problem
/// (twin fits, two routes, refits, warm against cold, a reordered or rescaled
/// design), in units of its SE. Both sides share every convention, so only
/// the searches' stopping points separate them. Mirrors `beta_se_own` in
/// `validation/grid/tol.R`; change together.
pub(crate) const SE_FRAC_OWN: f64 = 1e-4;

/// A searched quantity with no SE of its own (SEs, df, variance components,
/// FD derivatives), relative. 0.1% of an SE or a df changes no conclusion; an
/// Rx SE where a Hessian SE was asked, or a wrong derivative, misses by more.
/// Mirrors `stddev_rel`, `se_rel`, `se_hessian_rel` and `coef_df_rel` in
/// `validation/grid/tol.R`; change together.
pub(crate) const NO_SE_REL: f64 = 1e-3;

/// Converged deviances on the same objective, absolute. Near the optimum
/// Δdev ≈ z², so 1e-4 matches [`SE_FRAC`].
/// Mirrors `dev_eps` in `validation/grid/tol.R`; change together.
pub(crate) const DEV_ABS: f64 = 1e-4;

/// A deviance better than the reference by more than this is a convention
/// mismatch (a missing constant), not a better fit. Mirrors `dev_big` in
/// `validation/grid/tol.R`; change together.
pub(crate) const DEV_BIG: f64 = 0.5;

/// Monte Carlo band: a seeded estimate against its expected value, in units
/// of its standard error (binomial for a rate or coverage, sampling for an
/// estimate against its generating truth). Every k·SE Monte Carlo check of
/// the crate and of the R port reads this one value. Why 4.5: it keeps the
/// family-wise error of all of them near 1%. The calibration tier's 4410
/// level and coverage checks expect 0.014 chance failures at their declared
/// margins (exact binomial tails, `inference::mc_data::bands::MC_LEVEL_K`),
/// and the other ~90 checks add 6.8e-6 each (two-sided normal), about 1.5%
/// in all. The DKW and KS bands set their own α. Mirrors `MC_SE_K` in
/// `validation/grid/tol.R` and `glmm-r/tests/testthat/helper-bands.R`; change
/// together.
pub(crate) const MC_SE_K: f64 = 4.5;

/// With `GLMM_WATCH=1`, prints `WATCH <class> <file>:<line> <gap/band>` for the
/// check's caller, so a report can list the checks that drift toward their band.
#[track_caller]
fn watch(class: &str, ratio: f64) {
    if std::env::var_os("GLMM_WATCH").is_some_and(|v| v == "1") {
        let at = std::panic::Location::caller();
        println!("WATCH {class} {}:{} {ratio:.3e}", at.file(), at.line());
    }
}

/// Elementwise relative check within `band`; the failure names the worst
/// element. Equal values pass outright (exact zeros and equal infinities
/// included) and a NaN reference matches only a NaN. Any other NaN or
/// infinity on either side fails, and so does a reference with no non-NaN
/// value, which would assert nothing.
#[track_caller]
fn assert_rel(got: &[f64], want: &[f64], band: f64, class: &str, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert!(
        want.iter().any(|w| !w.is_nan()),
        "{what}: every reference value is NaN, nothing is asserted"
    );
    let mut worst = (0.0f64, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let rel = if g == w || (g.is_nan() && w.is_nan()) {
            0.0
        } else {
            (g - w).abs() / w.abs()
        };
        let rel = if rel.is_nan() { f64::INFINITY } else { rel };
        if rel > worst.0 {
            worst = (rel, i);
        }
    }
    let (rel, i) = worst;
    watch(class, rel / band);
    assert!(
        rel <= band,
        "{what}[{i}] = {} vs {} (rel {rel:.2e}, band {band:.1e}, worst of {})",
        got[i],
        want[i],
        got.len()
    );
}

/// Assert the same math through different code (two routes, wiring, a port, a
/// platform, a closed form) within `max(EXACT_REL, 10·ε·κ)` relative,
/// elementwise, `10·ε·κ` rounded up to 1, 2 or 5 times a power of ten.
/// `kappa` is 1.0 unless the design is ill-conditioned on purpose; then it is
/// the design's condition number, written in the test as a number with its
/// source. Past a band of 1e-3 the check needs a stated absolute band
/// instead, so this refuses it.
#[track_caller]
pub(crate) fn assert_exact(got: &[f64], want: &[f64], kappa: f64, what: &str) {
    let band = EXACT_REL.max(round_up_125(10.0 * f64::EPSILON * kappa));
    assert!(
        band <= 1e-3,
        "{what}: κ = {kappa:e} puts the band above 1e-3; use a stated absolute band"
    );
    assert_rel(got, want, band, "EXACT", what);
}

/// `x > 0` rounded up to the next 1, 2 or 5 times a power of ten.
fn round_up_125(x: f64) -> f64 {
    let decade = 10f64.powf(x.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * decade)
        .find(|&b| b >= x)
        .unwrap()
}

/// Assert searched quantities with no SE of their own (SEs, df, variance
/// components, FD derivatives) within [`NO_SE_REL`] relative, elementwise.
#[track_caller]
pub(crate) fn assert_no_se(got: &[f64], want: &[f64], what: &str) {
    assert_rel(got, want, NO_SE_REL, "SEARCH_NO_SE", what);
}

/// [`assert_no_se`] against a reference that carries its own relative error
/// `ref_rel`, a named constant next to the reference with its source: the band
/// is [`NO_SE_REL`] plus that error. Compares `got/want` with 1, so the gap is
/// relative.
#[track_caller]
pub(crate) fn assert_no_se_with_ref_error(got: &[f64], want: &[f64], ref_rel: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let ratio: Vec<f64> = got.iter().zip(want).map(|(g, w)| g / w).collect();
    assert_abs(&ratio, &vec![1.0; ratio.len()], NO_SE_REL + ref_rel, what);
}

/// Elementwise `|got − want| / scale ≤ band`, for references at or near 0
/// whose natural size is not their own: a gradient at the optimum, a small
/// entry of a large matrix, a variance at 0. `scale` is written in the test
/// with its source and must be finite and positive. Equal values pass (NaN
/// against NaN included); any other NaN fails.
#[track_caller]
fn assert_scaled(got: &[f64], want: &[f64], scale: &[f64], band: f64, class: &str, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert_eq!(scale.len(), want.len(), "{what}: scale length");
    assert!(!want.is_empty(), "{what}: empty, nothing is asserted");
    assert!(
        scale.iter().all(|s| s.is_finite() && *s > 0.0),
        "{what}: every scale must be finite and positive"
    );
    let mut worst = (0.0f64, 0usize);
    for (i, ((&g, &w), &s)) in got.iter().zip(want).zip(scale).enumerate() {
        let d = if g == w || (g.is_nan() && w.is_nan()) {
            0.0
        } else {
            (g - w).abs() / s
        };
        let d = if d.is_nan() { f64::INFINITY } else { d };
        if d > worst.0 {
            worst = (d, i);
        }
    }
    let (d, i) = worst;
    watch(class, d / band);
    assert!(
        d <= band,
        "{what}[{i}] = {} vs {} (gap {d:.2e} of scale {}, band {band:.1e}, worst of {})",
        got[i],
        want[i],
        scale[i],
        got.len()
    );
}

/// [`assert_exact`] on a stated scale: elementwise `|got − want| ≤
/// EXACT_REL·scale`, for references at or near 0 (see [`assert_scaled`]).
#[track_caller]
pub(crate) fn assert_exact_on_scale(got: &[f64], want: &[f64], scale: &[f64], what: &str) {
    assert_scaled(got, want, scale, EXACT_REL, "EXACT", what);
}

/// [`assert_exact`] past a band of 1e-3: elementwise `|got − want| ≤ band`,
/// `band` the stated absolute band derived from the error mechanism.
#[track_caller]
pub(crate) fn assert_exact_abs(got: &[f64], want: &[f64], band: f64, what: &str) {
    assert_scaled(got, want, &vec![1.0; want.len()], band, "EXACT", what);
}

/// [`assert_no_se`] on a stated scale: elementwise `|got − want| ≤
/// NO_SE_REL·scale`, for searched or FD quantities at or near 0 (see
/// [`assert_scaled`]).
#[track_caller]
pub(crate) fn assert_no_se_on_scale(got: &[f64], want: &[f64], scale: &[f64], what: &str) {
    assert_scaled(got, want, scale, NO_SE_REL, "SEARCH_NO_SE", what);
}

/// The scale of each entry of a column-major lower vech covariance block:
/// `√(D_rr·D_cc)`, so an off-diagonal near 0 is read against its variances.
pub(crate) fn vech_cov_scale(v: &[f64]) -> Vec<f64> {
    let q = crate::fit::vech_q(v.len());
    let d = |k: usize| v[crate::fit::vech_at(q, k, k)];
    (0..q)
        .flat_map(|c| (c..q).map(move |r| (d(r) * d(c)).sqrt()))
        .collect()
}

/// Assert a pin of an iterative fit against its frozen values. `se` is the
/// fit's SE for β and `None` for every other quantity but correlations, which
/// use [`assert_pin_corr`]. A pin of a closed form is [`assert_exact`] on
/// every target.
///
/// On the anchor the check is [`assert_exact`] at κ = 1, so any move above
/// round-off fails: re-pin with a provenance line, or find what changed. On
/// every other target the reductions round differently and the search stops
/// elsewhere inside its tolerance, so the check is the SEARCH band:
/// [`assert_within_se`] with `Some(se)`, [`assert_no_se`] with `None`.
///
/// # Which machine the pins are frozen on
///
/// This is the one place that says it; every pin site cites this function rather
/// than re-explaining. If you are re-freezing a pin, read this first.
///
/// **The anchor is x86_64-unknown-linux-gnu**, Intel Core Ultra 7 265H (Arrow
/// Lake-H, AVX2 + FMA, no AVX-512). Pins are frozen there from the test
/// profile, and this function holds them there at [`EXACT_REL`]: a pin that
/// no longer reproduces fails, and is re-pinned with a provenance line naming
/// the crate version, or investigated.
///
/// **Re-freezing rule: re-pin on the anchor.** A value harvested on another
/// machine is as arithmetically valid as the anchor's, but mixing the two splits
/// the corpus across two references and makes "bit-exact on the anchor" stop
/// being checkable — which is the property that lets a real regression be told
/// apart from a port.
///
/// **Not covered by any of this: checks against a frozen R/Julia reference**
/// (everything in `tests/validation_oracle.rs`, and the lme4 goldens of the
/// lib tests). Those are cross-ENGINE agreement at the class bands, and
/// re-pinning them to any machine of ours would be re-pinning the oracle.
#[track_caller]
pub(crate) fn assert_pin(got: &[f64], want: &[f64], se: Option<&[f64]>, what: &str) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        if let Some(se) = se {
            check_se(se, want, what);
        }
        assert_exact(got, want, 1.0, what);
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    assert_pin_off_anchor(got, want, se, what);
}

/// [`assert_pin`] off the anchor: the SEARCH band.
#[track_caller]
fn assert_pin_off_anchor(got: &[f64], want: &[f64], se: Option<&[f64]>, what: &str) {
    match se {
        Some(se) => assert_within_se(got, want, se, what),
        None => assert_no_se(got, want, what),
    }
}

/// [`assert_pin`] for correlations, which can sit at 0: [`assert_exact`] on the
/// anchor, [`NO_SE_REL`] absolute elsewhere.
#[track_caller]
pub(crate) fn assert_pin_corr(got: &[f64], want: &[f64], what: &str) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    assert_exact(got, want, 1.0, what);
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    assert_pin_corr_off_anchor(got, want, what);
}

/// [`assert_pin_corr`] off the anchor.
#[track_caller]
fn assert_pin_corr_off_anchor(got: &[f64], want: &[f64], what: &str) {
    assert_abs(got, want, NO_SE_REL, what);
}

/// Refuses an SE vector of the wrong length or with an SE that is not finite
/// and positive: a negative SE would let any gap pass.
#[track_caller]
fn check_se(se: &[f64], want: &[f64], what: &str) {
    assert_eq!(se.len(), want.len(), "{what}: SE length");
    assert!(
        se.iter().all(|s| s.is_finite() && *s > 0.0),
        "{what}: every SE must be finite and positive"
    );
}

/// Assert searched estimates against a reference within [`SE_FRAC`] of their
/// SE, elementwise. `se` is the reference's SE (or the fit's own, for a pin).
/// The failure names the worst element in SE units.
#[track_caller]
pub(crate) fn assert_within_se(got: &[f64], want: &[f64], se: &[f64], what: &str) {
    within_se(got, want, se, SE_FRAC, "SEARCH_SE", what);
}

/// [`assert_within_se`] for glmm against glmm, within [`SE_FRAC_OWN`] of the
/// SE.
#[track_caller]
pub(crate) fn assert_within_se_own(got: &[f64], want: &[f64], se: &[f64], what: &str) {
    within_se(got, want, se, SE_FRAC_OWN, "SEARCH_SE_OWN", what);
}

/// The body of [`assert_within_se`] at `frac` of the SE.
#[track_caller]
fn within_se(got: &[f64], want: &[f64], se: &[f64], frac: f64, class: &str, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert!(!want.is_empty(), "{what}: empty, nothing is asserted");
    check_se(se, want, what);
    let mut worst = (0.0f64, 0usize);
    for (i, ((&g, &w), &s)) in got.iter().zip(want).zip(se).enumerate() {
        let z = (g - w).abs() / s;
        // NaN (a NaN on either side) ranks as the worst possible.
        let z = if z.is_nan() { f64::INFINITY } else { z };
        if z > worst.0 {
            worst = (z, i);
        }
    }
    let (z, i) = worst;
    watch(class, z / frac);
    assert!(
        z <= frac,
        "{what}[{i}] = {} vs {} ({z:.2e} SE, SE {}, worst of {})",
        got[i],
        want[i],
        se[i],
        got.len()
    );
}

/// Assert values elementwise within an absolute `band`, for quantities on a
/// fixed scale that can sit near 0 (correlations). The failure names the worst
/// element; a NaN on either side fails.
#[track_caller]
pub(crate) fn assert_abs(got: &[f64], want: &[f64], band: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert!(!want.is_empty(), "{what}: empty, nothing is asserted");
    let mut worst = (0.0f64, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs();
        let d = if d.is_nan() { f64::INFINITY } else { d };
        if d > worst.0 {
            worst = (d, i);
        }
    }
    let (d, i) = worst;
    watch("SEARCH_NO_SE", d / band);
    assert!(
        d <= band,
        "{what}[{i}] = {} vs {} (abs {d:.2e}, worst of {})",
        got[i],
        want[i],
        got.len()
    );
}

/// The DEVIANCE band at deviance `dev`: [`DEV_ABS`], or 1e-11·|dev| when that
/// is larger, since round-off grows with |dev| (1.9e-12 relative measured at
/// |dev| ≈ 1.6e10).
fn dev_band(dev: f64) -> f64 {
    DEV_ABS.max(1e-11 * dev.abs())
}

/// Assert two deviances on the same objective agree within the DEVIANCE band
/// at `want`, in either direction: two glmm fits, or glmm against an exact
/// high-precision evaluation, which glmm cannot beat.
#[track_caller]
pub(crate) fn assert_dev_close(got: f64, want: f64, what: &str) {
    let band = dev_band(want);
    let gap = (got - want).abs();
    watch("DEVIANCE", gap / band);
    assert!(
        gap <= band,
        "{what}: deviance {got} vs {want} (gap {gap:.2e}, band {band:.1e})"
    );
}

/// Assert a likelihood-ratio statistic, the difference of two deviances on the
/// same objectives, within the sum of their DEVIANCE bands, `2·DEV_ABS`, in
/// either direction: a better optimum on either model moves the statistic, so
/// it has no better side. Mirrors `lrt_abs` in `validation/grid/tol.R`; change
/// together.
#[track_caller]
pub(crate) fn assert_lr_close(got: f64, want: f64, what: &str) {
    let band = 2.0 * DEV_ABS;
    let gap = (got - want).abs();
    watch("DEVIANCE", gap / band);
    assert!(
        gap <= band,
        "{what}: statistic {got} vs {want} (gap {gap:.2e}, band {band:.1e})"
    );
}

/// Assert a fitted log-likelihood is not worse than a reference's (an external
/// engine, or another glmm route that may stop short) by more than the
/// DEVIANCE band at the reference's deviance, in deviance units.
/// Better always passes, up to [`DEV_BIG`]: a larger win is a constants bug.
/// The watch ratio is signed, negative when the fit is better.
#[track_caller]
pub(crate) fn assert_loglik_not_worse(loglik: f64, reference: f64, what: &str) {
    let worse = -2.0 * (loglik - reference);
    let band = dev_band(2.0 * reference);
    watch("DEVIANCE", worse / band);
    assert!(
        (-DEV_BIG..=band).contains(&worse),
        "{what}: loglik {loglik} vs reference {reference} (deviance {worse:+.2e} worse, band {band:.1e})"
    );
}

/// [`assert_loglik_not_worse`] on two deviances.
#[track_caller]
pub(crate) fn assert_dev_not_worse(dev: f64, reference: f64, what: &str) {
    assert_loglik_not_worse(-0.5 * dev, -0.5 * reference, what);
}

// Each class helper passes a gap at 0.9 of its band and fails one at 1.1.

#[test]
fn class_helper_exact_passes_inside_band() {
    assert_exact(&[1.0 + 0.9 * EXACT_REL], &[1.0], 1.0, "κ = 1");
    // 10·ε·1e8 = 2.2e-7, rounded up.
    let band = 5e-7;
    assert_exact(&[1.0 + 0.9 * band], &[1.0], 1e8, "κ = 1e8");
}

#[test]
#[should_panic(expected = "κ = 1[0]")]
fn class_helper_exact_fails_above_band() {
    assert_exact(&[1.0 + 1.1 * EXACT_REL], &[1.0], 1.0, "κ = 1");
}

#[test]
#[should_panic(expected = "κ = 1e8[0]")]
fn class_helper_exact_kappa_fails_above_band() {
    let band = 5e-7;
    assert_exact(&[1.0 + 1.1 * band], &[1.0], 1e8, "κ = 1e8");
}

#[test]
#[should_panic(expected = "puts the band above 1e-3")]
fn class_helper_exact_refuses_kappa_past_relative_bands() {
    assert_exact(&[1.0], &[1.0], 1e12, "κ = 1e12");
}

#[test]
fn class_helper_no_se_passes_inside_band() {
    assert_no_se(&[1.0 + 0.9 * NO_SE_REL], &[1.0], "sd");
}

#[test]
#[should_panic(expected = "sd[0]")]
fn class_helper_no_se_fails_above_band() {
    assert_no_se(&[1.0 + 1.1 * NO_SE_REL], &[1.0], "sd");
}

#[test]
fn class_helper_within_se_passes_inside_band() {
    assert_within_se(&[1.0 + 0.9 * SE_FRAC * 0.5], &[1.0], &[0.5], "β");
}

#[test]
#[should_panic(expected = "β[0]")]
fn class_helper_within_se_fails_above_band() {
    assert_within_se(&[1.0 + 1.1 * SE_FRAC * 0.5], &[1.0], &[0.5], "β");
}

#[test]
fn class_helper_within_se_own_passes_inside_band() {
    assert_within_se_own(&[1.0 + 0.9 * SE_FRAC_OWN * 0.5], &[1.0], &[0.5], "β");
}

#[test]
#[should_panic(expected = "β[0]")]
fn class_helper_within_se_own_fails_above_band() {
    assert_within_se_own(&[1.0 + 1.1 * SE_FRAC_OWN * 0.5], &[1.0], &[0.5], "β");
}

#[test]
#[should_panic(expected = "β: empty")]
fn class_helper_within_se_refuses_empty() {
    assert_within_se(&[], &[], &[], "β");
}

#[test]
#[should_panic(expected = "every SE must be finite and positive")]
fn class_helper_within_se_refuses_negative_se() {
    assert_within_se(&[2.0], &[1.0], &[-0.5], "β");
}

#[test]
fn class_helper_abs_passes_inside_band() {
    assert_abs(&[0.9 * NO_SE_REL], &[0.0], NO_SE_REL, "corr");
}

#[test]
#[should_panic(expected = "corr[0]")]
fn class_helper_abs_fails_above_band() {
    assert_abs(&[1.1 * NO_SE_REL], &[0.0], NO_SE_REL, "corr");
}

#[test]
#[should_panic(expected = "corr: empty")]
fn class_helper_abs_refuses_empty() {
    assert_abs(&[], &[], NO_SE_REL, "corr");
}

// A NaN result fails each shared body: `NaN > worst` is false, so only the
// NaN-to-infinity step stops it passing.

#[test]
#[should_panic(expected = "b[0]")]
fn class_helper_exact_fails_on_nan() {
    assert_exact(&[f64::NAN], &[1.0], 1.0, "b");
}

#[test]
#[should_panic(expected = "g[0]")]
fn class_helper_exact_on_scale_fails_on_nan() {
    assert_exact_on_scale(&[f64::NAN], &[1.0], &[1.0], "g");
}

#[test]
#[should_panic(expected = "b[0]")]
fn class_helper_within_se_fails_on_nan() {
    assert_within_se(&[f64::NAN], &[1.0], &[1.0], "b");
}

#[test]
#[should_panic(expected = "corr[0]")]
fn class_helper_abs_fails_on_nan() {
    assert_abs(&[f64::NAN], &[0.0], NO_SE_REL, "corr");
}

#[test]
fn class_helper_exact_on_scale_passes_inside_band() {
    // A gradient entry near 0 on the scale 1.
    assert_exact_on_scale(&[1e-13 + 0.9 * EXACT_REL], &[1e-13], &[1.0], "g");
}

#[test]
#[should_panic(expected = "g[0]")]
fn class_helper_exact_on_scale_fails_above_band() {
    assert_exact_on_scale(&[1e-13 + 1.1 * EXACT_REL], &[1e-13], &[1.0], "g");
}

#[test]
#[should_panic(expected = "every scale must be finite and positive")]
fn class_helper_exact_on_scale_refuses_a_zero_scale() {
    assert_exact_on_scale(&[0.0], &[0.0], &[0.0], "g");
}

#[test]
fn class_helper_exact_abs_passes_inside_band() {
    assert_exact_abs(&[5.0 + 0.9 * 2e-3], &[5.0], 2e-3, "v");
}

#[test]
#[should_panic(expected = "v[0]")]
fn class_helper_exact_abs_fails_above_band() {
    assert_exact_abs(&[5.0 + 1.1 * 2e-3], &[5.0], 2e-3, "v");
}

#[test]
fn class_helper_no_se_on_scale_passes_inside_band() {
    assert_no_se_on_scale(&[0.9 * NO_SE_REL * 4.0], &[0.0], &[4.0], "fd");
}

#[test]
#[should_panic(expected = "fd[0]")]
fn class_helper_no_se_on_scale_fails_above_band() {
    assert_no_se_on_scale(&[1.1 * NO_SE_REL * 4.0], &[0.0], &[4.0], "fd");
}

#[test]
fn class_helper_no_se_with_ref_error_passes_inside_band() {
    assert_no_se_with_ref_error(&[1.0 + 0.9 * (NO_SE_REL + 2e-3)], &[1.0], 2e-3, "se");
}

#[test]
#[should_panic(expected = "se[0]")]
fn class_helper_no_se_with_ref_error_fails_above_band() {
    assert_no_se_with_ref_error(&[1.0 + 1.1 * (NO_SE_REL + 2e-3)], &[1.0], 2e-3, "se");
}

#[test]
fn class_helper_dev_close_passes_inside_band() {
    assert_dev_close(10.0 + 0.9 * DEV_ABS, 10.0, "worse");
    assert_dev_close(10.0 - 0.9 * DEV_ABS, 10.0, "better");
    // At |dev| = 1e8 the band is 1e-11·|dev| = 1e-3.
    assert_dev_close(1e8 + 0.9e-3, 1e8, "large");
}

#[test]
#[should_panic(expected = "better")]
fn class_helper_dev_close_fails_above_band_when_better() {
    assert_dev_close(10.0 - 1.1 * DEV_ABS, 10.0, "better");
}

#[test]
#[should_panic(expected = "worse")]
fn class_helper_dev_close_fails_above_band_when_worse() {
    assert_dev_close(10.0 + 1.1 * DEV_ABS, 10.0, "worse");
}

#[test]
#[should_panic(expected = "large")]
fn class_helper_dev_close_fails_above_relative_band() {
    assert_dev_close(1e8 + 1.1e-3, 1e8, "large");
}

#[test]
fn class_helper_lr_close_passes_inside_band() {
    assert_lr_close(10.0 + 0.9 * 2.0 * DEV_ABS, 10.0, "above");
    assert_lr_close(10.0 - 0.9 * 2.0 * DEV_ABS, 10.0, "below");
}

#[test]
#[should_panic(expected = "above: statistic")]
fn class_helper_lr_close_fails_above_band() {
    assert_lr_close(10.0 + 1.1 * 2.0 * DEV_ABS, 10.0, "above");
}

#[test]
#[should_panic(expected = "below: statistic")]
fn class_helper_lr_close_fails_below_band() {
    assert_lr_close(10.0 - 1.1 * 2.0 * DEV_ABS, 10.0, "below");
}

// A log-likelihood moves by half the deviance, so 0.45 of a deviance band in
// log-likelihood is 0.9 of the band.

#[test]
fn class_helper_loglik_not_worse_passes_inside_band() {
    assert_loglik_not_worse(-5.0 - 0.45 * DEV_ABS, -5.0, "worse");
    assert_loglik_not_worse(-5.0 + 0.45 * DEV_BIG, -5.0, "better");
    // Reference deviance 1e8: the band is 1e-11·|dev| = 1e-3.
    assert_loglik_not_worse(-5e7 - 0.45e-3, -5e7, "large");
}

#[test]
#[should_panic(expected = "worse")]
fn class_helper_loglik_not_worse_fails_above_band() {
    assert_loglik_not_worse(-5.0 - 0.55 * DEV_ABS, -5.0, "worse");
}

#[test]
#[should_panic(expected = "large")]
fn class_helper_loglik_not_worse_fails_above_relative_band() {
    assert_loglik_not_worse(-5e7 - 0.55e-3, -5e7, "large");
}

#[test]
#[should_panic(expected = "better")]
fn class_helper_loglik_not_worse_fails_beyond_dev_big() {
    assert_loglik_not_worse(-5.0 + 0.55 * DEV_BIG, -5.0, "better");
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn class_helper_pin_passes_inside_band_on_anchor() {
    assert_pin(&[1.0 + 0.9 * EXACT_REL], &[1.0], Some(&[1.0]), "β");
    assert_pin(&[1.0 + 0.9 * EXACT_REL], &[1.0], None, "sd");
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
#[should_panic(expected = "β[0]")]
fn class_helper_pin_with_se_fails_above_band_on_anchor() {
    assert_pin(&[1.0 + 1.1 * EXACT_REL], &[1.0], Some(&[1.0]), "β");
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
#[should_panic(expected = "sd[0]")]
fn class_helper_pin_without_se_fails_above_band_on_anchor() {
    assert_pin(&[1.0 + 1.1 * EXACT_REL], &[1.0], None, "sd");
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
#[test]
fn class_helper_pin_passes_inside_band_off_anchor() {
    assert_pin(&[1.0 + 0.9 * SE_FRAC * 0.5], &[1.0], Some(&[0.5]), "β");
    assert_pin(&[1.0 + 0.9 * NO_SE_REL], &[1.0], None, "sd");
}

// The off-anchor arms are plain functions, so their fail side runs natively
// too; wasm skips `should_panic` tests.

#[test]
#[should_panic(expected = "β[0]")]
fn class_helper_pin_with_se_fails_above_band_off_anchor() {
    assert_pin_off_anchor(&[1.0 + 1.1 * SE_FRAC * 0.5], &[1.0], Some(&[0.5]), "β");
}

#[test]
#[should_panic(expected = "sd[0]")]
fn class_helper_pin_without_se_fails_above_band_off_anchor() {
    assert_pin_off_anchor(&[1.0 + 1.1 * NO_SE_REL], &[1.0], None, "sd");
}

#[test]
#[should_panic(expected = "β: SE length")]
fn class_helper_pin_refuses_se_of_wrong_length() {
    assert_pin(&[1.0], &[1.0], Some(&[]), "β");
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn class_helper_pin_corr_passes_inside_band_on_anchor() {
    assert_pin_corr(&[0.5 * (1.0 + 0.9 * EXACT_REL)], &[0.5], "corr");
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
#[should_panic(expected = "corr[0]")]
fn class_helper_pin_corr_fails_above_band_on_anchor() {
    assert_pin_corr(&[0.5 * (1.0 + 1.1 * EXACT_REL)], &[0.5], "corr");
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
#[test]
fn class_helper_pin_corr_passes_inside_band_off_anchor() {
    assert_pin_corr(&[0.9 * NO_SE_REL], &[0.0], "corr");
}

#[test]
#[should_panic(expected = "corr[0]")]
fn class_helper_pin_corr_fails_above_band_off_anchor() {
    assert_pin_corr_off_anchor(&[1.1 * NO_SE_REL], &[0.0], "corr");
}

/// Makes one watched check and returns the line it is made on.
fn watched_check() -> u32 {
    let line = line!() + 1;
    assert_exact(&[1.0 + 0.5 * EXACT_REL], &[1.0], 1.0, "watched");
    line
}

// Reruns itself in a child with `GLMM_WATCH=1`, since the harness captures
// the parent's stdout. wasm has no processes to spawn.
#[cfg(not(target_family = "wasm"))]
#[test]
fn class_helper_watch_prints_the_callers_line() {
    if std::env::var_os("GLMM_WATCH_CHILD").is_some() {
        watched_check();
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["class_helper_watch_prints_the_callers_line", "--nocapture"])
        .env("GLMM_WATCH", "1")
        .env("GLMM_WATCH_CHILD", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "child failed: {stdout}");
    let want = format!("WATCH EXACT {}:{} 5.000e-1", file!(), watched_check());
    assert!(stdout.contains(&want), "{want:?} not in:\n{stdout}");
}

/// Uniform(0,1) via a 64-bit LCG (splitmix-style constants). Reproduces the
/// `+INF`-plateau cell bit for bit. `pub(crate)` so `src/sparse/tests.rs`
/// shares this generator with `src/fit/glmm_tests.rs` instead of each keeping
/// its own copy.
pub(crate) fn inf_plateau_lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*state >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
}

pub(crate) fn inf_plateau_normal(state: &mut u64) -> f64 {
    let (u1, u2) = (inf_plateau_lcg_next(state), inf_plateau_lcg_next(state));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

pub(crate) fn inf_plateau_exp1(state: &mut u64) -> f64 {
    -inf_plateau_lcg_next(state).ln()
}

/// Poisson(lambda) by the naive product-of-uniforms method — matches the
/// reproduction exactly, including its large-lambda normal-approximation
/// branch (never hit at this fixture's means).
pub(crate) fn inf_plateau_poisson(state: &mut u64, lambda: f64) -> f64 {
    if lambda > 200.0 {
        return (lambda + lambda.sqrt() * inf_plateau_normal(state))
            .max(0.0)
            .round();
    }
    let l = (-lambda).exp();
    let (mut k, mut prod) = (0.0f64, inf_plateau_lcg_next(state));
    while prod > l {
        k += 1.0;
        prod *= inf_plateau_lcg_next(state);
        if k > 1e6 {
            break;
        }
    }
    k
}

/// Parse a `cluster,x,grp,y` sim CSV → (X=[1,x,grp_b], y, dense cluster ids, n_clusters).
/// `pub(crate)` so `src/sparse/tests.rs` can load the same fixtures.
pub(crate) fn sim_clustered(csv: &str) -> (Vec<f64>, Vec<f64>, Vec<u32>, usize) {
    let mut x = Vec::<f64>::new();
    let mut y = Vec::<f64>::new();
    let mut raw = Vec::<u32>::new();
    for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split(',').map(|s| s.trim_matches('"')).collect();
        raw.push(f[0].parse().unwrap());
        x.extend_from_slice(&[
            1.0,
            f[1].parse().unwrap(),
            f64::from(u32::from(f[2] == "b")),
        ]);
        y.push(f[3].parse().unwrap());
    }
    let (ids, nc) = dense_ids(&raw);
    (x, y, ids, nc)
}

/// The error the stable entry returns on `data`; panics when the fit is
/// accepted (a `Fit` has no `Debug`, so `unwrap_err` is not available).
fn refusal(data: &Data<'_>, model: &ModelSpec, opts: &FitOptions) -> FitError {
    match crate::fit(data, model, opts) {
        Err(e) => e,
        Ok(_) => panic!("the input must be refused"),
    }
}

/// A wrong-length weights vector is refused on an otherwise-open path
/// (fixed-only OLS).
#[test]
fn weights_shape_still_asserted() {
    let n = 4;
    let x = vec![1.0f64; n];
    let y = vec![1.0, 2.0, 3.0, 4.0];
    let model = ModelSpec {
        family: Family::Gaussian,
        re: None,
    };
    let w = vec![1.0; n - 1];
    let e = refusal(
        &Data::new(&x, &y, n, 1).weights(&w),
        &model,
        &FitOptions::default(),
    );
    assert!(
        matches!(&e, FitError::Weights(m) if m.contains("weights must have n elements")),
        "{e:?}"
    );
}

/// Valid 4-row, 1-column fixed-only Gaussian OLS input, shared by the
/// entry-check tests below — each breaks exactly one field of it.
fn shape_check_fixture() -> (Vec<f64>, Vec<f64>, ModelSpec) {
    let n = 4;
    let x = vec![1.0f64; n];
    let y = vec![1.0, 2.0, 3.0, 4.0];
    let model = ModelSpec {
        family: Family::Gaussian,
        re: None,
    };
    (x, y, model)
}

/// `y` shorter than `n` is refused at the entry, the same shape check as the
/// weights length above.
#[test]
fn wrong_y_length_is_a_shape_error() {
    let (x, _y, model) = shape_check_fixture();
    let y = vec![1.0, 2.0, 3.0];
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
    assert!(
        matches!(&e, FitError::Shape(m) if m.contains("y must have n elements")),
        "{e:?}"
    );
}

/// `x` short of `n*p` elements is refused at the entry, the same shape check
/// as the weights length above.
#[test]
fn wrong_x_length_is_a_shape_error() {
    let (x, y, model) = shape_check_fixture();
    let x = x[..x.len() - 1].to_vec();
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
    assert!(
        matches!(&e, FitError::Shape(m) if m.contains("n*p")),
        "{e:?}"
    );
}

/// An `n` whose `n * p` or `n * s` overflows `usize` is a wrong length, not a
/// panic.
#[test]
fn n_times_p_overflow_is_a_shape_error() {
    let model = ModelSpec::fixed(Family::Gaussian);
    let opts = FitOptions::default();
    let e = refusal(&Data::new(&[], &[], usize::MAX / 2 + 1, 2), &model, &opts);
    assert!(
        matches!(&e, FitError::Shape(m) if m == "x must have n*p elements in row-major layout"),
        "{e:?}"
    );
    let (x, y, _) = shape_check_fixture();
    let e = refusal(
        &Data::new(&x, &y, 4, 1).re_columns(&[], usize::MAX),
        &model,
        &opts,
    );
    assert!(
        matches!(&e, FitError::Shape(m) if m == "re_columns must have n*s elements in row-major layout"),
        "{e:?}"
    );
}

/// Zero rows are refused at the fit entry, with or without random effects.
#[test]
fn zero_rows_is_a_shape_error() {
    let opts = FitOptions::default();
    let fixed = refusal(
        &Data::new(&[], &[], 0, 1),
        &ModelSpec::fixed(Family::Gaussian),
        &opts,
    );
    let ids = GroupIds::new(vec![]);
    let mixed = refusal(
        &Data::new(&[], &[], 0, 1).ids(&ids),
        &ModelSpec::mixed(Family::Gaussian, ReStructure::intercept()),
        &opts,
    );
    for e in [fixed, mixed] {
        assert!(
            matches!(&e, FitError::Shape(m) if m == "Data has no rows (n = 0); a fit needs at least one row"),
            "{e:?}"
        );
    }
}

/// A zero weight is below the weights' interval, so it is refused the same
/// way as a wrong-length weights vector, naming its row.
#[test]
fn nonpositive_weight_is_rejected() {
    let (x, y, model) = shape_check_fixture();
    let w = [1.0, 0.0, 1.0, 1.0];
    let e = refusal(
        &Data::new(&x, &y, 4, 1).weights(&w),
        &model,
        &FitOptions::default(),
    );
    assert!(
        matches!(&e, FitError::Weights(m) if m.contains("weights") && m.contains("(row ")),
        "{e:?}"
    );
    assert_eq!(e.row(), Some(1));
    assert_eq!(
        e.message().text_with_row(5),
        format!(
            "Data weights must be within [{:e}, {MAX_DATA_ABS:e}] (row 5, value {:e}; \
             glmm::limits::MAX_DATA_ABS)",
            1.0 / MAX_DATA_ABS,
            0.0
        )
    );
}

/// The offset finiteness check is family-independent, so a NaN offset is
/// refused on a negative-binomial GLM, naming its row — there is no
/// NB-specific rejection anywhere else on this route.
#[test]
fn nonfinite_offset_on_a_negative_binomial_glm_is_rejected() {
    let (x, y, mut model) = shape_check_fixture();
    model.family = Family::NegativeBinomial {
        link: NegBinomialLink::Log,
    };
    let o = [0.0, f64::NAN, 0.0, 0.0];
    let e = refusal(
        &Data::new(&x, &y, 4, 1).offset(&o),
        &model,
        &FitOptions::default(),
    );
    assert!(
        matches!(&e, FitError::Offset(m) if m.contains("offset") && m.contains("(row ")),
        "{e:?}"
    );
    assert_eq!(e.row(), Some(1));
    assert_eq!(
        e.to_string(),
        format!(
            "Data offset must be finite with |offset| <= {MAX_LOG_OFFSET_ABS:e} on this link \
             (row 1, value NaN; glmm::limits::MAX_LOG_OFFSET_ABS)"
        )
    );
}

/// A NaN or an infinite value in `x` is refused at the entry, naming its row
/// and column.
#[test]
fn nonfinite_x_is_rejected() {
    for bad in [f64::NAN, f64::INFINITY] {
        let (mut x, y, model) = shape_check_fixture();
        x[2] = bad;
        let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
        let text = |row: usize| {
            format!(
                "x must be finite with |x| <= {MAX_DATA_ABS:e} (row {row}, column 0, \
                 value {bad:e}; glmm::limits::MAX_DATA_ABS)"
            )
        };
        assert!(
            matches!(&e, FitError::Shape(m) if *m == text(2)),
            "x = {bad}: {e:?}"
        );
        // The row is a field, and a port can name it in its own numbering.
        assert_eq!(e.row(), Some(2));
        assert_eq!(e.message().text_with_row(3), text(3));
        assert_eq!(e.message().text_with_row(2), e.to_string());
        // Equality reads the text, so a built error equals the refusal.
        assert_eq!(e, FitError::Shape(text(2).into()));
        assert_eq!(format!("{e:?}"), format!("Shape({:?})", text(2)));
    }
}

/// An `ErrorMessage` compares with the text in either order and with a
/// `String`, and gives its text back as a `String`, as a `String` does.
#[test]
fn error_message_reads_as_its_text() {
    let (mut x, y, model) = shape_check_fixture();
    x[2] = f64::NAN;
    let FitError::Shape(m) = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default())
    else {
        panic!("expected FitError::Shape");
    };
    let owned = format!(
        "x must be finite with |x| <= {MAX_DATA_ABS:e} (row 2, column 0, value NaN; \
         glmm::limits::MAX_DATA_ABS)"
    );
    let text = owned.as_str();
    assert!(m == text && m == *text && m == owned);
    assert!(text == m && *text == m && owned == m);
    assert!(m != owned.replace("(row 2", "(row 3").as_str());
    assert_eq!(m, ErrorMessage::from(owned.clone()));
    let back: String = m.into();
    assert_eq!(back, owned);
}

/// A NaN in `y` is refused at the entry as a response no family supports.
#[test]
fn nonfinite_y_nan_is_rejected() {
    let (x, mut y, model) = shape_check_fixture();
    y[1] = f64::NAN;
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
    assert!(
        matches!(&e, FitError::ResponseOutOfSupport(m) if *m == format!(
            "y must be finite with |y| <= {MAX_DATA_ABS:e} (row 1, value NaN; \
             glmm::limits::MAX_DATA_ABS)"
        )),
        "{e:?}"
    );
    assert_eq!(e.row(), Some(1));
}

/// A value past `MAX_DATA_ABS` in x (either sign), in `re_columns`, in y and
/// in an identity-link offset is refused with that input's variant, its row,
/// its value and the limit's name.
#[test]
fn values_past_max_data_abs_are_refused() {
    let big = 2.0 * MAX_DATA_ABS;
    let opts = FitOptions::default();
    let (x, y, model) = shape_check_fixture();
    let lim = "glmm::limits::MAX_DATA_ABS";
    let check_row = |e: &FitError| {
        assert_eq!(e.row(), Some(2), "{e:?}");
        assert!(e.message().text_with_row(3).contains("(row 3,"), "{e:?}");
    };
    let mut ran = 0;
    for v in [big, -big] {
        let mut x = x.clone();
        x[2] = v;
        let e = refusal(&Data::new(&x, &y, 4, 1), &model, &opts);
        let want = format!(
            "x must be finite with |x| <= {MAX_DATA_ABS:e} (row 2, column 0, value {v:e}; {lim})"
        );
        assert!(matches!(&e, FitError::Shape(m) if *m == want), "{e:?}");
        check_row(&e);
        ran += 1;
    }
    let z = [-1.0, 1.0, big, -1.0];
    let ids = GroupIds::new(vec![0, 0, 1, 1]);
    let slope_on_z = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![1],
            extra_groupings: vec![],
        }),
    };
    let e = refusal(
        &Data::new(&x, &y, 4, 1).ids(&ids).re_columns(&z, 1),
        &slope_on_z,
        &opts,
    );
    assert!(
        matches!(&e, FitError::Shape(m) if m.contains(&format!("value {big:e}; {lim}"))
            && m.contains("re_columns")),
        "{e:?}"
    );
    check_row(&e);
    ran += 1;
    let mut y_big = y.clone();
    y_big[2] = big;
    let e = refusal(&Data::new(&x, &y_big, 4, 1), &model, &opts);
    let want =
        format!("y must be finite with |y| <= {MAX_DATA_ABS:e} (row 2, value {big:e}; {lim})");
    assert!(
        matches!(&e, FitError::ResponseOutOfSupport(m) if *m == want),
        "{e:?}"
    );
    check_row(&e);
    ran += 1;
    let o = [0.0, 0.0, big, 0.0];
    let e = refusal(&Data::new(&x, &y, 4, 1).offset(&o), &model, &opts);
    assert!(
        matches!(&e, FitError::Offset(m) if m.contains(&format!("value {big:e}; {lim}"))),
        "{e:?}"
    );
    check_row(&e);
    ran += 1;
    assert_eq!(ran, 5);
}

/// A weight below `1/MAX_DATA_ABS` or above `MAX_DATA_ABS` is refused, naming
/// its row and value.
#[test]
fn weights_outside_their_interval_are_refused() {
    let (x, y, model) = shape_check_fixture();
    let mut ran = 0;
    for v in [0.5 / MAX_DATA_ABS, 2.0 * MAX_DATA_ABS] {
        let w = [1.0, v, 1.0, 1.0];
        let e = refusal(
            &Data::new(&x, &y, 4, 1).weights(&w),
            &model,
            &FitOptions::default(),
        );
        let want = format!(
            "Data weights must be within [{:e}, {MAX_DATA_ABS:e}] (row 1, value {v:e}; \
             glmm::limits::MAX_DATA_ABS)",
            1.0 / MAX_DATA_ABS
        );
        assert!(matches!(&e, FitError::Weights(m) if *m == want), "{e:?}");
        assert_eq!(e.row(), Some(1));
        ran += 1;
    }
    assert_eq!(ran, 2);
}

/// On a log link the offset is bounded by `MAX_LOG_OFFSET_ABS`; the same
/// offset on the identity link passes.
#[test]
fn an_offset_on_a_log_link_is_bounded() {
    let (x, y, gaussian) = shape_check_fixture();
    let v = MAX_LOG_OFFSET_ABS + 1.0;
    let o = [0.0, v, 0.0, 0.0];
    let data = Data::new(&x, &y, 4, 1).offset(&o);
    let poisson = ModelSpec::fixed(Family::Poisson {
        link: PoissonLink::Log,
    });
    let opts = FitOptions::default();
    let e = refusal(&data, &poisson, &opts);
    assert!(
        matches!(&e, FitError::Offset(m) if m.contains(&format!("value {v:e}; glmm::limits::MAX_LOG_OFFSET_ABS"))),
        "{e:?}"
    );
    assert_eq!(e.row(), Some(1));
    assert!(super::common::validate(&data, &gaussian, None, &opts).is_ok());
}

/// A binomial weight (trial count) above 2⁵³ is refused: above it consecutive
/// integers are not exact in f64.
#[test]
fn binomial_trials_past_max_trials_are_refused() {
    let x = vec![1.0; 4];
    let y = vec![0.5; 4];
    let w = [2.0, 2.0, 2.0, 2.0 * MAX_TRIALS];
    let model = ModelSpec::fixed(Family::Binomial {
        link: BinomialLink::Logit,
    });
    let e = refusal(
        &Data::new(&x, &y, 4, 1).weights(&w),
        &model,
        &FitOptions::default(),
    );
    assert!(
        matches!(&e, FitError::Weights(m) if m.contains(&format!(
            "value {:e}; glmm::limits::MAX_TRIALS", 2.0 * MAX_TRIALS
        ))),
        "{e:?}"
    );
    assert_eq!(e.row(), Some(3));
}

/// An inverse-Gaussian held dispersion outside `[1/MAX_DATA_ABS,
/// MAX_DATA_ABS]` is refused, named as the ports name the option.
#[test]
fn an_inverse_gaussian_held_dispersion_outside_its_interval_is_refused() {
    let (x, y, _) = shape_check_fixture();
    let model = ModelSpec::fixed(Family::InverseGaussian {
        link: InverseGaussianLink::Log,
    });
    let mut ran = 0;
    for v in [0.5 / MAX_DATA_ABS, 2.0 * MAX_DATA_ABS] {
        let opts = FitOptions {
            dispersion: Dispersion::Fixed(v),
            ..FitOptions::default()
        };
        let e = refusal(&Data::new(&x, &y, 4, 1), &model, &opts);
        let want = format!(
            "dispersion on an inverse-Gaussian model must be within [{:e}, {MAX_DATA_ABS:e}] \
             (value {v:e}; glmm::limits::MAX_DATA_ABS)",
            1.0 / MAX_DATA_ABS
        );
        assert!(
            matches!(&e, FitError::OptionValue(m) if *m == want),
            "{e:?}"
        );
        ran += 1;
    }
    assert_eq!(ran, 2);
}

/// A held Gamma dispersion whose internal value `v / weight_scale` is outside
/// `[GAMMA_PHI_LO, GAMMA_PHI_HI]` is refused, with the range printed in the
/// caller's units. Weights all 8 put `weight_scale` at 8. The mixed model
/// checks the GLMM path, which never reads the GLM's held value.
#[test]
fn a_held_gamma_dispersion_outside_its_box_is_refused() {
    let (x, y, _) = shape_check_fixture();
    let gamma = Family::Gamma {
        link: GammaLink::Log,
    };
    let fixed = ModelSpec::fixed(gamma);
    let mixed = ModelSpec::mixed(gamma, ReStructure::intercept());
    let ids = GroupIds::new(vec![0, 0, 1, 1]);
    let w = [8.0; 4];
    let plain = Data::new(&x, &y, 4, 1);
    let cases = [
        (plain, &fixed, 1e15, 1.0),
        (plain, &fixed, GAMMA_PHI_LO / 2.0, 1.0),
        (plain.weights(&w), &fixed, GAMMA_PHI_HI * 16.0, 8.0),
        (plain.ids(&ids), &mixed, 1e15, 1.0),
    ];
    let mut ran = 0;
    for (data, model, v, s) in cases {
        let opts = FitOptions {
            dispersion: Dispersion::Fixed(v),
            ..FitOptions::default()
        };
        let e = refusal(&data, model, &opts);
        let want = format!(
            "dispersion on a Gamma model must be within [{:e}, {:e}] (value {v:e}; \
             glmm::limits::GAMMA_PHI_LO, glmm::limits::GAMMA_PHI_HI)",
            GAMMA_PHI_LO * s,
            GAMMA_PHI_HI * s
        );
        assert!(
            matches!(&e, FitError::OptionValue(m) if *m == want),
            "{v}: {e:?}"
        );
        ran += 1;
    }
    assert_eq!(ran, 4);
}

/// A negative-binomial shape seed outside the shape search box is refused,
/// named as the ports name the warm start.
#[test]
fn a_negative_binomial_shape_seed_outside_its_box_is_refused() {
    let (x, y, _) = shape_check_fixture();
    let model = ModelSpec::fixed(Family::NegativeBinomial {
        link: NegBinomialLink::Log,
    });
    let mut ran = 0;
    for v in [NB_THETA_LO / 2.0, NB_THETA_HI * 2.0] {
        let start = StartValues {
            dispersion: Some(v),
            ..StartValues::default()
        };
        let e = match crate::fit_with_start(
            &Data::new(&x, &y, 4, 1),
            &model,
            &start,
            &FitOptions::default(),
        ) {
            Err(e) => e,
            Ok(_) => panic!("seed {v} must be refused"),
        };
        let want = format!(
            "warm-start dispersion (the negative-binomial shape seed) must be within \
             [{NB_THETA_LO:e}, {NB_THETA_HI:e}] (value {v:e}; glmm::limits::NB_THETA_LO, \
             glmm::limits::NB_THETA_HI)"
        );
        assert!(matches!(&e, FitError::Start(m) if *m == want), "{e:?}");
        ran += 1;
    }
    assert_eq!(ran, 2);
}

/// Every edge of every input range is itself inside it: the entry check (not
/// a fit, so no edge value has to fit well) accepts each.
#[test]
fn every_input_range_edge_is_accepted() {
    let (x, y, gaussian) = shape_check_fixture();
    let opts = FitOptions::default();
    let mut ran = 0;
    let mut accept =
        |data: &Data<'_>, model: &ModelSpec, start: Option<&StartValues>, opts: &FitOptions| {
            let got = super::common::validate(data, model, start, opts);
            assert!(got.is_ok(), "case {ran}: {:?}", got.err());
            ran += 1;
        };
    for v in [MAX_DATA_ABS, -MAX_DATA_ABS] {
        let mut x = x.clone();
        x[2] = v;
        accept(&Data::new(&x, &y, 4, 1), &gaussian, None, &opts);
    }
    let z = [-1.0, 1.0, MAX_DATA_ABS, -1.0];
    let ids = GroupIds::new(vec![0, 0, 1, 1]);
    let slope_on_z = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![1],
            extra_groupings: vec![],
        }),
    };
    accept(
        &Data::new(&x, &y, 4, 1).ids(&ids).re_columns(&z, 1),
        &slope_on_z,
        None,
        &opts,
    );
    let y_edge = [1.0, 2.0, MAX_DATA_ABS, 4.0];
    accept(&Data::new(&x, &y_edge, 4, 1), &gaussian, None, &opts);
    for v in [1.0 / MAX_DATA_ABS, MAX_DATA_ABS] {
        let w = [1.0, v, 1.0, 1.0];
        accept(&Data::new(&x, &y, 4, 1).weights(&w), &gaussian, None, &opts);
    }
    let poisson = ModelSpec::fixed(Family::Poisson {
        link: PoissonLink::Log,
    });
    for (model, limit) in [(&poisson, MAX_LOG_OFFSET_ABS), (&gaussian, MAX_DATA_ABS)] {
        for v in [limit, -limit] {
            let o = [0.0, v, 0.0, 0.0];
            accept(&Data::new(&x, &y, 4, 1).offset(&o), model, None, &opts);
        }
    }
    let binomial = ModelSpec::fixed(Family::Binomial {
        link: BinomialLink::Logit,
    });
    let half = [0.5; 4];
    let trials = [2.0, 2.0, 2.0, MAX_TRIALS];
    accept(
        &Data::new(&x, &half, 4, 1).weights(&trials),
        &binomial,
        None,
        &opts,
    );
    let ig = ModelSpec::fixed(Family::InverseGaussian {
        link: InverseGaussianLink::Log,
    });
    for v in [1.0 / MAX_DATA_ABS, MAX_DATA_ABS] {
        let held = FitOptions {
            dispersion: Dispersion::Fixed(v),
            ..FitOptions::default()
        };
        accept(&Data::new(&x, &y, 4, 1), &ig, None, &held);
    }
    let nb = ModelSpec::fixed(Family::NegativeBinomial {
        link: NegBinomialLink::Log,
    });
    for v in [NB_THETA_LO, NB_THETA_HI] {
        let start = StartValues {
            dispersion: Some(v),
            ..StartValues::default()
        };
        accept(&Data::new(&x, &y, 4, 1), &nb, Some(&start), &opts);
    }
    let gamma = ModelSpec::fixed(Family::Gamma {
        link: GammaLink::Log,
    });
    let w8 = [8.0; 4];
    for (w, s) in [(None, 1.0), (Some(&w8[..]), 8.0)] {
        for v in [GAMMA_PHI_LO * s, GAMMA_PHI_HI * s] {
            let held = FitOptions {
                dispersion: Dispersion::Fixed(v),
                ..FitOptions::default()
            };
            let data = Data::new(&x, &y, 4, 1);
            let data = match w {
                Some(w) => data.weights(w),
                None => data,
            };
            accept(&data, &gamma, None, &held);
        }
    }
    assert_eq!(ran, 19);
}

/// Eight rows: x an intercept and `tᵢ = i/8 − 0.4`, `yᵢ = 1 + i/8` (all > 0),
/// two rows per group.
fn units_fixture() -> (Vec<f64>, Vec<f64>, Vec<f64>, GroupIds) {
    let n = 8;
    let t: Vec<f64> = (0..n).map(|i| i as f64 / 8.0 - 0.4).collect();
    let x = t.iter().flat_map(|&ti| [1.0, ti]).collect();
    let y = (0..n).map(|i| 1.0 + i as f64 / 8.0).collect();
    let ids = GroupIds::new((0..n as u32).map(|i| i / 2).collect());
    (x, t, y, ids)
}

/// A response rescaled past `MAX_DATA_ABS` (by 1e200 or 2⁸⁰⁰) is refused at
/// its first row on every family that takes a continuous response, fixed and
/// with a random intercept, rather than fitted in units no sum of squares can
/// hold.
#[test]
fn y_scaled_past_the_data_range_is_refused_on_every_family() {
    let (x, _, y, ids) = units_fixture();
    let gamma = |link| Family::Gamma { link };
    let ig = |link| Family::InverseGaussian { link };
    let models = [
        (Family::Gaussian, false),
        (Family::Gaussian, true),
        (gamma(GammaLink::Log), false),
        (gamma(GammaLink::Log), true),
        (gamma(GammaLink::Inverse), false),
        (gamma(GammaLink::Inverse), true),
        (ig(InverseGaussianLink::Log), false),
        (ig(InverseGaussianLink::InverseSquared), false),
    ];
    let mut refused = 0;
    for (family, mixed) in models {
        let model = if mixed {
            ModelSpec::mixed(family, ReStructure::intercept())
        } else {
            ModelSpec::fixed(family)
        };
        for c in [1e200, 2f64.powi(800)] {
            let yc: Vec<f64> = y.iter().map(|v| v * c).collect();
            let data = Data::new(&x, &yc, 8, 2);
            let data = if mixed { data.ids(&ids) } else { data };
            let e = refusal(&data, &model, &FitOptions::default());
            assert!(
                matches!(&e, FitError::ResponseOutOfSupport(m)
                    if m.contains("glmm::limits::MAX_DATA_ABS")),
                "{family:?} mixed {mixed} c {c:e}: {e:?}"
            );
            assert_eq!(e.row(), Some(0));
            refused += 1;
        }
    }
    assert_eq!(refused, 16);
}

/// A predictor rescaled or shifted past `MAX_DATA_ABS` is refused at its
/// first cell, on a Gaussian mixed model and on a binomial GLM.
#[test]
fn x_moved_past_the_data_range_is_refused() {
    let (_, t, y, ids) = units_fixture();
    let y01: Vec<f64> = (0..8).map(|i| (i % 2) as f64).collect();
    let lmm = ModelSpec::mixed(Family::Gaussian, ReStructure::intercept());
    let glm = ModelSpec::fixed(Family::Binomial {
        link: BinomialLink::Logit,
    });
    let mut refused = 0;
    for moved in [
        t.iter().map(|ti| ti * 1e200 + 1.0).collect::<Vec<_>>(),
        t.iter().map(|ti| ti + 1e200).collect(),
    ] {
        let x: Vec<f64> = moved.iter().flat_map(|&v| [1.0, v]).collect();
        for (data, model) in [
            (Data::new(&x, &y, 8, 2).ids(&ids), &lmm),
            (Data::new(&x, &y01, 8, 2), &glm),
        ] {
            let e = refusal(&data, model, &FitOptions::default());
            assert!(
                matches!(&e, FitError::Shape(m)
                    if m.contains("column 1,") && m.contains("glmm::limits::MAX_DATA_ABS")),
                "{e:?}"
            );
            assert_eq!(e.row(), Some(0));
            refused += 1;
        }
    }
    assert_eq!(refused, 4);
}

/// A negative Poisson response is out of the family's domain and is refused
/// at the entry, before the kernel can converge on a meaningless answer (an
/// unrefused negative count reaches the kernel as `converged = true` with
/// logLik = −∞).
#[test]
fn poisson_negative_response_is_rejected() {
    let (x, mut y, mut model) = shape_check_fixture();
    model.family = Family::Poisson {
        link: PoissonLink::Log,
    };
    y[1] = -1.0;
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
    assert!(
        matches!(&e, FitError::ResponseOutOfSupport(m)
            if m.contains("Poisson response must be >= 0 (row 1)")),
        "{e:?}"
    );
    assert_eq!(e.row(), Some(1));
    assert_eq!(
        e.message().text_with_row(12),
        "Poisson response must be >= 0 (row 12)"
    );
}

/// Same domain check as Poisson above, on the negative-binomial GLM route.
#[test]
fn nb_negative_response_is_rejected() {
    let (x, mut y, mut model) = shape_check_fixture();
    model.family = Family::NegativeBinomial {
        link: NegBinomialLink::Log,
    };
    y[1] = -1.0;
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
    assert!(
        matches!(&e, FitError::ResponseOutOfSupport(m)
            if m.contains("negative-binomial response must be >= 0")),
        "{e:?}"
    );
}

/// A binomial response above 1 or below 0 is out of the success-proportion
/// domain and is refused at the entry — an unrefused one fits with
/// `converged = true` and a NaN logLik.
#[test]
fn binomial_response_outside_zero_one_is_rejected() {
    let (x, _, mut model) = shape_check_fixture();
    model.family = Family::Binomial {
        link: BinomialLink::Logit,
    };
    for y in [vec![0.0, 1.0, 2.0, 0.0], vec![0.0, -0.1, 1.0, 0.0]] {
        let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
        assert!(
            matches!(&e, FitError::ResponseOutOfSupport(m)
                if m.contains("binomial response (the success proportion) must be in [0, 1]")),
            "y = {y:?}: {e:?}"
        );
    }
}

/// A non-positive Gamma response is out of domain and is refused at the
/// entry — an unrefused one gives "Fit failed … simpler random effects /
/// rescale predictors", advice that has nothing to do with the actual problem.
#[test]
fn gamma_nonpositive_response_is_rejected() {
    let (x, mut y, mut model) = shape_check_fixture();
    model.family = Family::Gamma {
        link: GammaLink::Log,
    };
    y[1] = 0.0;
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
    assert!(
        matches!(&e, FitError::ResponseOutOfSupport(m) if m.contains("Gamma response must be > 0")),
        "{e:?}"
    );
}

/// Same domain check as Gamma above, on the inverse-Gaussian GLM route.
#[test]
fn inverse_gaussian_nonpositive_response_is_rejected() {
    let (x, mut y, mut model) = shape_check_fixture();
    model.family = Family::InverseGaussian {
        link: InverseGaussianLink::Log,
    };
    y[1] = -3.0;
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
    assert!(
        matches!(&e, FitError::ResponseOutOfSupport(m)
            if m.contains("inverse-Gaussian response must be > 0")),
        "{e:?}"
    );
}

/// A held dispersion that is not a finite positive number is not a
/// variance-family scale and is refused at the entry — an unrefused negative
/// one gives `converged = TRUE` with NaN SEs and logLik. `+∞` is the value
/// only the finiteness half of the check refuses.
#[test]
fn bad_dispersion_is_rejected() {
    let (x, y, mut model) = shape_check_fixture();
    model.family = Family::Gamma {
        link: GammaLink::Log,
    };
    for d in [-1.0, f64::NAN, f64::INFINITY] {
        let opts = FitOptions {
            dispersion: Dispersion::Fixed(d),
            ..FitOptions::default()
        };
        let e = refusal(&Data::new(&x, &y, 4, 1), &model, &opts);
        assert!(
            matches!(&e, FitError::OptionValue(m)
                if m == "FitOptions.dispersion must be finite and > 0"),
            "dispersion = {d}: {e:?}"
        );
    }
}

/// A held dispersion on a family that has none (Poisson's φ ≡ 1) is ignored,
/// per the field's own doc — the fit comes out identical to the same call
/// with the default dispersion.
#[test]
fn dispersion_on_a_family_without_one_is_ignored() {
    let (x, y, mut model) = shape_check_fixture();
    model.family = Family::Poisson {
        link: PoissonLink::Log,
    };
    let without = fit_cold(
        &x,
        &y,
        4,
        1,
        &model,
        &GroupIds::default(),
        &FitOptions::default(),
    );
    let opts = FitOptions {
        dispersion: Dispersion::Fixed(2.0),
        ..FitOptions::default()
    };
    let with = fit_cold(&x, &y, 4, 1, &model, &GroupIds::default(), &opts);
    assert!(without.converged() && with.converged());
    assert_eq!(without.beta, with.beta);
    // `deviance` is NaN on every GLM fit by design (see `Fit::deviance`'s
    // doc); `loglik` is this route's real fitted criterion.
    assert_eq!(without.loglik, with.loglik);
}

/// A non-integer Poisson count still fits (the deviance and score are
/// continuous in `y`), but is reported through `Note::NonIntegerResponse`,
/// matching R's `poisson()$initialize` warning.
#[test]
fn poisson_non_integer_response_is_noted() {
    let (x, _, mut model) = shape_check_fixture();
    model.family = Family::Poisson {
        link: PoissonLink::Log,
    };
    let y = vec![1.0, 2.5, 3.0, 4.0];
    let f = fit_cold(
        &x,
        &y,
        4,
        1,
        &model,
        &GroupIds::default(),
        &FitOptions::default(),
    );
    assert!(f.converged(), "expected a converged Poisson GLM fit");
    let notes: Vec<_> = f
        .diagnostics
        .notes
        .iter()
        .filter(|n| matches!(n, Note::NonIntegerResponse { .. }))
        .collect();
    assert_eq!(
        notes.len(),
        1,
        "expected one note, got {:?}",
        f.diagnostics.notes
    );
    assert!(matches!(notes[0], Note::NonIntegerResponse { rows: 1 }));
}

/// A binomial aggregated fit whose derived successes `y·wᵢ` are not integers
/// (rounding trial weights against a proportion) is noted the same way as a
/// non-integer Poisson count above, matching R's `binomial()$initialize`
/// warning.
#[test]
fn binomial_non_integer_successes_is_noted() {
    let (x, _y, mut model) = shape_check_fixture();
    model.family = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let y = vec![0.5, 0.5, 0.5, 0.6];
    let opts = FitOptions::default();
    let f = fit_warm_wo(
        &x,
        &y,
        4,
        1,
        &model,
        &GroupIds::default(),
        None,
        Some(&[2.0, 2.0, 2.0, 3.0]),
        None,
        &opts,
    );
    assert!(f.converged(), "expected a converged binomial GLM fit");
    let notes: Vec<_> = f
        .diagnostics
        .notes
        .iter()
        .filter(|n| matches!(n, Note::NonIntegerResponse { .. }))
        .collect();
    assert_eq!(
        notes.len(),
        1,
        "expected one note, got {:?}",
        f.diagnostics.notes
    );
    assert!(matches!(notes[0], Note::NonIntegerResponse { rows: 1 }));
}

/// On a design with an aliased column the fit goes through the reduced
/// re-entry, and the non-integer count is still attached once, with no weight
/// power reported for an unweighted fit.
#[test]
fn data_notes_attach_once_on_the_aliased_route() {
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let x: Vec<f64> = xs.iter().flat_map(|&v| [1.0, v, 2.0 * v]).collect();
    let y = vec![1.0, 2.0, 2.5, 4.0, 3.0, 6.0];
    let model = ModelSpec::fixed(Family::Poisson {
        link: PoissonLink::Log,
    });
    let f = fit_cold(
        &x,
        &y,
        6,
        3,
        &model,
        &GroupIds::default(),
        &FitOptions::default(),
    );
    assert_eq!(f.diagnostics.aliased, [false, false, true]);
    let notes: Vec<_> = (f.diagnostics.notes.iter())
        .filter(|n| matches!(n, Note::NonIntegerResponse { .. }))
        .collect();
    assert_eq!(notes.len(), 1, "notes: {:?}", f.diagnostics.notes);
    assert!(matches!(notes[0], Note::NonIntegerResponse { rows: 1 }));
    assert!(f.weight_power.is_nan(), "weight_power {}", f.weight_power);
}

/// A `StartValues.beta` neither empty nor exactly `p`-wide is refused
/// through `fit_with_start`, the one entry that takes a start.
#[test]
fn wrong_width_start_beta_is_rejected() {
    let (x, y, model) = shape_check_fixture();
    let p = 1;
    let start = StartValues {
        beta: vec![0.0; p + 1],
        theta: vec![],
        dispersion: None,
    };
    let data = Data::new(&x, &y, 4, p);
    let Err(e) = crate::fit_with_start(&data, &model, &start, &FitOptions::default()) else {
        panic!("the start must be refused");
    };
    assert!(
        matches!(&e, FitError::Start(m) if m.contains("beta")),
        "{e:?}"
    );
}

/// A model with random effects and a `Data` without ids is refused: the
/// level counts come from the ids, so there is nothing to size the random
/// effects by.
#[test]
fn mixed_spec_without_ids_is_an_ids_error() {
    let (x, y, _) = shape_check_fixture();
    let model = ModelSpec::mixed(Family::Gaussian, crate::Re::intercept());
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &FitOptions::default());
    assert!(matches!(&e, FitError::Ids(m) if m.contains("ids")), "{e:?}");
}

/// Ids attached to a model without random effects are refused rather than
/// ignored, since the caller then meant a model the spec does not describe;
/// empty ids count as none, and that fit goes through.
#[test]
fn fixed_spec_with_ids_is_an_ids_error() {
    let (x, y, model) = shape_check_fixture();
    let ids = GroupIds::new(vec![0, 0, 1, 1]);
    let e = refusal(
        &Data::new(&x, &y, 4, 1).ids(&ids),
        &model,
        &FitOptions::default(),
    );
    assert!(
        matches!(&e, FitError::Ids(m) if m.contains("without random effects")),
        "{e:?}"
    );
    let none = GroupIds::default();
    let fit = crate::fit(
        &Data::new(&x, &y, 4, 1).ids(&none),
        &model,
        &FitOptions::default(),
    );
    assert!(fit.is_ok_and(|f| f.converged()));
}

/// A `SeFor::Only` column past `p` is refused at the entry, naming the
/// column, instead of indexing past the design deep in a kernel.
#[test]
fn se_for_index_past_p_is_an_option_value_error() {
    let (x, y, model) = shape_check_fixture();
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 7]),
        ..FitOptions::default()
    };
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &opts);
    assert!(
        matches!(&e, FitError::OptionValue(m) if m.contains("column 7")),
        "{e:?}"
    );
}

/// A repeated `SeFor::Only` column is refused at the entry: more targets
/// than `p` would overrun the p×p scratch of the joint Wald pass.
#[test]
fn se_for_repeated_column_is_an_option_value_error() {
    let (x, y, model) = shape_check_fixture();
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 0]),
        ..FitOptions::default()
    };
    let e = refusal(&Data::new(&x, &y, 4, 1), &model, &opts);
    assert!(
        matches!(&e, FitError::OptionValue(m) if m.contains("column 0 twice")),
        "{e:?}"
    );
}

/// The alias verdicts by their definition, the reference of
/// `alias_check_matches_the_sweep`: modified Gram–Schmidt on the columns of
/// `x`, each divided by the power of two at its largest entry, with one
/// reorthogonalization. 1e-7 is `ALIAS_TOL`, 1e-12 `ALIAS_COPY_TOL`.
fn alias_sweep(x: &[f64], n: usize, p: usize) -> Vec<bool> {
    let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
    let mut kept: Vec<Vec<f64>> = Vec::new();
    let mut intercept = false;
    (0..p)
        .map(|d| {
            let mut v: Vec<f64> = (0..n).map(|i| x[i * p + d]).collect();
            let ones = v.iter().all(|&a| a == 1.0);
            let big = v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
            if big > 0.0 {
                let r = 2f64.powi(-(big.log2().floor() as i32));
                v.iter_mut().for_each(|a| *a *= r);
            }
            let whole = norm(&v);
            let first = v[0];
            let mean = v.iter().map(|a| a - first).sum::<f64>() / n as f64;
            let centred = norm(&v.iter().map(|a| (a - first) - mean).collect::<Vec<_>>());
            for _ in 0..2 {
                for q in &kept {
                    let c: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
                    v.iter_mut().zip(q).for_each(|(a, b)| *a -= c * b);
                }
            }
            let left = norm(&v);
            let aliased = if intercept {
                left <= 1e-7 * centred || centred <= 1e-12 * whole
            } else {
                left <= 1e-7 * whole
            };
            intercept |= ones;
            if !aliased {
                v.iter_mut().for_each(|a| *a /= left);
                kept.push(v);
            }
            aliased
        })
        .collect()
}

/// Every row `v` of the null basis maps `x` to zero: `|(Xv)ᵢ|` is at most
/// `tol·Σⱼ|xᵢⱼvⱼ|`, summed over the rows with `summed`, and there is one unit
/// row per aliased column.
#[track_caller]
fn assert_null_basis(x: &[f64], p: usize, tol: f64, summed: bool, what: &str) {
    let (aliased, basis) = super::common::alias_check(x, x.len() / p, p);
    let dropped = aliased.iter().filter(|&&a| a).count();
    assert_eq!(basis.len(), dropped * p, "{what}");
    for v in basis.chunks(p) {
        let norm2 = v.iter().map(|a| a * a).sum::<f64>();
        assert_exact(&[norm2], &[1.0], 1.0, what);
        let (mut off, mut size) = (0.0, 0.0);
        for row in x.chunks(p) {
            let xv: f64 = row.iter().zip(v).map(|(a, b)| a * b).sum();
            let s: f64 = row.iter().zip(v).map(|(a, b)| (a * b).abs()).sum();
            assert!(
                summed || xv.abs() <= tol * s,
                "{what}: {xv:e} against {s:e}"
            );
            off += xv.abs();
            size += s;
        }
        assert!(off <= tol * size, "{what}: {off:e} against {size:e}");
    }
}

/// What the last column of a [`hard_design`] is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Last {
    /// An exact combination of all the others.
    Combination,
    /// Twice column 1 plus noise of this share of it.
    NearCopy(f64),
    /// Noise around this mean.
    Shifted(f64),
    /// `2x + 2³²`, with `x + 2³³` in the column before it.
    AmongShifted,
    /// Three shares that sum to 1 up to rounding.
    Shares,
}

/// 200 rows, 40 columns: an intercept, 38 columns that share one factor with
/// noise down to 1e-4 of it, and the last column.
fn hard_design(last: Last, rep: usize, st: &mut u64) -> (Vec<f64>, usize, usize) {
    use super::delta_tests::normal;
    let (n, p) = (200, 40);
    let noise = [1e-1, 1e-2, 1e-3, 1e-4][rep % 4];
    let w: Vec<f64> = (0..p).map(|_| normal(st)).collect();
    let load: Vec<f64> = (0..p).map(|_| 0.5 * (lcg(st) + 1.0)).collect();
    let mut x = vec![1.0; n * p];
    for (i, row) in x.chunks_mut(p).enumerate() {
        let t = normal(st);
        for j in 1..p - 1 {
            row[j] = t * load[j] + noise * normal(st);
        }
        let whole = (i * 37 % 7) as f64 - 3.0;
        row[p - 1] = match last {
            Last::Combination => (0..p - 1).map(|j| w[j] * row[j]).sum(),
            Last::NearCopy(e) => 2.0 * (row[1] + e * load[1] * normal(st)),
            Last::Shifted(a) => normal(st) + a,
            Last::AmongShifted => {
                row[p - 2] = whole + 2f64.powi(33);
                2.0 * whole + 2f64.powi(32)
            }
            Last::Shares => {
                let s = [(); 3].map(|()| lcg(st) + 1.1);
                let total: f64 = s.iter().sum();
                s.iter().map(|v| v / total).sum()
            }
        };
    }
    (x, n, p)
}

/// The alias check decides most columns on `XᵀX` within an error bound; on
/// designs built to defeat that, its verdicts are those of [`alias_sweep`],
/// and the null basis maps X to zero: to round-off for an exact dependency,
/// within the drop tolerance for a near one.
#[test]
fn alias_check_matches_the_sweep() {
    let mut st = 8_817_264_546u64;
    let cases = [
        (Last::Combination, true, EXACT_REL),
        (Last::NearCopy(1e-6), false, EXACT_REL),
        (Last::NearCopy(1e-8), true, 1e-7),
        (Last::Shifted(1e8), false, EXACT_REL),
        (Last::Shifted(1e10), false, EXACT_REL),
        (Last::AmongShifted, true, EXACT_REL),
        (Last::Shares, true, EXACT_REL),
    ];
    let check = |x: &[f64], n: usize, p: usize, tol: f64, what: &str| {
        let got = super::detect_aliased(x, n, p);
        assert_eq!(got, alias_sweep(x, n, p), "{what}");
        assert_null_basis(x, p, tol, true, what);
        got.iter().filter(|&&a| a).count()
    };
    for (last, drops, tol) in cases {
        for rep in 0..60 {
            let (x, n, p) = hard_design(last, rep, &mut st);
            let what = format!("{last:?}, design {rep}");
            assert_eq!(check(&x, n, p, tol, &what), usize::from(drops), "{what}");
        }
    }
    // A factor of 20 levels, in treatment coding and with a dummy per level.
    for full in [false, true] {
        let (n, k) = (400, 20);
        let p = k + usize::from(full);
        let mut x = vec![0.0; n * p];
        for (i, row) in x.chunks_mut(p).enumerate() {
            row[0] = 1.0;
            match (i % k + usize::from(full)).checked_sub(1) {
                Some(j) => row[j + 1] = 1.0,
                None => continue,
            }
        }
        assert_eq!(check(&x, n, p, EXACT_REL, "factor"), usize::from(full));
    }
    // `1 + a + b + a:b`, 6 × 5 levels, 11 of the 30 cells empty.
    let (a, b, n) = (6, 5, 400);
    let cells: Vec<usize> = (0..a * b).filter(|c| c * 7 % 30 < 19).collect();
    let mut x = vec![0.0; n * a * b];
    for (i, row) in x.chunks_mut(a * b).enumerate() {
        let c = cells[i * 11 % cells.len()];
        let (u, v) = (c / b, c % b);
        row[0] = 1.0;
        if u > 0 {
            row[u] = 1.0;
        }
        if v > 0 {
            row[a - 1 + v] = 1.0;
        }
        if u > 0 && v > 0 {
            row[a + b - 1 + (u - 1) * (b - 1) + v - 1] = 1.0;
        }
    }
    assert_eq!(check(&x, n, a * b, EXACT_REL, "interaction"), 11);
}

/// An exact dependency on 39 correlated columns whose squared residual
/// rounding lifts above 1e-14 in `XᵀX`, with 200 rows for 40 columns.
#[test]
fn exact_dependency_hidden_by_rounding_is_aliased() {
    let mut st = 4;
    let (x, n, p) = hard_design(Last::Combination, 3, &mut st);
    let mut want = vec![false; p];
    want[p - 1] = true;
    assert_eq!(super::detect_aliased(&x, n, p), want);
}

/// `sin(1.7·i + 0.3)`, 40 rows.
fn wave() -> Vec<f64> {
    (0..40).map(|i| (1.7 * i as f64 + 0.3).sin()).collect()
}

/// Row-major design of `row(i, xᵢ)` over [`wave`], and its verdicts.
fn wave_design<const P: usize>(row: impl Fn(usize, f64) -> [f64; P]) -> (Vec<f64>, Vec<bool>) {
    let x: Vec<f64> = wave()
        .into_iter()
        .enumerate()
        .flat_map(|(i, v)| row(i, v))
        .collect();
    let aliased = super::detect_aliased(&x, 40, P);
    (x, aliased)
}

#[test]
fn shifted_predictor_is_kept_next_to_an_intercept() {
    for a in [1e5, 1e7, 1e8, 1e10] {
        let (_, aliased) = wave_design(|_, x| [1.0, x + a]);
        assert_eq!(aliased, [false, false], "x + {a:e}");
    }
}

/// Only a column of exact ones before the shifted one is an intercept.
#[test]
fn shifted_predictor_keeps_the_raw_check_without_an_intercept() {
    let (_, constant) = wave_design(|_, x| [2.0, x + 1e8]);
    assert_eq!(constant, [false, true], "after a constant column of 2");
    let (_, before) = wave_design(|_, x| [x + 1e8, 1.0]);
    assert_eq!(before, [false, true], "before the intercept");
}

#[test]
fn exact_copy_of_the_intercept_is_aliased() {
    for c in [1.0, 0.1, 3e7] {
        let (x, aliased) = wave_design(|_, x| [1.0, x, c]);
        assert_eq!(aliased, [false, false, true], "[1, x, {c}]");
        assert_null_basis(&x, 3, 1e-12, false, &format!("[1, x, {c}]"));
        let (x, aliased) = wave_design(|_, x| [1.0, c, x]);
        assert_eq!(aliased, [false, true, false], "[1, {c}, x]");
        assert_null_basis(&x, 3, 1e-12, false, &format!("[1, {c}, x]"));
    }
}

/// Every entry is exact in f64: column 2 is `2·column 1 − 3·2³²`.
#[test]
fn exact_dependency_among_shifted_columns_is_aliased() {
    let (x, aliased) = wave_design(|i, _| {
        let v = (i % 7) as f64 - 3.0;
        [1.0, v + 2f64.powi(33), 2.0 * v + 2f64.powi(32)]
    });
    assert_eq!(aliased, [false, false, true]);
    assert_null_basis(&x, 3, 1e-12, false, "among shifted columns");
}

/// The squares of `x·s` underflow to 0 without the column scaling, and the
/// null vector of a dependency between two such columns has entries whose
/// squares overflow.
#[test]
fn tiny_column_is_kept_next_to_an_intercept() {
    for s in [1e-200, 1e-300] {
        let (_, aliased) = wave_design(|_, x| [1.0, x * s]);
        assert_eq!(aliased, [false, false], "x·{s:e}");
        let (x, aliased) = wave_design(|_, x| [1.0, x * s, 2.0 * (x * s)]);
        assert_eq!(aliased, [false, false, true], "x·{s:e} and its double");
        assert_null_basis(&x, 3, EXACT_REL, true, &format!("x·{s:e}"));
    }
}

/// The two dummies span the intercept, which is dropped and still makes
/// `x + 1e8` a column judged on its spread; the fit drops no other column.
#[test]
fn aliased_intercept_still_centres() {
    let (x, aliased) = wave_design(|i, x| {
        let a = (i % 2) as f64;
        [a, 1.0 - a, 1.0, x + 1e8]
    });
    let want = [false, false, true, false];
    assert_eq!(aliased, want);
    let y: Vec<f64> = (0..40).map(|i| (2.3 * i as f64 + 0.7).sin()).collect();
    let f = fit_cold(
        &x,
        &y,
        40,
        4,
        &ModelSpec::fixed(Family::Gaussian),
        &GroupIds::default(),
        &FitOptions::default(),
    );
    assert_eq!(f.aliased(), want);
    assert!(f.beta()[3].is_finite());
}

/// The verdicts on the design with these rows are those of [`alias_sweep`] and
/// drop the columns `want`, all exact dependencies.
#[track_caller]
fn assert_sweep<const P: usize>(rows: impl Iterator<Item = [f64; P]>, want: &[usize], what: &str) {
    let x: Vec<f64> = rows.flatten().collect();
    let aliased = super::detect_aliased(&x, x.len() / P, P);
    assert_eq!(aliased, alias_sweep(&x, x.len() / P, P), "{what}");
    let dropped: Vec<usize> = (0..P).filter(|&j| aliased[j]).collect();
    assert_eq!(dropped, want, "{what}");
    assert_null_basis(&x, P, EXACT_REL, true, what);
}

/// Row `i` of a 3-level factor in sum coding with all three coded columns,
/// `c₃ = −c₁ − c₂`.
fn sum_coding(i: usize) -> [f64; 4] {
    let (a, b) = [
        (2. / 3., -1. / 3.),
        (-1. / 3., 2. / 3.),
        (-1. / 3., -1. / 3.),
    ][i % 3];
    [1.0, a, b, -a - b]
}

/// The rounding of a sum over the rows grows with their number, because equal
/// terms round the same way.
#[test]
fn exact_dependency_on_many_rows_is_aliased() {
    for n in [10_000, 15_000, 20_001, 25_000, 30_000, 40_000, 50_000] {
        assert_sweep(
            (0..n).map(sum_coding),
            &[3],
            &format!("sum coding, {n} rows"),
        );
    }
    let n = 30_000;
    let x: Vec<f64> = (0..n).flat_map(sum_coding).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * x[i * 4 + 1] + (2.3 * i as f64).sin())
        .collect();
    let f = fit_cold(
        &x,
        &y,
        n,
        4,
        &ModelSpec::fixed(Family::Gaussian),
        &GroupIds::default(),
        &FitOptions::default(),
    );
    assert!(f.converged());
    assert_eq!(f.aliased(), [false, false, false, true]);
    assert!(f.beta()[..3].iter().all(|b| b.is_finite()));
}

/// Calendar years to the fourth power, with a multiple of the year.
#[test]
fn repeated_term_of_a_raw_polynomial_is_aliased() {
    let mut st = 5u64;
    for rep in 0..12 {
        let t: Vec<f64> = (0..10_000)
            .map(|_| ((1960.0 + 60.0 * lcg(&mut st)) * 10.0).round() / 10.0)
            .collect();
        let row = |&t: &f64| [1.0, t, t * t, t.powi(3), t.powi(4), 3.0 * t];
        assert_sweep(t.iter().map(row), &[5], &format!("years, draw {rep}"));
        // No intercept, so nothing is centred.
        let row = |t: &f64| {
            let t = 1.0 + (t - 1900.0) / 120.0;
            [1, 2, 3, 4, 5, 6, 7, 8, 9].map(|k| if k < 9 { t.powi(k) } else { 7.0 * t.powi(8) })
        };
        assert_sweep(
            t[..500].iter().map(row),
            &[8],
            &format!("powers, draw {rep}"),
        );
    }
}

/// Column 2 is kept `e` from column 1 and column 3 `e²` from their
/// difference; column 5 is a multiple of column 1.
#[test]
fn exact_dependency_on_near_dependent_columns_is_aliased() {
    use super::delta_tests::normal;
    let mut st = 11u64;
    for e in [1e-2, 1e-3, 1e-4, 1e-5] {
        for rep in 0..10 {
            let rows = (0..300).map(|_| {
                let a = 100.0 + 10.0 * normal(&mut st);
                let b = a + e * normal(&mut st);
                let c = (b - a) + e * e * normal(&mut st);
                [1.0, a, b, c, normal(&mut st), 2.0 * a - 50.0]
            });
            assert_sweep(rows, &[5], &format!("e = {e:e}, draw {rep}"));
        }
    }
    // Columns 2 and 3 are settled on X, and in the multiple of column 3 the
    // terms of its residual cancel.
    for rep in 0..10 {
        let e = 1e-3;
        let x: Vec<f64> = (0..200)
            .flat_map(|_| {
                let [a, u, v] = [(); 3].map(|()| normal(&mut st));
                let d = v + e * normal(&mut st);
                [a, a + e * u, u + e * v, d, 3.0 * a, 5.0 * d, a + d]
            })
            .collect();
        let aliased = super::detect_aliased(&x, 200, 7);
        assert_eq!(aliased, alias_sweep(&x, 200, 7), "three steps, draw {rep}");
        assert_eq!(aliased, [false, false, false, false, true, true, true]);
        assert_null_basis(&x, 7, 1e-7, true, "three steps");
    }
}

/// The intercept depends on `x + 1e9` only to 1e-9, so it does not span the
/// means of the columns after it to rounding.
#[test]
fn intercept_aliased_to_tolerance_does_not_centre() {
    let rows = wave().into_iter().enumerate().map(|(i, x)| {
        let d = (i % 2) as f64;
        [x + 1e9, d, 1.0, d + 1e10]
    });
    let x: Vec<f64> = rows.flatten().collect();
    assert_eq!(super::detect_aliased(&x, 40, 4), alias_sweep(&x, 40, 4));
    // A constant after that intercept is still a copy of it.
    let rows = wave().into_iter().map(|x| [x + 1e9, 1.0, x * x, 3.0]);
    let x: Vec<f64> = rows.flatten().collect();
    assert_eq!(super::detect_aliased(&x, 40, 4), [false, true, false, true]);
    assert_null_basis(&x, 4, 1e-7, true, "constant after an aliased intercept");
}

/// The basis follows the mask it is given, not the verdicts on `x`.
#[cfg(feature = "orchestrate")]
#[test]
fn null_basis_follows_the_given_mask() {
    let (x, aliased) = wave_design(|_, x| [1.0, x, 2.0 * x]);
    assert_eq!(aliased, [false, false, true]);
    assert_eq!(super::common::null_basis(&x, 40, 3, &aliased).len(), 3);
    assert!(super::common::null_basis(&x, 40, 3, &[false; 3]).is_empty());
}

#[test]
fn fit_rank_deficient_drops_and_matches_reduced() {
    let n = 30;
    let p = 3;
    let mut st = 7u64;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let x1 = lcg(&mut st);
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        x[i * p + 2] = 1.0 + x1; // col2 = col0 + col1 exactly
        y[i] = 0.5 + 0.4 * x1 + 0.3 * lcg(&mut st);
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: None,
    };
    let f = fit_cold(
        &x,
        &y,
        n,
        p,
        &model,
        &GroupIds::default(),
        &FitOptions {
            se_for: SeFor::Only(vec![0, 1, 2]),
            ..FitOptions::default()
        },
    );

    assert!(f.converged(), "reduced OLS must converge");
    assert_eq!(
        f.aliased(),
        vec![false, false, true],
        "later collinear column dropped"
    );
    assert!(f.beta[2].is_nan(), "aliased β = NaN");
    assert!(f.se[2].is_nan(), "aliased se = NaN");
    // An aliased column has no covariance either: its whole `vcov` row and
    // column are NaN, while the kept block stays consistent with `se`.
    for i in 0..p {
        assert!(
            f.vcov()[i * p + 2].is_nan(),
            "aliased column keeps a NaN vcov col"
        );
        assert!(
            f.vcov()[2 * p + i].is_nan(),
            "aliased column keeps a NaN vcov row"
        );
    }
    assert_vcov_agrees_with_se(&f, p, "aliased");
    // Row-major with both triangles, written by the salvage at flat indices:
    // symmetric bit for bit (NaN included), and a kept off-diagonal is filled.
    let v = f.vcov();
    for i in 0..p {
        for j in 0..p {
            assert_eq!(v[i * p + j].to_bits(), v[j * p + i].to_bits(), "({i},{j})");
        }
    }
    assert!(v[1].is_finite() && v[1] != 0.0, "{}", v[1]);

    // Direct fit on the 2-column reduced design.
    let mut xr = vec![0.0f64; n * 2];
    for i in 0..n {
        xr[i * 2] = x[i * p];
        xr[i * 2 + 1] = x[i * p + 1];
    }
    let fr = fit_cold(
        &xr,
        &y,
        n,
        2,
        &model,
        &GroupIds::default(),
        &FitOptions {
            se_for: SeFor::Only(vec![0, 1]),
            ..FitOptions::default()
        },
    );
    assert_exact(&f.beta[..2], &fr.beta, 1.0, "β vs the reduced fit");
}

/// An aliased fixed column that is also a random slope is dropped from the
/// fixed part, and its slope reads the same values from a random-effect-only
/// column, so the fit is the fit of `[1, x1]` with `x2` as `re_columns`.
#[test]
fn aliased_random_slope_fits_on_a_random_effect_only_column() {
    let (x, y, n, p, ids) = aliased_slope_design();
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![2], // the aliased column, as a random slope
            extra_groupings: vec![],
        }),
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1, 2]),
        ..FitOptions::default()
    };
    let f = crate::fit(&Data::new(&x, &y, n, p).ids(&ids), &model, &opts).expect("fits");
    let xr: Vec<f64> = x.chunks(p).flat_map(|r| r[..2].iter().copied()).collect();
    let z: Vec<f64> = x.chunks(p).map(|r| r[2]).collect();
    let twin_opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    let twin = crate::fit(
        &Data::new(&xr, &y, n, 2).ids(&ids).re_columns(&z, 1),
        &model,
        &twin_opts,
    )
    .expect("the twin fits");
    assert!(f.converged() && twin.converged());
    assert_eq!(f.aliased(), vec![false, false, true]);
    assert!(f.beta[2].is_nan() && f.se[2].is_nan());
    let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&f.beta[..2]), bits(&twin.beta), "β");
    assert_eq!(bits(&f.se[..2]), bits(&twin.se), "se");
    assert_eq!(f.deviance.to_bits(), twin.deviance.to_bits(), "deviance");
    assert_eq!(
        bits(&f.varcorr.concat()),
        bits(&twin.varcorr.concat()),
        "varcorr"
    );
    assert_eq!(bits(&f.tau2), bits(&twin.tau2), "tau2");
}

/// The aliased column as a random slope in two crossed groupings: both slope
/// lists read one shared random-effect-only column, index `k + 0` with
/// `k = 2` kept columns.
#[test]
fn aliased_random_slope_in_two_groupings_reads_one_shared_column() {
    let (x, y, n, p, mut ids) = aliased_slope_design();
    ids.extra = vec![(0..n).map(|i| ((i / 8) % 4) as u32).collect()];
    let model = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept()
            .slopes([2])
            .extra(Grouping::crossed().slopes([2])),
    );
    let (spec_r, sources) = super::common::remap_spec_slopes(&model, &[0, 1]);
    assert_eq!(sources, vec![2]);
    let re = spec_r.re.as_ref().expect("mixed");
    assert_eq!(re.slopes, vec![2]);
    assert_eq!(re.extra_groupings[0].slopes, vec![2]);
    let f = fit_cold(&x, &y, n, p, &model, &ids, &FitOptions::default());
    assert!(f.converged(), "{:?}", f.diagnostics);
    assert_eq!(f.aliased(), vec![false, false, true]);
    assert!(f.beta[2].is_nan());
}

/// `y ~ 1 + x1 + x2` over 8 clusters of 12 rows, with `x2 = 1 + x1` exactly,
/// so column 2 is aliased and column 1 is not.
fn aliased_slope_design() -> (Vec<f64>, Vec<f64>, usize, usize, GroupIds) {
    let (n_clusters, per) = (8usize, 12usize);
    let n = n_clusters * per;
    let p = 3usize;
    let mut st = 29u64;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut ids = vec![0u32; n];
    for i in 0..n {
        ids[i] = (i % n_clusters) as u32;
        let x1 = lcg(&mut st);
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        x[i * p + 2] = 1.0 + x1; // col2 = col0 + col1 exactly ⇒ aliased at 1e-14
        y[i] = 0.5 + 0.4 * x1 + 0.3 * lcg(&mut st);
    }
    let ids = GroupIds {
        primary: ids,
        extra: vec![],
    };
    (x, y, n, p, ids)
}

/// The degenerate-shape GLMM return (`n <= p`) reports an intercept-free
/// block's slopes only in `tau2`, as a fitted model does: one slope
/// variance, not the block's three θ entries.
#[test]
fn degenerate_glmm_intercept_free_block_reports_the_slope_width() {
    let (n, p) = (3usize, 3usize);
    let x: Vec<f64> = (0..n * p).map(|k| (k % 5) as f64 + 0.5).collect();
    let y = vec![1.0, 2.0, 0.0];
    let ids = GroupIds {
        primary: vec![0, 1, 1],
        extra: vec![],
    };
    let model = ModelSpec {
        family: Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        re: Some(ReStructure {
            terms: vec![crate::ReTerm::no_intercept().slopes([1u32])],
            slopes: vec![1],
            extra_groupings: vec![],
        }),
    };
    let f = fit_cold(&x, &y, n, p, &model, &ids, &FitOptions::default());
    assert!(!f.converged() && f.beta.iter().all(|b| b.is_nan()));
    assert_eq!(f.tau2.len(), 1, "tau2 {:?}", f.tau2);
    assert!(f.tau2.iter().all(|t| t.is_nan()), "tau2 NaN-filled");
    assert_eq!(f.ranef_levels(), [2]);
}

/// Rank-deficiency salvage on a fixed-only design: near-collinear
/// `y ~ 1 + x1 + x2 + x3` (x3 ≈ x1+x2) must drop x3, mark it in `Fit::aliased`,
/// and fit the reduced model.
///
/// Values recorded from glmm. They are validated by `sim_collinear_glm`, whose
/// cross-engine cell checks the same fit against R's `stats::glm` — including
/// that R drops the SAME column (R keeps the name and writes `NA`; glmm keeps
/// the column and writes NaN). That agreement claim lives there, not here, so
/// this test can pin at a band the closed-form OLS path actually holds.
#[test]
fn fit_sim_collinear_drops_the_aliased_column() {
    // Surviving coefficients of the reduced fit; index 3 is the dropped x3.
    const REF_BETA: [f64; 3] = [0.9521742640860978, 0.7192032159906663, -0.43352501721286113];
    const REF_SE: [f64; 3] = [0.05307754868563462, 0.0526001540491167, 0.05132117947475763];

    let csv = include_str!("../../../validation/data/simulated/sim_collinear.csv");
    let mut y = Vec::<f64>::new();
    let mut cols: Vec<[f64; 3]> = Vec::new();
    for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split(',').map(|s| s.trim_matches('"')).collect();
        y.push(f[0].parse().unwrap());
        cols.push([
            f[1].parse().unwrap(),
            f[2].parse().unwrap(),
            f[3].parse().unwrap(),
        ]);
    }
    let n = y.len();
    let p = 4; // intercept + x1 + x2 + x3
    let mut x = vec![0.0f64; n * p];
    for i in 0..n {
        x[i * p] = 1.0;
        x[i * p + 1] = cols[i][0];
        x[i * p + 2] = cols[i][1];
        x[i * p + 3] = cols[i][2];
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: None,
    };
    let f = fit_cold(
        &x,
        &y,
        n,
        p,
        &model,
        &GroupIds::default(),
        &FitOptions {
            se_for: SeFor::Only(vec![0, 1, 2, 3]),
            ..FitOptions::default()
        },
    );

    assert!(f.converged(), "reduced fit converges");
    assert_eq!(
        f.aliased(),
        vec![false, false, false, true],
        "x3 is the dependent column and the only one dropped"
    );
    assert!(f.beta[3].is_nan(), "aliased β = NaN");
    assert!(f.se[3].is_nan(), "aliased se = NaN");
    assert_exact(&f.beta[..3], &REF_BETA, 1.0, "beta");
    assert_exact(&f.se[..3], &REF_SE, 1.0, "se");
}

/// A design with two columns entangled to `δ = 2⁻ᵏ`, `[1, a, a + δ·b]`, and
/// the same model on well-conditioned columns, `[1, a, b]` (row-major, `n`
/// rows, `p = 3`). `a` and `b` are integers below 64 in magnitude, so
/// `a + δ·b` is exact in f64 for `k ≤ 40` and the two designs span exactly the
/// same space: the coefficient of `a + δ·b` is the `[1, a, b]` fit's `b`
/// coefficient divided by `δ`, and so is its SE, with no rounding in the map.
/// At `k = 20`, `cond(X)` after standardization is about 2e6, so a Gram of `X`
/// loses about 1e-4 relative where the reparameterized fit is exact to
/// round-off; the pivot ratio stays near 1e-12, above the alias gate's
/// `ALIAS_TOL`² = 1e-14, so nothing is dropped. Each step of `k` quarters the ratio.
pub(crate) fn entangled_dyadic_designs(n: usize, k: i32) -> (Vec<f64>, Vec<f64>, f64) {
    let delta = 2f64.powi(-k);
    let mut x = Vec::with_capacity(3 * n);
    let mut xr = Vec::with_capacity(3 * n);
    for i in 0..n {
        let a = ((i * 37) % 101) as f64 - 50.0;
        let b = ((i * 53) % 97) as f64 - 48.0;
        x.extend([1.0, a, a + delta * b]);
        xr.extend([1.0, a, b]);
    }
    (x, xr, delta)
}

/// Deterministic pseudo-data (NR LCG), uniform in (−1, 1). The shared LCG
/// fixture generator for the crate's unit tests, so fixtures seeded alike
/// draw the same stream. Mirrored in R by `tests/fixtures/gen_crossed_slope_lme4.R`
/// (change together).
pub(crate) fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

/// n=48, p=3, 6 clusters — same shape as `src/lmm/tests.rs`'s `hand_dataset`, adapted
/// to the row-major f64 layout the friendly API expects.
pub(super) fn lmm_hand_dataset() -> (Vec<f64>, Vec<f64>, usize, usize) {
    let n = 48usize;
    let p = 3;
    let n_clusters = 6usize;
    let mut st = 42u64;
    let u_c: Vec<f64> = (0..n_clusters).map(|_| 0.6 * lcg(&mut st)).collect();
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let c = i % n_clusters;
        let x1 = lcg(&mut st);
        let x2 = lcg(&mut st);
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        x[i * p + 2] = x2;
        y[i] = 0.5 + 0.4 * x1 - 0.2 * x2 + u_c[c] + 0.8 * lcg(&mut st);
    }
    (x, y, n, p)
}

/// n=60, p=3 weighted-collinear OLS design: predictor columns 1 and 2
/// (`a` and `a + delta`) are identical on the first `split` rows and differ by
/// exactly 1 on the rest, and those differing rows carry weight `WSMALL`. Full
/// rank on the raw `X` (the alias gate passes it through untouched) and
/// near-singular on the weighted Gram `X'WX`, which is the case nothing
/// upstream of the solve can see. `WSMALL = 1e-11` puts the weighted pivot at
/// ~2e-13 — inside the flagging band and still positive-definite enough for
/// faer's Cholesky to accept it; a smaller weight makes `X'WX` numerically
/// indefinite and the route refuses on `llt` instead, which is a different
/// path. Shared by the ill-conditioned-flag pin (`FitDiagnostics`), the
/// `Note::IllConditioned` pin through the stable entry, and the honest-SE
/// report — each reads a different downstream field off the same design, so
/// the three must stay byte-identical or one could pass while silently no
/// longer testing what it claims to.
pub(crate) fn weighted_collinear_ols_fixture() -> (Vec<f64>, Vec<f64>, Vec<f64>, usize, usize) {
    let (n, p, split) = (60usize, 3usize, 40usize);
    const WSMALL: f64 = 1e-11;
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let a = ((i * 13) % 17) as f64 - 8.0;
        let delta = if i < split { 0.0 } else { 1.0 };
        x.extend_from_slice(&[1.0, a, a + delta]);
        y.push(0.5 + 1.3 * a + 0.477 * (a + delta) + ((i % 3) as f64 - 1.0));
        w.push(if i < split { 1.0 } else { WSMALL });
    }
    (x, y, w, n, p)
}

#[test]
fn theta_width_counts_vech_blocks() {
    // intercept-only primary + 1 slope → q_p=2 → 3; one intercept-only crossed → +1.
    let re = ReStructure {
        terms: Vec::new(),
        slopes: vec![1],
        extra_groupings: vec![Grouping {
            terms: Vec::new(),
            relation: GroupingRelation::Crossed,
            slopes: vec![],
        }],
    };
    assert_eq!(super::common::theta_width(Some(&re)), 3 + 1);
    assert_eq!(super::common::theta_width(None), 0);
}

fn fit_with_varcorr(vech: Vec<f64>) -> Fit {
    Fit {
        beta: vec![],
        se: vec![],
        vcov: vec![],
        tau2: vec![],
        dispersion: 1.0,
        diagnostics: crate::Diagnostics::from_flags(true, false, 0),
        varcorr: vec![vech],
        stddev_se: vec![],
        n_eval: 0,
        #[cfg(feature = "counters")]
        counters: crate::counters::EvalCounters::new(),
        deviance: f64::NAN,
        loglik: f64::NAN,
        df: 0,
        reml: false,
        weight_power: f64::NAN,
        weight_power_estimated: false,
        se_type: SeType::Model,
        model_vcov: Vec::new(),
        robust: None,
        nobs: 0,
        objective: crate::inference::Objective::Laplace,
        fitted: vec![],
        ranef: vec![],
        ranef_levels: vec![],
        condvar: vec![],
        condvar_x: vec![],
        condvar_cross: None,
        coef_df: vec![],
        satterthwaite: None,
        design_summary: None,
        null_basis: Vec::new(),
        survey: None,
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "ranef_levels")]
fn check_shape_refuses_a_grouping_without_its_level_count() {
    super::check_shape(&fit_with_varcorr(vec![4.0]));
}

/// q=3 hand-computed, chosen specifically to catch a vech-indexing bug:
/// D = [[4,1,2],[1,9,3],[2,3,16]] (sd = [2,3,4], all off-diagonal terms
/// distinct so a transposed/misindexed vech would mismatch). Column-major
/// lower-tri vech walk: c=0 → (D00,D10,D20)=(4,1,2); c=1 → (D11,D21)=(9,3);
/// c=2 → (D22)=(16). vech = [4,1,2,9,3,16], len=6 ⇒ q=3.
///
/// Also covers q=1, the common random-intercept case and the only length-1
/// vech: a scalar block has no off-diagonal, stddev is sqrt(variance) and the
/// 1x1 correlation matrix is [[1.0]].
#[test]
fn stddev_corr_q3_hand_math() {
    let (sd1, corr1) = fit_with_varcorr(vec![9.0]).stddev_corr(0);
    assert_eq!(sd1, vec![3.0]);
    assert_eq!(corr1, vec![vec![1.0]]);

    let f = fit_with_varcorr(vec![4.0, 1.0, 2.0, 9.0, 3.0, 16.0]);
    let (sd, corr) = f.stddev_corr(0);
    assert_eq!(sd, vec![2.0, 3.0, 4.0]);
    #[allow(clippy::needless_range_loop)]
    for i in 0..3 {
        assert_eq!(corr[i][i], 1.0);
    }
    // corr(0,1) = D10/(sd0*sd1) = 1/(2*3); corr(0,2) = D20/(sd0*sd2) =
    // 2/(2*4) = 0.25; corr(1,2) = D21/(sd1*sd2) = 3/(3*4) = 0.25.
    assert_exact(
        &[
            corr[0][1], corr[1][0], corr[0][2], corr[2][0], corr[1][2], corr[2][1],
        ],
        &[1.0 / 6.0, 1.0 / 6.0, 0.25, 0.25, 0.25, 0.25],
        1.0,
        "corr off the diagonal",
    );

    // The same block as the full covariance, row-major: the nine hand values.
    assert_eq!(fit_with_varcorr(vec![9.0]).varcorr(0), vec![9.0]);
    assert_eq!(f.n_re(0), 3);
    assert_eq!(
        f.varcorr(0),
        vec![4.0, 1.0, 2.0, 1.0, 9.0, 3.0, 2.0, 3.0, 16.0]
    );
}

/// assemble_varcorr emits one block per grouping in declaration order:
/// primary q=2 then one scalar extra (θ=0.7, q=1) → D=0.49. The primary's
/// col-major lower-tri vech(Λ) [2, 0.5, 1] is Λ=[[2,0],[0.5,1]], so
/// D=ΛΛ'=[[4,1],[1,1.25]] and vech(D) = [4, 1, 1.25]; every block is ×scale.
#[test]
fn assemble_varcorr_one_block_per_grouping() {
    let g = crate::lmm::LmmGroupings::from_cluster_spec_ext(
        &SizedSpec {
            spec: ModelSpec {
                family: Family::Gaussian,
                re: Some(ReStructure {
                    terms: Vec::new(),
                    slopes: vec![1],
                    extra_groupings: vec![Grouping {
                        terms: Vec::new(),
                        relation: GroupingRelation::Crossed,
                        slopes: vec![],
                    }],
                }),
            },
            n_primary: 4,
            extra_counts: vec![3],
            tail_fill: 0.0,
        },
        &[1],
        &[],
    );
    let theta = [2.0, 0.5, 1.0, 0.7];
    let vc = super::common::assemble_varcorr(&theta, &g, 1.0, ColumnScaling::IDENTITY);
    assert_eq!(vc.len(), 2);
    assert_eq!(vc[0], vec![4.0, 1.0, 1.25]);
    assert_exact(&vc[1], &[0.49], 1.0, "extra D");
    let scaled = super::common::assemble_varcorr(&theta, &g, 3.0, ColumnScaling::IDENTITY);
    assert_eq!(scaled[0], vec![12.0, 3.0, 3.75]);
    assert_exact(&scaled[1], &[1.47], 1.0, "scaled extra D");
}

#[test]
fn spec_sized_from_ids_derives_counts() {
    let re = ReStructure {
        terms: Vec::new(),
        slopes: vec![],
        extra_groupings: vec![
            Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: vec![],
            },
            Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::NestedWithin,
                slopes: vec![],
            },
        ],
    };
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(re),
    };
    let ids = GroupIds {
        primary: vec![0, 1, 2, 0, 1, 2], // 3 primary levels
        extra: vec![vec![0, 0, 1, 1, 2, 2], vec![0, 1, 2, 3, 4, 5]], // crossed 3, nested 6 children
    };
    let (sized, _ids, _perm) = super::spec_sized_from_ids(&model, &ids, true);
    assert_eq!(sized.n_primary, 3);
    // Crossed: 3 levels; nested: 6 children / 3 parents = 2 per parent.
    assert_eq!(sized.extra_counts, vec![3, 2]);
}

/// UNBALANCED nesting (3 parents with 3, 2 and 1 distinct children), the
/// WIDEST parent first in primary order (id 0 → 3 children `{0,1,2}`, id 1 → 2 `{3,4}`, id 2 → 1 `{5}`). A
/// `children.div_ceil(n_primary)` formula would compute `⌈6/3⌉ = 2` from the
/// global `max(extra)+1 = 6` — under-sizing parent 0's true 3-wide block
/// because the fullest parent isn't the one that sets the global max id.
/// The true per-parent count (grouping rows by `(primary, extra)` pairs)
/// gets this right regardless of which parent is fullest.
/// The mirror layout, widest parent last (`0 → {0}`, `1 → {3,4}`, `2 → {6,7,8}`), is checked too.
#[test]
fn spec_sized_from_ids_nested_unbalanced_first_parent_widest() {
    let re = ReStructure {
        terms: Vec::new(),
        slopes: vec![],
        extra_groupings: vec![Grouping {
            terms: Vec::new(),
            relation: GroupingRelation::NestedWithin,
            slopes: vec![],
        }],
    };
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(re),
    };
    // Widest parent first (where a global `div_ceil` formula under-sizes it)
    // and widest parent last (padded contiguous ids, as `grouping_ids` emits):
    // the width is the true per-parent maximum either way.
    for ids in [
        GroupIds {
            primary: vec![0, 0, 0, 1, 1, 2],
            extra: vec![vec![0, 1, 2, 3, 4, 5]],
        },
        GroupIds {
            primary: vec![0, 1, 1, 2, 2, 2],
            extra: vec![vec![0, 3, 4, 6, 7, 8]],
        },
    ] {
        let (sized, _ids, _perm) = super::spec_sized_from_ids(&model, &ids, true);
        assert_eq!(sized.n_primary, 3, "{:?}", ids.primary);
        assert_eq!(sized.extra_counts, vec![3], "{:?}", ids.primary);
    }
}

/// Anti-panic floor: an over-envelope mixed model must return a `Fit`, never
/// panic — for both Sparse-routed shapes (over-count: 7 crossed extras >
/// MAX_EXTRA_GROUPINGS; a q_g = 5 slope block on an extra grouping) across
/// every family. `classify_design` routes both shapes to Sparse, and the sparse
/// path builds its own cap-free structures (`SparseLmmWorkspace::new` does not
/// call `add_rows_multi`, and `from_cluster_spec_ext` carries no
/// `n_extras <= MAX_EXTRA_GROUPINGS` guard). The constant-`y` input is
/// degenerate, so the fits need not converge; they only have to return.
#[test]
fn fit_over_envelope_never_panics() {
    let families = [
        Family::Gaussian,
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        Family::Gamma {
            link: crate::GammaLink::Log,
        },
        Family::NegativeBinomial {
            link: NegBinomialLink::Log,
        },
    ];
    for family in families {
        // Over-count: 7 crossed intercept-only extras.
        let extra_groupings: Vec<Grouping> = (0..7)
            .map(|_| Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: vec![],
            })
            .collect();
        let model = SizedSpec {
            spec: ModelSpec {
                family,
                re: Some(ReStructure {
                    terms: Vec::new(),
                    slopes: vec![],
                    extra_groupings,
                }),
            },
            n_primary: 2,
            extra_counts: vec![2; 7],
            tail_fill: 0.0,
        };
        assert!(matches!(classify_design(&model, true), Solver::Sparse));
        let (n, p) = (8, 1);
        let x = vec![1.0f64; n * p];
        let y = vec![1.0f64; n];
        let ids = GroupIds {
            primary: vec![0; n],
            extra: vec![vec![0; n]; 7],
        };
        let fit = fit_cold(
            &x,
            &y,
            n,
            p,
            &model.spec,
            &ids,
            &FitOptions {
                se_for: SeFor::Only(vec![0]),
                ..FitOptions::default()
            },
        );
        assert_eq!(fit.beta.len(), p, "{family:?} over-count returns a Fit");

        // Over-width: one crossed extra with a width-5 slope block (q_g = 5),
        // beside a primary slope so the extra's is not the only one.
        let model_w = SizedSpec {
            spec: ModelSpec {
                family,
                re: Some(ReStructure {
                    terms: Vec::new(),
                    slopes: vec![1],
                    extra_groupings: vec![Grouping {
                        terms: Vec::new(),
                        relation: GroupingRelation::Crossed,
                        slopes: vec![1, 2, 3, 4],
                    }],
                }),
            },
            n_primary: 4,
            extra_counts: vec![4],
            tail_fill: 0.0,
        };
        assert!(matches!(classify_design(&model_w, true), Solver::Sparse));
        let (n, p) = (16, 5);
        let mut st = 11u64;
        let x: Vec<f64> = (0..n)
            .flat_map(|_| {
                let mut r = [0.0f64; 5];
                r[0] = 1.0;
                for v in r[1..].iter_mut() {
                    *v = lcg(&mut st);
                }
                r
            })
            .collect();
        let y = vec![1.0f64; n];
        let ids = GroupIds {
            primary: (0..n as u32).map(|i| i % 4).collect(),
            extra: vec![(0..n as u32).map(|i| (i / 4) % 4).collect()],
        };
        let fit = fit_cold(
            &x,
            &y,
            n,
            p,
            &model_w.spec,
            &ids,
            &FitOptions {
                se_for: SeFor::Only(vec![1]),
                ..FitOptions::default()
            },
        );
        assert_eq!(fit.beta.len(), p, "{family:?} over-width returns a Fit");
    }
}

/// Anti-panic floor past `MAX_THETA`: a Poisson `(1 + x1 + … + x13 | g)`
/// (θ length 105) routes to the sparse solver, and its search ends with
/// pinned components, so the pin pass and the probe run on a θ longer than
/// any stack buffer sized off `MAX_THETA`. The slopes' variances are truly 0;
/// the intercept's is not. With 20 groups the fit pins 8 diagonals (x86_64
/// Linux, 2026-10-31); with 7 groups whether it pins at all depends on the
/// seed and the platform.
#[test]
fn fit_glmm_past_max_theta_pins_without_panic() {
    let (n, p, n_levels) = (300usize, 14usize, 20u32);
    let mut st = 1u64;
    let b: Vec<f64> = (0..n_levels).map(|_| 0.8 * lcg(&mut st)).collect();
    let primary: Vec<u32> = (0..n as u32).map(|i| i % n_levels).collect();
    let x: Vec<f64> = (0..n)
        .flat_map(|_| {
            let mut r = [1.0f64; 14];
            for v in r[1..].iter_mut() {
                *v = lcg(&mut st);
            }
            r
        })
        .collect();
    // Poisson draws by inversion of the CDF.
    let y: Vec<f64> = primary
        .iter()
        .map(|&g| {
            let mu = (1.0 + b[g as usize]).exp();
            let u = 0.5 * (lcg(&mut st) + 1.0);
            let (mut k, mut pk) = (0.0f64, (-mu).exp());
            let mut cdf = pk;
            while u > cdf {
                k += 1.0;
                pk *= mu / k;
                cdf += pk;
            }
            k
        })
        .collect();
    let spec = ModelSpec {
        family: Family::Poisson {
            link: PoissonLink::Log,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: (1..p as u32).collect(),
            extra_groupings: vec![],
        }),
    };
    assert!(p * (p + 1) / 2 > crate::consts::MAX_THETA);
    let ids = GroupIds {
        primary,
        extra: vec![],
    };
    let fit = fit_cold(
        &x,
        &y,
        n,
        p,
        &spec,
        &ids,
        &FitOptions {
            se_for: SeFor::Only(vec![]),
            ..FitOptions::default()
        },
    );
    assert!(fit.converged(), "the fit converges");
    assert_eq!(fit.diagnostics().boundary, Boundary::AtBoundary);
}

/// Degenerate shapes on the mixed non-Gaussian route: `p == 0` (no fixed
/// columns at all) and `n <= p` must return a non-converged `Fit`, never
/// panic — for the in-envelope (dense) and the over-envelope (7 crossed
/// extras, routes `Sparse`/`Packed`) layout, across the wired non-Gaussian
/// families. The all-zero-column case is the
/// width-0 re-entry: the column is aliased, so `fit_rank_deficient` re-enters
/// the fit with no column kept. The last case is `n == p`.
/// A degenerate fit has no conditional modes but keeps its level counts, and
/// the fit still reorders it, when the crossed extra has more levels or is the
/// only grouping with a slope, and still nests a grouping it finds nested:
/// `ranef` is all NaN at full length and `ranef_levels` and the `varcorr`
/// blocks come back in declaration order.
#[test]
fn degenerate_reordered_fit_keeps_declaration_order() {
    let model = ModelSpec::mixed(
        Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        crate::Re::intercept().extra(Grouping::crossed()),
    );
    let n = 8;
    let ids = GroupIds {
        primary: (0..n).map(|i| (i % 2) as u32).collect(),
        extra: vec![(0..n).map(|i| (i / 2) as u32).collect()],
    };
    let fit = fit_cold(
        &[],
        &vec![1.0f64; n],
        n,
        0,
        &model,
        &ids,
        &FitOptions::default(),
    );
    assert!(!fit.converged());
    assert_eq!(fit.ranef.len(), 6);
    assert!(fit.ranef.iter().all(|v| v.is_nan()));
    assert_eq!(fit.ranef_levels(), &[2, 4]);

    // `(1 | h) + (1 + x | g)` with `n <= p`: the rule moves g first, and h's
    // one-column block still comes before g's two-column one.
    let model = ModelSpec::mixed(
        Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        crate::Re::intercept().extra(Grouping::crossed().slopes([1])),
    );
    let (n, p) = (2, 2);
    let ids = GroupIds {
        primary: vec![0, 0],
        extra: vec![vec![0, 1]],
    };
    assert!(!super::spec_sized_from_ids(&model, &ids, true)
        .2
        .is_identity());
    let fit = fit_cold(
        &[1.0, -0.5, 1.0, 0.5],
        &vec![1.0f64; n],
        n,
        p,
        &model,
        &ids,
        &FitOptions::default(),
    );
    assert!(!fit.converged());
    assert_eq!(fit.ranef_levels(), &[1, 2]);
    assert_eq!((fit.varcorr[0].len(), fit.varcorr[1].len()), (1, 3));
    assert_eq!(fit.ranef.len(), 1 + 2 * 2);
    assert!(fit.ranef.iter().all(|v| v.is_nan()));

    // The same with h nested in g once g moves first (`p == 0`, the slope on
    // a random-effect-only column): h's 30 declared levels, not g's 12 × 3
    // padded slots.
    let (x, _, counts, n, h, g) = nested_slope_case(true);
    let slope: Vec<f64> = x.chunks(2).map(|r| r[1]).collect();
    let model = ModelSpec::mixed(
        Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        crate::Re::intercept().extra(Grouping::crossed().slopes([0])),
    );
    let ids = GroupIds::new(h).extra(g);
    let data = Data::new(&[], &counts, n, 0)
        .re_columns(&slope, 1)
        .ids(&ids);
    let fit = crate::fit(&data, &model, &FitOptions::default()).unwrap();
    assert!(!fit.converged());
    assert_eq!(fit.ranef_levels(), &[30, 12]);
    assert_eq!(fit.ranef.len(), 30 + 2 * 12);
    assert!(fit.ranef.iter().all(|v| v.is_nan()));
}

/// Where a slope grouping goes first, on the sizing alone (no fit), on a
/// Gaussian model with `condvar` on: when it has the most columns, or when
/// it is the one reading the dense kernel takes, a declared nested extra
/// then read crossed on its observed pairs. When no reading takes the dense
/// kernel, the most columns go first even though both readings route
/// sparse.
#[test]
fn grouping_order_puts_the_most_columns_or_the_dense_reading_first() {
    let n = 1200;
    let ids_of = |levels: &[u32]| GroupIds {
        primary: (0..n).map(|i| i % levels[0]).collect(),
        extra: levels[1..]
            .iter()
            .map(|&l| (0..n).map(|i| (i / 2) % l).collect())
            .collect(),
    };
    let gauss = |re: ReStructure| ModelSpec::mixed(Family::Gaussian, re);
    let slope_last =
        |slopes: Vec<u32>| crate::Re::intercept().extra(Grouping::crossed().slopes(slopes));

    // `(1 | h) + (1 + x | g)`, few levels: g moves first, with its slope and
    // its ids, and the ids are cloned.
    for h_levels in [3, crate::consts::MAX_CROSSED_LEVELS as u32] {
        let model = gauss(slope_last(vec![1]));
        let ids = ids_of(&[h_levels, 4]);
        let (sized, sids, perm) = super::spec_sized_from_ids(&model, &ids, true);
        assert!(!perm.is_identity(), "h with {h_levels} levels");
        let re = sized.spec.re.as_ref().unwrap();
        assert_eq!(re.slopes, vec![1]);
        assert!(re.extra_groupings[0].slopes.is_empty());
        assert_eq!(
            (sized.n_primary, sized.extra_counts.clone()),
            (4, vec![h_levels as usize])
        );
        assert!(matches!(sids, std::borrow::Cow::Owned(_)));
        assert_eq!(
            (&sids.primary, &sids.extra[0]),
            (&ids.extra[0], &ids.primary)
        );
        assert!(matches!(classify_design(&sized, true), Solver::NoZ));
    }

    let stays = |model: ModelSpec, ids: GroupIds, case: &str| {
        let (sized, sids, perm) = super::spec_sized_from_ids(&model, &ids, true);
        assert!(perm.is_identity(), "{case}");
        assert_eq!(sized, super::sized_as_declared(&model, &ids), "{case}");
        assert!(matches!(sids, std::borrow::Cow::Borrowed(_)), "{case}");
    };
    // `(1 | h) + (1 + x | g)` plus a nest of 2 children in h: its nested
    // reading keeps the slope on an extra, so g goes first and the nest is
    // read crossed, its 6 observed pairs numbered in slot order.
    let mut ids = ids_of(&[3, 4]);
    let nested_ids: Vec<u32> = (0..n).map(|i| (i % 3) * 2 + (i / 7) % 2).collect();
    ids.extra.push(nested_ids.clone());
    let model = gauss(slope_last(vec![1]).extra(Grouping::nested()));
    let (sized, sids, perm) = super::spec_sized_from_ids(&model, &ids, true);
    assert!(!perm.is_identity(), "a nested extra");
    let re = sized.spec.re.as_ref().unwrap();
    assert_eq!(re.slopes, vec![1], "a nested extra");
    assert!(re
        .extra_groupings
        .iter()
        .all(|g| g.relation == GroupingRelation::Crossed && g.slopes.is_empty()));
    assert_eq!(
        (sized.n_primary, sized.extra_counts.clone()),
        (4, vec![3, 6])
    );
    assert_eq!(
        (&sids.primary, &sids.extra[0], &sids.extra[1]),
        (&ids.extra[0], &ids.primary, &nested_ids)
    );
    assert!(matches!(classify_design(&sized, true), Solver::NoZ));
    stays(
        gauss(slope_last(vec![1])),
        ids_of(&[crate::consts::MAX_CROSSED_LEVELS as u32 + 1, 4]),
        "h with 501 levels",
    );
    stays(
        gauss(
            crate::Re::intercept()
                .slopes([1])
                .extra(Grouping::crossed()),
        ),
        ids_of(&[3, 40]),
        "a slope already on the primary",
    );

    // (model, ids, the slot-0 grouping's levels and slopes afterwards).
    let moves = [
        (
            gauss(
                crate::Re::intercept()
                    .extra(Grouping::crossed().slopes([1]))
                    .extra(Grouping::crossed().slopes([2])),
            ),
            ids_of(&[3, 4, 5]),
            (5, vec![2]),
            "two slope groupings",
        ),
        (
            gauss(slope_last(
                (1..=crate::consts::MAX_PRIMARY_Q as u32).collect(),
            )),
            ids_of(&[3, 4]),
            (4, (1..=crate::consts::MAX_PRIMARY_Q as u32).collect()),
            "a slope grouping wider than MAX_PRIMARY_Q",
        ),
    ];
    for (model, ids, (levels, slopes), case) in moves {
        let (sized, _, perm) = super::spec_sized_from_ids(&model, &ids, true);
        assert!(!perm.is_identity(), "{case}");
        assert_eq!(sized.n_primary, levels, "{case}");
        assert_eq!(sized.spec.re.as_ref().unwrap().slopes, slopes, "{case}");
        assert!(
            matches!(classify_design(&sized, true), Solver::Sparse),
            "{case}"
        );
    }
}

/// `(1 | h) + (1 + x | g)` data with h nested in g: 12 levels of g with a
/// random intercept and a slope on `x`, 3 children h per g (2 for g 0 to 5
/// when `shuffled`), 10 rows per child with `x` varying within it, a child
/// intercept and noise. `counts` is a count response off the same linear
/// predictor. Balanced, `h = 3·g + k` and each child's padded slot is its id;
/// shuffled, the 30 children `j` (in parent order) are declared as
/// `7·j mod 30`, so a declared level is not its slot. Returns
/// `(x, y, counts, n, h, g)`, `x` row-major `n × 2` with an intercept column.
#[allow(clippy::type_complexity)]
pub(crate) fn nested_slope_case(
    shuffled: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, usize, Vec<u32>, Vec<u32>) {
    let mut st = 53u64;
    let ug: Vec<(f64, f64)> = (0..12)
        .map(|_| (0.6 * lcg(&mut st), 0.3 * lcg(&mut st)))
        .collect();
    let parents: Vec<u32> = (0..12u32)
        .flat_map(|gi| std::iter::repeat_n(gi, if shuffled && gi < 6 { 2 } else { 3 }))
        .collect();
    let uh: Vec<f64> = parents.iter().map(|_| 0.4 * lcg(&mut st)).collect();
    let (mut x, mut y, mut counts, mut h, mut g) = (vec![], vec![], vec![], vec![], vec![]);
    for (j, &gi) in parents.iter().enumerate() {
        let id = if shuffled { 7 * j % parents.len() } else { j };
        for _ in 0..10 {
            let x1 = lcg(&mut st);
            let (u0, u1) = ug[gi as usize];
            let eta = 0.3 + 0.5 * x1 + u0 + u1 * x1 + uh[j];
            x.extend([1.0, x1]);
            y.push(eta + 0.5 * lcg(&mut st));
            counts.push(((eta + 0.7).exp() + 0.5 * (lcg(&mut st) + 1.0)).floor());
            h.push(id as u32);
            g.push(gi);
        }
    }
    (x, y, counts, h.len(), h, g)
}

/// `(1 | a) + (1 | h) + (1 | g)` data with h nested in g and a crossed with
/// both: 12 levels of g, 3 children h each, 10 rows per child with `x`
/// varying within it, and a at 5 levels, `(j + r) mod 5` on row r of child j.
/// The 36 children `j` (in parent order) are declared as `7·j mod 36`, so a
/// declared level is not its slot. `counts` is a count response off the same
/// linear predictor. Returns `(x, y, counts, n, a, h, g)`, `x` row-major
/// `n × 2` with an intercept column.
#[allow(clippy::type_complexity)]
pub(crate) fn nest_away_case() -> (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    usize,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
) {
    let mut st = 71u64;
    let ug: Vec<f64> = (0..12).map(|_| 0.6 * lcg(&mut st)).collect();
    let uh: Vec<f64> = (0..36).map(|_| 0.4 * lcg(&mut st)).collect();
    let ua: Vec<f64> = (0..5).map(|_| 0.5 * lcg(&mut st)).collect();
    let (mut x, mut y, mut counts) = (vec![], vec![], vec![]);
    let (mut a, mut h, mut g) = (vec![], vec![], vec![]);
    for j in 0..36usize {
        for r in 0..10 {
            let x1 = lcg(&mut st);
            let ai = (j + r) % 5;
            let eta = 0.3 + 0.5 * x1 + ug[j / 3] + uh[j] + ua[ai];
            x.extend([1.0, x1]);
            y.push(eta + 0.5 * lcg(&mut st));
            counts.push(((eta + 0.7).exp() + 0.5 * (lcg(&mut st) + 1.0)).floor());
            a.push(ai as u32);
            h.push((7 * j % 36) as u32);
            g.push((j / 3) as u32);
        }
    }
    (x, y, counts, h.len(), a, h, g)
}

/// Parents g, parent `f` with `children[f]` children h, 6 rows each, an
/// intercept and a slope column: `(x, y, counts, n, g, padded, pairs)`, with
/// `padded` the child ids `f·W + j` (`W` the widest parent's count) and
/// `pairs` the observed (parent, child) pairs numbered in that order.
#[allow(clippy::type_complexity)]
pub(crate) fn declared_nest_case(
    children: &[usize],
) -> (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    usize,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
) {
    let w = *children.iter().max().unwrap();
    let mut st = 97u64;
    let (mut x, mut y, mut counts) = (vec![], vec![], vec![]);
    let (mut g, mut padded, mut pairs) = (vec![], vec![], vec![]);
    let mut pair = 0u32;
    for (f, &k) in children.iter().enumerate() {
        let ug = 0.6 * lcg(&mut st);
        for j in 0..k {
            let uh = 0.5 * lcg(&mut st);
            for _ in 0..6 {
                let x1 = lcg(&mut st);
                let eta = 0.3 + 0.5 * x1 + ug + uh;
                x.extend([1.0, x1]);
                y.push(eta + 0.5 * lcg(&mut st));
                counts.push(((eta + 0.7).exp() + 0.5 * (lcg(&mut st) + 1.0)).floor());
                g.push(f as u32);
                padded.push((f * w + j) as u32);
                pairs.push(pair);
            }
            pair += 1;
        }
    }
    (x, y, counts, g.len(), g, padded, pairs)
}

/// The two spellings of [`nested_slope_case`]'s model: slope last
/// `(1 | h) + (1 + x | g)`, both groupings crossed as written, and slope
/// first `(1 + x | g)` with h nested in it.
pub(crate) fn nested_slope_spellings(family: Family) -> (ModelSpec, ModelSpec) {
    (
        ModelSpec::mixed(
            family,
            ReStructure::intercept().extra(Grouping::crossed().slopes([1])),
        ),
        ModelSpec::mixed(
            family,
            ReStructure::intercept()
                .slopes([1])
                .extra(Grouping::nested()),
        ),
    )
}

/// Owned string labels, one per row.
fn labels(l: &[&str]) -> Vec<String> {
    l.iter().map(|s| s.to_string()).collect()
}

/// Genuinely crossed with matching cardinality — a child label reused across
/// parents (Penicillin's `sample` spans every `plate`). `detect_flat_nesting`
/// must fail closed to `Crossed` (`None`), never routing it through the nested padded layout.
#[test]
fn detect_flat_nesting_shared_child_stays_crossed() {
    let primary: Vec<u32> = vec![0, 1, 0, 1];
    let child = labels(&["x", "x", "y", "y"]);
    assert_eq!(super::common::detect_flat_nesting(&primary, &child), None);
}

/// Genuine nesting but WILDLY uneven (the shape of an observation-level
/// factor like grouseticks' `INDEX`): one parent holds most of the children
/// — 5/1/1 — so the padded rectangle `n_parents · max_children = 3·5 = 15`
/// exceeds `NESTING_INFLATION_BOUND · 7 levels = 14`. Detection fails
/// closed to `Crossed` (`None`) even though every child nests cleanly.
#[test]
fn detect_flat_nesting_high_inflation_stays_crossed() {
    let primary: Vec<u32> = vec![0, 0, 0, 0, 0, 1, 2];
    let child = labels(&["a", "b", "c", "d", "e", "f", "g"]);
    assert_eq!(super::common::detect_flat_nesting(&primary, &child), None);
}

/// The inflation bound at equality: 4/1/1 children, so the padded rectangle
/// `3·4 = 12` equals `NESTING_INFLATION_BOUND · 6 levels = 12`, and the
/// layout stays nested. Four slots per parent, children in lexicographic
/// order within each, the unfilled slots unlabelled (`nested_padded_ids`).
#[test]
fn detect_flat_nesting_inflation_at_the_bound_stays_nested() {
    let primary: Vec<u32> = vec![0, 0, 0, 0, 1, 2];
    let child = labels(&["a", "b", "c", "d", "e", "f"]);
    let (ids, labels) = super::common::detect_flat_nesting(&primary, &child).unwrap();
    assert_eq!(ids, vec![0, 1, 2, 3, 4, 8]);
    let slot = |s: &str| Some(s.to_string());
    assert_eq!(
        labels,
        vec![
            slot("a"),
            slot("b"),
            slot("c"),
            slot("d"),
            slot("e"),
            None,
            None,
            None,
            slot("f"),
            None,
            None,
            None,
        ]
    );
}

/// An intercept-only grouping nested in a slope grouping written after it,
/// under `detect_flat_nesting`'s two guards, becomes a `NestedWithin` extra
/// on padded ids with the slope grouping first, so the spec and ids are those
/// of the slope-first nested spelling. A child level under two parents, a
/// padded rectangle past the inflation bound and a declared level with no rows
/// leave it crossed, with the slope grouping still first.
#[test]
fn a_slope_swap_nests_the_displaced_grouping_under_the_flat_nesting_guards() {
    let (last, first) = nested_slope_spellings(Family::Gaussian);
    for shuffled in [false, true] {
        let (_, _, _, _, h, g) = nested_slope_case(shuffled);
        let ids = GroupIds::new(h.clone()).extra(g.clone());
        let (sized, sids, perm) = super::spec_sized_from_ids(&last, &ids, true);
        assert!(!perm.is_identity(), "shuffled {shuffled}");
        let padded = super::common::nested_padded_ids(&g, &h).0;
        if !shuffled {
            assert_eq!(padded, h);
        }
        let want = GroupIds::new(g.clone()).extra(padded);
        assert_eq!(
            sized,
            super::sized_as_declared(&first, &want),
            "shuffled {shuffled}"
        );
        assert_eq!(*sids, want, "shuffled {shuffled}");
    }

    // `(1 | h) + (1 | c) + (1 + x | g)`: g moves first, h nests in it and c
    // stays a crossed extra.
    let (_, _, _, n, h, g) = nested_slope_case(false);
    let c: Vec<u32> = (0..n as u32).map(|i| i % 5).collect();
    let three = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept()
            .extra(Grouping::crossed())
            .extra(Grouping::crossed().slopes([1])),
    );
    let ids = GroupIds::new(h.clone()).extra(c.clone()).extra(g.clone());
    let (sized, sids, perm) = super::spec_sized_from_ids(&three, &ids, true);
    assert!(!perm.is_identity());
    let re = sized.spec.re.as_ref().unwrap();
    assert_eq!(re.extra_groupings[0].relation, GroupingRelation::Crossed);
    assert_eq!(
        re.extra_groupings[1].relation,
        GroupingRelation::NestedWithin
    );
    assert_eq!(
        (&sids.primary, &sids.extra[0], &sids.extra[1]),
        (&g, &c, &h)
    );

    let stays_crossed = |h: Vec<u32>, g: Vec<u32>, case: &str| {
        let ids = GroupIds::new(h.clone()).extra(g.clone());
        let (sized, sids, perm) = super::spec_sized_from_ids(&last, &ids, true);
        assert!(!perm.is_identity(), "{case}");
        let re = sized.spec.re.as_ref().unwrap();
        assert_eq!(
            re.extra_groupings[0].relation,
            GroupingRelation::Crossed,
            "{case}"
        );
        assert_eq!((&sids.primary, &sids.extra[0]), (&g, &h), "{case}");
        let declared = *h.iter().max().unwrap() as usize + 1;
        assert_eq!(sized.extra_counts, vec![declared], "{case}");
    };
    let mut two_parents = h.clone();
    two_parents[0] = 3;
    stays_crossed(two_parents, g.clone(), "a child level under two parents");
    // Parent 0 holds children 0 to 4, parents 1 to 11 one child each: a
    // 12 × 5 rectangle over 16 levels, past 2 · 16.
    let wide_h: Vec<u32> = (0..32)
        .map(|i| if i < 10 { i / 2 } else { 5 + (i - 10) / 2 })
        .collect();
    let wide_g: Vec<u32> = wide_h.iter().map(|&k| k.saturating_sub(4)).collect();
    stays_crossed(wide_h, wide_g, "a padded rectangle past the bound");
    let gap: Vec<u32> = h.iter().map(|&k| k + u32::from(k >= 5)).collect();
    stays_crossed(gap, g, "a declared level with no rows");
}

/// `(g, h)` ids of a balanced nest: `parents` levels of g with `w` children h
/// each, child ids global (`h = w·g + k`), `rows` rows per child, the rows of
/// one child spread through the data.
pub(crate) fn balanced_nest(parents: u32, w: u32, rows: u32) -> (Vec<u32>, Vec<u32>) {
    let (mut g, mut h) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        for j in 0..parents * w {
            g.push(j / w);
            h.push(j);
        }
    }
    (g, h)
}

/// One nest reaches the kernel as one input however it is spelled: child
/// first, parent first (both declared crossed) or child declared nested on
/// padded ids, for a Gaussian and a Poisson model. Child labels local to
/// their parent span parents, so the same groupings then stay crossed.
#[test]
fn every_spelling_of_one_nest_reaches_one_kernel_input() {
    let (g, h) = balanced_nest(12, 3, 10);
    let padded_ids = GroupIds::new(g.clone()).extra(super::common::nested_padded_ids(&g, &h).0);
    let local: Vec<u32> = h.iter().map(|&k| k % 3).collect();
    for family in [
        Family::Gaussian,
        Family::Poisson {
            link: PoissonLink::Log,
        },
    ] {
        let crossed = ModelSpec::mixed(family, ReStructure::intercept().extra(Grouping::crossed()));
        let nested = ModelSpec::mixed(family, ReStructure::intercept().extra(Grouping::nested()));
        let want = super::sized_as_declared(&nested, &padded_ids);
        for (name, model, ids) in [
            (
                "child first",
                &crossed,
                GroupIds::new(h.clone()).extra(g.clone()),
            ),
            (
                "parent first",
                &crossed,
                GroupIds::new(g.clone()).extra(h.clone()),
            ),
            ("declared nested", &nested, padded_ids.clone()),
        ] {
            let (sized, sids, _) = super::spec_sized_from_ids(model, &ids, false);
            assert_eq!(sized, want, "{family:?}, {name}");
            assert_eq!(*sids, padded_ids, "{family:?}, {name}");
        }
        for ids in [
            GroupIds::new(local.clone()).extra(g.clone()),
            GroupIds::new(g.clone()).extra(local.clone()),
        ] {
            let (sized, _, perm) = super::spec_sized_from_ids(&crossed, &ids, false);
            let re = sized.spec.re.as_ref().unwrap();
            assert_eq!(re.extra_groupings[0].relation, GroupingRelation::Crossed);
            assert_eq!(sized.n_primary, 12, "{family:?}: g has the most levels");
            assert_eq!(perm.is_identity(), ids.primary == g);
        }
    }
}

/// A nest keeps its nested reading while its widest parent has at most K
/// children, 7 on a Gaussian model and 5 on a Poisson one; past K it is read
/// crossed with the child, which has the most levels, first. A Poisson nest
/// within K whose nested reading would not fit the structured layout (a
/// 4-column primary plus 5 child slots) keeps the parent first and crossed,
/// since the child first would put the parent's slopes on an extra.
#[test]
fn a_nest_keeps_its_reading_up_to_k_children() {
    let poisson = Family::Poisson {
        link: PoissonLink::Log,
    };
    let parents = 20;
    // `(1 | g) + (1 | h)`'s reading on W children per parent: whether h is
    // nested, and the primary's level count.
    let reading = |family: Family, slopes: Vec<u32>, w: u32| {
        let (g, h) = balanced_nest(parents, w, 2);
        let model = ModelSpec::mixed(
            family,
            ReStructure::intercept()
                .slopes(slopes)
                .extra(Grouping::crossed()),
        );
        let ids = GroupIds::new(g).extra(h);
        let (sized, _, _) = super::spec_sized_from_ids(&model, &ids, false);
        let re = sized.spec.re.as_ref().unwrap();
        (
            re.extra_groupings[0].relation == GroupingRelation::NestedWithin,
            sized.n_primary,
        )
    };
    let p = parents as usize;
    for (w, gaussian_nested, poisson_nested) in
        [(5, true, true), (6, true, false), (8, false, false)]
    {
        for (family, nested) in [
            (Family::Gaussian, gaussian_nested),
            (poisson, poisson_nested),
        ] {
            let want = if nested {
                (true, p)
            } else {
                (false, p * w as usize)
            };
            assert_eq!(reading(family, vec![], w), want, "{family:?}, W {w}");
        }
    }
    assert_eq!(reading(poisson, vec![1, 2, 3], 5), (false, p));
}

/// The grouping with the most random-effect columns (levels × (1 + slopes))
/// goes first: crossed a (5 levels), b (40) and s (12, with a slope: 24
/// columns). A Gaussian with `condvar` off takes b and the sparse kernel; a
/// Poisson model keeps only the readings on the structured layout, which
/// takes s; so does a Gaussian with `condvar` on, whose readings must stay on
/// the dense kernel. Without the slope b goes first for both; with a and b
/// both at 40 levels the declared primary a stays.
#[test]
fn most_columns_go_first() {
    use super::Solver::{NoZ, Sparse};
    let poisson = Family::Poisson {
        link: PoissonLink::Log,
    };
    // Row i meets a level `i % a_levels`, b `(i / a_levels) % 40` and s
    // `i % 12`: no grouping is nested in another.
    let ids_of = |a_levels: u32| {
        let n = 40 * a_levels * 12;
        GroupIds::new((0..n).map(|i| i % a_levels).collect())
            .extra((0..n).map(|i| (i / a_levels) % 40).collect())
            .extra((0..n).map(|i| i % 12).collect())
    };
    let model = |family: Family, s_slopes: Vec<u32>| {
        ModelSpec::mixed(
            family,
            ReStructure::intercept()
                .extra(Grouping::crossed())
                .extra(Grouping::crossed().slopes(s_slopes)),
        )
    };
    let ids = ids_of(5);

    let (sized, _, _) = super::spec_sized_from_ids(&model(Family::Gaussian, vec![1]), &ids, false);
    assert_eq!(sized.n_primary, 40);
    assert_eq!(super::classify_design(&sized, false), Sparse);

    for (family, condvar) in [(poisson, false), (Family::Gaussian, true)] {
        let (sized, _, _) = super::spec_sized_from_ids(&model(family, vec![1]), &ids, condvar);
        let ctx = format!("{family:?}, condvar {condvar}");
        assert_eq!(sized.n_primary, 12, "{ctx}");
        assert_eq!(sized.spec.re.as_ref().unwrap().slopes, vec![1], "{ctx}");
        assert_eq!(super::classify_design(&sized, condvar), NoZ, "{ctx}");
        if family == poisson {
            let g = crate::lmm::LmmGroupings::from_cluster_spec(&sized, &[1]);
            assert!(g.structured_extras_eligible());
        }
    }

    for family in [Family::Gaussian, poisson] {
        let (sized, _, perm) = super::spec_sized_from_ids(&model(family, vec![]), &ids, false);
        assert_eq!(sized.n_primary, 40, "{family:?}, no slope");
        assert!(!perm.is_identity());
        let ids = ids_of(40);
        let (_, sids, perm) = super::spec_sized_from_ids(&model(family, vec![]), &ids, false);
        assert!(perm.is_identity(), "{family:?}, a and b tied");
        assert!(matches!(sids, std::borrow::Cow::Borrowed(_)));
    }
}

/// Three-level ids, school ⊃ class ⊃ student (6 schools, 3 classes each, 4
/// students per class), all declared crossed: every pair is a nest, and the
/// two within K (class in school, student in class) compete. The kernel holds
/// the one whose parent has the most columns, student in class, and reads
/// school crossed: the input of the spelling that declares class primary,
/// school crossed and student nested, with one nested grouping as
/// `check_model_shape` requires.
#[test]
fn of_several_nests_the_parent_with_the_most_columns_keeps_its_nest() {
    let (mut school, mut class, mut student) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..2 {
        for s in 0..72u32 {
            school.push(s / 12);
            class.push(s / 4);
            student.push(s);
        }
    }
    let three = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept()
            .extra(Grouping::crossed())
            .extra(Grouping::crossed()),
    );
    let ids = GroupIds::new(school.clone())
        .extra(class.clone())
        .extra(student.clone());
    let (sized, sids, _) = super::spec_sized_from_ids(&three, &ids, false);
    let declared = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept()
            .extra(Grouping::crossed())
            .extra(Grouping::nested()),
    );
    let want_ids = GroupIds::new(class.clone())
        .extra(school)
        .extra(super::common::nested_padded_ids(&class, &student).0);
    assert_eq!(sized, super::sized_as_declared(&declared, &want_ids));
    assert_eq!(*sids, want_ids);
    assert_eq!(sized.extra_counts, vec![6, 4]);
    assert_eq!(check_model_shape(&sized.spec, 1), Ok(()));
}

/// The fit swaps the primary with the second extra here (it has the most
/// levels), so one block sits between the two swapped ones and every block
/// has its own width.
#[test]
fn swap_blocks_moves_blocks_of_unequal_width() {
    let model = ModelSpec::mixed(
        Family::Gaussian,
        crate::Re::intercept()
            .extra(Grouping::crossed())
            .extra(Grouping::crossed()),
    );
    let n = 12;
    let ids = GroupIds {
        primary: (0..n).map(|i| (i % 2) as u32).collect(),
        extra: vec![
            (0..n).map(|i| (i % 3) as u32).collect(),
            // Not `i % 4`, which is nested in `i % 2`.
            (0..n).map(|i| (i / 3) as u32).collect(),
        ],
    };
    let (_sized, _ids, perm) = super::spec_sized_from_ids(&model, &ids, true);
    let mut v = ["a0", "a1", "m0", "m1", "m2", "b0"];
    perm.swap_blocks(&mut v, |i| [2, 3, 1][i]);
    assert_eq!(v, ["b0", "m0", "m1", "m2", "a0", "a1"]);
    perm.swap_blocks(&mut v, |i| [1, 3, 2][i]);
    assert_eq!(v, ["a0", "a1", "m0", "m1", "m2", "b0"]);
    let mut empty: [f64; 0] = [];
    perm.swap_blocks(&mut empty, |i| [2, 3, 1][i]);
    assert!(empty.is_empty());
}

#[test]
fn fit_glmm_degenerate_width_never_panics() {
    let families = [
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        Family::Gamma {
            link: crate::GammaLink::Log,
        },
        Family::NegativeBinomial {
            link: NegBinomialLink::Log,
        },
    ];
    for family in families {
        // p == 0, in-envelope (no extra groupings).
        let model = ModelSpec {
            family,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![],
                extra_groupings: vec![],
            }),
        };
        let (n, p) = (4, 0);
        let ids = GroupIds {
            primary: vec![0, 1, 0, 1],
            extra: vec![],
        };
        let fit = fit_cold(
            &[],
            &vec![1.0f64; n],
            n,
            p,
            &model,
            &ids,
            &FitOptions::default(),
        );
        assert!(
            !fit.converged(),
            "{family:?} p=0 in-envelope: degenerate fit does not report converged"
        );

        // p == 0, over-envelope (7 crossed extras > MAX_EXTRA_GROUPINGS).
        let extra_groupings: Vec<Grouping> = (0..7)
            .map(|_| Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: vec![],
            })
            .collect();
        let model_over = SizedSpec {
            spec: ModelSpec {
                family,
                re: Some(ReStructure {
                    terms: Vec::new(),
                    slopes: vec![],
                    extra_groupings,
                }),
            },
            n_primary: 2,
            extra_counts: vec![2; 7],
            tail_fill: 0.0,
        };
        assert!(matches!(classify_design(&model_over, true), Solver::Sparse));
        let (n, p) = (8, 0);
        let ids = GroupIds {
            primary: vec![0; n],
            extra: vec![vec![0; n]; 7],
        };
        let fit = fit_cold(
            &[],
            &vec![1.0f64; n],
            n,
            p,
            &model_over.spec,
            &ids,
            &FitOptions::default(),
        );
        assert!(
            !fit.converged(),
            "{family:?} p=0 over-envelope: degenerate fit does not report converged"
        );

        // p == 1 with the one fixed column all zero.
        let n = 4;
        let ids = GroupIds {
            primary: vec![0, 1, 0, 1],
            extra: vec![],
        };
        let fit = fit_cold(
            &vec![0.0f64; n],
            &vec![1.0f64; n],
            n,
            1,
            &model,
            &ids,
            &FitOptions::default(),
        );
        assert!(
            !fit.converged(),
            "{family:?} all-zero column: degenerate fit does not report converged"
        );

        // n == p: four independent columns (lower-triangular ones) on four rows.
        let (n, p) = (4, 4);
        let x: Vec<f64> = (0..n * p)
            .map(|t| if t % p <= t / p { 1.0 } else { 0.0 })
            .collect();
        let fit = fit_cold(
            &x,
            &vec![1.0f64; n],
            n,
            p,
            &model,
            &ids,
            &FitOptions::default(),
        );
        assert!(
            !fit.converged() && fit.beta.iter().all(|b| b.is_nan()),
            "{family:?} n == p: degenerate fit is NaN and does not report converged"
        );
        assert_eq!(
            (fit.nobs, fit.objective),
            (n, Objective::Laplace),
            "{family:?} n == p"
        );
    }
}

/// Warm-path start-independence: on an LMM the MLE is start-independent, so a
/// warm fit from a perturbed `StartValues.theta` reaches the same β̂ as the cold
/// fit to optimizer tolerance — a good start shortens the path without moving the
/// MLE. n_theta=1 (intercept-only 6-cluster), so theta=[5.0] is
/// well off the THETA0 blind start.
///
/// Run once with a full β start and once from a θ-only start (`beta` empty —
/// the per-component cold marker the ports need for lme4's
/// `start = list(theta = …)`). The LMM ignores a β start anyway (β is solved
/// exactly given θ), so the empty row pins that an empty β is accepted rather
/// than faulting the entry assert, and that θ still threads through.
#[test]
fn fit_warm_start_reaches_cold_beta() {
    let (x, y, n, p) = lmm_hand_dataset();
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    };
    let ids = ids_from_sizing(&model, &Sizing::FixedClusters { n_clusters: 6 }, &[], n);
    let opts = FitOptions {
        se_for: SeFor::Only(vec![1, 2]),
        ..FitOptions::default()
    };
    let cold = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    for beta in [vec![0.0; p], vec![]] {
        let start = StartValues {
            beta,
            theta: vec![5.0],
            dispersion: None,
        };
        let warm = fit_warm_wo(&x, &y, n, p, &model, &ids, Some(&start), None, None, &opts);
        assert!(
            cold.converged() && warm.converged(),
            "both fits must converge (start beta {:?})",
            start.beta
        );
        // An ignored θ start would replay the cold search, eval for eval.
        assert_ne!(
            warm.n_eval, cold.n_eval,
            "the θ start must reach the search (start beta {:?})",
            start.beta
        );
        assert_within_se_own(
            &warm.beta[1..3],
            &cold.beta[1..3],
            &cold.se[1..3],
            &format!("β warm vs cold (start beta {:?})", start.beta),
        );
    }
}

/// Map raw cluster labels to dense 0-based ids (first-seen order) + the count.
pub(super) fn dense_ids(raw: &[u32]) -> (Vec<u32>, usize) {
    use std::collections::HashMap;
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut next = 0u32;
    let ids: Vec<u32> = raw
        .iter()
        .map(|&r| {
            *map.entry(r).or_insert_with(|| {
                let v = next;
                next += 1;
                v
            })
        })
        .collect();
    (ids, next as usize)
}

/// Map string factor labels to dense 0-based ids (first-seen order) + the count.
pub(super) fn dense_str(raw: &[String]) -> (Vec<u32>, usize) {
    use std::collections::HashMap;
    let mut map: HashMap<String, u32> = HashMap::new();
    let mut next = 0u32;
    let ids: Vec<u32> = raw
        .iter()
        .map(|r| {
            *map.entry(r.clone()).or_insert_with(|| {
                let v = next;
                next += 1;
                v
            })
        })
        .collect();
    (ids, next as usize)
}

/// In-envelope designs route NoZ (byte-identical fast path); over-envelope
/// route Sparse. The boundary is the cap edge.
#[test]
fn classify_routes_at_the_cap_edge() {
    // A scalar-intercept LMM (q_p=1, no extras) — deep in-envelope.
    let in_env = SizedSpec {
        spec: ModelSpec {
            family: Family::Gaussian,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![],
                extra_groupings: vec![],
            }),
        },
        n_primary: 10,
        extra_counts: vec![],
        tail_fill: 0.0,
    };
    assert!(matches!(
        super::classify_design(&in_env, true),
        super::Solver::NoZ
    ));

    // Exactly MAX_EXTRA_GROUPINGS intercept-only crossed groupings (24 crossed
    // levels, far under MAX_CROSSED_LEVELS): at the cap ⇒ NoZ.
    let at_cap_count = SizedSpec {
        spec: ModelSpec {
            family: Family::Gaussian,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![],
                extra_groupings: (0..crate::consts::MAX_EXTRA_GROUPINGS)
                    .map(|_| Grouping {
                        terms: Vec::new(),
                        relation: GroupingRelation::Crossed,
                        slopes: vec![],
                    })
                    .collect(),
            }),
        },
        n_primary: 10,
        extra_counts: vec![4],
        tail_fill: 0.0,
    };
    assert!(matches!(
        super::classify_design(&at_cap_count, true),
        super::Solver::NoZ
    ));
    // q_p = MAX_PRIMARY_Q exactly: at the cap ⇒ NoZ.
    let at_cap_q = SizedSpec {
        spec: ModelSpec {
            family: Family::Gaussian,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: (1..crate::consts::MAX_PRIMARY_Q as u32).collect(), // q_p = MAX_PRIMARY_Q
                extra_groupings: vec![],
            }),
        },
        n_primary: 10,
        extra_counts: vec![],
        tail_fill: 0.0,
    };
    assert!(matches!(
        super::classify_design(&at_cap_q, true),
        super::Solver::NoZ
    ));

    // MAX_EXTRA_GROUPINGS+1 crossed groupings — over-envelope ⇒ Sparse.
    let over = SizedSpec {
        spec: ModelSpec {
            family: Family::Gaussian,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![],
                extra_groupings: (0..(crate::consts::MAX_EXTRA_GROUPINGS + 1))
                    .map(|_| Grouping {
                        terms: Vec::new(),
                        relation: GroupingRelation::Crossed,
                        slopes: vec![],
                    })
                    .collect(),
            }),
        },
        n_primary: 10,
        extra_counts: vec![4],
        tail_fill: 0.0,
    };
    assert!(matches!(
        super::classify_design(&over, true),
        super::Solver::Sparse
    ));

    // Wide primary slope block past MAX_PRIMARY_Q ⇒ Sparse.
    let wide = SizedSpec {
        spec: ModelSpec {
            family: Family::Gaussian,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: (1..=crate::consts::MAX_PRIMARY_Q as u32).collect(), // q_p = 1 + MAX_PRIMARY_Q
                extra_groupings: vec![],
            }),
        },
        n_primary: 10,
        extra_counts: vec![],
        tail_fill: 0.0,
    };
    assert!(matches!(
        super::classify_design(&wide, true),
        super::Solver::Sparse
    ));
}

/// On a Gaussian with `condvar` on, a total `Crossed` level count past
/// MAX_CROSSED_LEVELS routes Sparse (the
/// dense tail is cubic in the SUM of crossed levels, so two half-cap
/// factors trip it together); at the cap exactly, intercept-only crossed
/// extras stay NoZ. Nested extras don't count toward the sum (they live in
/// the per-family elimination path, not the dense tail).
#[test]
fn classify_routes_many_crossed_levels_to_sparse() {
    let cap = crate::consts::MAX_CROSSED_LEVELS as u32;
    let spec = |extras: Vec<(Grouping, u32)>| SizedSpec {
        spec: ModelSpec {
            family: Family::Gaussian,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![],
                extra_groupings: extras.iter().map(|(g, _)| g.clone()).collect(),
            }),
        },
        n_primary: 10,
        extra_counts: extras.iter().map(|&(_, k)| k as usize).collect(),
        tail_fill: 0.0,
    };
    let crossed = |n_clusters: u32| {
        let g = Grouping {
            terms: Vec::new(),
            relation: GroupingRelation::Crossed,
            slopes: vec![],
        };
        (g, n_clusters)
    };
    // One factor over the cap ⇒ Sparse.
    let over = spec(vec![crossed(cap + 1)]);
    assert!(matches!(
        super::classify_design(&over, true),
        super::Solver::Sparse
    ));
    // Sum over factors trips the cap even when each is under it.
    let sum_over = spec(vec![crossed(cap / 2 + 1), crossed(cap / 2 + 1)]);
    assert!(matches!(
        super::classify_design(&sum_over, true),
        super::Solver::Sparse
    ));
    // Exactly at the cap ⇒ NoZ unchanged.
    let at_cap = spec(vec![crossed(cap)]);
    assert!(matches!(
        super::classify_design(&at_cap, true),
        super::Solver::NoZ
    ));
    // A many-level NESTED extra doesn't count toward the crossed sum.
    let nested = spec(vec![(
        Grouping {
            terms: Vec::new(),
            relation: GroupingRelation::NestedWithin,
            slopes: vec![],
        },
        cap + 1,
    )]);
    assert!(matches!(
        super::classify_design(&nested, true),
        super::Solver::NoZ
    ));
}

/// `(1 | g) + (1 | c)` for `family`, every grouping intercept-only and
/// crossed.
fn one_crossed_spec(family: Family) -> ModelSpec {
    ModelSpec {
        family,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: vec![],
            }],
        }),
    }
}

/// Ids of `(1 | g) + (1 | c)` with g at 1000 levels and c at `c_levels`:
/// g level `f` meets the `m` c levels `f·m .. f·m + m` (mod `c_levels`), with
/// 2 rows per pair met, so every family touches `m` of the `c_levels` tail
/// columns and the tail fill is `m(m+1) / (c_levels(c_levels+1))`.
pub(crate) fn rotating_crossed_ids(c_levels: u32, m: u32) -> GroupIds {
    let (mut g, mut c) = (Vec::new(), Vec::new());
    for f in 0..1000u32 {
        for j in 0..m {
            for _ in 0..2 {
                g.push(f);
                c.push((f * m + j) % c_levels);
            }
        }
    }
    GroupIds::new(g).extra(c)
}

/// [`rotating_crossed_ids`]'s design as `(1 | g) + (1 | c)` under `family`.
pub(crate) fn rotating_crossed_design(
    family: Family,
    c_levels: u32,
    m: u32,
) -> (ModelSpec, GroupIds) {
    (one_crossed_spec(family), rotating_crossed_ids(c_levels, m))
}

/// The tail fill counts, per family, the distinct (grouping, level) tail
/// columns its rows touch: g at 6 levels and c at 4, g level 0 meeting c
/// levels 0 and 1 and the others all four, gives `(3 + 5·10) / (6·10)`; a
/// second crossed grouping d at 2 levels that every g level meets gives
/// `e = 6`, `e_0 = 4`, `e_f = 6` otherwise.
#[test]
fn tail_fill_counts_each_familys_tail_columns() {
    let (mut g, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new());
    for f in 0..6u32 {
        for level in 0..if f == 0 { 2 } else { 4 } {
            for r in 0..2u32 {
                g.push(f);
                c.push(level);
                d.push(r);
            }
        }
    }
    let one = one_crossed_spec(Family::Gaussian);
    let ids = GroupIds::new(g.clone()).extra(c.clone());
    let (sized, _, perm) = super::spec_sized_from_ids(&one, &ids, false);
    assert!(perm.is_identity());
    assert_exact(&[sized.tail_fill], &[53.0 / 60.0], 1.0, "tail_fill");
    assert_eq!(
        super::sized_as_declared(&one, &ids).tail_fill,
        sized.tail_fill
    );

    let mut two = one.clone();
    let re = two.re.as_mut().unwrap();
    re.extra_groupings.push(re.extra_groupings[0].clone());
    let ids = GroupIds::new(g).extra(c).extra(d);
    let (sized, _, perm) = super::spec_sized_from_ids(&two, &ids, false);
    assert!(perm.is_identity());
    let want = (10.0 + 5.0 * 21.0) / (6.0 * 21.0);
    assert_exact(&[sized.tail_fill], &[want], 1.0, "tail_fill, two extras");
    assert_eq!(
        super::sized_as_declared(&two, &ids).tail_fill,
        sized.tail_fill
    );
}

/// A Gaussian picks its kernel by `condvar` and the tail: with `condvar` on,
/// dense up to `MAX_CROSSED_LEVELS`; with it off, dense up to
/// `DENSE_KERNEL_MAX_TAIL` crossed levels or from `DENSE_KERNEL_MIN_FILL` up,
/// sparse otherwise. A GLMM reads neither and stays dense.
#[test]
fn gaussian_kernel_reads_condvar_and_the_tail_fill() {
    use super::Solver::{NoZ, Sparse};
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    // (c levels, families' tail columns m, condvar off, condvar on).
    for (c_levels, m, off, on) in [
        (65, 1, Sparse, NoZ),
        (64, 1, NoZ, NoZ),
        // Fill 465/20100 ≈ 0.0231 and 435/20100 ≈ 0.0216.
        (200, 30, NoZ, NoZ),
        (200, 29, Sparse, NoZ),
    ] {
        let ctx = format!("c {c_levels}, m {m}");
        for (family, want_off, want_on) in [(Family::Gaussian, off, on), (binomial, NoZ, NoZ)] {
            let (model, ids) = rotating_crossed_design(family, c_levels, m);
            let (sized, _, perm) = super::spec_sized_from_ids(&model, &ids, false);
            assert!(perm.is_identity(), "{ctx}");
            assert_eq!(
                super::classify_design(&sized, false),
                want_off,
                "{ctx}, {family:?}"
            );
            assert_eq!(
                super::classify_design(&sized, true),
                want_on,
                "{ctx}, {family:?}"
            );
        }
    }
    // At `m = 1` g would nest in c, 2 children per parent, and fit nested.
    let (model, ids) = rotating_crossed_design(binomial, 600, 2);
    let (sized, _, perm) = super::spec_sized_from_ids(&model, &ids, false);
    assert!(perm.is_identity());
    assert_eq!(super::classify_design(&sized, false), NoZ);
    assert_eq!(super::classify_design(&sized, true), NoZ);
}

/// The dense-tail byte bound, at its edge: 1 GiB natively, 256 MiB on wasm32,
/// over `blocks` e × e f64 buffers. Through `classify_design`, a Gaussian with
/// `condvar` off holds 4 blocks with an intercept-only primary and 2 with a
/// primary slope, plus its `n_primary · w · e` couplings (w = 1 or 2, here
/// 10 primary levels), a GLMM 4. No data and no fit, so nothing large is
/// allocated.
#[test]
fn dense_tails_stop_at_the_byte_bound() {
    use super::dense_tail_fits;
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert!(dense_tail_fits(11_585, 1) && !dense_tail_fits(11_586, 1));
        assert!(dense_tail_fits(8_192, 2) && !dense_tail_fits(8_193, 2));
        assert!(dense_tail_fits(6_688, 3) && !dense_tail_fits(6_689, 3));
        assert!(dense_tail_fits(5_792, 4) && !dense_tail_fits(5_793, 4));
    }
    #[cfg(target_arch = "wasm32")]
    {
        assert!(dense_tail_fits(5_792, 1) && !dense_tail_fits(5_793, 1));
        assert!(dense_tail_fits(4_096, 2) && !dense_tail_fits(4_097, 2));
        assert!(dense_tail_fits(3_344, 3) && !dense_tail_fits(3_345, 3));
        assert!(dense_tail_fits(2_896, 4) && !dense_tail_fits(2_897, 4));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use super::Solver::{NoZ, Sparse};
        let sized = |family: Family, slope: bool, levels: usize| {
            let mut spec = one_crossed_spec(family);
            if slope {
                spec.re.as_mut().unwrap().slopes = vec![1];
            }
            SizedSpec {
                spec,
                n_primary: 10,
                extra_counts: vec![levels],
                tail_fill: 1.0,
            }
        };
        let binomial = Family::Binomial {
            link: BinomialLink::Logit,
        };
        for (family, slope, last) in [
            (Family::Gaussian, false, 5_791),
            (Family::Gaussian, true, 8_187),
            (binomial, false, 5_792),
        ] {
            let ctx = format!("{family:?}, slope {slope}");
            assert_eq!(
                super::classify_design(&sized(family, slope, last), false),
                NoZ,
                "{ctx}"
            );
            assert_eq!(
                super::classify_design(&sized(family, slope, last + 1), false),
                Sparse,
                "{ctx}"
            );
        }
    }
}

/// The measured q_g performance boundary for
/// Gaussian, and the only-implemented-route boundary for non-Gaussian: ANY
/// slope-carrying extra grouping routes Sparse. Gaussian intercept-only
/// extras (q_g = 1) stay NoZ (NoZ won 12–15× on the measured slice); the
/// dense NoZ GLMM kernel builds intercept-only extras exclusively, so for
/// non-Gaussian families Sparse is a correctness route, not a perf choice.
#[test]
fn classify_routes_slope_extras_to_sparse_all_families() {
    let spec = |family: Family, extra_slopes: Vec<u32>| SizedSpec {
        spec: ModelSpec {
            family,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![],
                extra_groupings: vec![Grouping {
                    terms: Vec::new(),
                    relation: GroupingRelation::Crossed,
                    slopes: extra_slopes,
                }],
            }),
        },
        n_primary: 10,
        extra_counts: vec![5],
        tail_fill: 0.0,
    };
    // Gaussian, slope-carrying extra (q_g = 2, in-envelope) ⇒ Sparse.
    let g_slope = spec(Family::Gaussian, vec![1]);
    assert!(matches!(
        super::classify_design(&g_slope, true),
        super::Solver::Sparse
    ));
    // Gaussian, intercept-only extra ⇒ NoZ.
    let g_int = spec(Family::Gaussian, vec![]);
    assert!(matches!(
        super::classify_design(&g_int, true),
        super::Solver::NoZ
    ));
    // Non-Gaussian, slope-carrying extra ⇒ Sparse (the only kernel that fits it).
    let p_slope = spec(
        Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        vec![1],
    );
    assert!(matches!(
        super::classify_design(&p_slope, true),
        super::Solver::Sparse
    ));
}

/// A primary random slope column past `p` is refused at the entry, before any
/// workspace is built — the RE-envelope caps above route a design to
/// `Solver::Sparse`, but the column has to name a real design column on
/// every route regardless of which solver it reaches.
#[test]
fn out_of_range_primary_slope_column_is_rejected() {
    let n = 4;
    let p = 2;
    let x = vec![0.0f64; n * p];
    let y = vec![0.0f64; n];
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![7],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds::new(vec![0, 0, 1, 1]);
    let e = refusal(
        &Data::new(&x, &y, n, p).ids(&ids),
        &model,
        &FitOptions::default(),
    );
    assert!(
        matches!(&e, FitError::Shape(m) if m.contains("primary slope column 7")),
        "{e:?}"
    );
}

/// An extra-grouping random slope column past `p` is refused the same way as
/// the primary one above.
#[test]
fn out_of_range_extra_slope_column_is_rejected() {
    let n = 4;
    let p = 2;
    let x = vec![0.0f64; n * p];
    let y = vec![0.0f64; n];
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: vec![7],
            }],
        }),
    };
    let ids = GroupIds::new(vec![0, 0, 1, 1]).extra(vec![0, 1, 0, 1]);
    let e = refusal(
        &Data::new(&x, &y, n, p).ids(&ids),
        &model,
        &FitOptions::default(),
    );
    assert!(
        matches!(&e, FitError::Shape(m) if m.contains("extra-grouping slope column 7")),
        "{e:?}"
    );
}

/// Each refusal of the random-effect-only columns (`Data::re_columns`): a slope
/// index past `p + s`, a column no slope reads, the wrong length and a
/// non-finite entry, each a `FitError::Shape` naming the index or the cell.
#[test]
fn re_columns_shape_errors() {
    let (n, p) = (4, 2);
    let x = vec![1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let y = vec![0.5, 1.0, 1.5, 2.0];
    let ids = GroupIds::new(vec![0, 0, 1, 1]);
    let model = |slopes: Vec<u32>| ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes,
            extra_groupings: vec![],
        }),
    };
    let z1 = vec![-1.0, 1.0, 1.0, -1.0];
    let z2 = vec![-1.0, 2.0, 1.0, 2.0, 1.0, 3.0, -1.0, 3.0];
    let mut z_nan = z1.clone();
    z_nan[2] = f64::NAN;
    let nan_text = format!(
        "re_columns must be finite with |re_columns| <= {MAX_DATA_ABS:e} (row 2, column 0, \
         value NaN; glmm::limits::MAX_DATA_ABS)"
    );
    let cases: [(&[f64], usize, Vec<u32>, &str); 4] = [
        (
            &z1,
            1,
            vec![3],
            "primary slope column 3 out of range (p=2, s=1)",
        ),
        (
            &z2,
            2,
            vec![2],
            "re_columns column 1 (slope index 3) is read by no random slope",
        ),
        (
            &z1[..3],
            1,
            vec![2],
            "re_columns must have n*s elements in row-major layout",
        ),
        (&z_nan, 1, vec![2], &nan_text),
    ];
    let mut refused = 0;
    for (z, s, slopes, want) in cases {
        let data = Data::new(&x, &y, n, p).ids(&ids).re_columns(z, s);
        let e = refusal(&data, &model(slopes), &FitOptions::default());
        assert!(matches!(&e, FitError::Shape(m) if m == want), "{e:?}");
        refused += 1;
    }
    assert_eq!(refused, 4);
}

/// A binomial-logit GLMM with a single intercept-only grouping (4
/// clusters) — the nagq tests below each override exactly the field that
/// trips their own check.
fn nagq_check_spec() -> ModelSpec {
    ModelSpec {
        family: Family::Binomial {
            link: BinomialLink::Logit,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    }
}

#[test]
fn nagq_even_rejected() {
    // nagq=4 is even, in range, on an otherwise legal model: only the parity check fires.
    let e = check_model_shape(&nagq_check_spec(), 4).unwrap_err();
    assert!(
        matches!(&e, FitError::OptionValue(m) if m.contains("must be 0 (automatic) or odd in 1..=")),
        "{e:?}"
    );
    // A message without a row: no field, and nothing to renumber.
    assert_eq!(e.row(), None);
    assert_eq!(e.message().text_with_row(9), e.to_string());
}

#[test]
fn nagq_above_max_rejected() {
    // nagq=27 is odd but past MAX_NAGQ (25).
    let e = check_model_shape(&nagq_check_spec(), 27).unwrap_err();
    assert!(
        matches!(&e, FitError::Envelope(m) if m.contains("nagq") && m.contains("25")),
        "{e:?}"
    );
}

/// Bit patterns of the fields a `nagq` that is ignored must leave unmoved:
/// β̂, the deviance and the notes.
fn nagq_fields(f: &Fit) -> (Vec<u64>, u64, String) {
    (
        f.beta.iter().map(|b| b.to_bits()).collect(),
        f.deviance.to_bits(),
        format!("{:?}", f.diagnostics.notes),
    )
}

/// `nagq > 1` on a model without random effects has no integral to
/// approximate: the fit runs at Laplace's answer, bit for bit, with no note.
#[test]
fn nagq_on_a_fixed_only_model_is_ignored() {
    let (x, _, mut model) = shape_check_fixture();
    model.family = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let y = vec![0.0, 1.0, 1.0, 0.0];
    let data = Data::new(&x, &y, 4, 1);
    let at = |nagq| {
        let opts = FitOptions {
            nagq,
            ..FitOptions::default()
        };
        crate::fit(&data, &model, &opts).unwrap_or_else(|e| panic!("nagq={nagq}: {e}"))
    };
    assert_eq!(nagq_fields(&at(3)), nagq_fields(&at(1)));
}

/// `nagq > 1` on a Gaussian mixed model is ignored the same way: its marginal
/// likelihood is exact, so the fit is the `nagq = 1` fit, bit for bit.
#[test]
fn nagq_on_a_gaussian_lmm_is_ignored() {
    let (x, y, n, p) = lmm_hand_dataset();
    let ids = GroupIds::new((0..n).map(|i| (i % 6) as u32).collect());
    let mut model = nagq_check_spec();
    model.family = Family::Gaussian;
    let data = Data::new(&x, &y, n, p).ids(&ids);
    let at = |nagq| {
        let opts = FitOptions {
            nagq,
            ..FitOptions::default()
        };
        crate::fit(&data, &model, &opts).unwrap_or_else(|e| panic!("nagq={nagq}: {e}"))
    };
    let (three, one) = (at(3), at(1));
    assert!(one.converged());
    assert_eq!(nagq_fields(&three), nagq_fields(&one));
}

/// The negative-binomial dispersion θ sits outside the integral (a
/// per-row constant in u), so the binomial/Poisson AGQ kernels serve NB.
#[test]
fn nagq_on_a_negative_binomial_glmm_is_accepted() {
    let mut model = nagq_check_spec();
    model.family = Family::NegativeBinomial {
        link: NegBinomialLink::Log,
    };
    assert_eq!(check_model_shape(&model, 3), Ok(()));
}

#[test]
fn nagq_over_the_q_cap_is_rejected() {
    let mut model = nagq_check_spec();
    // q_p = 4, past the temporary q_p<=3 cap.
    model.re.as_mut().unwrap().slopes = vec![0, 1, 2];
    let e = check_model_shape(&model, 3).unwrap_err();
    assert!(
        matches!(&e, FitError::Unsupported(m) if m.contains("exceeds the temporary")),
        "{e:?}"
    );
}

/// A slope index listed twice in one block, in the default block or inside one
/// term, and on the primary or an extra grouping, is refused: it would fit a
/// covariance block over two copies of one column.
#[test]
fn repeated_slope_index_is_refused() {
    let primary = crate::Re::intercept().slopes([1, 1]);
    let one_term = crate::Re::intercept().terms([crate::ReTerm::intercept().slopes([1, 1])]);
    let extra = crate::Re::intercept().extra(Grouping::crossed().slopes([2, 2]));
    for (re, want) in [
        (primary, "primary grouping: slope column 1 is repeated"),
        (one_term, "primary grouping: slope column 1 is repeated"),
        (extra, "extra grouping 0: slope column 2 is repeated"),
    ] {
        let e = check_model_shape(&ModelSpec::mixed(Family::Gaussian, re), 1).unwrap_err();
        assert!(matches!(e, FitError::Shape(_)), "{e:?}");
        assert_eq!(e.to_string(), want);
    }
}

/// The notes of the shared identification check on `f`, in order, as their
/// `Debug` text (`Note` has no `PartialEq`).
fn identification_notes_of(f: &Fit) -> Vec<String> {
    let kinds = f.diagnostics.notes.iter().filter(|n| {
        matches!(
            n,
            Note::SingleLevelGrouping { .. }
                | Note::RepeatedGrouping { .. }
                | Note::OneTrialPerLevel { .. }
                | Note::SlopeConstantWithinLevels { .. }
                | Note::SeparatedByGrouping { .. }
        )
    });
    kinds.map(|n| format!("{n:?}")).collect()
}

/// The matrix door notes each random-effect structure these data cannot
/// identify, and stays silent on the close shapes that are identified: a
/// slope constant within levels that takes enough distinct values, a block
/// without a random intercept, and two copies of one grouping that share no
/// random-effect column.
#[test]
fn matrix_door_notes_unidentified_random_effects() {
    let n = 24;
    let level = |i: usize| i / 4;
    let t = |i: usize| (i % 4) as f64;
    let x: Vec<f64> = (0..n).flat_map(|i| [1.0, t(i)]).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.5 * t(i) + 0.3 * ((level(i) * 7) % 5) as f64 + 0.1 * ((i * 3) % 7) as f64)
        .collect();
    let yb: Vec<f64> = (0..n).map(|i| f64::from(level(i) < 3)).collect();
    // Constant within levels: six distinct values, and two.
    let c: Vec<f64> = (0..n).map(|i| level(i) as f64).collect();
    let d: Vec<f64> = (0..n).map(|i| (level(i) % 2) as f64).collect();
    // ±1 per level: two values, but one square.
    let pm: Vec<f64> = d.iter().map(|v| 2.0 * v - 1.0).collect();
    let primary: Vec<u32> = (0..n).map(|i| level(i) as u32).collect();
    let relabelled: Vec<u32> = primary.iter().map(|&g| 5 - g).collect();
    let gaussian = Family::Gaussian;
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let crossed = crate::Re::intercept().extra(Grouping::crossed());
    let no_intercept = || crate::ReTerm::no_intercept();
    let cases = vec![
        (
            "one level",
            gaussian,
            crate::Re::intercept(),
            vec![vec![0; n]],
            None,
            vec![Note::SingleLevelGrouping { grouping: 0 }],
        ),
        (
            "one-level extra grouping",
            gaussian,
            crossed.clone(),
            vec![primary.clone(), vec![0; n]],
            None,
            vec![Note::SingleLevelGrouping { grouping: 1 }],
        ),
        (
            "relabelled copy",
            gaussian,
            crossed.clone(),
            vec![primary.clone(), relabelled.clone()],
            None,
            vec![Note::RepeatedGrouping {
                first: 0,
                second: 1,
            }],
        ),
        (
            "intercept column as a slope",
            gaussian,
            crate::Re::intercept().slopes([0]),
            vec![primary.clone()],
            None,
            vec![Note::SlopeConstantWithinLevels {
                grouping: 0,
                slopes: vec![0],
            }],
        ),
        (
            "intercept column as a slope, binomial, response constant within levels",
            binomial,
            crate::Re::intercept().slopes([0]),
            vec![primary.clone()],
            None,
            vec![
                Note::SlopeConstantWithinLevels {
                    grouping: 0,
                    slopes: vec![0],
                },
                Note::SeparatedByGrouping { grouping: 0 },
            ],
        ),
        (
            "intercept column as a slope, Poisson",
            Family::Poisson {
                link: PoissonLink::Log,
            },
            crate::Re::intercept().slopes([0]),
            vec![primary.clone()],
            None,
            vec![Note::SlopeConstantWithinLevels {
                grouping: 0,
                slopes: vec![0],
            }],
        ),
        (
            "constant slope with two values",
            gaussian,
            crate::Re::intercept().slopes([1, 2]),
            vec![primary.clone()],
            Some(&d[..]),
            vec![Note::SlopeConstantWithinLevels {
                grouping: 0,
                slopes: vec![1],
            }],
        ),
        (
            "response constant within levels",
            binomial,
            crate::Re::intercept(),
            vec![primary.clone()],
            None,
            vec![Note::SeparatedByGrouping { grouping: 0 }],
        ),
        (
            "response constant within one-row levels",
            binomial,
            crate::Re::intercept(),
            vec![(0..n as u32).collect()],
            None,
            vec![Note::OneTrialPerLevel { grouping: 0 }],
        ),
        (
            "binomial with two rows in one level",
            binomial,
            crate::Re::intercept(),
            vec![(0..n as u32)
                .map(|i| if i <= 11 { i } else { i - 1 })
                .collect()],
            None,
            vec![],
        ),
        (
            "Poisson with one row per level",
            Family::Poisson {
                link: PoissonLink::Log,
            },
            crate::Re::intercept(),
            vec![(0..n as u32).collect()],
            None,
            vec![],
        ),
        (
            "constant slope with six values",
            gaussian,
            crate::Re::intercept().slopes([1, 2]),
            vec![primary.clone()],
            Some(&c[..]),
            vec![],
        ),
        (
            "varying slope",
            gaussian,
            crate::Re::intercept().slopes([1]),
            vec![primary.clone()],
            None,
            vec![],
        ),
        (
            "constant slope without an intercept",
            gaussian,
            crate::Re::intercept().terms([no_intercept().slopes([2])]),
            vec![primary.clone()],
            Some(&c[..]),
            vec![],
        ),
        (
            "copy sharing no column",
            gaussian,
            crate::Re::intercept().extra(Grouping::crossed().terms([no_intercept().slopes([1])])),
            vec![primary.clone(), relabelled.clone()],
            None,
            vec![],
        ),
        (
            "uncorrelated slope of ±1",
            gaussian,
            crate::Re::intercept().slopes([2]).uncorrelated(),
            vec![primary.clone()],
            Some(&pm[..]),
            vec![Note::SlopeConstantWithinLevels {
                grouping: 0,
                slopes: vec![0],
            }],
        ),
        (
            "uncorrelated slope of 0 and 1",
            gaussian,
            crate::Re::intercept().slopes([2]).uncorrelated(),
            vec![primary.clone()],
            Some(&d[..]),
            vec![],
        ),
    ];
    assert_eq!(cases.len(), 17);
    for (what, family, re, groups, z, want) in cases {
        let ids = GroupIds {
            primary: groups[0].clone(),
            extra: groups[1..].to_vec(),
        };
        let resp = if family == gaussian { &y } else { &yb };
        let mut data = Data::new(&x, resp, n, 2).ids(&ids);
        if let Some(z) = z {
            data = data.re_columns(z, 1);
        }
        let f = crate::fit(&data, &ModelSpec::mixed(family, re), &FitOptions::default())
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let want: Vec<String> = want.iter().map(|n| format!("{n:?}")).collect();
        assert_eq!(identification_notes_of(&f), want, "{what}");
    }
}

/// `OneTrialPerLevel` counts a level's trials as its summed weights, not its
/// rows: one row of five trials per level is identified, one 0/1 row of
/// weight 1 per level is not, and the same holds under adaptive quadrature.
#[test]
fn one_trial_per_level_counts_trials_not_rows() {
    let n = 24;
    let x: Vec<f64> = (0..n).flat_map(|i| [1.0, (i % 4) as f64]).collect();
    let ids = GroupIds {
        primary: (0..n as u32).collect(),
        extra: vec![],
    };
    let spec = ModelSpec::mixed(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        crate::Re::intercept(),
    );
    let fit = |y: &[f64], w: &[f64], opts: &FitOptions| {
        let data = Data::new(&x, y, n, 2).ids(&ids).weights(w);
        crate::fit(&data, &spec, opts).unwrap()
    };
    let laplace = FitOptions::default();
    let proportions: Vec<f64> = (0..n).map(|i| (i % 3) as f64 / 5.0).collect();
    assert_eq!(
        identification_notes_of(&fit(&proportions, &vec![5.0; n], &laplace)),
        Vec::<String>::new()
    );
    let binary: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
    let one_trial = vec![format!("{:?}", Note::OneTrialPerLevel { grouping: 0 })];
    assert_eq!(
        identification_notes_of(&fit(&binary, &vec![1.0; n], &laplace)),
        one_trial
    );
    let agq = fit(
        &binary,
        &vec![1.0; n],
        &FitOptions {
            nagq: 7,
            ..FitOptions::default()
        },
    );
    assert_eq!(agq.objective(), Objective::Agq { nodes: 7 });
    assert_eq!(identification_notes_of(&agq), one_trial);
}

/// The matrix door runs lme4's `check.nobs.vs.nRE` per term: one row per
/// level is noted on a Gaussian model (`n == count`) and not on a Poisson one
/// (`n < count` only); `(1 + x | g)` on two rows per level counts two columns,
/// and `(1 + x || g)` there counts one per term, so it passes.
#[test]
fn matrix_door_notes_few_rows_for_random_effects() {
    let n = 24;
    let x: Vec<f64> = (0..n).flat_map(|i| [1.0, (i % 2) as f64]).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i * 5) % 7) as f64).collect();
    let few_rows = |family, re: crate::Re, rows_per_level: usize| -> Vec<String> {
        let ids = GroupIds {
            primary: (0..n).map(|i| (i / rows_per_level) as u32).collect(),
            extra: vec![],
        };
        let data = Data::new(&x, &y, n, 2).ids(&ids);
        let f = crate::fit(&data, &ModelSpec::mixed(family, re), &FitOptions::default()).unwrap();
        (f.diagnostics.notes.iter())
            .filter(|n| matches!(n, Note::FewRowsForRandomEffects { .. }))
            .map(|n| format!("{n:?}"))
            .collect()
    };
    let note = |terms: &str, random_effects| {
        vec![format!(
            "{:?}",
            Note::FewRowsForRandomEffects {
                terms: terms.to_string(),
                grouping: "grouping 0".to_string(),
                random_effects,
                rows: 24,
            }
        )]
    };
    let poisson = Family::Poisson {
        link: PoissonLink::Log,
    };
    let gaussian = Family::Gaussian;
    assert_eq!(few_rows(gaussian, crate::Re::intercept(), 1), note("1", 24));
    assert!(few_rows(poisson, crate::Re::intercept(), 1).is_empty());
    assert!(few_rows(gaussian, crate::Re::intercept(), 2).is_empty());
    let slope = crate::Re::intercept().slopes([1]);
    assert_eq!(
        few_rows(gaussian, slope.clone(), 2),
        note("1 + column 1", 24)
    );
    assert!(few_rows(gaussian, slope.uncorrelated(), 2).is_empty());
}

/// A binomial response constant over all rows is constant within every level
/// too, but that is the constant-response case, not separation through the
/// grouping: no `SeparatedByGrouping`.
#[test]
fn a_constant_binomial_response_is_not_separated_by_grouping() {
    let n = 24;
    let x: Vec<f64> = (0..n).flat_map(|i| [1.0, (i % 4) as f64]).collect();
    let ids = GroupIds {
        primary: (0..n).map(|i| (i / 4) as u32).collect(),
        extra: vec![],
    };
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    for value in [0.0, 1.0] {
        let y = vec![value; n];
        let data = Data::new(&x, &y, n, 2).ids(&ids);
        let f = crate::fit(
            &data,
            &ModelSpec::mixed(binomial, crate::Re::intercept()),
            &FitOptions::default(),
        )
        .unwrap();
        assert!(identification_notes_of(&f).is_empty(), "y = {value}");
    }
}

/// The note comes from the check on the reduced design: a model whose only
/// fixed column is all zero drops it, fails at `p = 0`, and still names the
/// repeated grouping.
#[test]
fn identification_note_survives_a_failed_fit() {
    let n = 24;
    let x = vec![0.0; n];
    let y: Vec<f64> = (0..n).map(|i| f64::from((i * 5) % 3 == 0)).collect();
    let ids = GroupIds {
        primary: (0..n).map(|i| (i / 4) as u32).collect(),
        extra: vec![(0..n).map(|i| 5 - (i / 4) as u32).collect()],
    };
    let spec = ModelSpec::mixed(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        crate::Re::intercept().extra(Grouping::crossed()),
    );
    let data = Data::new(&x, &y, n, 1).ids(&ids);
    let f = crate::fit(&data, &spec, &FitOptions::default()).unwrap();
    assert!(!f.converged());
    assert!(
        f.diagnostics.notes.iter().any(|n| matches!(
            n,
            Note::RepeatedGrouping {
                first: 0,
                second: 1
            }
        )),
        "{:?}",
        f.diagnostics.notes
    );
}

/// A Gaussian LMM whose ML likelihood keeps rising as the group variance
/// grows (12 weighted rows, 10 groups of one or two rows) has no finite
/// maximum, so its fit must not end converged with no note.
#[test]
#[ignore = "an LMM whose ML likelihood rises without bound in the group variance stops at an interior point, converged, with no note"]
fn a_gaussian_lmm_without_a_finite_ml_maximum_is_not_silent() {
    let y = [
        5.653009808417115,
        -0.6536440004991728,
        1.9879421871004077,
        -3.9836886561645226,
        -0.6875399167378251,
        11.645612063593296,
        7.1882985336482665,
        2.848061165203353,
        3.348582763064386,
        1.5108602793216335,
        7.918580314956953,
        1.9331210316515386,
    ];
    let x2 = [
        -0.4356478163840148,
        -0.4199319819677705,
        -1.1127910745219936,
        -0.11190375416332736,
        -1.7756632204478608,
        0.6935337245392426,
        -1.4036148527186703,
        1.7575240001334855,
        1.4802124262699394,
        -1.9162129934087428,
        0.6445879145103244,
        -0.26270439033653414,
    ];
    let w = [
        0.9070619365279919,
        0.4087594069392292,
        2.2295003983900763,
        1.4912237973743012,
        2.108672032852572,
        1.9559309203185207,
        0.3702055456220765,
        1.6837738960354316,
        1.0380694391022025,
        2.144138211382625,
        1.4868912214648211,
        2.799029387373056,
    ];
    let x: Vec<f64> = (0..12)
        .flat_map(|i| [1.0, x2[i], f64::from(i == 7 || i == 8)])
        .collect();
    let ids = GroupIds {
        primary: vec![0, 1, 2, 3, 4, 5, 6, 3, 7, 7, 8, 9],
        extra: vec![],
    };
    let f = crate::fit(
        &Data::new(&x, &y, 12, 3).ids(&ids).weights(&w),
        &ModelSpec::mixed(Family::Gaussian, crate::Re::intercept()),
        &FitOptions {
            reml: Some(false),
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(
        !f.converged() || !f.diagnostics.notes.is_empty(),
        "converged with no note: loglik {}, varcorr {:?}, notes {:?}",
        f.loglik,
        f.varcorr,
        f.diagnostics.notes
    );
}

/// Tier-0 short-circuit: a fixed-only
/// fit (no random effects, no θ to search) must run the direct GLM/OLS path and
/// enter the BOBYQA search ZERO times. `fit_cold`'s `(family, None)` dispatch arms
/// route straight to `fit_ols_prebuilt`/`fit_glm`/`fit_glm_nb`, each of which hard-sets
/// `n_eval: 0`; this pins that invariant end-to-end (through the whole cold path,
/// not just `classify_design`) across every wired fixed-only family, so a future
/// change that accidentally sent a no-Z model through the optimizer would trip it.
/// NB's outer θ↔β alternation is a golden-section search, not BOBYQA — it also
/// leaves `n_eval` at the inner IRLS 0.
#[test]
fn fixed_only_fit_runs_zero_bobyqa_evals() {
    let n = 24;
    let p = 2;
    let mut st = 3u64;
    let mut x = vec![0.0f64; n * p];
    let mut xv = vec![0.0f64; n];
    for i in 0..n {
        let x1 = lcg(&mut st);
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        xv[i] = x1;
    }
    // Per-family responses in each family's valid range so the direct fit is a
    // real convergent fit, not a degenerate one — the n_eval==0 invariant holds
    // regardless, but a healthy fit makes the guard exercise the live path.
    let families: [(Family, Vec<f64>); 5] = [
        (
            Family::Gaussian,
            (0..n).map(|i| 0.5 + 0.4 * xv[i]).collect(),
        ),
        (
            Family::Binomial {
                link: BinomialLink::Logit,
            },
            (0..n).map(|i| f64::from(u32::from(xv[i] > 0.0))).collect(),
        ),
        (
            Family::Poisson {
                link: crate::PoissonLink::Log,
            },
            (0..n).map(|i| f64::from(1 + (i % 4) as u32)).collect(),
        ),
        (
            Family::Gamma {
                link: crate::GammaLink::Log,
            },
            (0..n).map(|i| 1.0 + 0.5 * (xv[i] + 1.0)).collect(),
        ),
        (
            Family::NegativeBinomial {
                link: NegBinomialLink::Log,
            },
            (0..n).map(|i| f64::from(1 + (i % 4) as u32)).collect(),
        ),
    ];
    for (family, y) in families {
        let model = ModelSpec { family, re: None };
        let f = fit_cold(
            &x,
            &y,
            n,
            p,
            &model,
            &GroupIds::default(),
            &FitOptions {
                se_for: SeFor::Only(vec![0, 1]),
                ..FitOptions::default()
            },
        );
        assert_eq!(
            f.n_eval, 0,
            "{family:?} fixed-only fit must enter BOBYQA zero times"
        );
    }
}

// ---------------------------------------------------------------------------
// `Fit::vcov` — gating tests for the `targets`-subset carve-out.
// ---------------------------------------------------------------------------

/// `ranef(g)` slices the stored modes per grouping: the blocks concatenate to
/// the stored vector bit for bit, on a nested grouping whose padded slots are
/// part of its block, on a block without a random intercept (whose hidden
/// intercept `n_re` does not count) and on two groupings of different `q`;
/// `condvar(g)` does the same with its `q(q+1)/2` values per level, and is
/// empty on a fit that did not ask for them. On a fit that did not converge
/// the modes are empty while the level counts are not, and `ranef(g)` does
/// not panic.
#[test]
fn ranef_blocks_partition_the_stored_modes() {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let gaussian = |re: ReStructure| ModelSpec {
        family: Family::Gaussian,
        re: Some(re),
    };
    // (1 | a) + (1 | a:b): four parents, the last with two children where the
    // others have three, so the child block is padded to 4 · 3 slots.
    let mut st = 11u64;
    let (mut x, mut y, mut a, mut b) = (vec![], vec![], vec![], vec![]);
    let mut child = 0u32;
    for parent in 0..4u32 {
        let u = 0.8 * lcg(&mut st);
        for _ in 0..if parent == 3 { 2 } else { 3 } {
            let v = 0.5 * lcg(&mut st);
            for _ in 0..4 {
                let t = lcg(&mut st);
                x.extend([1.0, t]);
                y.push(1.0 + 0.5 * t + u + v + 0.3 * lcg(&mut st));
                a.push(parent);
                b.push(child);
            }
            child += 1;
        }
    }
    let nested_fit = fit_cold(
        &x,
        &y,
        y.len(),
        2,
        &gaussian(ReStructure::intercept().extra(Grouping::nested())),
        &GroupIds {
            primary: a,
            extra: vec![b],
        },
        &FitOptions::default(),
    );
    assert_eq!(
        nested_fit.ranef_levels(),
        &[4, 12],
        "the child block is padded"
    );
    // (0 + x | g): eight groups of six rows, a random slope and no intercept.
    let (mut x, mut y, mut g) = (vec![], vec![], vec![]);
    for grp in 0..8u32 {
        let s = 0.6 * lcg(&mut st);
        for _ in 0..6 {
            let t = lcg(&mut st);
            x.extend([1.0, t]);
            y.push(0.2 + (0.5 + s) * t + 0.3 * lcg(&mut st));
            g.push(grp);
        }
    }
    let no_intercept_fit = fit_cold(
        &x,
        &y,
        y.len(),
        2,
        &gaussian(ReStructure::intercept().terms([crate::ReTerm::no_intercept().slopes([1])])),
        &GroupIds {
            primary: g,
            extra: vec![],
        },
        &FitOptions::default(),
    );
    assert_eq!(no_intercept_fit.n_re(0), 1);
    // (1 + x | a) + (1 | b), crossed: groupings of q = 2 and q = 1, so where a
    // block starts depends on the other grouping's width. Fitted with the
    // conditional covariances, and once without them.
    let w: Vec<f64> = (0..5).map(|_| 0.5 * lcg(&mut st)).collect();
    let (mut x, mut y, mut a, mut b) = (vec![], vec![], vec![], vec![]);
    for grp in 0..8u32 {
        let (u, s) = (0.8 * lcg(&mut st), 0.4 * lcg(&mut st));
        for k in 0..6u32 {
            let t = lcg(&mut st);
            let item = (grp + k) % 5;
            x.extend([1.0, t]);
            y.push(1.0 + (0.5 + s) * t + u + w[item as usize] + 0.3 * lcg(&mut st));
            a.push(grp);
            b.push(item);
        }
    }
    let mixed_spec = gaussian(
        ReStructure::intercept()
            .slopes([1])
            .extra(Grouping::crossed()),
    );
    let mixed_ids = GroupIds {
        primary: a,
        extra: vec![b],
    };
    let fit_mixed = |condvar: bool| {
        let opts = FitOptions {
            condvar,
            ..FitOptions::default()
        };
        fit_cold(&x, &y, y.len(), 2, &mixed_spec, &mixed_ids, &opts)
    };
    let mixed_q_fit = fit_mixed(true);
    assert_eq!((mixed_q_fit.n_re(0), mixed_q_fit.n_re(1)), (2, 1));
    for f in [&nested_fit, &no_intercept_fit, &mixed_q_fit] {
        assert!(f.converged() && !f.ranef.is_empty() && f.ranef.iter().all(|v| v.is_finite()));
        let joined: Vec<f64> = (0..f.n_groupings())
            .flat_map(|g| f.ranef(g).to_vec())
            .collect();
        assert_eq!(bits(&joined), bits(&f.ranef));
    }
    // The padded child slot (parent 3, within-parent 2) holds a zero mode.
    assert_eq!(nested_fit.ranef(1)[3 * 3 + 2], 0.0);
    // The conditional covariances partition the same way, `q(q+1)/2` values
    // per level.
    assert!(!mixed_q_fit.condvar.is_empty());
    let joined: Vec<f64> = (0..mixed_q_fit.n_groupings())
        .flat_map(|g| mixed_q_fit.condvar(g).to_vec())
        .collect();
    assert_eq!(bits(&joined), bits(&mixed_q_fit.condvar));
    // Not asked for: `condvar(g)` is empty where `ranef(g)` is not.
    let no_condvar_fit = fit_mixed(false);
    assert_eq!(no_condvar_fit.n_groupings(), 2);
    for g in 0..2 {
        assert!(no_condvar_fit.condvar(g).is_empty() && !no_condvar_fit.ranef(g).is_empty());
    }

    // A max_fun-capped mixed fit: a finite endpoint that did not converge.
    let (x, y, n, p) = lmm_hand_dataset();
    let ids = GroupIds {
        primary: (0..n).map(|i| (i % 6) as u32).collect(),
        extra: vec![],
    };
    let model = gaussian(ReStructure::intercept());
    let opts = FitOptions::default();
    let mut ws = super::core::build_workspace(&model, &ids, n, p, &opts);
    {
        let (lmm, _, _) = ws.lmm_parts().expect("a Gaussian mixed workspace");
        let mut config = bobyqa::Config::new(1);
        config.max_fun = 5;
        lmm.solver = bobyqa::Bobyqa::new(1, config).expect("legal minimal config");
    }
    let data = Data::new(&x, &y, n, p);
    let unconverged_fit = super::core::fit_on(&mut ws, &data, None, &opts)
        .unwrap()
        .into_fit(&data, &model, &opts);
    assert!(!unconverged_fit.converged());
    assert!(unconverged_fit.n_groupings() > 0);
    for g in 0..unconverged_fit.n_groupings() {
        assert_eq!(
            unconverged_fit.ranef(g).len(),
            unconverged_fit.ranef_levels()[g] * unconverged_fit.n_re(g)
        );
        assert!(unconverged_fit.ranef(g).iter().all(|v| v.is_nan()));
        assert!(unconverged_fit.ranef_levels()[g] > 0);
    }
}

/// `vcov` must be a symmetric p×p whose diagonal IS `se²`, on every estimator
/// path — no path may report a finite `se[j]` next to a
/// NaN diagonal entry `(j, j)` of `vcov`. Covers OLS / GLM / LMM / GLMM (both `WaldSe` arms), since
/// each sources `vcov` from a different matrix.
fn assert_vcov_agrees_with_se(fit: &Fit, p: usize, ctx: &str) {
    assert_eq!(fit.vcov().len(), p * p, "{ctx}: vcov is not p×p");
    for j in 0..p {
        if fit.se[j].is_finite() {
            assert!(
                fit.vcov()[j * p + j].is_finite(),
                "{ctx}: finite se[{j}] alongside NaN vcov[{j}][{j}]"
            );
            assert_exact(
                &[fit.vcov()[j * p + j]],
                &[fit.se[j] * fit.se[j]],
                1.0,
                &format!("{ctx}: vcov[{j}][{j}] vs se[{j}]²"),
            );
        }
    }
    for i in 0..p {
        for j in 0..p {
            if fit.vcov()[i * p + j].is_finite() || fit.vcov()[j * p + i].is_finite() {
                assert_eq!(
                    fit.vcov()[i * p + j],
                    fit.vcov()[j * p + i],
                    "{ctx}: vcov not symmetric"
                );
            }
        }
    }
}

#[test]
fn vcov_diagonal_is_se_squared_on_every_path() {
    let (x, y, n, p) = lmm_hand_dataset();
    let all: Vec<u32> = (0..p as u32).collect();
    let opts = FitOptions {
        se_for: SeFor::Only(all.clone()),
        ..FitOptions::default()
    };

    // OLS — Gaussian, no RE.
    let ols = fit_cold(
        &x,
        &y,
        n,
        p,
        &ModelSpec {
            family: Family::Gaussian,
            re: None,
        },
        &GroupIds::default(),
        &opts,
    );
    assert!(ols.converged());
    assert_vcov_agrees_with_se(&ols, p, "ols");

    // LMM — Gaussian, 6 clusters.
    let ids = GroupIds {
        primary: (0..n).map(|i| (i % 6) as u32).collect(),
        extra: vec![],
    };
    let lmm_model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    };
    let lmm = fit_cold(&x, &y, n, p, &lmm_model, &ids, &opts);
    assert!(lmm.converged());
    assert_vcov_agrees_with_se(&lmm, p, "lmm");

    // GLM / GLMM — Bernoulli response off the same design.
    let yb: Vec<f64> = y.iter().map(|&v| f64::from(v > 0.5)).collect();
    let binom = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let glm = fit_cold(
        &x,
        &yb,
        n,
        p,
        &ModelSpec {
            family: binom,
            re: None,
        },
        &GroupIds::default(),
        &opts,
    );
    assert!(glm.converged());
    assert_vcov_agrees_with_se(&glm, p, "glm");

    // GLMM on both SE arms — each sources vcov from a different matrix
    // (FD-Hessian β block vs Schur inverse).
    for wald_se in [WaldSe::Hessian, WaldSe::Rx] {
        let glmm = fit_cold(
            &x,
            &yb,
            n,
            p,
            &ModelSpec {
                family: binom,
                re: Some(ReStructure {
                    terms: Vec::new(),
                    slopes: vec![],
                    extra_groupings: vec![],
                }),
            },
            &ids,
            &FitOptions {
                se_for: SeFor::Only(all.clone()),
                wald_se,
                ..FitOptions::default()
            },
        );
        assert!(glmm.converged(), "glmm {wald_se:?} did not converge");
        assert_vcov_agrees_with_se(&glmm, p, &format!("glmm {wald_se:?}"));
    }
}

/// The sanctioned `targets=` carve-out (gate 2's one exception): under a target
/// subset, `vcov` is finite exactly on the target block and NaN outside it —
/// never a finite `se` next to a NaN variance, and never a fabricated
/// covariance for a coefficient whose variance was never computed.
#[test]
fn vcov_is_nan_outside_the_target_block() {
    let (x, y, n, p) = lmm_hand_dataset();
    let fit = fit_cold(
        &x,
        &y,
        n,
        p,
        &ModelSpec {
            family: Family::Gaussian,
            re: None,
        },
        &GroupIds::default(),
        &FitOptions {
            se_for: SeFor::Only(vec![2]), // only the last predictor
            ..FitOptions::default()
        },
    );
    assert!(fit.converged());
    assert!(fit.se[2].is_finite() && fit.vcov()[2 * p + 2].is_finite());
    assert!(fit.se[0].is_nan() && fit.se[1].is_nan());
    for j in [0usize, 1] {
        for i in 0..p {
            assert!(
                fit.vcov()[i * p + j].is_nan() && fit.vcov()[j * p + i].is_nan(),
                "vcov must be NaN outside the target block at ({i},{j})"
            );
        }
    }
    assert_vcov_agrees_with_se(&fit, p, "targets subset");

    // The GLMM's workspace covariance holds every column pair (the loop tier's
    // contrasts read it); the stable `vcov` still masks it to the targets.
    let yb: Vec<f64> = y.iter().map(|&v| f64::from(v > 0.5)).collect();
    let ids = GroupIds {
        primary: (0..n).map(|i| (i % 6) as u32).collect(),
        extra: vec![],
    };
    for wald_se in [WaldSe::Hessian, WaldSe::Rx] {
        let glmm = fit_cold(
            &x,
            &yb,
            n,
            p,
            &ModelSpec {
                family: Family::Binomial {
                    link: BinomialLink::Logit,
                },
                re: Some(ReStructure {
                    terms: Vec::new(),
                    slopes: vec![],
                    extra_groupings: vec![],
                }),
            },
            &ids,
            &FitOptions {
                se_for: SeFor::Only(vec![2]),
                wald_se,
                ..FitOptions::default()
            },
        );
        assert!(glmm.converged(), "glmm {wald_se:?} did not converge");
        assert!(glmm.vcov()[2 * p + 2].is_finite(), "glmm {wald_se:?}");
        for j in [0usize, 1] {
            for i in 0..p {
                assert!(
                    glmm.vcov()[i * p + j].is_nan() && glmm.vcov()[j * p + i].is_nan(),
                    "glmm {wald_se:?}: vcov must be NaN outside the target block at ({i},{j})"
                );
            }
        }
        assert_vcov_agrees_with_se(&glmm, p, &format!("glmm {wald_se:?} targets subset"));
    }
}

// ---------------------------------------------------------------------------
// The public `Diagnostics` surface: its fields and the notes channel.
// ---------------------------------------------------------------------------

/// `Boundary` at both ends of the range the dense LMM route can report:
/// the deterministic τ̂=0 pin fixture (`fit_lmm_weighted_boundary_matches_wls`'s
/// design, same construction) lands `AtBoundary`, lmm_hand_dataset() with `i % 6` grouping lands `Interior`.
/// Also pins the one place `singular` and `boundary` are NOT interchangeable —
/// `singular` additionally carries the post-hoc negligible-component check.
#[test]
fn diagnostics_boundary_reports_both_ends() {
    let n = 48usize;
    let n_clusters = 6usize;
    let mut st = 7u64;
    let mut x = vec![0.0f64; n * 2];
    let mut y = vec![0.0f64; n];
    let mut ids = vec![0u32; n];
    for i in 0..n {
        ids[i] = (i % n_clusters) as u32;
        let x1 = lcg(&mut st);
        x[i * 2] = 1.0;
        x[i * 2 + 1] = x1;
        // ±0.8 cancels exactly per cluster ⇒ the between-cluster variance MLE
        // is 0 and the optimizer pins it there.
        let e = if (i / n_clusters) % 2 == 0 { 0.8 } else { -0.8 };
        y[i] = 0.5 + 0.4 * x1 + e;
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    let pinned = fit_cold(
        &x,
        &y,
        n,
        2,
        &model,
        &GroupIds {
            primary: ids,
            extra: vec![],
        },
        &opts,
    );
    assert!(pinned.converged(), "a boundary fit still converges");
    assert_eq!(pinned.diagnostics.boundary, Boundary::AtBoundary);
    assert!(pinned.singular());
    assert_eq!(
        pinned.tau2,
        vec![0.0],
        "pin must be exact 0.0, not merely small"
    );
    assert!(pinned.beta[1].is_finite());

    let (xs, ys, ns, ps) = lmm_hand_dataset();
    let ids_s: Vec<u32> = (0..ns).map(|i| (i % 6) as u32).collect();
    let interior = fit_cold(
        &xs,
        &ys,
        ns,
        ps,
        &ModelSpec {
            family: Family::Gaussian,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![],
                extra_groupings: vec![],
            }),
        },
        &GroupIds {
            primary: ids_s,
            extra: vec![],
        },
        &FitOptions {
            se_for: SeFor::Only((0..ps as u32).collect()),
            ..FitOptions::default()
        },
    );
    assert!(interior.converged());
    assert_eq!(interior.diagnostics.boundary, Boundary::Interior);
    assert!(
        !interior.diagnostics.pinned.iter().flatten().any(|&b| b),
        "nothing pinned"
    );
}

/// `pinned[g][i]` must pair with `stddev_corr(g).0[i]` — the whole point of the
/// alignment. Asserted on the one shape where a wrong
/// mapping is VISIBLE — a q=2 primary block where the SLOPE component pins and
/// the intercept stays interior, so swapping the two bits (or reading the vech
/// off-diagonal as a component) flips the assertion.
///
/// The design: x1 is a within-cluster antithetic ±1 pattern carrying a real
/// fixed slope but no cluster-varying one, and the ±0.8 period-4 residual is
/// in quadrature against it, so every cluster has Σresid = 0 and Σx1·resid = 0
/// exactly. The planted u₀ keeps the intercept component off the boundary, and
/// the quadrature keeps σ̂² positive: a residual collinear with x1 instead
/// sends σ̂² to 0 and the intercept θ to the box bound.
#[test]
fn diagnostics_pinned_aligns_with_varcorr_blocks() {
    let (nc, per) = (16usize, 16usize);
    let n = nc * per;
    let mut st = 5u64;
    let u0: Vec<f64> = (0..nc).map(|_| 0.6 * lcg(&mut st)).collect();
    let mut x = vec![0.0f64; n * 2];
    let mut y = vec![0.0f64; n];
    let mut ids = vec![0u32; n];
    for (c, &uc) in u0.iter().enumerate() {
        for k in 0..per {
            let i = c * per + k;
            ids[i] = c as u32;
            let x1 = if k % 2 == 0 { 1.0 } else { -1.0 };
            let e = if (k / 2) % 2 == 0 { 0.8 } else { -0.8 };
            x[i * 2] = 1.0;
            x[i * 2 + 1] = x1;
            y[i] = 0.5 + 0.4 * x1 + uc + e;
        }
    }
    let fit = fit_cold(
        &x,
        &y,
        n,
        2,
        &ModelSpec {
            family: Family::Gaussian,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![1],
                extra_groupings: vec![],
            }),
        },
        &GroupIds {
            primary: ids,
            extra: vec![],
        },
        &FitOptions {
            se_for: SeFor::Only(vec![0, 1]),
            ..FitOptions::default()
        },
    );
    assert!(fit.converged());
    assert_eq!(fit.diagnostics.pinned.len(), fit.varcorr.len());
    let (sd, _) = fit.stddev_corr(0);
    assert_eq!(fit.diagnostics.pinned[0].len(), sd.len());
    assert_eq!(
        fit.diagnostics.pinned[0],
        vec![false, true],
        "the SLOPE component is the pinned one; stddev {sd:?}"
    );
    // The pairing, stated as the invariant rather than as two literals: the
    // pinned slot's stddev collapses and the unpinned one's does not.
    //
    // NOT exactly zero, and that is not slack in the assertion. The pin fixes
    // the DIAGONAL θ (λ₁₁ = 0 exactly), while `stddev_corr(0).0[1]` is
    // √D₁₁ = √(λ₁₀² + λ₁₁²) — so it inherits whatever the off-diagonal λ₁₀
    // settled on, measured here at 4.4e-9 against a 0.6-scale intercept
    // component. A q≥2 pinned component reads as negligible, not as 0.0.
    assert!(
        sd[1] / sd[0] < 1e-6,
        "pinned component's stddev must collapse: {sd:?}"
    );
    assert!(sd[0] > 0.0, "interior component's stddev is positive");
    assert_eq!(fit.diagnostics.boundary, Boundary::AtBoundary);
    assert!(
        !fit.diagnostics
            .notes
            .iter()
            .any(|n| matches!(n, Note::VarianceAtLimit)),
        "the intercept component must be off the box bound: {:?}",
        fit.diagnostics.notes
    );
}

/// `Note::IllConditioned` through the STABLE entry, positive and negative.
/// Positive: `x = [1, a, a+δ]` where δ lives entirely on rows carrying weight
/// 1e-11 — full-rank raw (so the alias gate passes it through untouched) and
/// near-singular once weighted, which is the case nothing upstream of the fit
/// can see. Negative: the same design at unit weights raises nothing.
#[test]
fn diagnostics_ill_conditioned_note_through_fit_cold() {
    let (x, y, w, n, p) = weighted_collinear_ols_fixture();
    let model = ModelSpec {
        family: Family::Gaussian,
        re: None,
    };
    let targets: Vec<u32> = (0..p as u32).collect();
    let flagged = fit_warm_wo(
        &x,
        &y,
        n,
        p,
        &model,
        &GroupIds::default(),
        None,
        Some(&w),
        None,
        &FitOptions {
            se_for: SeFor::Only(targets.clone()),
            weight_power: Some(WeightPower::Fixed(1.0)),
            ..FitOptions::default()
        },
    );
    assert!(flagged.converged(), "fit-and-flag: the design is returned");
    assert_eq!(flagged.aliased(), vec![false; p], "nothing was dropped");
    assert_eq!(flagged.diagnostics.notes.len(), 1);
    let Note::IllConditioned { columns, pivot } = &flagged.diagnostics.notes[0] else {
        panic!(
            "expected IllConditioned, got {:?}",
            flagged.diagnostics.notes[0]
        );
    };
    assert_eq!(columns, &vec![2u32], "the later column of the pair");
    assert!(
        *pivot < crate::ols::PIVOT_MIN,
        "the note carries the measured ratio, got {pivot}"
    );

    let clean = fit_cold(
        &x,
        &y,
        n,
        p,
        &model,
        &GroupIds::default(),
        &FitOptions {
            se_for: SeFor::Only(targets),
            ..FitOptions::default()
        },
    );
    assert!(clean.converged());
    assert!(
        clean.diagnostics.notes.is_empty(),
        "unweighted, the same design is well-conditioned"
    );
    assert!(clean.diagnostics.pinned.is_empty(), "no RE, nothing to pin");
}

/// The three GLMM-only carrier flags each become their own `Note`, through
/// `materialize_diagnostics` directly rather than a real GLMM fit: this pins the
/// mapping itself, one flag at a time, without depending on a fixture that
/// happens to trip both. The payloads a real solve produces are asserted
/// separately — `pirls_exhausted_note_counts_fit_path_evals_only` and
/// `exact_profile_fallback_reruns_on_pql_then_joint` in `glmm_tests`.
#[test]
fn carrier_flags_become_pirls_and_hessian_notes() {
    let d = super::common::FitDiagnostics {
        pirls_exhausted: 3,
        final_pirls_exhausted: true,
        hessian_fallback: true,
        exact_profile_fallback: true,
        ..super::common::FitDiagnostics::fixed_only(true)
    };
    let diag = super::common::materialize_diagnostics(&d, 0, &[]);
    assert_eq!(
        diag.notes.len(),
        3,
        "expected one PirlsExhausted, one HessianSeFallback and one ExactProfileFallback, got {:?}",
        diag.notes
    );
    let Note::PirlsExhausted { evals, final_eval } = &diag.notes[0] else {
        panic!("expected PirlsExhausted, got {:?}", diag.notes[0]);
    };
    assert_eq!(*evals, 3);
    assert!(*final_eval);
    assert!(
        matches!(diag.notes[1], Note::HessianSeFallback),
        "expected HessianSeFallback, got {:?}",
        diag.notes[1]
    );
    assert!(
        matches!(diag.notes[2], Note::ExactProfileFallback),
        "expected ExactProfileFallback, got {:?}",
        diag.notes[2]
    );
}

/// One frozen CSV fixture lowered through the formula frontend: `factors`
/// names the grouping columns, every other column is numeric.
#[cfg(feature = "formula")]
pub(crate) fn fixture_lowered(
    csv: &str,
    factors: &[&str],
    formula: &str,
    family: Family,
) -> crate::formula::Lowered {
    use crate::formula::{lower, Column, Table};
    let mut lines = csv.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<String> = lines
        .next()
        .unwrap()
        .split(',')
        .map(|s| s.trim_matches('"').to_string())
        .collect();
    let rows: Vec<Vec<String>> = lines
        .map(|l| {
            l.split(',')
                .map(|s| s.trim_matches('"').to_string())
                .collect()
        })
        .collect();
    let columns = header
        .iter()
        .enumerate()
        .map(|(j, name)| {
            let col = if factors.contains(&name.as_str()) {
                let labels: Vec<String> = rows.iter().map(|r| r[j].clone()).collect();
                Column::factor_from_labels(&labels)
            } else {
                Column::Numeric(rows.iter().map(|r| r[j].parse().unwrap()).collect())
            };
            (name.clone(), col)
        })
        .collect();
    lower(
        formula,
        &Table {
            n: rows.len(),
            columns,
        },
        family,
    )
    .unwrap()
}

/// `fit_rank_deficient` copies `nobs` and `objective` from its reduced fit (an
/// ML fit here, so the copy is not the REML default), and a fit whose aliased
/// column is also a random slope carries its reduced fit's: the criterion on a
/// Gaussian mixed model, the quadrature on a GLMM.
#[test]
fn rank_deficient_fits_carry_nobs_and_the_route_objective() {
    let (n_clusters, per) = (8usize, 12usize);
    let n = n_clusters * per;
    let p = 3usize;
    let mut st = 29u64;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let x1 = lcg(&mut st);
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        x[i * p + 2] = 1.0 + x1; // col2 = col0 + col1 exactly
        y[i] = 0.5 + 0.4 * x1 + 0.3 * lcg(&mut st);
    }
    let yb: Vec<f64> = y.iter().map(|&v| if v > 0.5 { 1.0 } else { 0.0 }).collect();
    let ids = GroupIds {
        primary: (0..n).map(|i| (i % n_clusters) as u32).collect(),
        extra: vec![],
    };
    let spec = |family: Family, slopes: Vec<u32>| ModelSpec {
        family,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes,
            extra_groupings: vec![],
        }),
    };
    let opts = |reml: Option<bool>, nagq: u8| FitOptions {
        se_for: SeFor::Only(vec![0, 1, 2]),
        reml,
        nagq,
        ..FitOptions::default()
    };

    // Salvaged: column 2 dropped, the reduced ML fit's values.
    let f = fit_cold(
        &x,
        &y,
        n,
        p,
        &spec(Family::Gaussian, vec![]),
        &ids,
        &opts(Some(false), 1),
    );
    assert_eq!(f.aliased(), vec![false, false, true]);
    assert_eq!((f.nobs, f.objective), (n, Objective::MaximumLikelihood));

    // The aliased column is also a random slope.
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let cases = [
        (Family::Gaussian, &y, None, 1, Objective::Reml),
        (
            Family::Gaussian,
            &y,
            Some(false),
            1,
            Objective::MaximumLikelihood,
        ),
        (binomial, &yb, None, 1, Objective::Laplace),
        (binomial, &yb, None, 3, Objective::Agq { nodes: 3 }),
    ];
    for (family, y, reml, nagq, want) in cases {
        let f = fit_cold(&x, y, n, p, &spec(family, vec![2]), &ids, &opts(reml, nagq));
        assert_eq!(
            (f.nobs, f.objective),
            (n, want),
            "{family:?}, reml {reml:?}, nagq {nagq}"
        );
    }
}

/// What [`dense_joint`] returns: `Z` (`n × K`, `K` the length of
/// `Fit::ranef`), `cv` and `kx` in the same column order, and each grouping's
/// `(levels, q)` in declaration order.
#[cfg(feature = "formula")]
pub(crate) struct DenseJoint {
    pub(crate) z: faer::Mat<f64>,
    pub(crate) cv: faer::Mat<f64>,
    pub(crate) kx: faer::Mat<f64>,
    pub(crate) groups: Vec<(usize, usize)>,
}

/// The whole random-effect vector's conditional covariance by brute force on
/// `lo`'s design: `Z` dense over every grouping's reported columns
/// (level-major, the layout of `Fit::ranef`), `Λ` block-diagonal from
/// `varcorr`, `W` the prior weights on a Gaussian fit and the observed
/// curvature at `η̂ = Xβ̂ + Zb̂ + o` otherwise, then `cv = σ̂²·Λ(ΛᵀZᵀWZΛ + I)⁻¹Λᵀ` and
/// `kx = Λ(ΛᵀZᵀWZΛ + I)⁻¹ΛᵀZᵀWX` by dense LU.
#[cfg(feature = "formula")]
pub(crate) fn dense_joint(lo: &crate::formula::Lowered, fit: &Fit) -> DenseJoint {
    use faer::linalg::solvers::Solve;
    use faer::Mat;
    let (n, p, re_p) = (lo.n, lo.p, lo.re_p);
    let spec = lo.spec();
    let re = spec.re.as_ref().unwrap();
    let col = |i: usize, c: usize| -> f64 {
        if c < p {
            lo.x[i * p + c]
        } else {
            lo.re_columns[i * re_p + c - p]
        }
    };
    // Per grouping: row ids, levels, reported columns (`None` the intercept).
    type Group<'a> = (&'a [u32], usize, Vec<Option<usize>>);
    let mut groups: Vec<Group> = Vec::new();
    let reported = |slopes: &[u32], terms: &[crate::ReTerm]| -> Vec<Option<usize>> {
        let hidden = !terms.is_empty() && !terms.iter().any(|t| t.intercept);
        let mut v: Vec<Option<usize>> = if hidden { vec![] } else { vec![None] };
        v.extend(slopes.iter().map(|&c| Some(c as usize)));
        v
    };
    groups.push((
        &lo.ids.primary,
        fit.ranef_levels[0],
        reported(&re.slopes, &re.terms),
    ));
    for (e, gr) in re.extra_groupings.iter().enumerate() {
        groups.push((
            &lo.ids.extra[e],
            fit.ranef_levels[e + 1],
            reported(&gr.slopes, &gr.terms),
        ));
    }
    let gaussian = matches!(spec.family, Family::Gaussian);
    let sigma_sq = if gaussian { fit.dispersion } else { 1.0 };
    // Λ_g: the lower factor of varcorr_g/σ̂², a non-positive pivot a zero column.
    let lams: Vec<Vec<f64>> = groups
        .iter()
        .enumerate()
        .map(|(g, (_, _, cols))| {
            let q = cols.len();
            let mut d = vec![0.0; q * q];
            let mut t = 0;
            for c in 0..q {
                for r in c..q {
                    d[r * q + c] = fit.varcorr[g][t] / sigma_sq;
                    d[c * q + r] = d[r * q + c];
                    t += 1;
                }
            }
            let mut l = vec![0.0f64; q * q];
            for c in 0..q {
                let piv = d[c * q + c] - (0..c).map(|k| l[c * q + k].powi(2)).sum::<f64>();
                if piv <= 1e-14 * d[c * q + c].abs().max(1e-300) {
                    continue;
                }
                l[c * q + c] = piv.sqrt();
                for r in (c + 1)..q {
                    let s = d[r * q + c] - (0..c).map(|k| l[r * q + k] * l[c * q + k]).sum::<f64>();
                    l[r * q + c] = s / l[c * q + c];
                }
            }
            l
        })
        .collect();
    let offs: Vec<usize> = groups
        .iter()
        .scan(0, |acc, (_, lv, cols)| {
            let o = *acc;
            *acc += lv * cols.len();
            Some(o)
        })
        .collect();
    let kt: usize = groups.iter().map(|(_, lv, cols)| lv * cols.len()).sum();
    assert_eq!(kt, fit.ranef.len(), "reference Z width against ranef");
    let z = Mat::<f64>::from_fn(n, kt, |i, k| {
        let g = offs.iter().rposition(|&o| o <= k).unwrap();
        let q = groups[g].2.len();
        let (lvl, r) = ((k - offs[g]) / q, (k - offs[g]) % q);
        if groups[g].0[i] as usize != lvl {
            return 0.0;
        }
        groups[g].2[r].map_or(1.0, |c| col(i, c))
    });
    let lam = Mat::<f64>::from_fn(kt, kt, |a, b| {
        let g = offs.iter().rposition(|&o| o <= a).unwrap();
        let q = groups[g].2.len();
        if b < offs[g] || (b - offs[g]) / q != (a - offs[g]) / q {
            return 0.0;
        }
        lams[g][((a - offs[g]) % q) * q + (b - offs[g]) % q]
    });
    let w: Vec<f64> = (0..n)
        .map(|i| {
            let pw = lo.weights.as_ref().map_or(1.0, |w| w[i]);
            if gaussian {
                return pw;
            }
            let mut eta = lo.offset.as_ref().map_or(0.0, |o| o[i]);
            eta += (0..p).map(|j| lo.x[i * p + j] * fit.beta[j]).sum::<f64>();
            eta += (0..kt).map(|k| z[(i, k)] * fit.ranef[k]).sum::<f64>();
            // The observed curvature, as the GLMM kernel's `W`; it is the
            // Fisher weight on a canonical link.
            let (mu, w, _) =
                crate::family::irls_weight_and_resid(spec.family, f64::NAN, lo.y[i], eta);
            let eta = crate::family::clamp_eta(spec.family, eta);
            crate::family::observed_weight(spec.family, f64::NAN, lo.y[i], pw, eta, mu, pw * w)
        })
        .collect();
    let m = &z * &lam;
    let wm = Mat::<f64>::from_fn(n, kt, |i, k| w[i] * m[(i, k)]);
    let a = m.transpose() * &wm + Mat::<f64>::identity(kt, kt);
    let x = Mat::<f64>::from_fn(n, p, |i, j| lo.x[i * p + j]);
    let ainv = a.partial_piv_lu().solve(Mat::<f64>::identity(kt, kt));
    let cv = (&lam * &ainv * lam.transpose()) * faer::Scale(sigma_sq);
    let kx = &lam * &ainv * wm.transpose() * &x;
    let groups = groups
        .iter()
        .map(|(_, lv, cols)| (*lv, cols.len()))
        .collect();
    DenseJoint { z, cv, kx, groups }
}

/// [`Fit::condvar`] and [`Fit::condvar_x`] read off [`dense_joint`] level by
/// level.
#[cfg(feature = "formula")]
fn dense_condvar(lo: &crate::formula::Lowered, fit: &Fit) -> (Vec<f64>, Vec<f64>) {
    let DenseJoint { cv, kx, groups, .. } = dense_joint(lo, fit);
    let p = lo.p;
    let (mut condvar, mut condvar_x) = (Vec::new(), Vec::new());
    let mut b = 0;
    for (levels, q) in groups {
        for _ in 0..levels {
            for c in 0..q {
                for r in c..q {
                    condvar.push(cv[(b + r, b + c)]);
                }
            }
            for r in 0..q {
                condvar_x.extend((0..p).map(|j| kx[(b + r, j)]));
            }
            b += q;
        }
    }
    (condvar, condvar_x)
}

/// `Fit::condvar` and `Fit::condvar_x` equal a dense inverse of the
/// mixed-model matrix at the fitted parameters on every covered layout: the
/// per-group, nested and dense crossed LMM routes, the hidden column of an
/// intercept-free block and an uncorrelated block, a random-effect-only slope,
/// and the GLMM blocked and structured layouts (the latter with the grouping
/// order the grouping order step reverses). The default options form none, and leave
/// every other estimate bitwise where the `condvar: true` fit has it.
#[cfg(feature = "formula")]
#[test]
fn condvar_matches_a_dense_inverse() {
    let sleep = include_str!("../../../validation/data/empirical/sleepstudy.csv");
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let poisson = Family::Poisson {
        link: PoissonLink::Log,
    };
    let shapes: [(&str, &[&str], &str, Family); 8] = [
        (
            sleep,
            &["Subject"],
            "Reaction ~ Days + (1 + Days | Subject)",
            Family::Gaussian,
        ),
        (
            include_str!("../../../validation/data/empirical/Pastes.csv"),
            &["batch", "cask", "sample"],
            "strength ~ 1 + (1 | batch/cask)",
            Family::Gaussian,
        ),
        (
            include_str!("../../../validation/data/empirical/Penicillin.csv"),
            &["plate", "sample"],
            "diameter ~ 1 + (1 | plate) + (1 | sample)",
            Family::Gaussian,
        ),
        (
            sleep,
            &["Subject"],
            "Reaction ~ Days + (Days || Subject)",
            Family::Gaussian,
        ),
        (
            sleep,
            &["Subject"],
            "Reaction ~ Days + (0 + Days | Subject)",
            Family::Gaussian,
        ),
        (
            sleep,
            &["Subject"],
            "Reaction ~ 1 + (Days | Subject)",
            Family::Gaussian,
        ),
        (
            include_str!("../../../validation/data/simulated/sim_factorial_bern.csv"),
            &["subj", "g", "h"],
            "y ~ x + g + (1 | subj)",
            binomial,
        ),
        (
            include_str!("../../../validation/data/empirical/grouseticks.csv"),
            &["INDEX", "BROOD", "YEAR", "LOCATION"],
            "TICKS ~ YEAR + cHEIGHT + (1 | LOCATION) + (1 | BROOD)",
            poisson,
        ),
    ];
    let mut ran = 0;
    for (csv, factors, formula, family) in shapes {
        let lo = fixture_lowered(csv, factors, formula, family);
        let opts = FitOptions {
            condvar: true,
            ..FitOptions::default()
        };
        let model = crate::formula::fit_lowered(formula, lo, &opts).unwrap();
        let (lo, fit) = (model.lowered(), model.fit());
        assert!(fit.converged(), "{formula}: not converged");
        assert!(
            !fit.condvar.is_empty(),
            "{formula}: no conditional variances"
        );
        let off_lowered = fixture_lowered(csv, factors, formula, family);
        let off_model =
            crate::formula::fit_lowered(formula, off_lowered, &FitOptions::default()).unwrap();
        let off = off_model.fit();
        assert!(off.condvar.is_empty() && off.condvar_x.is_empty() && off.condvar_cross.is_none());
        let bits = |v: &[f64]| v.iter().map(|b| b.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&off.beta), bits(&fit.beta), "{formula}: beta moved");
        assert_eq!(bits(&off.se), bits(&fit.se), "{formula}: se moved");
        assert_eq!(bits(&off.ranef), bits(&fit.ranef), "{formula}: ranef moved");
        assert_eq!(
            off.deviance.to_bits(),
            fit.deviance.to_bits(),
            "{formula}: deviance moved"
        );
        let (cv, cx) = dense_condvar(lo, fit);
        // The labelling keeps a labelled level's vech and drops a padded slot's.
        let blocks = model.ranef().unwrap();
        let mut at = 0;
        for (block, info) in blocks.iter().zip(&lo.re_groups) {
            let v = info.terms.len() * (info.terms.len() + 1) / 2;
            let kept: Vec<f64> = (0..info.slot_labels.len())
                .filter(|&l| info.slot_labels[l].is_some())
                .flat_map(|l| fit.condvar[at + l * v..at + (l + 1) * v].to_vec())
                .collect();
            assert_eq!(block.condvar, kept, "{formula}: RanefBlock::condvar");
            assert_eq!(block.condvar.len(), block.levels.len() * v);
            at += info.slot_labels.len() * v;
        }
        // Two crate paths, one through the standardized kernel and one through
        // the caller's design, on the scale `1 + max |want|` of each block.
        for (what, got, want) in [
            ("condvar", &fit.condvar, &cv),
            ("condvar_x", &fit.condvar_x, &cx),
        ] {
            let scale = 1.0 + want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert_exact_on_scale(
                got,
                want,
                &vec![scale; want.len()],
                &format!("{formula} {what}"),
            );
        }
        ran += 1;
    }
    assert_eq!(ran, 8);
}

/// Where the conditional variances are not computed, `condvar` and
/// `condvar_x` are empty even when asked for, while `ranef` is not: a Gaussian
/// LMM on the sparse route (random slopes on two groupings) and a GLMM on the
/// packed layout (the same shape, binomial).
#[cfg(feature = "formula")]
#[test]
fn condvar_is_empty_where_not_covered() {
    let shapes: [(&str, &[&str], &str, Family); 2] = [
        (
            include_str!("../../../validation/data/simulated/sim_slope_extra.csv"),
            &["g1", "g2"],
            "y ~ 1 + x + (1 + x | g1) + (1 + x | g2)",
            Family::Gaussian,
        ),
        (
            include_str!("../../../validation/data/simulated/sim_factorial_bern.csv"),
            &["subj", "g", "h"],
            "y ~ x + (1 + x | subj) + (1 + x | g)",
            Family::Binomial {
                link: BinomialLink::Logit,
            },
        ),
    ];
    for (csv, factors, formula, family) in shapes {
        let lo = fixture_lowered(csv, factors, formula, family);
        let opts = FitOptions {
            condvar: true,
            ..FitOptions::default()
        };
        let fit = crate::fit(&lo.data(), lo.spec(), &opts).unwrap();
        assert!(
            !fit.ranef.is_empty() && fit.ranef.iter().all(|v| v.is_finite()),
            "{formula}: no ranef"
        );
        assert!(fit.condvar.is_empty(), "{formula}: condvar");
        assert!(fit.condvar_x.is_empty(), "{formula}: condvar_x");
    }
}

// ── weight_power and se_type ────────────────────────────────────────

/// `lmm_hand_dataset` (48 rows, 6 clusters of `i % 6`) with weights from 1 to
/// 4 and its cluster ids.
fn weighted_hand() -> (Vec<f64>, Vec<f64>, Vec<f64>, GroupIds, usize, usize) {
    let (x, y, n, p) = lmm_hand_dataset();
    let w = (0..n).map(|i| 1.0 + (i % 4) as f64).collect();
    let ids = GroupIds::new((0..n).map(|i| (i % 6) as u32).collect());
    (x, y, w, ids, n, p)
}

/// Every refusal of a named `weight_power` or `se_type`, with its
/// variant and the part of its message that says what to do instead.
#[test]
fn weight_power_and_se_type_refusals() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum V {
        Unsupported,
        Weights,
        OptionValue,
    }
    #[derive(Clone, Copy)]
    enum W {
        None,
        Spread,
        Equal,
        Wide,
    }
    let (x, y, spread, one, n, p) = weighted_hand();
    let equal = vec![2.0; n];
    let wide: Vec<f64> = (0..n).map(|i| 10f64.powi((i % 4) as i32)).collect();
    let counts: Vec<f64> = y.iter().map(|v| (3.0 * v.abs()).round()).collect();
    let crossed = one.clone().extra((0..n).map(|i| (i % 4) as u32).collect());
    let gaussian = ModelSpec::mixed(Family::Gaussian, ReStructure::intercept());
    let ols = ModelSpec::fixed(Family::Gaussian);
    let crossed_spec = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept().extra(Grouping::crossed()),
    );
    let poisson = ModelSpec::fixed(Family::Poisson {
        link: PoissonLink::Log,
    });
    let est = Some(WeightPower::Estimate);
    let robust = Some(SeType::Robust);
    let use_one = "use weight_power = 1";
    let use_model = r#"use se_type = "model""#;
    type Case<'a> = (
        &'a str,
        &'a ModelSpec,
        W,
        usize,
        Option<WeightPower>,
        Option<SeType>,
        Option<bool>,
        V,
        &'a str,
    );
    #[rustfmt::skip]
    let cases: Vec<Case> = vec![
        ("estimate, crossed grouping", &crossed_spec, W::Spread, n, est, None, None, V::Unsupported, use_one),
        ("estimate, non-Gaussian", &poisson, W::Spread, n, est, None, None, V::Unsupported, use_one),
        ("estimate, no weights", &gaussian, W::None, n, est, None, None, V::Weights, "give weights"),
        ("estimate, weights all equal", &gaussian, W::Equal, n, est, None, None, V::Weights, use_one),
        ("estimate, fewer than 20 rows", &ols, W::Spread, 19, est, None, None, V::Unsupported, use_one),
        ("robust, crossed grouping", &crossed_spec, W::None, n, None, robust, None, V::Unsupported, use_model),
        ("robust, non-Gaussian", &poisson, W::None, n, None, robust, None, V::Unsupported, use_model),
        ("robust, ML mixed fit", &gaussian, W::None, n, None, robust, Some(false), V::Unsupported, use_model),
        ("robust, ML δ fit", &ols, W::Spread, n, est, robust, Some(false), V::Unsupported, use_model),
        ("fixed power not finite", &gaussian, W::Spread, n, Some(WeightPower::Fixed(f64::NAN)), None, None, V::OptionValue, "finite number"),
        ("fixed power, w^v out of range", &gaussian, W::Wide, n, Some(WeightPower::Fixed(400.0)), None, None, V::Weights, "nearer 0"),
        ("fixed power != 1, non-Gaussian", &poisson, W::Spread, n, Some(WeightPower::Fixed(0.5)), None, None, V::Unsupported, use_one),
    ];
    for (name, spec, w, rows, power, se, reml, want, says) in cases {
        let resp = if spec.family == Family::Gaussian {
            &y
        } else {
            &counts
        };
        let ids = if spec
            .re
            .as_ref()
            .is_some_and(|re| !re.extra_groupings.is_empty())
        {
            &crossed
        } else {
            &one
        };
        let mut data = Data::new(&x[..rows * p], &resp[..rows], rows, p);
        if spec.re.is_some() {
            data = data.ids(ids);
        }
        data = match w {
            W::None => data,
            W::Spread => data.weights(&spread[..rows]),
            W::Equal => data.weights(&equal[..rows]),
            W::Wide => data.weights(&wide[..rows]),
        };
        let opts = FitOptions {
            weight_power: power,
            se_type: se,
            reml,
            ..FitOptions::default()
        };
        let e = refusal(&data, spec, &opts);
        let got = match &e {
            FitError::Unsupported(_) => V::Unsupported,
            FitError::Weights(_) => V::Weights,
            FitError::OptionValue(_) => V::OptionValue,
            other => panic!("{name}: {other:?}"),
        };
        assert_eq!(got, want, "{name}: {e}");
        assert!(e.message().contains(says), "{name}: {e}");
    }
    // The out-of-range power names the first row whose w^400 overflows (10^400).
    let opts = FitOptions {
        weight_power: Some(WeightPower::Fixed(400.0)),
        ..FitOptions::default()
    };
    let e = refusal(
        &Data::new(&x, &y, n, p).ids(&one).weights(&wide),
        &gaussian,
        &opts,
    );
    assert_eq!(e.row(), Some(1), "{e}");
}

/// `Fixed(1.0)` runs on every family as the claimed fit; a power without
/// weights is the unweighted fit with no note, and reports NaN.
#[test]
fn fixed_power_one_fits_every_family_and_no_weights_ignores_it() {
    let (x, y, w, _, n, p) = weighted_hand();
    let counts: Vec<f64> = y.iter().map(|v| (3.0 * v.abs()).round()).collect();
    let poisson = ModelSpec::fixed(Family::Poisson {
        link: PoissonLink::Log,
    });
    let one = FitOptions {
        weight_power: Some(WeightPower::Fixed(1.0)),
        ..FitOptions::default()
    };
    let data = Data::new(&x, &counts, n, p).weights(&w);
    let named = crate::fit(&data, &poisson, &one).unwrap();
    let claimed = crate::fit(&data, &poisson, &FitOptions::default()).unwrap();
    assert_eq!(named.beta, claimed.beta);
    assert_eq!(named.weight_power(), 1.0);

    let ols = ModelSpec::fixed(Family::Gaussian);
    let two = FitOptions {
        weight_power: Some(WeightPower::Fixed(2.0)),
        ..FitOptions::default()
    };
    let plain = Data::new(&x, &y, n, p);
    let a = crate::fit(&plain, &ols, &two).unwrap();
    let b = crate::fit(&plain, &ols, &FitOptions::default()).unwrap();
    assert_eq!(
        (a.beta.clone(), a.se.clone(), a.loglik),
        (b.beta, b.se, b.loglik)
    );
    assert!(a.diagnostics.notes.is_empty());
    assert!(a.weight_power().is_nan());
    assert_eq!(a.se_type(), SeType::Model);
}

/// `Fixed(0)` is the unweighted fit, and `Fixed(v)` is the claimed
/// fit on the caller's own `w^v`, with the same parameter count; on a mixed
/// model and on OLS, and on a rank-deficient design (whose reduced re-entry
/// must raise the weights once).
#[test]
fn fixed_power_is_the_claimed_fit_on_powered_weights() {
    let (x, y, w, ids, n, p) = weighted_hand();
    // Column 3 repeats column 1, so the alias gate drops it.
    let xa: Vec<f64> = x.chunks(p).flat_map(|r| [r[0], r[1], r[2], r[1]]).collect();
    let mixed = ModelSpec::mixed(Family::Gaussian, ReStructure::intercept());
    let ols = ModelSpec::fixed(Family::Gaussian);
    let fit_at = |x: &[f64], p: usize, spec: &ModelSpec, w: Option<&[f64]>, power: Option<f64>| {
        let opts = FitOptions {
            weight_power: power.map(WeightPower::Fixed),
            ..FitOptions::default()
        };
        let mut data = Data::new(x, &y, n, p);
        if spec.re.is_some() {
            data = data.ids(&ids);
        }
        if let Some(w) = w {
            data = data.weights(w);
        }
        crate::fit(&data, spec, &opts).unwrap()
    };
    for (spec, x, p) in [(&mixed, &x, p), (&ols, &x, p), (&mixed, &xa, p + 1)] {
        let zero = fit_at(x, p, spec, Some(&w), Some(0.0));
        let plain = fit_at(x, p, spec, None, None);
        assert_exact(&zero.beta, &plain.beta, 1.0, "Fixed(0) β");
        assert_exact(&zero.se, &plain.se, 1.0, "Fixed(0) se");
        assert_exact(&[zero.loglik], &[plain.loglik], 1.0, "Fixed(0) loglik");
        for v in [0.5, 2.0] {
            let wv: Vec<f64> = w.iter().map(|wi| wi.powf(v)).collect();
            let powered = fit_at(x, p, spec, Some(&w), Some(v));
            let claimed = fit_at(x, p, spec, Some(&wv), Some(1.0));
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&powered.beta), bits(&claimed.beta), "v = {v}");
            assert_eq!(bits(&powered.se), bits(&claimed.se), "v = {v}");
            assert_eq!(powered.loglik, claimed.loglik, "v = {v}");
            assert_eq!(powered.df(), claimed.df(), "v = {v}");
            assert_eq!(powered.weight_power(), v);
            assert_eq!(claimed.weight_power(), 1.0);
        }
    }
}

/// The loop tier's workspace door panics on a named power other than 1
/// or a robust SE (the stable entry refuses or fits them, as above), and
/// takes `Fixed(1.0)` and `Model` named.
#[cfg(feature = "loop_advanced")]
mod loop_tier_power_and_se_type {
    use super::*;

    fn build(power: Option<WeightPower>, se: Option<SeType>) {
        let (_, _, _, ids, n, p) = weighted_hand();
        let opts = FitOptions {
            weight_power: power,
            se_type: se,
            ..FitOptions::default()
        };
        let spec = ModelSpec::mixed(Family::Gaussian, ReStructure::intercept());
        super::super::build_workspace(&spec, &ids, n, p, &opts);
    }

    #[test]
    #[should_panic(expected = "the loop tier fits the weights as given")]
    fn estimate_panics() {
        build(Some(WeightPower::Estimate), None);
    }

    #[test]
    #[should_panic(expected = "the loop tier fits the weights as given")]
    fn a_fixed_power_other_than_one_panics() {
        build(Some(WeightPower::Fixed(0.5)), None);
    }

    #[test]
    #[should_panic(expected = "the loop tier fits the weights as given")]
    fn robust_panics() {
        build(None, Some(SeType::Robust));
    }

    #[test]
    fn the_claimed_values_named_build() {
        build(Some(WeightPower::Fixed(1.0)), Some(SeType::Model));
    }
}
