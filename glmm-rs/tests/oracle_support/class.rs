// The class bands and their helpers for the integration tests. Each constant
// and helper mirrors its namesake in `src/fit/common_tests.rs`, which an
// integration test cannot reach (`pub(crate)`, `cfg(test)`), and its entry in
// `validation/grid/tol.R`; change together
// (`every_copy_of_the_class_bands_equals_tol_r` in `tests/grid_reference.rs`
// checks the values). Std only, so a test crate that builds without the golden
// reader of `mod.rs` includes this file by `#[path]`.

/// Same math through different code: two routes, wiring, a port, a closed
/// form. Mirrors `EXACT_REL`; `tol.R` `port_rel`.
pub const EXACT_REL: f64 = 1e-10;

/// A searched estimate against an external engine's, in units of its SE.
/// Mirrors `SE_FRAC`; `tol.R` `beta_se`.
pub const SE_FRAC: f64 = 0.01;

/// A searched estimate of glmm against another glmm fit, in units of its SE.
/// Mirrors `SE_FRAC_OWN`; `tol.R` `beta_se_own`.
pub const SE_FRAC_OWN: f64 = 1e-4;

/// A searched quantity with no SE of its own (SEs, df, variance components),
/// relative. Mirrors `NO_SE_REL`; `tol.R` `se_rel`, `stddev_rel`,
/// `se_hessian_rel`, `coef_df_rel`.
pub const NO_SE_REL: f64 = 1e-3;

/// Converged deviances on the same objective, absolute; [`dev_band`] adds the
/// relative floor. Mirrors `DEV_ABS`; `tol.R` `dev_eps`.
pub const DEV_ABS: f64 = 1e-4;

/// A deviance better than an external reference's by more than this is a
/// convention mismatch. Mirrors `DEV_BIG`; `tol.R` `dev_big`.
pub const DEV_BIG: f64 = 0.5;

/// A likelihood-ratio statistic, the difference of two deviances: the sum of
/// their bands. Mirrors `assert_lr_close`'s band; `tol.R` `lrt_abs`.
pub const LR_ABS: f64 = 2.0 * DEV_ABS;

/// With `GLMM_WATCH=1`, prints `WATCH <class> <file>:<line> <gap/band>` for
/// the check's caller. Mirrors `watch`.
#[track_caller]
pub fn watch(class: &str, ratio: f64) {
    if std::env::var_os("GLMM_WATCH").is_some_and(|v| v == "1") {
        let at = std::panic::Location::caller();
        println!("WATCH {class} {}:{} {ratio:.3e}", at.file(), at.line());
    }
}

/// The DEVIANCE band at deviance `dev`: [`DEV_ABS`], or 1e-11·|dev| when that
/// is larger. Mirrors `dev_band`.
pub fn dev_band(dev: f64) -> f64 {
    DEV_ABS.max(1e-11 * dev.abs())
}

/// `x > 0` rounded up to the next 1, 2 or 5 times a power of ten.
pub fn round_up_125(x: f64) -> f64 {
    let decade = 10f64.powf(x.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * decade)
        .find(|&b| b >= x)
        .unwrap()
}

/// Elementwise relative check within `band`; equal values pass (NaN against
/// NaN included), any other NaN fails. Mirrors `assert_rel`.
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

/// The same math through different code within `max(EXACT_REL, 10·ε·κ)`
/// relative, `10·ε·κ` rounded up to 1, 2 or 5 times a power of ten; `kappa`
/// is 1.0 unless the input is ill-conditioned on purpose. Mirrors
/// `assert_exact`.
#[track_caller]
pub fn assert_exact(got: &[f64], want: &[f64], kappa: f64, what: &str) {
    assert_rel(got, want, exact_band(kappa), "EXACT", what);
}

/// The EXACT band at condition number `kappa`; refuses one above 1e-3.
pub fn exact_band(kappa: f64) -> f64 {
    let band = EXACT_REL.max(round_up_125(10.0 * f64::EPSILON * kappa));
    assert!(
        band <= 1e-3,
        "κ = {kappa:e} puts the band above 1e-3; use a stated absolute band"
    );
    band
}

/// [`assert_exact`] on a stated scale: elementwise `|got − want| ≤
/// EXACT_REL·scale`, for references at or near 0. Mirrors
/// `assert_exact_on_scale`.
#[track_caller]
pub fn assert_exact_on_scale(got: &[f64], want: &[f64], scale: &[f64], what: &str) {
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
    watch("EXACT", d / EXACT_REL);
    assert!(
        d <= EXACT_REL,
        "{what}[{i}] = {} vs {} (gap {d:.2e} of scale {}, band {EXACT_REL:.1e}, worst of {})",
        got[i],
        want[i],
        scale[i],
        got.len()
    );
}

/// Searched quantities with no SE of their own within [`NO_SE_REL`]
/// relative. Mirrors `assert_no_se`.
#[track_caller]
pub fn assert_no_se(got: &[f64], want: &[f64], what: &str) {
    assert_rel(got, want, NO_SE_REL, "SEARCH_NO_SE", what);
}

/// A pin of an iterative fit against its frozen values, `None` for every
/// quantity but β: [`assert_exact`] on the anchor (x86_64 Linux, where the
/// pins are frozen; a move fails and is re-pinned with a provenance line or
/// investigated), [`assert_no_se`] elsewhere. Mirrors `assert_pin` with
/// `se = None`.
#[track_caller]
pub fn assert_pin(got: &[f64], want: &[f64], what: &str) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    assert_exact(got, want, 1.0, what);
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    assert_no_se(got, want, what);
}

/// Two deviances on the same objective within the DEVIANCE band at `want`, in
/// either direction: two glmm fits. Mirrors `assert_dev_close`.
#[track_caller]
pub fn assert_dev_close(got: f64, want: f64, what: &str) {
    let band = dev_band(want);
    let gap = (got - want).abs();
    watch("DEVIANCE", gap / band);
    assert!(
        gap <= band,
        "{what}: deviance {got} vs {want} (gap {gap:.2e}, band {band:.1e})"
    );
}

/// A fitted log-likelihood not worse than an external reference's by more
/// than the DEVIANCE band at the reference's deviance, in deviance units;
/// better passes up to [`DEV_BIG`]. The watch ratio is signed, negative when
/// the fit is better. Mirrors `assert_loglik_not_worse`.
#[track_caller]
pub fn assert_loglik_not_worse(loglik: f64, reference: f64, what: &str) {
    let worse = -2.0 * (loglik - reference);
    let band = dev_band(2.0 * reference);
    watch("DEVIANCE", worse / band);
    assert!(
        (-DEV_BIG..=band).contains(&worse),
        "{what}: loglik {loglik} vs reference {reference} (deviance {worse:+.2e} worse, band {band:.1e})"
    );
}

/// Searched estimates against an external engine's within [`SE_FRAC`] of
/// their SE, elementwise. Mirrors `assert_within_se`.
#[track_caller]
pub fn assert_within_se(got: &[f64], want: &[f64], se: &[f64], what: &str) {
    within_se(got, want, se, SE_FRAC, "SEARCH_SE", what);
}

/// [`assert_within_se`] for glmm against glmm, within [`SE_FRAC_OWN`] of the
/// SE. Mirrors `assert_within_se_own`.
#[track_caller]
pub fn assert_within_se_own(got: &[f64], want: &[f64], se: &[f64], what: &str) {
    within_se(got, want, se, SE_FRAC_OWN, "SEARCH_SE_OWN", what);
}

/// The body of [`assert_within_se`] at `frac` of the SE; refuses an SE that is
/// not finite and positive. Mirrors `within_se`.
#[track_caller]
fn within_se(got: &[f64], want: &[f64], se: &[f64], frac: f64, class: &str, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert_eq!(se.len(), want.len(), "{what}: SE length");
    assert!(!want.is_empty(), "{what}: empty, nothing is asserted");
    assert!(
        se.iter().all(|s| s.is_finite() && *s > 0.0),
        "{what}: every SE must be finite and positive"
    );
    let mut worst = (0.0f64, 0usize);
    for (i, ((&g, &w), &s)) in got.iter().zip(want).zip(se).enumerate() {
        let z = (g - w).abs() / s;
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
