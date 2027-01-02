//! The fitted weight power: the search
//! against a dense grid of the crate's own profile, its identities, notes and
//! the `None` resolution.

use super::common::resolve_weight_power;
use super::common_tests::{
    assert_abs, assert_dev_close, assert_exact, assert_loglik_not_worse, assert_no_se,
    assert_within_se_own, lcg, MC_SE_K,
};
use super::delta::{delta_bracket, implausibility_note, probe_options, profile};
use super::*;
use crate::{Grouping, PoissonLink, ReStructure};

/// One seeded dataset: `[1, x]` rows, weights spanning `[scale, scale·spread]`
/// (both ends attained), noise variance `(w/scale)^(−delta0)`, and with
/// `groups > 0` a random intercept of SD 0.8 on `i % groups`.
pub(super) struct Set {
    pub(super) x: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) w: Vec<f64>,
    pub(super) ids: GroupIds,
    pub(super) n: usize,
    groups: usize,
}

pub(super) fn normal(st: &mut u64) -> f64 {
    let u1 = 0.5 * (lcg(st) + 1.0) + 1e-12;
    let u2 = 0.5 * (lcg(st) + 1.0);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

pub(super) fn dataset(
    seed: u64,
    n: usize,
    groups: usize,
    scale: f64,
    spread: f64,
    delta0: f64,
) -> Set {
    let mut st = seed;
    let u: Vec<f64> = (0..groups.max(1)).map(|_| 0.8 * normal(&mut st)).collect();
    let mut x = Vec::with_capacity(2 * n);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = lcg(&mut st);
        let r = match i {
            0 => 1.0,
            1 => spread,
            _ => spread.powf(0.5 * (lcg(&mut st) + 1.0)),
        };
        let g = if groups > 0 { u[i % groups] } else { 0.0 };
        x.extend_from_slice(&[1.0, x1]);
        y.push(1.0 + 0.5 * x1 + g + normal(&mut st) * r.powf(-0.5 * delta0));
        w.push(scale * r);
    }
    let ids = GroupIds::new((0..n).map(|i| (i % groups.max(1)) as u32).collect());
    Set {
        x,
        y,
        w,
        ids,
        n,
        groups,
    }
}

impl Set {
    pub(super) fn spec(&self) -> ModelSpec {
        if self.groups > 0 {
            ModelSpec::mixed(Family::Gaussian, ReStructure::intercept())
        } else {
            ModelSpec::fixed(Family::Gaussian)
        }
    }

    fn data<'a>(&'a self, w: Option<&'a [f64]>) -> Data<'a> {
        let mut d = Data::new(&self.x, &self.y, self.n, 2);
        if self.groups > 0 {
            d = d.ids(&self.ids);
        }
        match w {
            Some(w) => d.weights(w),
            None => d,
        }
    }

    fn fit(&self, opts: &FitOptions) -> Fit {
        crate::fit(&self.data(Some(&self.w)), &self.spec(), opts).unwrap()
    }

    /// The best deviance (`−2·loglik`) of the profile on 2001 points over the
    /// bracket, by REML or ML.
    fn grid_best(&self, reml: bool) -> f64 {
        let (lo, hi) = delta_bracket(&self.w);
        let probe = probe_options(&FitOptions::default(), reml);
        let data = self.data(Some(&self.w));
        (0..2001)
            .map(|k| {
                let d = lo + (hi - lo) * k as f64 / 2000.0;
                -2.0 * profile(&data, &self.spec(), &probe, None, d, &[]).0
            })
            .filter(|v| v.is_finite())
            .fold(f64::INFINITY, f64::min)
    }
}

/// WLS datasets: spreads 20 to 1e16, and weights near zero (1e-12 to 1e-8).
fn wls_sets() -> Vec<Set> {
    vec![
        dataset(1, 50, 0, 1.0, 20.0, 1.0),
        dataset(2, 100, 0, 1.0, 1e6, 0.5),
        dataset(3, 60, 0, 1.0, 1e16, 0.0),
        dataset(4, 80, 0, 1e-12, 1e4, 2.0),
    ]
}

/// Random-intercept datasets, the same spreads.
fn mixed_sets() -> Vec<Set> {
    vec![
        dataset(11, 120, 12, 1.0, 20.0, 1.0),
        dataset(12, 200, 20, 1.0, 1e6, 0.5),
        dataset(13, 150, 10, 1.0, 1e16, 0.5),
        dataset(14, 100, 10, 1e-12, 1e3, 0.0),
    ]
}

fn has_search_note(fit: &Fit) -> bool {
    fit.diagnostics.notes.iter().any(|n| {
        matches!(
            n,
            Note::WeightPowerAtBound { .. } | Note::WeightPowerSearchFailures { .. }
        )
    })
}

#[test]
fn delta_bracket_follows_the_weight_spread() {
    // ln(1e28)/ln(s), clamped to [2, 30].
    for (s, want) in [
        (20.0, 28.0 / 20f64.log10()),
        (100.0, 14.0),
        (1e6, 28.0 / 6.0),
        (1.5, 30.0),
        (1e40, 2.0),
    ] {
        let (lo, hi) = delta_bracket(&[3.0, 3.0 * s, 3.0 * s.sqrt()]);
        assert_eq!(lo, -hi, "s = {s}");
        assert_exact(&[hi], &[want], 1.0, &format!("s = {s}: upper end"));
    }
}

/// By REML, through the default call (which resolves to the δ fit on these
/// shapes): δ̂'s deviance is no worse than the grid's best (by more than the
/// DEVIANCE band); no fit fails at spreads up to 1e16; the fit
/// reports REML, its log-likelihood is the profile at δ̂, and δ̂ counts in
/// `df`. Past what `f64` resolves, the search notes its probes.
#[test]
fn reml_search_reaches_the_grid_best() {
    for set in wls_sets().into_iter().chain(mixed_sets()) {
        let fit = set.fit(&FitOptions::default());
        let delta = fit.weight_power();
        assert!(fit.converged() && fit.loglik().is_finite(), "δ̂ = {delta}");
        assert!(fit.weight_power_estimated && fit.reml());
        let what = format!("groups {}: vs the grid's best", set.groups);
        assert_loglik_not_worse(fit.loglik(), -0.5 * set.grid_best(true), &what);
        let probe = probe_options(&FitOptions::default(), true);
        let at = profile(
            &set.data(Some(&set.w)),
            &set.spec(),
            &probe,
            None,
            delta,
            &[],
        )
        .0;
        assert_exact(&[fit.loglik()], &[at], 1.0, "loglik vs the profile at δ̂");
        let claimed = set.fit(&FitOptions {
            weight_power: Some(WeightPower::Fixed(1.0)),
            ..FitOptions::default()
        });
        assert_eq!(fit.df(), claimed.df() + 1);
        assert!(!has_search_note(&fit));
    }
    // Spread 1e16 with the profile peaking near δ = 1.5: from δ ≈ 0.6 the
    // inner fits need the QR kernel and the rescale retry. δ̂ and its
    // log-likelihood against the 110-digit REML maximum, at the data floor.
    let rough = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let fit = rough.fit(&FitOptions::default());
    assert!(fit.converged(), "{:?}", fit.diagnostics.notes);
    assert_abs(
        &[fit.weight_power(), fit.loglik()],
        &[HI_PREC_MAX.0, HI_PREC_MAX.1],
        DATA_FLOOR,
        "δ̂ and loglik vs the 110-digit maximum",
    );
    let notes = &fit.diagnostics.notes;
    assert!(
        !notes
            .iter()
            .any(|n| matches!(n, Note::WeightPowerSearchFailures { .. })),
        "{notes:?}"
    );
}

/// Spread 1e16 at δ = −1.5: the internal θ̂ (about 7e-5) is below `PIN_THETA`,
/// but zeroing it costs about 281 log-likelihood units, so the incumbent check
/// keeps it. A pinned fit would equal the WLS fit, the same model with no
/// random intercept.
#[test]
fn a_pin_that_costs_deviance_is_undone() {
    let set = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let opts = FitOptions {
        weight_power: Some(WeightPower::Fixed(-1.5)),
        reml: Some(true),
        ..FitOptions::default()
    };
    let mixed = set.fit(&opts);
    let wls = crate::fit(
        &Data::new(&set.x, &set.y, set.n, 2).weights(&set.w),
        &ModelSpec::fixed(Family::Gaussian),
        &opts,
    )
    .unwrap();
    assert!(mixed.converged() && mixed.varcorr(0)[0] > 0.0);
    assert!(
        mixed.loglik() - wls.loglik() > 200.0,
        "{} vs {}",
        mixed.loglik(),
        wls.loglik()
    );
}

/// The δ dataset (spread 1e16) with a second, crossed random intercept on
/// `i % 7`, at δ = −2 by REML, from the warm start θ = (10, 10). The crossed
/// shape keeps the Gram kernel, so this note is its only guard.
/// Intercept-only crossed extras route to the dense kernel (`Solver::NoZ` in
/// `classify_design`). From this start the search stops at θ̂ near the start,
/// in the pivot noise (loglik −2349.31, pivot term 10.0, measured
/// 2026-11-15), neither on the box nor at an undone pin, so no retry runs.
/// From the cold start the rescale retry moves the pin's θ near 1 and the fit
/// is precise (loglik −2132.51, no note).
#[test]
fn a_crossed_fit_under_wide_weights_is_precision_limited() {
    let set = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let ids = set
        .ids
        .clone()
        .extra((0..150).map(|i| (i % 7) as u32).collect());
    let spec = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept().extra(Grouping::crossed()),
    );
    let opts = FitOptions {
        weight_power: Some(WeightPower::Fixed(-2.0)),
        reml: Some(true),
        ..FitOptions::default()
    };
    let data = Data::new(&set.x, &set.y, set.n, 2)
        .ids(&ids)
        .weights(&set.w);
    let start = StartValues::new(vec![], vec![10.0, 10.0]);
    let fit = crate::fit_with_start(&data, &spec, &start, &opts).unwrap();
    let notes = &fit.diagnostics.notes;
    assert!(
        notes.iter().any(|n| matches!(n, Note::PrecisionLimited)),
        "{notes:?}"
    );
}

/// The crossed model of the test above routes to the dense kernel
/// (`classify_design`), so this one forces the same model through the sparse
/// kernel (`fit_mle_sparse_pub`), whose `cxy` holds the X̃ Gram the pivot term
/// reads, and through the dense one (`fit_mle_noz_pub`), on the working
/// weights `w^−2` by REML. Both fits stop in the pivot noise and both carry
/// `PrecisionLimited`.
#[test]
fn a_sparse_routed_fit_computes_the_pivot_noise() {
    use super::common::spec_sized_from_ids;
    use super::{fit_mle_noz_pub, fit_mle_sparse_pub};
    let set = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let ids = set
        .ids
        .clone()
        .extra((0..150).map(|i| (i % 7) as u32).collect());
    let spec = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept().extra(Grouping::crossed()),
    );
    let (sized, ids, _) = spec_sized_from_ids(&spec, &ids, true);
    let w: Vec<f64> = set.w.iter().map(|w| w.powf(-2.0)).collect();
    let opts = FitOptions {
        reml: Some(true),
        ..FitOptions::default()
    };
    for kernel in ["dense", "sparse"] {
        let f = if kernel == "sparse" {
            fit_mle_sparse_pub
        } else {
            fit_mle_noz_pub
        };
        let fit = f(
            &set.x,
            &set.y,
            Some(&w),
            None,
            set.n,
            2,
            &sized,
            &ids.primary,
            &ids.extra,
            None,
            &opts,
        );
        let notes = &fit.diagnostics.notes;
        assert!(
            notes.iter().any(|n| matches!(n, Note::PrecisionLimited)),
            "{kernel}: loglik {}, {notes:?}",
            fit.loglik()
        );
    }
}

/// At δ = 1 and δ = 0 the profile is the REML log-likelihood of the
/// claimed fit and of the fit without weights.
#[test]
fn profile_at_one_and_zero_is_the_claimed_and_the_unweighted_fit() {
    let probe = probe_options(&FitOptions::default(), true);
    let reml = |power| FitOptions {
        weight_power: power,
        reml: Some(true),
        ..FitOptions::default()
    };
    for set in wls_sets().into_iter().chain(mixed_sets()) {
        let data = set.data(Some(&set.w));
        let claimed = set.fit(&reml(Some(WeightPower::Fixed(1.0)))).loglik();
        let plain = crate::fit(&set.data(None), &set.spec(), &reml(None))
            .unwrap()
            .loglik();
        for (d, want) in [(1.0, claimed), (0.0, plain)] {
            let got = profile(&data, &set.spec(), &probe, None, d, &[]).0;
            assert_exact(&[got], &[want], 1.0, &format!("δ = {d}"));
        }
    }
}

/// `w → 10·w` moves σ² only.
#[test]
fn scaling_the_weights_leaves_delta_and_beta() {
    for set in [
        dataset(1, 50, 0, 1.0, 20.0, 1.0),
        dataset(11, 120, 12, 1.0, 20.0, 1.0),
    ] {
        let a = set.fit(&FitOptions::default());
        let w10: Vec<f64> = set.w.iter().map(|w| 10.0 * w).collect();
        let b = crate::fit(&set.data(Some(&w10)), &set.spec(), &FitOptions::default()).unwrap();
        assert_no_se(&[b.weight_power()], &[a.weight_power()], "δ̂ after w → 10·w");
        assert_within_se_own(b.beta(), a.beta(), a.se(), "β after w → 10·w");
    }
}

/// A named `Estimate` with `reml = Some(false)` maximizes the ML
/// log-likelihood (the same grid check) and reports ML.
#[test]
fn ml_search_reaches_the_ml_grid_best() {
    let opts = FitOptions {
        weight_power: Some(WeightPower::Estimate),
        reml: Some(false),
        ..FitOptions::default()
    };
    for set in [
        dataset(2, 100, 0, 1.0, 1e6, 0.5),
        dataset(12, 200, 20, 1.0, 1e6, 0.5),
    ] {
        let fit = set.fit(&opts);
        assert!(!fit.reml() && fit.weight_power_estimated);
        let what = format!("groups {}: vs the grid's best", set.groups);
        assert_loglik_not_worse(fit.loglik(), -0.5 * set.grid_best(false), &what);
    }
}

/// With at most `p` rows off the common weight the profile goes flat; on
/// this dataset it rises to the bracket's end at rounding level.
#[test]
fn a_flat_profile_ends_at_the_bound_with_a_note() {
    let mut set = dataset(7, 40, 0, 1.0, 1.0, 0.0);
    set.w = vec![1.0; 40];
    set.w[0] = 3.0;
    let fit = set.fit(&FitOptions::default());
    let note = fit
        .diagnostics
        .notes
        .iter()
        .find_map(|n| match n {
            Note::WeightPowerAtBound {
                delta,
                lower,
                upper,
            } => Some((*delta, *lower, *upper)),
            _ => None,
        })
        .expect("a note");
    assert_eq!(note, (fit.weight_power(), -30.0, 30.0));
    assert!(fit.weight_power() > 20.0 && fit.converged());
}

/// The fit's notes of the search: (whether it is at the bound, whether
/// probes failed).
fn search_notes(fit: &Fit) -> (bool, bool) {
    let notes = &fit.diagnostics.notes;
    (
        notes
            .iter()
            .any(|n| matches!(n, Note::WeightPowerAtBound { .. })),
        notes
            .iter()
            .any(|n| matches!(n, Note::WeightPowerSearchFailures { .. })),
    )
}

/// Weights in [1e96, 1e100], up to the largest allowed, on noise steeper than
/// any power keeping `wᵢ^δ` within 1e±250: the bracket narrows to
/// ±ln(1e250)/ln(1e100) = ±2.5 (the spread alone gives ±7), no probe
/// fails, and the fit ends at the bound with its note and finite model and
/// robust SEs.
#[test]
fn huge_weights_narrow_the_bracket_and_the_fit_ends_at_the_bound() {
    for (seed, delta0) in [(6, 5.0), (13, 4.0), (0, 3.0)] {
        let set = dataset(seed, 60, 0, 1e96, 1e4, delta0);
        let (lower, upper) = delta_bracket(&set.w);
        let narrowed = 1e250_f64.ln() / 1e100_f64.ln();
        assert_eq!(lower, -upper);
        assert_exact(&[upper], &[narrowed], 1.0, "bracket upper end");
        for se_type in [SeType::Model, SeType::Robust] {
            let fit = set.fit(&FitOptions {
                se_type: Some(se_type),
                ..FitOptions::default()
            });
            assert!(fit.converged() && fit.loglik().is_finite(), "seed {seed}");
            assert!(
                fit.se().iter().all(|v| v.is_finite()),
                "seed {seed}: {:?}",
                fit.se()
            );
            assert_eq!(search_notes(&fit), (true, false), "seed {seed}");
            assert_no_se(&[fit.weight_power()], &[upper], "δ̂ at the bracket's end");
        }
    }
}

/// Weights in [1e12, 1e13] on noise steeper than the bracket: the spread alone
/// gives ±28, past the overflow of `w^δ` near 23.6; the bracket stops at
/// ln(1e250)/ln(1e13) ≈ 19.2, so the probe stays finite and the fit there
/// carries the bound note alone.
#[test]
fn large_weights_keep_the_bound_probe_finite() {
    let set = dataset(3, 60, 0, 1e12, 10.0, 25.0);
    let (_, upper) = delta_bracket(&set.w);
    assert_exact(
        &[upper],
        &[1e250_f64.ln() / (1e13_f64).ln()],
        1.0,
        "bracket upper end",
    );
    let fit = set.fit(&FitOptions::default());
    assert!(fit.converged() && fit.se().iter().all(|v| v.is_finite()));
    assert_eq!(search_notes(&fit), (true, false));
}

/// `None` resolves to the δ fit only on a Gaussian REML fit with
/// weights not all equal, at most one grouping factor and at least 20 rows.
/// The same fit with extra groupings takes the weights as given and carries
/// [`Note::WeightPowerNotEstimated`], once; no other fit carries it.
#[test]
fn none_resolves_to_estimate_only_in_scope() {
    let ols = dataset(7, 40, 0, 1.0, 20.0, 1.0);
    let mixed = dataset(17, 40, 4, 1.0, 20.0, 1.0);
    let crossed_ids = mixed
        .ids
        .clone()
        .extra((0..40).map(|i| (i % 3) as u32).collect());
    // Each of the 4 primary groups splits in two children.
    let nested_ids = mixed.ids.clone().extra(
        (0..40)
            .map(|i| ((i % 4) * 2 + (i / 4) % 2) as u32)
            .collect(),
    );
    let ids_19 =
        GroupIds::new(mixed.ids.primary[..19].to_vec()).extra(crossed_ids.extra[0][..19].to_vec());
    let crossed = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept().extra(Grouping::crossed()),
    );
    let nested = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept().extra(Grouping::nested()),
    );
    let poisson = ModelSpec::fixed(Family::Poisson {
        link: PoissonLink::Log,
    });
    let poisson_crossed = ModelSpec::mixed(
        Family::Poisson {
            link: PoissonLink::Log,
        },
        ReStructure::intercept().extra(Grouping::crossed()),
    );
    let counts: Vec<f64> = ols.y.iter().map(|v| v.abs().round()).collect();
    let mixed_counts: Vec<f64> = mixed.y.iter().map(|v| v.abs().round()).collect();
    let equal = vec![2.0; 40];
    let reml = |r| FitOptions {
        reml: r,
        ..FitOptions::default()
    };
    let fixed_1 = FitOptions {
        weight_power: Some(WeightPower::Fixed(1.0)),
        ..FitOptions::default()
    };
    let (ols_spec, mixed_spec) = (ols.spec(), mixed.spec());
    // (name, data, model, options, whether `None` resolves to the δ fit,
    // whether the fit carries `WeightPowerNotEstimated`)
    type Row<'a> = (&'a str, Data<'a>, &'a ModelSpec, FitOptions, bool, bool);
    let rows: Vec<Row> = vec![
        (
            "19 rows",
            Data::new(&ols.x[..38], &ols.y[..19], 19, 2).weights(&ols.w[..19]),
            &ols_spec,
            reml(None),
            false,
            false,
        ),
        (
            "weights all equal",
            ols.data(Some(&equal)),
            &ols_spec,
            reml(None),
            false,
            false,
        ),
        (
            "no weights",
            ols.data(None),
            &ols_spec,
            reml(None),
            false,
            false,
        ),
        (
            "crossed, REML",
            mixed.data(Some(&mixed.w)).ids(&crossed_ids),
            &crossed,
            reml(None),
            false,
            true,
        ),
        (
            "nested, REML",
            mixed.data(Some(&mixed.w)).ids(&nested_ids),
            &nested,
            reml(Some(true)),
            false,
            true,
        ),
        (
            "crossed, ML",
            mixed.data(Some(&mixed.w)).ids(&crossed_ids),
            &crossed,
            reml(Some(false)),
            false,
            false,
        ),
        (
            "crossed, weights all equal",
            mixed.data(Some(&equal)).ids(&crossed_ids),
            &crossed,
            reml(None),
            false,
            false,
        ),
        (
            "crossed, no weights",
            mixed.data(None).ids(&crossed_ids),
            &crossed,
            reml(None),
            false,
            false,
        ),
        (
            "crossed, weight_power named",
            mixed.data(Some(&mixed.w)).ids(&crossed_ids),
            &crossed,
            fixed_1,
            false,
            false,
        ),
        (
            "crossed, 19 rows",
            Data::new(&mixed.x[..38], &mixed.y[..19], 19, 2)
                .weights(&mixed.w[..19])
                .ids(&ids_19),
            &crossed,
            reml(None),
            false,
            false,
        ),
        (
            "Poisson, crossed",
            Data::new(&mixed.x, &mixed_counts, 40, 2)
                .weights(&mixed.w)
                .ids(&crossed_ids),
            &poisson_crossed,
            reml(None),
            false,
            false,
        ),
        (
            "Poisson",
            Data::new(&ols.x, &counts, 40, 2).weights(&ols.w),
            &poisson,
            reml(None),
            false,
            false,
        ),
        (
            "ML",
            ols.data(Some(&ols.w)),
            &ols_spec,
            reml(Some(false)),
            false,
            false,
        ),
        (
            "OLS, reml None",
            ols.data(Some(&ols.w)),
            &ols_spec,
            reml(None),
            true,
            false,
        ),
        (
            "OLS, REML",
            ols.data(Some(&ols.w)),
            &ols_spec,
            reml(Some(true)),
            true,
            false,
        ),
        (
            "random intercept",
            mixed.data(Some(&mixed.w)),
            &mixed_spec,
            reml(None),
            true,
            false,
        ),
    ];
    for (name, data, spec, opts, estimate, note) in rows {
        let want = if estimate {
            WeightPower::Estimate
        } else {
            WeightPower::Fixed(1.0)
        };
        assert_eq!(resolve_weight_power(spec, &data, &opts), Ok(want), "{name}");
        let fit = crate::fit(&data, spec, &opts).unwrap();
        assert_eq!(fit.weight_power_estimated, estimate, "{name}");
        let notes = fit.diagnostics.notes.iter();
        let count = notes
            .filter(|n| matches!(n, Note::WeightPowerNotEstimated))
            .count();
        assert_eq!(count, usize::from(note), "{name}");
    }
    // The in-scope call fits the power; the 19-row call takes the weights as given.
    assert_ne!(ols.fit(&FitOptions::default()).weight_power(), 1.0);
}

/// The weight-power notes as `(level, δ, factor)`: 1 for
/// `WeightPowerOutsideUnit` (factor NaN), 2 for `WeightPowerImplausible`.
fn levels(notes: &[Note]) -> Vec<(u8, f64, f64)> {
    notes
        .iter()
        .filter_map(|n| match *n {
            Note::WeightPowerOutsideUnit { delta } => Some((1, delta, f64::NAN)),
            Note::WeightPowerImplausible { delta, factor } => Some((2, delta, factor)),
            _ => None,
        })
        .collect()
}

/// [`implausibility_note`] as [`levels`] reads it.
fn level(delta: f64, w: &[f64], at_bound: bool) -> Vec<(u8, f64, f64)> {
    levels(
        &implausibility_note(delta, w, at_bound)
            .into_iter()
            .collect::<Vec<_>>(),
    )
}

/// The two levels on δ̂ alone: [0, 1] and [−1, 2] are closed, the factor
/// `s^|δ̂ − 1|` must pass 10, Level 2 replaces Level 1, and `WeightPowerAtBound`
/// silences Level 1 only.
#[test]
fn implausibility_levels_follow_delta_the_spread_and_the_bound() {
    let wide = [2.0, 2e6, 2e3]; // s = 1e6
    let narrow = [2.0, 6.0]; // s = 3
    for d in [0.0, 1.0, 0.5] {
        assert!(level(d, &wide, false).is_empty(), "{d}");
    }
    for d in [-1.0, 2.0, -0.5, 1.5] {
        let got = level(d, &wide, false);
        assert!(matches!(got[..], [(1, x, _)] if x == d), "{d}: {got:?}");
        assert!(level(d, &wide, true).is_empty(), "{d}");
    }
    // Outside [−1, 2]: factor 3^2 = 9 stays Level 1, 3^2.2 = 11.2 is Level 2.
    assert!(matches!(level(3.0, &narrow, false)[..], [(1, ..)]));
    assert!(level(3.0, &narrow, true).is_empty());
    let got = level(-1.2, &narrow, false);
    assert!(matches!(got[..], [(2, d, _)] if d == -1.2), "{got:?}");
    assert_exact(&[got[0].2], &[3f64.powf(2.2)], 1.0, "factor 3^2.2");
    for at_bound in [false, true] {
        let got = level(3.0, &wide, at_bound);
        assert!(matches!(got[..], [(2, ..)]), "{got:?}");
        assert_exact(&[got[0].2], &[1e12], 1.0, "factor at the bound");
    }
    // Far past the double range: the comparison holds in logs.
    let got = level(-30.0, &[1.0, 1e300], false);
    assert!(
        matches!(got[..], [(2, _, f)] if f == f64::INFINITY),
        "{got:?}"
    );
}

/// Through the fit: δ̂ well past 2 on weights spread 20 sets Level 2 with the
/// factor on the caller's weights (scaled near 1e-12); δ̂ in (1, 2] sets Level 1;
/// a fixed power outside [0, 1] sets neither.
#[test]
fn the_fit_sets_the_level_its_estimate_reaches() {
    let far = dataset(5, 200, 0, 1e-12, 20.0, 5.0);
    let fit = far.fit(&FitOptions::default());
    let delta = fit.weight_power();
    let got = levels(&fit.diagnostics.notes);
    assert!(
        matches!(got[..], [(2, d, _)] if d == delta),
        "δ̂ = {delta}: {got:?}"
    );
    assert_exact(
        &[got[0].2],
        &[20f64.powf((delta - 1.0).abs())],
        1.0,
        "factor",
    );

    let near = dataset(5, 200, 0, 1.0, 20.0, 1.5);
    let fit = near.fit(&FitOptions::default());
    let delta = fit.weight_power();
    let got = levels(&fit.diagnostics.notes);
    assert!(
        delta > 1.0 && delta <= 2.0 && matches!(got[..], [(1, d, _)] if d == delta),
        "δ̂ = {delta}: {got:?}"
    );

    for power in [3.0, -0.5] {
        let fixed = far.fit(&FitOptions {
            weight_power: Some(WeightPower::Fixed(power)),
            ..FitOptions::default()
        });
        assert!(levels(&fixed.diagnostics.notes).is_empty(), "{power}");
    }
}

/// The REML maxima of `dataset(13, 150, 10, 1.0, 1e16, 1.5)` at fixed δ, from
/// an evaluation of the same criterion in 110-digit arithmetic
/// (`validation/tools/prep/delta_reml_reference.py` on
/// `validation/data/simulated/delta_weights_seed13.csv`, `profile` mode), with
/// every digit the script prints. Under these weights the inner fits need the
/// QR kernel (δ ≥ 0.7) or the rescale retry (δ ≤ −1.5, and the box from
/// δ = 0.6 up).
const HI_PREC_REF: [(f64, f64); 5] = [
    (-2.0, -2311.6416712275),
    (-1.5, -1685.8949542837),
    (0.7, 867.1635428643),
    (1.0, 1194.9951306778),
    (1.5, 1601.8485274519),
];

/// The free REML maximum of the same dataset over δ: the argmax δ̂ = 1.501618
/// of the 110-digit profile, and the script's `profile` value there.
const HI_PREC_MAX: (f64, f64) = (1.501618, 1601.8574751121);

/// The data floor of the fits near δ = 1.5 on that dataset, absolute on δ̂ and
/// on the log-likelihood: one ulp of y on its heaviest rows moves the profile
/// by up to 3.3e-5 and the profile's round-off reaches 2.6e-4. A fit stopped
/// at the box edge, 0.15 short, still fails it.
const DATA_FLOOR: f64 = 1e-3;

/// The data the `HI_PREC_REF` script read are the rows of the test dataset:
/// x1, g and w bit for bit, and y bit for bit on the anchor, where the file
/// was written. One ulp of y on the heaviest rows moves the profile by up to
/// 3.3e-5 (`DATA_FLOOR`), so a class band on y would no longer say these are
/// the reference's data.
#[test]
fn the_reference_data_is_the_test_dataset() {
    let set = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let csv = include_str!("../../../validation/data/simulated/delta_weights_seed13.csv");
    let (mut y, mut w) = (Vec::new(), Vec::new());
    for (i, line) in csv.lines().skip(1).enumerate() {
        let f: Vec<f64> = line.split(',').map(|v| v.parse().unwrap()).collect();
        assert_eq!(f[0].to_bits(), set.x[2 * i + 1].to_bits(), "x1, row {i}");
        assert_eq!(f[3] as usize, i % 10, "g, row {i}");
        y.push(f[1]);
        w.push(f[2]);
    }
    assert_eq!(y.len(), set.n);
    assert_eq!(w, set.w, "w");
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    assert_eq!(y, set.y, "y");
    // Off the anchor `powf` and the normal draws round y differently: y is
    // built from a few libm calls, each within a few ulp, so the two differ by
    // a few tens of ε; 1e-14 is about 45ε.
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        const Y_OFF_ANCHOR_REL: f64 = 1e-14;
        for (i, (a, b)) in y.iter().zip(&set.y).enumerate() {
            assert!(
                (a - b).abs() <= Y_OFF_ANCHOR_REL * b.abs(),
                "y, row {i}: {a} vs {b}"
            );
        }
    }
}

fn hi_prec_ref(delta: f64) -> f64 {
    HI_PREC_REF.iter().find(|r| r.0 == delta).unwrap().1
}

/// A `Fixed(delta)` REML fit of `set` through the public door, cold or from
/// the caller-unit θ start `start`.
fn fixed_power_fit(set: &Set, delta: f64, start: Option<f64>) -> Fit {
    let opts = FitOptions {
        weight_power: Some(WeightPower::Fixed(delta)),
        reml: Some(true),
        ..FitOptions::default()
    };
    match start {
        Some(t) => crate::fit_with_start(
            &set.data(Some(&set.w)),
            &set.spec(),
            &StartValues::new(vec![], vec![t]),
            &opts,
        )
        .unwrap(),
        None => set.fit(&opts),
    }
}

/// `Fixed(1.5)`: θ̂ is past the box at the plain weight scale and the Gram
/// deviance is lost in rounding there (r²/y′Wy about 1e-23), so the fit
/// moves to the QR kernel and rescales. It reaches the reference at the data
/// floor, and σ̂² is within [`MC_SE_K`] SEs of the generating residual
/// variance at the weight scale's centre (1).
#[test]
fn fixed_power_one_point_five_reaches_the_reference() {
    let set = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let fit = fixed_power_fit(&set, 1.5, None);
    assert!(fit.converged(), "{:?}", fit.diagnostics.notes);
    assert_abs(
        &[fit.loglik()],
        &[hi_prec_ref(1.5)],
        DATA_FLOOR,
        "loglik vs the reference",
    );
    // The SE of a REML σ̂² on ν = n − p residual df is σ̂²·√(2/ν).
    let se = fit.dispersion * (2.0 / (set.n - 2) as f64).sqrt();
    assert!(
        (fit.dispersion - 1.0).abs() < MC_SE_K * se,
        "σ̂² {} must sit within MC_SE_K SEs ({se}) of the truth 1",
        fit.dispersion
    );
}

/// `Fixed(1.0)` and `Fixed(0.7)`: both stop at the Gram precision wall on the
/// Gram kernel alone; on the QR kernel they reach the reference.
#[test]
fn fixed_powers_one_and_point_seven_reach_the_reference() {
    let set = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    for delta in [1.0, 0.7] {
        let fit = fixed_power_fit(&set, delta, None);
        assert!(fit.converged(), "δ {delta}");
        assert_dev_close(
            -2.0 * fit.loglik(),
            -2.0 * hi_prec_ref(delta),
            &format!("δ {delta}: vs the reference"),
        );
    }
}

/// δ ∈ {0.6, 0.7, 0.8, 0.95}: θ̂ in kernel units is past the box at the plain
/// weight scale. From the cold start and the warm starts 0.1, 1, 10 and 100
/// (caller units) no fit ends with `VarianceAtLimit`; at 0.7 every start
/// reaches the reference, and at 0.8 and 0.95 every start's deviance agrees
/// with the others within the largest of their precision estimates (glmm's
/// own output: the fits are compared with each other). δ = 0.6 is fitted cold
/// only, so it has no start to agree with: from a warm start its search can
/// stop just inside the box (kernel θ̂ 999.995 against the box test's
/// 999.999), where no retry starts and no note fires.
#[test]
fn upper_powers_leave_the_box_from_every_start() {
    let set = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let opts = FitOptions {
        reml: Some(true),
        ..FitOptions::default()
    };
    let mut checked = 0;
    for delta in [0.6, 0.7, 0.8, 0.95] {
        let w = super::working_weights(&set.w, delta);
        let data = Data::new(&set.x, &set.y, set.n, 2)
            .ids(&set.ids)
            .weights(&w);
        let starts: &[Option<f64>] = if delta == 0.6 {
            &[None]
        } else {
            &[None, Some(0.1), Some(1.0), Some(10.0), Some(100.0)]
        };
        let mut rows = Vec::new();
        for &start in starts {
            let sv = start.map(|t| StartValues::new(vec![], vec![t]));
            let (fit, mut fws) =
                super::fit_keep_workspace(&data, &set.spec(), sv.as_ref(), &opts).unwrap();
            let notes = &fit.diagnostics.notes;
            assert!(
                fit.converged() && !notes.iter().any(|n| matches!(n, Note::VarianceAtLimit)),
                "δ {delta} start {start:?}: {notes:?}"
            );
            if delta == 0.7 {
                assert_dev_close(
                    -2.0 * fit.loglik(),
                    -2.0 * hi_prec_ref(0.7),
                    &format!("δ 0.7 start {start:?}: vs the reference"),
                );
            }
            rows.push((-2.0 * fit.loglik(), fws.lmm_endpoint_precision()));
            checked += 1;
        }
        let e = rows.iter().fold(0.0f64, |m, r| m.max(r.1));
        for &(d, _) in &rows {
            assert!(
                (d - rows[0].0).abs() <= e,
                "δ {delta}: deviance {d} against {} (E {e:e})",
                rows[0].0
            );
        }
    }
    assert_eq!(checked, 16);
}

/// δ = −2 and −1.5: the kernel θ̂ at the plain weight scale is tiny (about
/// 8.5e-7 at δ = −2, below the final search radius and the pin threshold),
/// so on the Gram search alone the endpoint depends on the start and the pin
/// is undone with no note. The rescale retry brings θ near 1 and every start
/// reaches the reference: the cold start and the caller-unit starts 1e-3,
/// 1e-2, 0.1, 1, 10 and 100. From 10 and 100 the Gram search stops in the
/// noise of the intercept's pivot (`LmmKernel::pivot_noise`), and the QR
/// kernel takes over first. The δ = −1.5 cold fit carries no
/// `PrecisionLimited`.
#[test]
fn negative_powers_reach_the_reference_from_every_start() {
    let set = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let mut checked = 0;
    for delta in [-2.0, -1.5] {
        for start in [
            None,
            Some(1e-3),
            Some(1e-2),
            Some(0.1),
            Some(1.0),
            Some(10.0),
            Some(100.0),
        ] {
            let fit = fixed_power_fit(&set, delta, start);
            assert!(fit.converged(), "δ {delta} start {start:?}");
            assert_dev_close(
                -2.0 * fit.loglik(),
                -2.0 * hi_prec_ref(delta),
                &format!("δ {delta} start {start:?}: vs the reference"),
            );
            if delta == -1.5 && start.is_none() {
                let notes = &fit.diagnostics.notes;
                assert!(
                    !notes.iter().any(|n| matches!(n, Note::PrecisionLimited)),
                    "{notes:?}"
                );
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 14);
}
