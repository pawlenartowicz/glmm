//! Unified fit-core tests: the reuse gate (`fit_on`-on-reused-ws vs `fit_cold`,
//! near-identity), route pinning (build_workspace classification + fit_on shape
//! panic), and the `FitView` accessor surface. The frozen goldens only ever fit
//! throwaway workspaces at `n == sized shape`, so they cannot catch stale state,
//! `n_max` over-reads, or option-reset misses — this suite is that guard.

use super::{build_workspace, fit_on, AgqCores, FitKind, FitWorkspace, NonZeroUsize};
use crate::fit::{
    common_tests::{
        assert_dev_close, assert_exact, assert_loglik_not_worse, assert_no_se,
        assert_within_se_own, lcg, nested_slope_case, nested_slope_spellings,
        weighted_collinear_ols_fixture,
    },
    spec_sized_from_ids,
};
use crate::test_support::{fit_cold, fit_warm_wo};
use crate::SeFor;
use crate::{
    BinomialLink, Data, Family, FitOptions, GroupIds, Grouping, GroupingRelation, ModelSpec,
    ReStructure,
};

// --- case builders (deterministic, no RNG) ---

fn ols_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let n = 30;
    let p = 3;
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let a = i as f64;
        let b = ((i * 5) % 7) as f64 - 3.0;
        x.extend_from_slice(&[1.0, a, b]);
        y.push(0.7 + 1.1 * a - 0.5 * b + ((i % 3) as f64 - 1.0));
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: None,
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![1, 2]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, GroupIds::default(), opts)
}

/// A fixed-effects Poisson(log) dataset (n=30, p=2, `re: None`) — routes to
/// `FitKind::Glm`. Deterministic, no RNG (the LCG is seeded, not random).
fn glm_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let n = 30;
    let p = 2;
    let mut st = 7u64;
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = 0.4 * lcg(&mut st);
        x.extend_from_slice(&[1.0, x1]);
        let eta: f64 = 0.5 + 0.6 * x1;
        y.push(eta.exp().round());
    }
    let model = ModelSpec {
        family: Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        re: None,
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, GroupIds::default(), opts)
}

fn lmm_intercept_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let n_clusters = 6usize;
    let per = 8usize;
    let n = n_clusters * per;
    let p = 2usize;
    let mut st = 13u64;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut ids_v = vec![0u32; n];
    for i in 0..n {
        ids_v[i] = (i % n_clusters) as u32;
        // deterministic pseudo-noise via a tiny LCG
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x1 = ((st >> 33) as f64 / (1u64 << 31) as f64) - 1.0;
        x[i * 2] = 1.0;
        x[i * 2 + 1] = x1;
        let re = 0.3 * ((ids_v[i] as f64) - (n_clusters as f64) / 2.0);
        y[i] = 0.5 + 0.4 * x1 + re + 0.1 * ((i % 5) as f64 - 2.0);
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts)
}

fn glmm_binomial_intercept_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let n_clusters = 8usize;
    let per = 16usize;
    let n = n_clusters * per;
    let p = 2usize;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut ids_v = vec![0u32; n];
    for i in 0..n {
        let c = i / per;
        ids_v[i] = c as u32;
        let x1 = ((i % per) as f64) / (per as f64) - 0.5;
        x[i * 2] = 1.0;
        x[i * 2 + 1] = x1;
        // Deterministic 0/1 with cluster shift + slope signal; not separable.
        let eta = -0.2 + 0.9 * x1 + 0.4 * (c as f64 - 3.5);
        y[i] = if (eta + ((i * 7 % 11) as f64 - 5.0) * 0.15) > 0.0 {
            1.0
        } else {
            0.0
        };
    }
    let model = ModelSpec {
        family: Family::Binomial {
            link: BinomialLink::Logit,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts)
}

/// The crossed-extra shape at binomial family: primary random intercept plus one
/// crossed intercept-only extra grouping, inside the dense GLMM envelope.
/// Deterministic 0/1 responses, same construction as
/// [`glmm_binomial_intercept_case`].
fn crossed_extra_glmm_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let g1 = 6usize; // primary intercept groups
    let g2 = 4usize; // crossed extra groups
    let n = 96usize;
    let p = 2usize;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut pid = vec![0u32; n];
    let mut eid = vec![0u32; n];
    for i in 0..n {
        let c1 = i % g1;
        let c2 = (i / g1) % g2;
        pid[i] = c1 as u32;
        eid[i] = c2 as u32;
        let x1 = ((i % 8) as f64) / 8.0 - 0.5;
        x[i * 2] = 1.0;
        x[i * 2 + 1] = x1;
        let eta = -0.1 + 0.8 * x1 + 0.3 * (c1 as f64 - 2.5) + 0.25 * (c2 as f64 - 1.5);
        y[i] = if (eta + ((i * 7 % 11) as f64 - 5.0) * 0.15) > 0.0 {
            1.0
        } else {
            0.0
        };
    }
    let model = ModelSpec {
        family: Family::Binomial {
            link: BinomialLink::Logit,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: vec![],
            }],
        }),
    };
    let ids = GroupIds {
        primary: pid,
        extra: vec![eid],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts)
}

/// UNBALANCED nesting, Gaussian: 4 parents, parent 0 owning 3 children and the
/// rest 2, child ids globalized as `3·parent + child`. `spec_sized_from_ids`
/// takes `n_per_parent` from the widest parent (3), so the build capacity is
/// `4·3 = 12` while the draw only reaches child id 10 — 11 used levels. That gap
/// is the under-filled case the capacity pin must accept.
fn nested_unbalanced_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let children_per_parent = [3usize, 2, 2, 2];
    let rows_per_child = 4usize;
    let p = 2usize;
    let mut st = 7u64;
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut pid = Vec::new();
    let mut eid = Vec::new();
    for (parent, &kids) in children_per_parent.iter().enumerate() {
        let u_p = 0.5 * lcg(&mut st);
        for child in 0..kids {
            let u_c = 0.3 * lcg(&mut st);
            for _ in 0..rows_per_child {
                let x1 = lcg(&mut st);
                x.extend_from_slice(&[1.0, x1]);
                y.push(0.4 + 0.6 * x1 + u_p + u_c + 0.2 * lcg(&mut st));
                pid.push(parent as u32);
                eid.push((3 * parent + child) as u32);
            }
        }
    }
    let n = y.len();
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::NestedWithin,
                slopes: vec![],
            }],
        }),
    };
    let ids = GroupIds {
        primary: pid,
        extra: vec![eid],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts)
}

// --- FitView accessor surface ---

#[test]
fn fitview_accessors_match_fit_for_ols() {
    let (x, y, n, p, model, ids, opts) = ols_case();
    let cold = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let v = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
    assert!(v.converged());
    assert_eq!(v.converged(), cold.converged());
    // OLS t_sq is target-compact: slot k is the k-th SE column's (β/se)².
    assert_eq!(v.t_sq().len(), opts.se_for.columns(p).len());
    assert_eq!(v.betas().len(), p);
    assert_exact(v.betas(), &cold.beta, 1.0, "betas vs fit_cold");
    for (k, &t) in opts.se_for.columns(p).iter().enumerate() {
        let t = t as usize;
        let want = (cold.beta[t] / cold.se[t]).powi(2);
        assert_exact(
            &[v.t_sq()[k]],
            &[want],
            1.0,
            &format!("t_sq[{k}] (target {t})"),
        );
    }
}

/// The one diagnostics carrier agrees with what `into_fit` materializes into
/// `Fit`, on all three shapes that reach it differently: OLS (a detection route
/// with no θ), the LMM's dense kernel, and the LMM's sparse kernel (both of
/// which report θ boundary state AND a recorded pivot).
/// Every case here is well-conditioned, so `ill_conditioned` must be false and
/// every pivot must sit far above its floor — this is the negative control for
/// the flag, and it is the case the alloc gate below profiles. The sparse
/// design's measured pivot ratio is 0.998, twelve decades clear of
/// `lmm::PIVOT_MIN`.
#[test]
fn fitview_diagnostics_agree_with_materialized_fit() {
    let (x, y, n, p, model, ids, opts) = ols_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let d = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .diagnostics();
    let cold = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    assert_eq!(d.converged, cold.converged());
    // OLS has no θ, so both sides of the carrier↔`Fit` agreement are pinned at
    // their absent-state values rather than agreeing about anything: assert the
    // values, not the equality. `boundary_hit == 1` is what `singular` reads,
    // and neither can ever become true on this route (see `ols.rs`'s note at
    // the `diagnostics` field). The LMM case below is where they carry state.
    assert_eq!(d.boundary_hit, 0, "OLS has no θ to pin");
    assert!(!cold.singular(), "OLS reports no variance component");
    assert!(!d.ill_conditioned);
    assert!(d.pivot > crate::ols::PIVOT_MIN, "pivot {}", d.pivot);

    let (x, y, n, p, model, ids, opts) = lmm_intercept_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    assert!(ws.is_lmm_dense());
    let d = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .diagnostics();
    let cold = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    assert_eq!(d.converged, cold.converged());
    assert!(!d.ill_conditioned);
    assert!(d.pivot > crate::lmm::PIVOT_MIN, "pivot {}", d.pivot);
    // `Fit::singular` is the carrier's boundary bit ORed with the
    // negligible-component check, so the carrier can only be the weaker of the
    // two — never `true` where the fit says `false`.
    assert!(d.boundary_hit != 1 || cold.singular());

    let (x, y, n, p, model, ids, opts) = crossed_extra_case(vec![1]);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    assert!(ws.is_lmm_sparse());
    let d = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .diagnostics();
    let cold = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    assert_eq!(d.converged, cold.converged());
    assert_eq!(d.boundary_hit == 1, cold.singular());
    assert!(!d.ill_conditioned);
    assert!(d.pivot > crate::lmm::PIVOT_MIN, "pivot {}", d.pivot);
}

/// The positive control the negative one above cannot give: a dense-LMM draw
/// that comes back FLAGGED. Column 2 is column 1 scaled by 0.1 and nudged by a
/// relative `D` of alternating sign — a NEAR-duplicate, not an exact one,
/// because an exact duplicate drives this route's θ-search to a non-finite
/// deviance and it returns `boundary_hit == 2` with no factor left to measure.
/// The near-duplicate converges normally and still records a pivot far under
/// `lmm::PIVOT_MIN`, which is the state this flag exists to report.
///
/// It has to go through `fit_on`, not `fit_cold`: the stable entries run the
/// pre-dispatch alias gate, which finds this pair redundant in the raw Gram and
/// drops column 2 before any solver sees it — asserted at the end, because that
/// contrast IS the loop tier's problem. A warm-loop caller bypasses the gate,
/// gets `converged: true` with a finite β̂ and an enormous SE, and has nothing
/// to count unless this flag fires.
#[test]
fn fitview_diagnostics_flag_a_rank_deficient_lmm_draw() {
    // Picked against the recorded pivot rather than guessed: 1e-6 puts it at
    // 9.7e-13, barely inside the band; 1e-7 puts it at 9.0e-15, with room.
    const D: f64 = 1e-7;
    let (n, n_clusters, p) = (48usize, 6usize, 3usize);
    let mut st = 11u64;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut ids_v = vec![0u32; n];
    for i in 0..n {
        ids_v[i] = (i % n_clusters) as u32;
        let x1 = lcg(&mut st);
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        x[i * p + 2] = 0.1 * x1 * (1.0 + D * if i % 2 == 0 { 1.0 } else { -1.0 });
        y[i] = 0.5 + 0.4 * x1 + 0.8 * lcg(&mut st);
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![1, 2]),
        ..FitOptions::default()
    };

    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    assert!(ws.is_lmm());
    let d = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .diagnostics();
    assert!(d.converged, "the near-duplicate design is still computable");
    assert!(
        d.ill_conditioned,
        "a near-duplicate column must raise the flag, pivot was {}",
        d.pivot
    );
    assert!(d.pivot < crate::lmm::PIVOT_MIN, "pivot {}", d.pivot);
    assert_eq!(
        d.pivot_col, 2,
        "the LATER column of the duplicated pair is the one named"
    );

    // Through the stable entry the alias gate drops column 2 first, so the same
    // design never reaches the flag — it reaches `aliased` instead. That split
    // is exactly why the loop tier needs a read of its own.
    let cold = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    assert_eq!(cold.aliased(), vec![false, false, true]);
}

/// The OLS twin of the LMM positive control, and the reason there are two: the
/// two routes compare against two SEPARATE constants that both happen to read
/// 1e-12, so a swapped comparison is invisible by value. Firing each arm
/// against its own design is what keeps both wirings under test if either
/// constant is ever recalibrated.
///
/// The design is full-rank raw and near-singular once weighted — the alias gate
/// tests the raw `x` and passes it, so unlike the LMM case above this one
/// reaches the flag through `fit_cold` too. The pivot is measured on the
/// weighted Gram, which is the whole point of recording it.
#[test]
fn fitview_diagnostics_flag_a_weighted_collinear_ols_fit() {
    let (x, y, w, n, p) = weighted_collinear_ols_fixture();
    let model = ModelSpec {
        family: Family::Gaussian,
        re: None,
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1, 2]),
        ..FitOptions::default()
    };
    let ids = GroupIds::default();

    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    assert!(ws.is_ols());
    let d = fit_on(&mut ws, &Data::new(&x, &y, n, p).weights(&w), None, &opts)
        .unwrap()
        .diagnostics();
    assert!(d.converged, "the fit is computable and must be returned");
    assert!(
        d.ill_conditioned,
        "the weighted collinearity must raise the flag, pivot was {}",
        d.pivot
    );
    assert!(d.pivot < crate::ols::PIVOT_MIN, "pivot {}", d.pivot);
    assert_eq!(d.pivot_col, 2);
    // Nothing is redundant in the RAW design, so the alias gate drops nothing
    // and the stable entry lands on the same flagged fit.
    let cold = fit_warm_wo(&x, &y, n, p, &model, &ids, None, Some(&w), None, &opts);
    assert!(cold.converged() && cold.aliased() == vec![false; p]);
}

/// The loop tier fits the weights as given, so its `Fit` reports power 1
/// whatever power `opts` names; only `fit` raises the weights to a power.
#[test]
fn into_fit_reports_the_power_it_fitted() {
    let (x, y, n, p, model, ids, base) = ols_case();
    let w: Vec<f64> = (0..n).map(|i| 1.0 + (i % 4) as f64).collect();
    let opts = FitOptions {
        weight_power: Some(crate::WeightPower::Fixed(0.5)),
        ..base
    };
    let data = Data::new(&x, &y, n, p).weights(&w);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let fit = fit_on(&mut ws, &data, None, &opts)
        .unwrap()
        .into_fit(&data, &model, &opts);
    assert_eq!(fit.weight_power(), 1.0);
}

/// [`glmm_nb_intercept_case`] plus a near-duplicate of its slope column (the
/// construction of `fitview_diagnostics_flag_a_rank_deficient_lmm_draw`).
fn ill_conditioned_nb_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    const D: f64 = 1e-7;
    let (x2, y, n, p2, model, ids, opts) = glmm_nb_intercept_case();
    let p = p2 + 1;
    let mut x = vec![0.0f64; n * p];
    for i in 0..n {
        x[i * p..i * p + p2].copy_from_slice(&x2[i * p2..(i + 1) * p2]);
        x[i * p + p2] = 0.1 * x2[i * p2 + 1] * (1.0 + D * if i % 2 == 0 { 1.0 } else { -1.0 });
    }
    (x, y, n, p, model, ids, opts)
}

/// The GLM-NB route assembles its `Fit` inside the kernel, so the loop-tier
/// carrier is read back off it; the GLMM-NB route reports the kernel's own. An
/// ill-conditioned draw must reach the carrier
/// with the pivot and column the assembled `Fit`'s `Note::IllConditioned`
/// carries, on both NB routes. `fit_on` skips the alias gate, so the
/// near-duplicate column of [`ill_conditioned_nb_case`] reaches the solver.
#[test]
fn fitview_diagnostics_flag_an_ill_conditioned_nb_draw() {
    let (x, y, n, p, mixed, ids, opts) = ill_conditioned_nb_case();
    let glm = ModelSpec {
        family: mixed.family,
        re: None,
    };
    for model in [glm, mixed] {
        let mut ws = build_workspace(&model, &ids, n, p, &opts);
        let mixed = model.re.is_some();
        assert_eq!((ws.is_glmm_nb(), ws.is_prebuilt()), (mixed, !mixed));
        let view = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
        let d = view.diagnostics();
        let fit = view.into_fit(&Data::new(&x, &y, n, p), &model, &opts);
        let (columns, pivot) = fit
            .diagnostics
            .notes
            .iter()
            .find_map(|note| match note {
                crate::Note::IllConditioned { columns, pivot } => Some((columns.clone(), *pivot)),
                _ => None,
            })
            .unwrap_or_else(|| panic!("mixed={mixed}: no IllConditioned note on the Fit"));
        assert!(d.ill_conditioned, "mixed={mixed}: carrier misses the note");
        assert_eq!(d.pivot.to_bits(), pivot.to_bits(), "mixed={mixed}: pivot");
        assert_eq!(vec![d.pivot_col], columns, "mixed={mixed}: column");
    }
}

/// A QR breakdown at the last IRLS step (`[1, x, e, e]`, `e` the indicator of
/// the last row: the Givens pass leaves `R_33` exactly zero) reaches the
/// loop-tier carrier on the GLM route and on the NB route, whose alternation
/// reads the flag back off its assembled `Fit`. With two duplicates
/// (`[1, x, e, e, e]`) both columns break down, and the fit reports neither as
/// an estimate. The workspace is prestandardized, so the design reaches IRLS
/// as built.
#[test]
fn fit_on_reports_a_breakdown_on_the_glm_and_nb_routes() {
    let n = 50usize;
    let opts = FitOptions::default();
    let cases = [
        (
            Family::Poisson {
                link: crate::PoissonLink::Log,
            },
            4usize,
        ),
        (
            Family::Poisson {
                link: crate::PoissonLink::Log,
            },
            5,
        ),
        (
            Family::NegativeBinomial {
                link: crate::NegBinomialLink::Log,
            },
            4,
        ),
        (
            Family::NegativeBinomial {
                link: crate::NegBinomialLink::Log,
            },
            5,
        ),
        (
            Family::Gamma {
                link: crate::GammaLink::Log,
            },
            5,
        ),
    ];
    for (family, p) in cases {
        let mut x = Vec::with_capacity(n * p);
        for i in 0..n {
            let e = f64::from(u8::from(i == n - 1));
            x.extend_from_slice(&[1.0, i as f64 / n as f64 - 0.5]);
            x.extend(std::iter::repeat_n(e, p - 2));
        }
        // Shifted off zero for Gamma, whose response is positive.
        let shift = f64::from(u8::from(matches!(family, Family::Gamma { .. })));
        let y: Vec<f64> = (0..n)
            .map(|i| {
                shift
                    + if i == n - 1 {
                        3.0
                    } else {
                        ((7 * i) % 5) as f64
                    }
            })
            .collect();
        let model = ModelSpec { family, re: None };
        let mut ws = build_workspace(&model, &GroupIds::default(), n, p, &opts);
        ws.set_prestandardized(true);
        let data = Data::new(&x, &y, n, p);
        let view = fit_on(&mut ws, &data, None, &opts).unwrap();
        let d = view.diagnostics();
        assert!(
            d.converged && d.se_unavailable && d.ill_conditioned,
            "{family:?}"
        );
        assert_eq!((d.pivot, d.pivot_col), (0.0, 3), "{family:?}");
        assert!(view.t_sq().iter().all(|t| t.is_nan()), "{family:?}");
        let fit = view.into_fit(&data, &model, &opts);
        assert!(fit.beta[3..].iter().all(|b| b.is_nan()), "{family:?} p={p}");
        assert!(fit.beta[..3].iter().all(|b| b.is_finite()), "{family:?}");
        assert!(fit.se.iter().all(|s| s.is_nan()), "{family:?}");
        assert!(fit.vcov().iter().all(|v| v.is_nan()), "{family:?}");
        assert!(fit.loglik.is_finite(), "{family:?}");
        // The df and the Pearson divisor count the estimated coefficients, as
        // a fit with the duplicates dropped beforehand does.
        let x3: Vec<f64> = x.chunks_exact(p).flat_map(|r| r[..3].to_vec()).collect();
        let dropped = crate::fit(&Data::new(&x3, &y, n, 3), &model, &opts).unwrap();
        assert_eq!(fit.df, dropped.df, "{family:?}: df");
        if matches!(family, Family::Gamma { .. }) {
            // Two IRLS fits on different designs, each stopping on its own.
            assert_no_se(&[fit.dispersion], &[dropped.dispersion], "dispersion");
            let intercept = |k| {
                let mut c = vec![0.0; k];
                c[0] = 1.0;
                c
            };
            assert_eq!(
                fit.contrast_t(&intercept(p)).unwrap().df,
                dropped.contrast_t(&intercept(3)).unwrap().df,
                "residual df"
            );
        }
        let notes = &fit.diagnostics.notes;
        assert!(
            notes
                .iter()
                .any(|n| matches!(n, crate::Note::SeUnavailable)),
            "{family:?}: {notes:?}"
        );
        assert!(
            notes.iter().any(|n| matches!(
                n,
                crate::Note::IllConditioned { columns, pivot } if columns == &[3] && *pivot == 0.0
            )),
            "{family:?}: {notes:?}"
        );
    }
}

/// The carrier must cost the warm loop NOTHING. Not a bound like the kernel
/// gates elsewhere — an exact zero: `FitDiagnostics` is `Copy` scalars only, so
/// reading it per draw may not touch the heap on ANY route. The `Prebuilt` arm
/// is the one that could regress here, since its carrier is read off a `Fit`
/// that owns several `Vec`s; if a future field starts cloning one of them, this
/// is what catches it.
///
/// Run: `RAYON_NUM_THREADS=1 cargo test -p glmm --features alloc-tests
/// fitview_diagnostics_zero_alloc -- --ignored --test-threads=1` (`alloc-tests`
/// installs the dhat allocator; `alloc_test_guard` serializes test bodies, but
/// libtest's own per-test thread spawn still needs `--test-threads=1`).
#[cfg(feature = "alloc-tests")]
#[test]
#[ignore]
fn fitview_diagnostics_zero_alloc() {
    let _serial = crate::test_support::alloc_test_guard();
    const N_CALLS: usize = 1000;

    let (xo, yo, no, po, mo, ido, oo) = ols_case();
    let mut ws_ols = build_workspace(&mo, &ido, no, po, &oo);
    let (xl, yl, nl, pl, ml, idl, ol) = lmm_intercept_case();
    let mut ws_lmm = build_workspace(&ml, &idl, nl, pl, &ol);
    let (xs, ys, ns, ps, ms, ids_s, os) = crossed_extra_case(vec![1]);
    let mut ws_sparse = build_workspace(&ms, &ids_s, ns, ps, &os);

    // Fit each arm ONCE outside the profiler — the fits themselves allocate
    // (faer internals, and the sparse kernel assembles a whole `Fit`); what is
    // being measured is only the carrier read off the resulting view.
    let v_ols = fit_on(&mut ws_ols, &Data::new(&xo, &yo, no, po), None, &oo).unwrap();
    let v_lmm = fit_on(&mut ws_lmm, &Data::new(&xl, &yl, nl, pl), None, &ol).unwrap();
    let v_sparse = fit_on(&mut ws_sparse, &Data::new(&xs, &ys, ns, ps), None, &os).unwrap();
    // An NB GLM draw carrying `Note::IllConditioned`, so the `Prebuilt` arm's
    // walk over the assembled `Fit`'s notes is exercised.
    let (xn, yn, nn, pn, mn, idn, on) = ill_conditioned_nb_case();
    let mn = ModelSpec { re: None, ..mn };
    let mut ws_nb = build_workspace(&mn, &idn, nn, pn, &on);
    let v_nb = fit_on(&mut ws_nb, &Data::new(&xn, &yn, nn, pn), None, &on).unwrap();
    assert!(v_nb.diagnostics().ill_conditioned);

    let profiler = dhat::Profiler::builder().testing().build();
    // `diagnostics()` is pure and its input (`v_*`) does not change across
    // iterations, so black-boxing only the RESULT stops the compiler from
    // discarding the call as dead code but not from proving the whole loop
    // body loop-invariant and hoisting it above the loop, which would leave
    // this measuring one real call plus 999 no-op reads of the cached value
    // instead of N_CALLS calls. Black-boxing the reference too — an opaque
    // input each iteration — blocks that hoist, so the assertion below is
    // actually over N_CALLS × 4 real `diagnostics()` calls.
    for _ in 0..N_CALLS {
        std::hint::black_box(std::hint::black_box(&v_ols).diagnostics());
        std::hint::black_box(std::hint::black_box(&v_lmm).diagnostics());
        std::hint::black_box(std::hint::black_box(&v_sparse).diagnostics());
        std::hint::black_box(std::hint::black_box(&v_nb).diagnostics());
    }
    let stats = dhat::HeapStats::get();
    drop(profiler);
    assert_eq!(
        stats.total_blocks, 0,
        "FitView::diagnostics allocated {} blocks across {} reads per arm",
        stats.total_blocks, N_CALLS
    );
}

// --- reuse gate + shape pin ---

#[test]
fn fit_on_glmm_dense_matches_fit_cold() {
    let (x, y, n, p, model, ids, opts) = glmm_binomial_intercept_case();
    let cold = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    assert!(cold.converged());
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    assert!(ws.is_glmm());
    let f1 = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .into_fit(&Data::new(&x, &y, n, p), &model, &opts);
    assert_exact(&cold.beta, &f1.beta, 1.0, "beta vs fit_cold");
    assert_exact(&cold.se, &f1.se, 1.0, "se vs fit_cold");

    // Second draw on the SAME ws — different responses, same shape. Guards stale
    // Z / PIRLS state that a repeat of draw 1 would agree with anyway.
    let y2: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 5 == 0 { 1.0 - v } else { v })
        .collect();
    let cold2 = fit_cold(&x, &y2, n, p, &model, &ids, &opts);
    assert!(cold2.converged());
    let f2 = fit_on(&mut ws, &Data::new(&x, &y2, n, p), None, &opts)
        .unwrap()
        .into_fit(&Data::new(&x, &y2, n, p), &model, &opts);
    assert_exact(&cold2.beta, &f2.beta, 1.0, "draw-2 beta vs fit_cold");
    assert_exact(&cold2.se, &f2.se, 1.0, "draw-2 se vs fit_cold");
}

/// GLMM-NB random intercept: 8 clusters (`i % 8`, so every prefix of
/// whole rounds keeps all 8 levels), a log-mean with a slope and a cluster
/// shift, and a deterministic overdispersed count drawn off [`lcg`].
fn glmm_nb_intercept_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let (n_clusters, n, p) = (8usize, 160usize, 2usize);
    let mut state = 46u64;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut ids_v = vec![0u32; n];
    for i in 0..n {
        let c = i % n_clusters;
        ids_v[i] = c as u32;
        let x1 = lcg(&mut state);
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        let mu = (1.2 + 0.5 * x1 + 0.6 * (c as f64 - 3.5) / 3.5).exp();
        // A log-scale spread around μ, then rounded: counts with more spread
        // than a Poisson's, so θ_NB is finite and inside its box.
        y[i] = (mu * (1.1 * lcg(&mut state)).exp()).round();
    }
    let model = ModelSpec {
        family: Family::NegativeBinomial {
            link: crate::NegBinomialLink::Log,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts)
}

/// The GLMM-NB route keeps one `GlmmWorkspace` across `fit_on` calls. Each
/// call must give the fit a fresh workspace gives (`fit_cold`), including a
/// second draw with other counts.
#[test]
fn fit_on_glmm_nb_reused_ws_matches_fit_cold() {
    let (x, y, n_max, p, model, ids, opts) = glmm_nb_intercept_case();
    let mut ws = build_workspace(&model, &ids, n_max, p, &opts);
    assert!(ws.is_glmm_nb());
    let y2: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 3 == 0 { v + 2.0 } else { v })
        .collect();
    let n = n_max;
    let mut first_beta = None;
    for (k, yd) in [&y, &y2].into_iter().enumerate() {
        let cold = fit_cold(&x, yd, n, p, &model, &ids, &opts);
        assert!(cold.converged(), "draw {k}: the fixture must converge");
        let via = fit_on(&mut ws, &Data::new(&x, yd, n, p), None, &opts)
            .unwrap()
            .into_fit(&Data::new(&x, yd, n, p), &model, &opts);
        assert_exact(&cold.beta, &via.beta, 1.0, &format!("draw {k} beta"));
        assert_exact(&cold.se, &via.se, 1.0, &format!("draw {k} se"));
        assert_exact(&cold.tau2, &via.tau2, 1.0, &format!("draw {k} tau2"));
        assert_exact(
            &[cold.dispersion],
            &[via.dispersion],
            1.0,
            &format!("draw {k} theta_nb"),
        );
        first_beta.get_or_insert(via.beta[1]);
    }
    // The draws must differ, or the reuse check above proves nothing.
    let f2 = fit_cold(&x, &y2, n, p, &model, &ids, &opts);
    assert!(
        (f2.beta[1] - first_beta.unwrap()).abs() > 1e-6,
        "draws are degenerate"
    );
}

/// The GLMM-NB route reports θ̂, the pins and the joint Wald χ² the kernel
/// computed, and still carries θ̂_NB as its dispersion.
#[test]
fn glmm_nb_view_reports_theta_pins_and_joint() {
    let (x, y, n, p, model, ids, opts) = glmm_nb_intercept_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    assert!(ws.is_glmm_nb());
    let data = Data::new(&x, &y, n, p);
    let view = fit_on(&mut ws, &data, None, &opts).unwrap();
    let (theta, joint, disp) = (view.theta().to_vec(), view.joint_t_sq(), view.dispersion());
    let disp_start = view.dispersion_start();
    let pins = view.diagnostics().pinned_components;
    let t_sq = view.t_sq().to_vec();
    let fit = view.into_fit(&data, &model, &opts);
    // θ̂ is the lower factor of D on a GLMM: intercept-only, θ₀² = varcorr.
    assert_exact(
        &[theta[0].powi(2)],
        &[fit.varcorr(0)[0]],
        1.0,
        "θ₀² vs varcorr",
    );
    // Joint Wald χ² over the targets (here column 1) from the assembled Fit.
    let w = fit.beta()[1].powi(2) / fit.vcov()[p + 1];
    assert_exact(
        &[joint, t_sq[1]],
        &[w, w],
        1.0,
        "joint Wald and t² vs the Fit",
    );
    assert_eq!(disp.to_bits(), fit.dispersion().to_bits());
    assert_eq!(
        disp_start.map(f64::to_bits),
        Some(fit.dispersion().to_bits())
    );
    assert_eq!(pins, 0, "fixture is interior");
}

/// A GLMM-NB fit with θ̂ on the boundary reports the pinned component.
#[test]
fn glmm_nb_view_flags_a_pinned_component() {
    let (_, _, n, p, model, mut ids, opts) = glmm_nb_intercept_case();
    // `glmm_nb_intercept_case`'s generator with x1 and y drawn per round
    // `i / n_clusters`, so every cluster holds the same rows: identical cluster
    // means pin θ̂ at 0 on any seed.
    let n_clusters = 8;
    let mut state = 46u64;
    let (mut x, mut y) = (vec![0.0f64; n * p], vec![0.0f64; n]);
    let (mut x1, mut yi) = (0.0, 0.0);
    for i in 0..n {
        if i % n_clusters == 0 {
            x1 = lcg(&mut state);
            yi = ((1.2 + 0.5 * x1).exp() * (1.1 * lcg(&mut state)).exp()).round();
        }
        ids.primary[i] = (i % n_clusters) as u32;
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        y[i] = yi;
    }
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let data = Data::new(&x, &y, n, p);
    let view = fit_on(&mut ws, &data, None, &opts).unwrap();
    assert_ne!(view.diagnostics().pinned_components, 0);
    let fit = view.into_fit(&data, &model, &opts);
    assert!(fit.singular());
}

// --- sparse routing (crossed extra-grouping random slope) ---

/// A crossed Gaussian LMM whose EXTRA grouping carries `extra_slopes` as its
/// random-slope x-columns, and the primary the same ones. With `vec![1]` this is
/// the shape `classify_design` routes to `Sparse`, and the shape a dense hot path
/// drops the extra slope from if it fails to route; the primary's slope keeps
/// the extra's from being the only one, which the fit could put first. With
/// `vec![]` (intercept-only groupings) the same design stays inside the dense
/// NoZ envelope. Returns a converging design either way.
fn crossed_extra_case(
    extra_slopes: Vec<u32>,
) -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let g1 = 8usize; // primary intercept groups
    let g2 = 5usize; // extra groups carrying the random slope
    let n = 80usize;
    let p = 2usize;
    let mut st = 99u64;
    let u1: Vec<f64> = (0..g1).map(|_| 0.5 * lcg(&mut st)).collect();
    let s2: Vec<f64> = (0..g2).map(|_| 0.4 * lcg(&mut st)).collect();
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut pid = vec![0u32; n];
    let mut eid = vec![0u32; n];
    for i in 0..n {
        let c1 = i % g1;
        let c2 = i % g2;
        pid[i] = c1 as u32;
        eid[i] = c2 as u32;
        let x1 = lcg(&mut st);
        x[i * 2] = 1.0;
        x[i * 2 + 1] = x1;
        y[i] = 0.5 + 0.7 * x1 + u1[c1] + s2[c2] * x1 + 0.2 * lcg(&mut st);
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: extra_slopes.clone(),
            extra_groupings: vec![Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: extra_slopes,
            }],
        }),
    };
    let ids = GroupIds {
        primary: pid,
        extra: vec![eid],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts)
}

/// Target count sizes the OLS/GLM result slots at build, so growing it per call
/// must fault here rather than deep inside the estimator's own bounds check.
#[test]
#[should_panic(expected = "target count is frozen at build")]
fn fit_on_panics_on_grown_target_count() {
    let (x, y, n, p, model, ids, opts) = ols_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let wider = FitOptions {
        se_for: SeFor::Only(vec![0, 1, 2]),
        ..opts
    };
    let _ = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &wider).unwrap();
}

/// One workspace fitted weighted, then unweighted, then with other weight
/// values (ending on unit weights), then weighted again gives each fit a fresh
/// workspace gives, bit for bit, on the OLS route (whose √w copy of the design
/// is sized on the first weighted call) and the dense GLMM route (whose
/// `prior_w` is refilled on every weighted call and read by the PIRLS
/// working-weight and deviance folds and the pass-3 effective residual).
/// Weights are a per-call input, so neither may carry a previous call's
/// weights into the next one.
#[test]
fn fit_on_weights_on_then_off_matches_fresh_workspaces() {
    let cases = [ols_case(), glmm_binomial_intercept_case()];
    for (x, y, n, p, model, ids, opts) in cases {
        let w: Vec<f64> = (0..n).map(|i| 1.0 + (i % 3) as f64).collect();
        let w2: Vec<f64> = (0..n).map(|i| 1.0 + (i % 4) as f64).collect();
        let unit = vec![1.0; n];
        let weighted = Data::new(&x, &y, n, p).weights(&w);
        let plain = Data::new(&x, &y, n, p);
        let weighted2 = Data::new(&x, &y, n, p).weights(&w2);
        let unit_weighted = Data::new(&x, &y, n, p).weights(&unit);
        let fresh = |data: &Data<'_>| {
            let mut ws = build_workspace(&model, &ids, n, p, &opts);
            fit_on(&mut ws, data, None, &opts)
                .unwrap()
                .into_fit(data, &model, &opts)
        };
        let mut ws = build_workspace(&model, &ids, n, p, &opts);
        for (k, data) in [weighted, plain, weighted2, unit_weighted, weighted]
            .iter()
            .enumerate()
        {
            let reused = fit_on(&mut ws, data, None, &opts)
                .unwrap()
                .into_fit(data, &model, &opts);
            let want = fresh(data);
            let bits = |v: &[f64]| v.iter().map(|b| b.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&reused.beta),
                bits(&want.beta),
                "{:?} call {k}: beta",
                model.family
            );
            assert_eq!(
                reused.deviance.to_bits(),
                want.deviance.to_bits(),
                "{:?} call {k}: deviance",
                model.family
            );
        }
    }
}

/// A second `NestedWithin` extra aliases the first's RE-column block
/// (`from_cluster_spec_ext` is last-wins) and `classify_design` does not count
/// nestings, so without the build-time shape gate this shape would fit and
/// return a wrong answer instead of refusing.
#[test]
#[should_panic(expected = "at most one NestedWithin")]
fn build_workspace_rejects_two_nested_groupings() {
    let (_, _, n, p, model, ids, opts) = nested_unbalanced_case();
    let mut model = model;
    let nested = model.re.as_ref().unwrap().extra_groupings[0].clone();
    model.re.as_mut().unwrap().extra_groupings.push(nested);
    let _ = build_workspace(&model, &ids, n, p, &opts);
}

// --- fit_on alloc reduction: stale-row tripwire per touched arm ---
//
// `Ols`/`Glm`/`Lmm` each gained a build-once `x_mat` sibling buffer that
// `fit_on` fills in place instead of allocating fresh every call: workspace
// `x_mat` reuse across different n must equal fresh single-shot fits. Rows
// past the CURRENT call's `n` keep the PREVIOUS call's values and are never
// read — each test below grows n and then shrinks it (shrinking leaves more of
// the buffer stale), for every arm that gained a buffer (the LMM's is the
// offset round trip at the end of this block).

#[test]
fn fit_on_ols_larger_then_smaller_matches_fit_cold() {
    let (full_x, full_y, n_max, p, model, _ids, opts) = ols_case();
    let mut ws = build_workspace(&model, &GroupIds::default(), n_max, p, &opts);
    for &n in &[10usize, 21, n_max, 12] {
        let x = &full_x[..n * p];
        let y = &full_y[..n];
        let ids = GroupIds::default();
        let cold = fit_cold(x, y, n, p, &model, &ids, &opts);
        let via = fit_on(&mut ws, &Data::new(x, y, n, p), None, &opts)
            .unwrap()
            .into_fit(&Data::new(x, y, n, p), &model, &opts);
        assert_exact(&cold.beta, &via.beta, 1.0, &format!("n={n} beta"));
        assert_exact(&cold.se, &via.se, 1.0, &format!("n={n} se"));
    }
}

#[test]
fn fit_on_glm_larger_then_smaller_matches_fit_cold() {
    let (full_x, full_y, n_max, p, model, _ids, opts) = glm_case();
    let mut ws = build_workspace(&model, &GroupIds::default(), n_max, p, &opts);
    assert!(ws.is_glm());
    for &n in &[12usize, n_max, 12] {
        let x = &full_x[..n * p];
        let y = &full_y[..n];
        let ids = GroupIds::default();
        let cold = fit_cold(x, y, n, p, &model, &ids, &opts);
        let via = fit_on(&mut ws, &Data::new(x, y, n, p), None, &opts)
            .unwrap()
            .into_fit(&Data::new(x, y, n, p), &model, &opts);
        assert_exact(&cold.beta, &via.beta, 1.0, &format!("n={n} beta"));
        assert_exact(&cold.se, &via.se, 1.0, &format!("n={n} se"));
    }
}

/// Dense-LMM workspace reuse over changed responses, without and with an
/// offset. A repeat of one draw would agree even with stale accumulator state;
/// a different draw will not. Every call refills the internal response
/// (`standardize::Units`, a build-once buffer) from `y − offset`, so a stale
/// entry from the previous call would show up as a wrong shift on the next.
/// Each pass builds its own workspace.
#[test]
fn fit_on_lmm_dense_reuse_with_and_without_offset_matches_fit_cold() {
    let (x, full_y, n, p, model, ids, base_opts) = lmm_intercept_case();
    let offset: Vec<f64> = (0..n).map(|i| 0.05 * ((i % 4) as f64 - 1.5)).collect();
    let y2: Vec<f64> = full_y
        .iter()
        .enumerate()
        .map(|(i, &v)| v + 0.1 * (i % 5) as f64)
        .collect();
    for offset in [None, Some(offset)] {
        let opts = base_opts.clone();
        let mut ws = build_workspace(&model, &ids, n, p, &opts);
        let mut beta0 = Vec::new();
        for (k, y) in [&full_y, &y2, &full_y].into_iter().enumerate() {
            let cold = fit_warm_wo(
                &x,
                y,
                n,
                p,
                &model,
                &ids,
                None,
                None,
                offset.as_deref(),
                &opts,
            );
            let mut data = Data::new(&x, y, n, p);
            if let Some(o) = &offset {
                data = data.offset(o);
            }
            let via = fit_on(&mut ws, &data, None, &opts)
                .unwrap()
                .into_fit(&data, &model, &opts);
            let tag = format!("offset={} draw {k}", offset.is_some());
            assert_exact(&cold.beta, &via.beta, 1.0, &format!("{tag} beta"));
            assert_exact(&cold.se, &via.se, 1.0, &format!("{tag} se"));
            assert_exact(&cold.tau2, &via.tau2, 1.0, &format!("{tag} tau2"));
            assert_exact(
                &[cold.dispersion],
                &[via.dispersion],
                1.0,
                &format!("{tag} dispersion"),
            );
            beta0.push(via.beta[0]);
        }
        // The second draw must actually move the fit, or the reuse check
        // above proves nothing.
        assert!(
            (beta0[0] - beta0[1]).abs() > 1e-6,
            "offset={}: draws are degenerate",
            offset.is_some()
        );
    }
}

/// Dense random-slope LMM whose slope column is deliberately far off unit RMS,
/// so the standardization scales it and the θ̂ read-back in `FitView::new` has
/// real work to do.
fn lmm_slope_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let n_clusters = 6usize;
    let per = 10usize;
    let n = n_clusters * per;
    let p = 2usize;
    let mut st = 271u64;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut ids_v = vec![0u32; n];
    for i in 0..n {
        let c = i % n_clusters;
        ids_v[i] = c as u32;
        // ×7 puts the column's RMS well away from 1 — the scale the read-back divides by.
        let x1 = 7.0 * lcg(&mut st);
        x[i * 2] = 1.0;
        x[i * 2 + 1] = x1;
        let u = 0.3 * ((c as f64) - (n_clusters as f64) / 2.0);
        let s = 0.05 * ((c as f64) - 2.0);
        y[i] = 0.5 + 0.4 * x1 + u + s * x1 + 0.1 * lcg(&mut st);
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![1],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts)
}

/// `lmm_slope_case`'s per-level slopes move with its intercepts (both linear
/// in the level), so θ̂ pins Λ's slope column at zero: the pass has two free
/// θ. This response swaps them for slopes unrelated to the intercepts, which
/// leave all three free.
fn slope_free_response(x: &[f64], y: &[f64]) -> Vec<f64> {
    (0..y.len())
        .map(|i| {
            let c = i % 6;
            let slope = 0.1 * [1.0, -1.0, 0.5, -0.5, 0.0, 0.0][c] - 0.05 * (c as f64 - 2.0);
            y[i] + slope * x[i * 2 + 1]
        })
        .collect()
}

/// `lmm_slope_case`'s fixed part plus noise from which each level's own
/// `[1, x]` fit is projected out: the levels agree exactly, so θ̂ pins every Λ
/// column and the pass has no free θ (its df is ν).
fn all_pinned_response(x: &[f64]) -> Vec<f64> {
    let n = x.len() / 2;
    let mut st = 99u64;
    let mut e: Vec<f64> = (0..n).map(|_| lcg(&mut st) - 0.5).collect();
    for c in 0..6 {
        let rows: Vec<usize> = (0..n).filter(|i| i % 6 == c).collect();
        let m = rows.len() as f64;
        let xm = rows.iter().map(|&i| x[i * 2 + 1]).sum::<f64>() / m;
        let em = rows.iter().map(|&i| e[i]).sum::<f64>() / m;
        let sxx: f64 = rows.iter().map(|&i| (x[i * 2 + 1] - xm).powi(2)).sum();
        let sxe: f64 = rows
            .iter()
            .map(|&i| (x[i * 2 + 1] - xm) * (e[i] - em))
            .sum();
        let b = sxe / sxx;
        for &i in &rows {
            e[i] -= em + b * (x[i * 2 + 1] - xm);
        }
    }
    (0..n)
        .map(|i| 0.5 + 0.4 * x[i * 2 + 1] + 0.1 * e[i])
        .collect()
}

/// The free θ the pass sees after the last fit on `ws`.
fn n_free(ws: &mut super::FitWorkspace) -> usize {
    let lmm = ws.lmm_parts().expect("an LMM workspace").0;
    crate::lmm::satterthwaite::free_coordinates(lmm.kernel.groupings(), &lmm.theta).len()
}

/// Intercept-only crossed design whose EXTRA factor outnumbers the primary, so
/// `spec_sized_from_ids` swaps the two and the workspace carries a non-identity
/// `Perm` — the state that makes a warm start arrive in the wrong slot order.
#[cfg(feature = "alloc-tests")]
fn reordered_crossed_case() -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
) {
    let g1 = 4usize; // primary
    let g2 = 9usize; // extra — the larger one, which is what triggers the swap
    let n = 72usize;
    let p = 2usize;
    let mut st = 4242u64;
    let u1: Vec<f64> = (0..g1).map(|_| 0.5 * lcg(&mut st)).collect();
    let u2: Vec<f64> = (0..g2).map(|_| 0.4 * lcg(&mut st)).collect();
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut pid = vec![0u32; n];
    let mut eid = vec![0u32; n];
    for i in 0..n {
        let (c1, c2) = (i % g1, i % g2);
        pid[i] = c1 as u32;
        eid[i] = c2 as u32;
        let x1 = lcg(&mut st);
        x[i * 2] = 1.0;
        x[i * 2 + 1] = x1;
        y[i] = 0.5 + 0.7 * x1 + u1[c1] + u2[c2] + 0.2 * lcg(&mut st);
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: vec![],
            }],
        }),
    };
    let ids = GroupIds {
        primary: pid,
        extra: vec![eid],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts)
}

/// The two per-draw θ marshalling steps `fit_on` does outside the solver — the
/// scaled-θ read-back in `FitView::new`, and permuting a warm start into slot
/// order — must cost the warm loop nothing. Three arms: a slope design with a
/// column scale and no reorder, an intercept-only design the fit reorders
/// (the grouping with the most columns goes first), and a lone slope grouping
/// written last, which the fit also reorders, with blocks of unequal width,
/// and which also carries a column scale.
///
/// `fit_on` as a whole cannot be measured at zero — the post-fit Cholesky
/// factors and the first warm call's BOBYQA instance allocate — so the gate is
/// a pin on the TOTAL over a fixed call count, one pin for the first two arms
/// and one for the third. Re-materializing θ̂ or re-cloning a start costs 2
/// blocks per draw, so a regression overshoots by `2 * N_CALLS`, well outside
/// the pin.
///
/// Run: `RAYON_NUM_THREADS=1 cargo test -p glmm --features alloc-tests
/// fit_on_theta_marshalling_bounded_alloc -- --ignored --test-threads=1`
/// (`alloc-tests` installs the dhat allocator; `alloc_test_guard` serializes
/// test bodies, but libtest's own per-test thread spawn still needs
/// `--test-threads=1`).
#[cfg(feature = "alloc-tests")]
#[test]
#[ignore]
fn fit_on_theta_marshalling_bounded_alloc() {
    let _serial = crate::test_support::alloc_test_guard();
    const N_CALLS: usize = 100;
    // Measured exactly 850 (2026-10-02) under this test's own `RAYON_NUM_THREADS=1` +
    // `--test-threads=1` protocol, and the same at any `RAYON_NUM_THREADS`:
    // 350 blocks for the two arms' warm BOBYQA instances (built on the first
    // warm call, inside the window), then per iteration the `L` of each
    // `linalg::SeqLlt` — two in each arm's Wald χ², one in the reordered arm's
    // crossed-tail RE recovery — 5 × 100 = 500. Pinned at the measurement with
    // no slack: if the count moves, re-measure and update, do not relax.
    //
    // dhat counts every thread, so the window must not race a thread that
    // starts on its own: with faer's `rayon` feature on, a faer call that reads
    // the global parallelism (`Mat::llt`) spawns rayon's pool, and its worker's
    // startup allocations (4 blocks) land inside or before the window depending
    // on scheduling.
    //
    // The blocks this test exists to keep at ZERO are the marshalling ones — 5
    // per iteration in the code that motivated the gate (scaled arm: scale
    // vector + θ̂ copy; reordered arm: θ̂ copy + a two-`Vec` start clone). They
    // are still zero.
    const BOUND: u64 = 850;

    let (xs, ys, ns, ps, ms, ids_s, os) = lmm_slope_case();
    let (_, _, perm_s) = spec_sized_from_ids(&ms, &ids_s, true);
    assert!(perm_s.is_identity());
    let mut ws_scaled = build_workspace(&ms, &ids_s, ns, ps, &os);
    assert!(ws_scaled.is_lmm());

    let (xr, yr, nr, pr, mr, ids_r, or) = reordered_crossed_case();
    let (_, _, perm_r) = spec_sized_from_ids(&mr, &ids_r, true);
    assert!(
        !perm_r.is_identity(),
        "the warm-start permutation arm needs a reordering workspace"
    );
    let mut ws_reordered = build_workspace(&mr, &ids_r, nr, pr, &or);
    assert!(ws_reordered.is_lmm());

    // One fit per arm outside the profiler, both to warm the workspace's lazy
    // buffers and to produce the warm start the profiled loop carries.
    let start_s = {
        let v = fit_on(&mut ws_scaled, &Data::new(&xs, &ys, ns, ps), None, &os).unwrap();
        assert!(
            v.theta().iter().all(|t| t.is_finite()) && v.theta().len() == 3,
            "the scaled arm must carry a q=2 θ"
        );
        crate::StartValues {
            beta: v.betas().to_vec(),
            theta: v.theta().to_vec(),
            dispersion: None,
        }
    };
    let start_r = {
        let v = fit_on(&mut ws_reordered, &Data::new(&xr, &yr, nr, pr), None, &or).unwrap();
        crate::StartValues {
            beta: v.betas().to_vec(),
            theta: v.theta().to_vec(),
            dispersion: None,
        }
    };

    let profiler = dhat::Profiler::builder().testing().build();
    for _ in 0..N_CALLS {
        let v = fit_on(
            &mut ws_scaled,
            &Data::new(&xs, &ys, ns, ps),
            Some(&start_s),
            &os,
        )
        .unwrap();
        std::hint::black_box(std::hint::black_box(&v).theta());
        let v = fit_on(
            &mut ws_reordered,
            &Data::new(&xr, &yr, nr, pr),
            Some(&start_r),
            &or,
        )
        .unwrap();
        std::hint::black_box(std::hint::black_box(&v).theta());
    }
    let stats = dhat::HeapStats::get();
    drop(profiler);
    assert!(
        stats.total_blocks <= BOUND,
        "fit_on allocated {} blocks across {} warm-path calls per arm (BOUND = {})",
        stats.total_blocks,
        N_CALLS,
        BOUND
    );

    // Third arm, its own window: `(1 | h) + (1 + x | g)` with x scaled, so one
    // draw moves θ blocks of width 1 and 3 and reads back a column scale.
    // Measured exactly 272 (2026-11-11) under the same protocol: 172 blocks
    // once, for the warm BOBYQA instance built on the first warm call, then one
    // block per iteration (222 at 50 calls). Pinned with no slack, as above.
    const SLOPE_BOUND: u64 = 272;
    let (mut xl, yl, nl, h, g) = lone_slope_case(0.6);
    for i in 0..nl {
        xl[i * 2 + 1] *= 7.0;
    }
    let (ml, _) = lone_slope_spellings(Family::Gaussian, vec![1]);
    let ids_l = GroupIds::new(h).extra(g);
    let ol = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        ..FitOptions::default()
    };
    let (_, _, perm_l) = spec_sized_from_ids(&ml, &ids_l, true);
    assert!(
        !perm_l.is_identity(),
        "the slope arm needs a reordering workspace"
    );
    let mut ws_slope = build_workspace(&ml, &ids_l, nl, 2, &ol);
    assert!(ws_slope.is_lmm());
    let start_l = {
        let v = fit_on(&mut ws_slope, &Data::new(&xl, &yl, nl, 2), None, &ol).unwrap();
        assert_eq!(v.theta().len(), 4);
        crate::StartValues {
            beta: v.betas().to_vec(),
            theta: v.theta().to_vec(),
            dispersion: None,
        }
    };
    crate::test_support::settle_background_allocs();
    let profiler = dhat::Profiler::builder().testing().build();
    for _ in 0..N_CALLS {
        let v = fit_on(
            &mut ws_slope,
            &Data::new(&xl, &yl, nl, 2),
            Some(&start_l),
            &ol,
        )
        .unwrap();
        std::hint::black_box(std::hint::black_box(&v).theta());
    }
    let stats = dhat::HeapStats::get();
    drop(profiler);
    assert!(
        stats.total_blocks <= SLOPE_BOUND,
        "fit_on allocated {} blocks across {} warm-path calls of the slope arm (SLOPE_BOUND = {})",
        stats.total_blocks,
        N_CALLS,
        SLOPE_BOUND
    );
}

/// A warm `fit_on` loop under `SeFor::All` (the default) allocates exactly
/// what it allocates under `SeFor::Only` over the same columns, on an LMM and
/// on a GLMM workspace: the `All` column list is written into the workspace's
/// own buffer, not built on every draw.
///
/// Run: `RAYON_NUM_THREADS=1 cargo test -p glmm --features alloc-tests
/// fit_on_se_for_all_allocates_like_the_explicit_list -- --ignored --test-threads=1`
#[cfg(feature = "alloc-tests")]
#[test]
#[ignore]
fn fit_on_se_for_all_allocates_like_the_explicit_list() {
    let _serial = crate::test_support::alloc_test_guard();
    const N_CALLS: usize = 50;
    let (xl, yl, nl, pl, ml, ids_l, _) = lmm_slope_case();
    let (xg, yg, ng, pg, mg, ids_g, _, offset) = glmm_pattern_draw(false, 7, 1);
    let cases = [
        ("LMM", Data::new(&xl, &yl, nl, pl), ml, ids_l),
        (
            "GLMM",
            Data::new(&xg, &yg, ng, pg).offset(&offset),
            mg,
            ids_g,
        ),
    ];
    for (arm, data, model, ids) in &cases {
        let (n, p) = (data.design.n, data.design.p);
        let mut blocks = Vec::new();
        for opts in [
            FitOptions::default(),
            FitOptions {
                se_for: SeFor::Only((0..p as u32).collect()),
                ..FitOptions::default()
            },
        ] {
            let mut ws = build_workspace(model, ids, n, p, &opts);
            let v = fit_on(&mut ws, data, None, &opts).unwrap();
            let start = crate::StartValues {
                beta: v.betas().to_vec(),
                theta: v.theta().to_vec(),
                dispersion: None,
            };
            // The first warm call builds the warm search's own state.
            let _ = fit_on(&mut ws, data, Some(&start), &opts).unwrap();
            crate::test_support::settle_background_allocs();
            let profiler = dhat::Profiler::builder().testing().build();
            for _ in 0..N_CALLS {
                let v = fit_on(&mut ws, data, Some(&start), &opts).unwrap();
                std::hint::black_box(std::hint::black_box(&v).theta());
            }
            let stats = dhat::HeapStats::get();
            drop(profiler);
            blocks.push(stats.total_blocks);
        }
        assert_eq!(
            blocks[0], blocks[1],
            "{arm}: {N_CALLS} warm draws allocated {} blocks under SeFor::All and {} under the explicit list",
            blocks[0], blocks[1]
        );
    }
}

/// A Poisson GLMM with one crossed grouping, on the structured layout
/// (`packed = false`: 12 × 6 intercept levels, 240 rows) or the packed layout
/// with the sparse factor of `A` (`packed = true`: a slope on both groupings,
/// 256·2 + 4·2 = 520 RE columns, past `PACKED_SPARSE_MIN_K`, 512 rows; the
/// primary's slope keeps the crossed one from being the only one, which the
/// fit could put first). Row `i` sits in primary level `i % g1` and crossed level
/// `(i / shift) % g2`; draws with the same `shift` share their rows' levels.
/// The response and the offset are drawn from `seed`.
#[allow(clippy::type_complexity)]
fn glmm_pattern_draw(
    packed: bool,
    shift: usize,
    seed: u64,
) -> (
    Vec<f64>,
    Vec<f64>,
    usize,
    usize,
    ModelSpec,
    GroupIds,
    FitOptions,
    Vec<f64>,
) {
    let (g1, g2, n, p) = if packed {
        (256usize, 4usize, 512usize, 2usize)
    } else {
        (12, 6, 240, 2)
    };
    let mut st = seed;
    let u1: Vec<f64> = (0..g1).map(|_| 0.5 * lcg(&mut st)).collect();
    let u2: Vec<f64> = (0..g2).map(|_| 0.5 * lcg(&mut st)).collect();
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let mut offset = vec![0.0f64; n];
    let (mut pid, mut eid) = (vec![0u32; n], vec![0u32; n]);
    for i in 0..n {
        let (c1, c2) = (i % g1, (i / shift) % g2);
        pid[i] = c1 as u32;
        eid[i] = c2 as u32;
        let x1 = lcg(&mut st);
        x[i * p] = 1.0;
        x[i * p + 1] = x1;
        offset[i] = 0.1 * lcg(&mut st);
        let eta = 0.5 + 0.3 * x1 + u1[c1] + u2[c2] * (1.0 + 0.5 * x1) + offset[i];
        // Poisson draw by Knuth's product of uniforms.
        let (floor, mut count, mut prod) = ((-eta.exp()).exp(), 0.0f64, 1.0f64);
        loop {
            prod *= 0.5 * (lcg(&mut st) + 1.0);
            if prod <= floor {
                break;
            }
            count += 1.0;
        }
        y[i] = count;
    }
    let model = ModelSpec {
        family: Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: if packed { vec![1] } else { vec![] },
            extra_groupings: vec![Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: if packed { vec![1] } else { vec![] },
            }],
        }),
    };
    let ids = GroupIds {
        primary: pid,
        extra: vec![eid],
    };
    let opts = FitOptions {
        se_for: SeFor::Only(vec![1]),
        ..FitOptions::default()
    };
    (x, y, n, p, model, ids, opts, offset)
}

/// The GLMM workspace keeps the packed columns, the sparse factor of `A` and
/// the crossed-Schur symbolic factor across `fit_on` draws, all on the level
/// ids it was built with. Each draw must give, bit for bit, the fit a fresh
/// workspace gives: the draws keep the ids and change the response and
/// offset.
#[test]
fn fit_on_glmm_reused_pattern_matches_a_fresh_workspace() {
    for packed in [false, true] {
        let mut reused = None;
        for (shift, seed) in [(7usize, 1u64), (7, 2), (7, 4)] {
            let (x, y, n, p, model, ids, opts, offset) = glmm_pattern_draw(packed, shift, seed);
            let data = Data::new(&x, &y, n, p).offset(&offset);
            let ws = reused.get_or_insert_with(|| build_workspace(&model, &ids, n, p, &opts));
            let a = fit_on(ws, &data, None, &opts).unwrap();
            let mut fresh = build_workspace(&model, &ids, n, p, &opts);
            let b = fit_on(&mut fresh, &data, None, &opts).unwrap();
            let tag = format!("packed={packed} shift={shift} seed={seed}");
            assert!(a.converged(), "{tag}: the fixture must converge");
            let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(a.betas()), bits(b.betas()), "{tag}: β");
            assert_eq!(bits(a.theta()), bits(b.theta()), "{tag}: θ");
            assert_eq!(bits(a.var_diag()), bits(b.var_diag()), "{tag}: Var(β)");
            assert_eq!(a.n_eval(), b.n_eval(), "{tag}: evaluations");
        }
        let Some(super::FitWorkspace {
            kind: super::FitKind::Glmm { ws },
            ..
        }) = &reused
        else {
            panic!("packed={packed}: the fixture must build a GLMM workspace");
        };
        let layout = if packed {
            crate::glmm::GlmmLayout::Packed
        } else {
            crate::glmm::GlmmLayout::Structured
        };
        assert_eq!(ws.layout, layout);
        assert_eq!(ws.packed.sparse.is_some(), packed);
        assert_eq!(ws.pattern.structured_schur.is_some(), !packed);
    }
}

/// [`super::super::glmm::prep_glmm_design`] on the level ids the workspace
/// was last prepared from allocates nothing, on the structured layout (the
/// crossed-Schur symbolic factor) and on the packed one (the sparse factor of
/// `A`): the symbolic structures are kept and the offset is copied into the
/// workspace's own buffer.
///
/// Run: `RAYON_NUM_THREADS=1 cargo test -p glmm --features alloc-tests
/// prep_glmm_design_on_the_same_ids_allocates_nothing -- --ignored --test-threads=1`
#[cfg(feature = "alloc-tests")]
#[test]
#[ignore]
fn prep_glmm_design_on_the_same_ids_allocates_nothing() {
    let _serial = crate::test_support::alloc_test_guard();
    const N_CALLS: u64 = 10;
    for packed in [false, true] {
        let (_x, _y, n, p, model, ids, opts, offset) = glmm_pattern_draw(packed, 7, 1);
        let mut fws = build_workspace(&model, &ids, n, p, &opts);
        let super::FitKind::Glmm { ws } = &mut fws.kind else {
            panic!("packed={packed}: the fixture must build a GLMM workspace");
        };
        let prep = |ws: &mut crate::glmm::GlmmWorkspace| {
            super::super::glmm::prep_glmm_design(
                ws,
                &ids.primary,
                &ids.extra,
                None,
                Some(&offset),
                n,
            )
            .unwrap();
        };
        prep(ws);
        assert_eq!(ws.packed.sparse.is_some(), packed);
        assert_eq!(ws.pattern.structured_schur.is_some(), !packed);
        crate::test_support::settle_background_allocs();
        let profiler = dhat::Profiler::builder().testing().build();
        for _ in 0..N_CALLS {
            prep(ws);
        }
        let stats = dhat::HeapStats::get();
        drop(profiler);
        assert_eq!(
            stats.total_blocks, 0,
            "packed={packed}: {N_CALLS} preps on the same ids allocated {} blocks",
            stats.total_blocks
        );
    }
}

/// Semantics pin for the shrink counter: `evals_after_last_improve` is the
/// number of evaluations recorded after the last strict improvement of the
/// per-stage incumbent. A ten-eval stage whose last improvement was eval 7
/// has three shrink evals.
#[cfg(feature = "counters")]
#[test]
fn eval_counters_count_evals_after_last_improvement() {
    use crate::counters::{EvalCounters, Stage};
    let mut c = EvalCounters::new();
    for obj in [5.0, 4.0, 4.5, 3.0, 3.5, 3.5, 3.5] {
        c.record_eval(Stage::Two, obj);
    }
    assert_eq!(c.stage_evals[Stage::Two as usize], 7);
    assert_eq!(c.stage_last_improve[Stage::Two as usize], 4);
    assert_eq!(c.evals_after_last_improve(Stage::Two), 3);
    assert_eq!(c.evals_after_last_improve(Stage::One), 0);
}

/// The PIRLS histogram buckets the pending per-eval iteration count and
/// clears it, so two evals of 3 and 5 iterations land in two different
/// buckets and nothing carries over into a third eval.
#[cfg(feature = "counters")]
#[test]
fn eval_counters_bucket_pirls_iterations_per_eval() {
    use crate::counters::EvalCounters;
    let mut c = EvalCounters::new();
    c.set_pirls_iters(3);
    c.commit_pirls_iters();
    c.set_pirls_iters(5);
    c.commit_pirls_iters();
    c.set_pirls_iters(3);
    c.commit_pirls_iters();
    assert_eq!(c.pirls_hist[3], 2);
    assert_eq!(c.pirls_hist[5], 1);
    assert_eq!(c.pirls_hist.iter().sum::<u32>(), 3);
}

/// Every route must carry the counters field, and a route with no
/// derivative-free search must report zeros rather than garbage. Run on the
/// OLS route, the fixed-θ GLM route (`FitKind::Glm`), and the negative-binomial
/// route (`FitKind::Prebuilt`), which alternates β and θ without BOBYQA.
#[cfg(feature = "counters")]
#[test]
fn fit_carries_zeroed_counters_on_closed_form_routes() {
    use crate::counters::Stage;
    let (x, y, n, p, model, ids, opts) = ols_case();
    let (gx, gy, gn, gp, glm_model, gids, gopts) = glm_case();
    let nb_model = ModelSpec {
        family: Family::NegativeBinomial {
            link: crate::NegBinomialLink::Log,
        },
        re: None,
    };
    let cases = [
        ("OLS", fit_cold(&x, &y, n, p, &model, &ids, &opts)),
        (
            "Poisson GLM",
            fit_cold(&gx, &gy, gn, gp, &glm_model, &gids, &gopts),
        ),
        (
            "NB GLM",
            fit_cold(&gx, &gy, gn, gp, &nb_model, &gids, &gopts),
        ),
    ];
    for (route, f) in cases {
        assert_eq!(f.n_eval, 0, "{route} runs no optimizer");
        assert_eq!(f.counters.stage_evals, [0, 0], "{route}");
        assert_eq!(
            f.counters.evals_after_last_improve(Stage::Two),
            0,
            "{route}"
        );
        assert_eq!(f.counters.agq_evals, 0, "{route}");
        assert_eq!(f.counters.pirls_hist.iter().sum::<u32>(), 0, "{route}");
    }
}

/// The GLMM outer-search route splits which BOBYQA stage runs
/// (`documentation/algorithms-glmm.md`'s "β profiling — the three outer
/// routes" section): `ExactProfile` (cbpp, binomial-logit, single intercept
/// grouping) runs stage 1 only; `Joint` (the Gamma fixture below at `nagq = 7`,
/// which `exact_profile_shape` excludes as AGQ) runs stage 2 only. The pair
/// separates the route without reading the in-crate-only
/// `GlmmWorkspace.outer_search` field.
#[cfg(feature = "counters")]
#[test]
fn counters_show_the_outer_search_stage_split() {
    let (x, y, cluster_ids, n) = crate::fit::glmm_tests::cbpp_design();
    let p = 4;
    let model = crate::fit::glmm_tests::cbpp_model();
    let f = fit_cold(
        &x,
        &y,
        n,
        p,
        &model,
        &GroupIds {
            primary: cluster_ids,
            extra: vec![],
        },
        &FitOptions {
            se_for: SeFor::Only((0..p as u32).collect()),
            ..FitOptions::default()
        },
    );
    assert!(f.counters.stage_evals[0] > 0, "ExactProfile runs stage 1");
    assert_eq!(f.counters.stage_evals[1], 0, "ExactProfile skips stage 2");

    let (x, y, cluster_ids, _) = crate::fit::common_tests::sim_clustered(include_str!(
        "../../../validation/data/simulated/sim_gamma.csv"
    ));
    let (n, p) = (y.len(), 3);
    let gamma_model = ModelSpec {
        family: Family::Gamma {
            link: crate::GammaLink::Log,
        },
        re: Some(ReStructure {
            slopes: vec![],
            terms: Vec::new(),
            extra_groupings: vec![],
        }),
    };
    let g = fit_cold(
        &x,
        &y,
        n,
        p,
        &gamma_model,
        &GroupIds {
            primary: cluster_ids,
            extra: vec![],
        },
        &FitOptions {
            se_for: SeFor::Only((0..p as u32).collect()),
            nagq: 7,
            ..FitOptions::default()
        },
    );
    assert_eq!(g.counters.stage_evals[0], 0, "Joint skips stage 1");
    assert!(g.counters.stage_evals[1] > 0, "Joint runs stage 2");
}

// --- over-envelope θ width -------------------------------------------------
//
// `classify_design` accepts a primary block past `MAX_PRIMARY_Q` by routing it
// to the sparse solver instead of refusing it, so a design's vech can be wider
// than `MAX_THETA` (96) — `(1 + x1..x13 | g)` is `q_p = 14`, hence
// `n_theta = 14·15/2 = 105`. Both cases below are that shape, at the smallest
// data that still routes there — one grouping level, `n == p` — because the
// search over a 105-wide θ is the whole cost of the fixture and none of its
// point: what these pin is the θ marshalling around the solver, not the answer.

/// θ width of `over_envelope_design`, past `MAX_THETA` by design.
#[cfg(test)]
const OVER_ENVELOPE_N_THETA: usize = 14 * 15 / 2;

/// Gaussian `(1 + x1..x13 | g)` on one grouping level × 14 rows. Column 1 is
/// pushed far off unit RMS, so the standardization scales it and the θ̂
/// read-back in `FitView::new` has the divide to do.
fn over_envelope_design() -> (Vec<f64>, Vec<f64>, usize, usize, ModelSpec, GroupIds) {
    let q_p = 14usize; // intercept + 13 slopes
    let n = 14usize;
    let p = q_p;
    let mut st = 90125u64;
    let mut x = vec![0.0f64; n * p];
    let mut y = vec![0.0f64; n];
    let ids_v = vec![0u32; n];
    for i in 0..n {
        x[i * p] = 1.0;
        for j in 1..p {
            let v = lcg(&mut st);
            x[i * p + j] = if j == 1 { 7.0 * v } else { v };
        }
        y[i] = 1.5 + 0.4 * x[i * p + 1] + 0.1 * lcg(&mut st);
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: (1..p as u32).collect(),
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    (x, y, n, p, model, ids)
}

/// A vech wider than `MAX_THETA` fits through `fit_cold` instead of panicking.
///
/// `FitView::new` maps θ̂ back out of the internal RE column scales in the
/// workspace's own θ buffer. Sized off the `MAX_THETA` constant that buffer
/// bounds-checks on this design, so the second half of the test pins the sizing
/// rule directly — off the built kernel's θ width — and pins that the divide
/// really ran, which is what puts the wide θ̂ in that buffer in the first place.
#[test]
fn over_envelope_vech_fits_through_the_theta_rescale() {
    let (x, y, n, p, model, ids) = over_envelope_design();
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0]),
        ..FitOptions::default()
    };
    assert_eq!(
        crate::fit::classify_design(&spec_sized_from_ids(&model, &ids, true).0, true),
        crate::fit::Solver::Sparse,
        "q_p past MAX_PRIMARY_Q must route to the sparse solver, not refuse"
    );
    let fit = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    assert_eq!(fit.tau2.len(), OVER_ENVELOPE_N_THETA);
    assert_eq!(fit.beta.len(), p);

    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    assert_eq!(
        ws.theta_declared_buf.len(),
        OVER_ENVELOPE_N_THETA,
        "the θ buffer is sized off the built kernel's own θ width, not a constant"
    );
    let view = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
    assert_eq!(view.theta().len(), OVER_ENVELOPE_N_THETA);
    assert!(
        !std::ptr::eq(view.theta().as_ptr(), view.kernel_theta().as_ptr()),
        "a scaled RE column must materialize θ̂ — otherwise this design no \
         longer exercises the rescale at all"
    );
}

/// The same width through `fit_warm_wo`'s θ start on a packed GLMM: `fit_glmm`
/// maps a caller's θ forward into the internal scale before the floor, and that
/// map needs the row scales for all 105 entries.
#[test]
fn over_envelope_vech_fits_through_a_warm_theta_start() {
    let (x, _, n, p, mut model, ids) = over_envelope_design();
    model.family = Family::Poisson {
        link: crate::PoissonLink::Log,
    };
    let y: Vec<f64> = (0..n).map(|i| (i % 4) as f64).collect();
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0]),
        ..FitOptions::default()
    };
    // A Cholesky-factor start: unit diagonals, zero off-diagonals.
    let mut theta = vec![0.0f64; OVER_ENVELOPE_N_THETA];
    let mut k = 0usize;
    for c in 0..14 {
        for r in c..14 {
            if r == c {
                theta[k] = 1.0;
            }
            k += 1;
        }
    }
    let start = crate::StartValues {
        beta: vec![],
        theta,
        dispersion: None,
    };
    let fit = fit_warm_wo(&x, &y, n, p, &model, &ids, Some(&start), None, None, &opts);
    assert_eq!(fit.tau2.len(), OVER_ENVELOPE_N_THETA);
    assert_eq!(fit.beta.len(), p);
}

/// `set_fixed_design(true)` reuses the design-only setup across draws (column
/// statistics, the standardized `x_mat`, and on the dense LMM route `U` and the
/// design part of the sufficient statistics). Every draw's fit must be
/// bit-identical to the same draw on a workspace without the promise:
/// unweighted, and weighted with an offset (the response-only rebuild reads
/// both).
#[test]
fn fit_on_fixed_design_matches_a_plain_workspace() {
    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let w: Vec<f64> = (0..n).map(|i| 0.5 + (i % 3) as f64 * 0.5).collect();
    let off: Vec<f64> = (0..n).map(|i| 0.1 * (i % 5) as f64).collect();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for weighted in [false, true] {
        let o = &opts;
        let mut fixed = build_workspace(&model, &ids, n, p, o);
        let mut plain = build_workspace(&model, &ids, n, p, o);
        fixed.set_fixed_design(true);
        for draw in 0..3 {
            let yd: Vec<f64> = y
                .iter()
                .enumerate()
                .map(|(i, &v)| v + 0.2 * draw as f64 * ((i % 7) as f64 - 3.0))
                .collect();
            let mut data = Data::new(&x, &yd, n, p);
            if weighted {
                data = data.weights(&w).offset(&off);
            }
            let a = fit_on(&mut fixed, &data, None, o).unwrap();
            let ra = (
                bits(a.betas()),
                bits(a.theta()),
                bits(a.var_diag()),
                a.n_eval(),
            );
            let b = fit_on(&mut plain, &data, None, o).unwrap();
            let rb = (
                bits(b.betas()),
                bits(b.theta()),
                bits(b.var_diag()),
                b.n_eval(),
            );
            assert_eq!(ra, rb, "weighted={weighted} draw {draw}");
        }
    }
}

/// The fixed-design promise is checked in debug builds: a changed `x` under
/// `set_fixed_design(true)` panics instead of fitting the old design.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "set_fixed_design(true) promises")]
fn fit_on_fixed_design_panics_in_debug_when_x_changes() {
    let (mut x, y, n, p, model, ids, opts) = lmm_slope_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    ws.set_fixed_design(true);
    let _ = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
    x[p + 1] += 1.0;
    let _ = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
}

/// The gradient-search diagnostics: a crossed binomial GLMM with two variance
/// parameters and a random-slope LMM take the BFGS route and report its
/// gradient count, its stop and its endpoint decrement, on the loop tier and
/// on the stable `Diagnostics`; a one-θ GLMM searches with BOBYQA and reports
/// none of them.
#[test]
fn fitview_reports_the_gradient_search() {
    let (x, y, n, p, model, ids, opts) = crossed_extra_glmm_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let d = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .diagnostics();
    assert!(d.outer_stop.is_some(), "the crossed GLMM did not route");
    assert!(d.n_grad > 0, "n_grad {}", d.n_grad);
    assert!(
        d.outer_decrement.is_finite(),
        "decrement {}",
        d.outer_decrement
    );

    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let d = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .diagnostics();
    assert!(d.outer_stop.is_some(), "the random-slope LMM did not route");
    assert!(d.n_grad > 0, "n_grad {}", d.n_grad);
    assert!(
        d.outer_decrement.is_finite(),
        "decrement {}",
        d.outer_decrement
    );
    let pd = fit_cold(&x, &y, n, p, &model, &ids, &opts).diagnostics;
    assert_eq!(pd.n_grad, d.n_grad as usize);
    assert_eq!(pd.outer_stop, d.outer_stop);
    assert_eq!(pd.outer_decrement.to_bits(), d.outer_decrement.to_bits());

    let (x, y, n, p, model, ids, opts) = glmm_binomial_intercept_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let d = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .diagnostics();
    assert_eq!(d.outer_stop, None, "a one-θ GLMM routed");
    assert_eq!(d.n_grad, 0);
    assert!(d.outer_decrement.is_nan());
    let pd = fit_cold(&x, &y, n, p, &model, &ids, &opts).diagnostics;
    assert_eq!((pd.n_grad, pd.outer_stop), (0, None));
    assert!(pd.outer_decrement.is_nan());
}

// --- loop-tier Satterthwaite ---

/// The bits of what a materialized fit reports, for bitwise comparisons.
fn fit_bits(f: &crate::Fit) -> Vec<u64> {
    let vcov = f.vcov();
    let varcorr = f.varcorr.iter().flatten();
    f.beta
        .iter()
        .chain(&f.se)
        .chain(vcov)
        .chain(&f.tau2)
        .chain(varcorr)
        .chain([&f.dispersion, &f.deviance])
        .map(|v| v.to_bits())
        .collect()
}

/// `df_out` equal to `want` bit for bit, NaN matching NaN.
fn assert_df_bits(got: &[f64], want: &[f64], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length");
    for (j, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
            "{ctx}[{j}]: {g} vs {w}"
        );
    }
}

#[test]
fn loop_satterthwaite_matches_stable_coef_df() {
    let (x, y, n, p, model, ids, mut opts) = lmm_slope_case();
    // One target of two, so the NaN off the targets is checked too.
    opts.se_for = SeFor::Only(vec![1]);
    // Each case also as an ML draw: the loop tier reads ν from the
    // workspace's criterion as the stable path does.
    let ml = |(x, y, n, p, model, ids, opts): (_, _, _, _, _, _, FitOptions)| {
        let opts = FitOptions {
            reml: Some(false),
            ..opts
        };
        (x, y, n, p, model, ids, opts)
    };
    let slope = (x, y, n, p, model, ids, opts);
    let cases = [
        ("slope (dense)", slope.clone()),
        ("intercept (dense)", lmm_intercept_case()),
        ("crossed slope (sparse)", crossed_extra_case(vec![1])),
        ("slope (dense), ML", ml(slope)),
        ("intercept (dense), ML", ml(lmm_intercept_case())),
        (
            "crossed slope (sparse), ML",
            ml(crossed_extra_case(vec![1])),
        ),
    ];
    for (tag, (x, y, n, p, model, ids, opts)) in cases {
        let cold = fit_cold(&x, &y, n, p, &model, &ids, &opts);
        assert!(
            opts.se_for
                .columns(p)
                .iter()
                .all(|&t| cold.coef_df[t as usize].is_finite()),
            "{tag}: the stable df is not finite on the targets"
        );
        let mut ws = build_workspace(&model, &ids, n, p, &opts);
        drop(fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap());
        let mut df = vec![0.0; p];
        assert_eq!(super::satterthwaite(&mut ws, &mut df), Ok(()), "{tag}");
        assert_df_bits(&df, &cold.coef_df, tag);
    }

    // One workspace over draws with two, none, three, none and two free θ: the
    // pass's buffers, reused across the calls, carry nothing from one to the
    // next (an all-pinned draw parks every pooled buffer and takes none). Then
    // the derivative route switches: a design one level of which has a constant
    // slope disarms the per-group gradient (the value route), and the next
    // draw arms it again, so the per-axis gradients are handed back and forth.
    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let y_free = slope_free_response(&x, &y);
    let y_pinned = all_pinned_response(&x);
    let mut x_disarmed = x.clone();
    for i in (0..n).step_by(6) {
        x_disarmed[i * 2 + 1] = x[1];
    }
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let mut df = vec![0.0; p];
    for (tag, x, y, free, armed) in [
        ("two free", &x, &y, 2, true),
        ("none free", &x, &y_pinned, 0, true),
        ("three free", &x, &y_free, 3, true),
        ("none free again", &x, &y_pinned, 0, true),
        ("two free again", &x, &y, 2, true),
        ("value route", &x_disarmed, &y_free, 2, false),
        ("gradient route again", &x, &y_free, 3, true),
    ] {
        drop(fit_on(&mut ws, &Data::new(x, y, n, p), None, &opts).unwrap());
        assert_eq!(n_free(&mut ws), free, "{tag}");
        let lmm = ws.lmm_parts().expect("an LMM workspace").0;
        assert_eq!(
            crate::lmm::per_group_gradient_armed(&lmm.kernel),
            armed,
            "{tag}"
        );
        assert_eq!(super::satterthwaite(&mut ws, &mut df), Ok(()), "{tag}");
        let cold = fit_cold(x, y, n, p, &model, &ids, &opts);
        assert_df_bits(&df, &cold.coef_df, tag);
    }
}

#[test]
fn satterthwaite_and_curvature_hint_commute() {
    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let fresh = || build_workspace(&model, &ids, n, p, &opts);
    let (mut ws_a, mut ws_b) = (fresh(), fresh());
    drop(fit_on(&mut ws_a, &Data::new(&x, &y, n, p), None, &opts).unwrap());
    drop(fit_on(&mut ws_b, &Data::new(&x, &y, n, p), None, &opts).unwrap());
    let (mut df_a, mut df_b) = (vec![0.0; p], vec![0.0; p]);

    super::satterthwaite(&mut ws_a, &mut df_a).unwrap();
    let hint_a = super::curvature_hint(&mut ws_a).expect("the per-group route gives a hint");
    let hint_b = super::curvature_hint(&mut ws_b).expect("the per-group route gives a hint");
    super::satterthwaite(&mut ws_b, &mut df_b).unwrap();

    assert_df_bits(&df_a, &df_b, "df, either order");
    let bits = |h: &crate::optim::CurvatureHint| -> Vec<u64> {
        h.inv_hessian().iter().map(|v| v.to_bits()).collect()
    };
    assert_eq!(bits(&hint_a), bits(&hint_b), "hint, either order");

    // The next fit on a workspace the pass ran on is a fresh workspace's.
    let y2: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, &v)| v + 0.2 * ((i % 7) as f64 - 3.0))
        .collect();
    let mut ws_c = fresh();
    for ws in [&mut ws_a, &mut ws_b] {
        let after = fit_on(ws, &Data::new(&x, &y2, n, p), None, &opts)
            .unwrap()
            .into_fit(&Data::new(&x, &y2, n, p), &model, &opts);
        let clean = fit_on(&mut ws_c, &Data::new(&x, &y2, n, p), None, &opts)
            .unwrap()
            .into_fit(&Data::new(&x, &y2, n, p), &model, &opts);
        assert_eq!(fit_bits(&after), fit_bits(&clean), "the fit after the pass");
        ws_c = fresh();
    }
}

/// A curvature hint taken on a REML pilot only seeds the BFGS search of an ML
/// fit (`lmm::lmm_curvature_hint`): the hinted fit is by ML and reaches the
/// unhinted ML fit's optimum.
#[test]
fn a_reml_curvature_hint_seeds_an_ml_fit() {
    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let y = slope_free_response(&x, &y);
    let mut pilot = build_workspace(&model, &ids, n, p, &opts);
    let reml = fit_on(&mut pilot, &Data::new(&x, &y, n, p), None, &opts)
        .unwrap()
        .into_fit(&Data::new(&x, &y, n, p), &model, &opts);
    let hint = super::curvature_hint(&mut pilot).expect("the per-group route gives a hint");
    let ml = FitOptions {
        reml: Some(false),
        ..opts.clone()
    };
    let fit_ml = |hint: Option<&crate::optim::CurvatureHint>| {
        let mut ws = build_workspace(&model, &ids, n, p, &ml);
        super::fit_on_hinted(&mut ws, &Data::new(&x, &y, n, p), None, hint, &ml)
            .unwrap()
            .into_fit(&Data::new(&x, &y, n, p), &model, &ml)
    };
    let (hinted, plain) = (fit_ml(Some(&hint)), fit_ml(None));
    assert!(reml.reml && !hinted.reml && !plain.reml);
    assert!(hinted.converged() && plain.converged());
    assert_dev_close(hinted.deviance, plain.deviance, "hinted vs unhinted");
    // The criterion moved the optimum: a search that read the hint's criterion
    // would land on the REML θ̂.
    assert!(
        (hinted.loglik - reml.loglik).abs() > 1e-3,
        "{} {}",
        hinted.loglik,
        reml.loglik
    );
}

#[test]
fn satterthwaite_on_non_lmm_workspace_is_no_df() {
    use crate::inference::contrast::{ContrastError, NoDfReason};
    for (tag, (x, y, n, p, model, ids, opts)) in [("ols", ols_case()), ("glm", glm_case())] {
        let mut ws = build_workspace(&model, &ids, n, p, &opts);
        drop(fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap());
        let mut df = vec![0.0; p];
        assert_eq!(
            super::satterthwaite(&mut ws, &mut df),
            Err(ContrastError::NoDf(NoDfReason::NotGaussianMixed)),
            "{tag}"
        );
        assert!(df.iter().all(|v| v.is_nan()), "{tag}: {df:?}");
    }
}

#[test]
#[should_panic(expected = "satterthwaite: df_out")]
fn satterthwaite_df_out_shape_checked() {
    let (x, y, n, p, model, ids, opts) = lmm_intercept_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    drop(fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap());
    let _ = super::satterthwaite(&mut ws, &mut vec![0.0; p + 1]);
}

/// The df of a pairwise contrast from the loop-tier pass against the stable
/// path's `Fit::contrast_t` on the same data and model: the loop side asks for
/// one target (column 2), so `(1, 0)` has neither column a target. The
/// per-target df stay those of `satterthwaite` bit for bit, and a `p == n`
/// pair and an out-of-range pair get NaN.
#[test]
fn loop_satterthwaite_contrast_df_matches_contrast_t() {
    let cases = [
        ("intercept REML", ContrastRe::Intercept, None),
        ("intercept ML", ContrastRe::Intercept, Some(false)),
        ("crossed (sparse)", ContrastRe::Crossed, None),
    ];
    let mut ran = 0;
    for (tag, re, reml) in cases {
        let (x, y, n, p, model, ids) = contrast_case(Family::Gaussian, re);
        let stable_opts = FitOptions {
            se_for: SeFor::All,
            reml,
            ..FitOptions::default()
        };
        let loop_opts = FitOptions {
            se_for: SeFor::Only(vec![2]),
            ..stable_opts.clone()
        };
        let stable = fit_cold(&x, &y, n, p, &model, &ids, &stable_opts);
        let data = Data::new(&x, &y, n, p);
        let mut ws_a = build_workspace(&model, &ids, n, p, &loop_opts);
        drop(fit_on(&mut ws_a, &data, None, &loop_opts).unwrap());
        let mut ws_b = build_workspace(&model, &ids, n, p, &loop_opts);
        drop(fit_on(&mut ws_b, &data, None, &loop_opts).unwrap());
        let (mut df_plain, mut df, mut cdf) = (vec![0.0; p], vec![0.0; p], vec![0.0; 4]);
        assert_eq!(
            super::satterthwaite(&mut ws_a, &mut df_plain),
            Ok(()),
            "{tag}"
        );
        assert_eq!(
            super::satterthwaite_with_contrasts(
                &mut ws_b,
                &mut df,
                &[(1, 0), (2, 1), (1, 1), (3, 0)],
                &mut cdf
            ),
            Ok(()),
            "{tag}"
        );
        assert_df_bits(&df, &df_plain, tag);
        let nu = if reml == Some(false) { n } else { n - p } as f64;
        for (k, (a, b)) in [(1usize, 0usize), (2, 1)].into_iter().enumerate() {
            let t = stable.contrast_t(&pair_vector(p, a, b)).unwrap();
            assert!(t.df < nu, "{tag} ({a},{b}): df {} not below ν", t.df);
            assert_exact(&[cdf[k]], &[t.df], 1.0, &format!("{tag} ({a},{b}): df"));
        }
        assert!(
            cdf[2].is_nan() && cdf[3].is_nan(),
            "{tag}: p == n and out of range: {cdf:?}"
        );
        ran += 1;
    }
    assert_eq!(ran, 3);
}

#[test]
fn satterthwaite_with_contrasts_on_non_lmm_is_no_df() {
    use crate::inference::contrast::{ContrastError, NoDfReason};
    let (x, y, n, p, model, ids, opts) = ols_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    drop(fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap());
    let (mut df, mut cdf) = (vec![0.0; p], vec![0.0; 1]);
    assert_eq!(
        super::satterthwaite_with_contrasts(&mut ws, &mut df, &[(1, 0)], &mut cdf),
        Err(ContrastError::NoDf(NoDfReason::NotGaussianMixed))
    );
    assert!(df.iter().chain(&cdf).all(|v| v.is_nan()), "{df:?} {cdf:?}");
}

#[test]
#[should_panic(expected = "contrast_df_out")]
fn satterthwaite_contrast_df_out_shape_checked() {
    let (x, y, n, p, model, ids, opts) = lmm_intercept_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    drop(fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap());
    let _ = super::satterthwaite_with_contrasts(&mut ws, &mut vec![0.0; p], &[(1, 0)], &mut []);
}

#[test]
fn satterthwaite_failed_pass_is_no_df_failed() {
    use crate::inference::contrast::{ContrastError, NoDfReason};
    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    drop(fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap());
    // A non-finite stencil point: the pass's centre, θ̂'s first coordinate.
    ws.lmm_parts().expect("an LMM workspace").0.theta[0] = f64::NAN;
    let mut df = vec![0.0; p];
    assert_eq!(
        super::satterthwaite(&mut ws, &mut df),
        Err(ContrastError::NoDf(NoDfReason::Failed))
    );
    assert!(df.iter().all(|v| v.is_nan()), "{df:?}");
}

#[test]
fn satterthwaite_no_endpoint_is_no_df_failed() {
    use crate::inference::contrast::{ContrastError, NoDfReason};
    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let fresh = || build_workspace(&model, &ids, n, p, &opts);
    let mut ws = fresh();
    let mut df = vec![0.0; p];
    drop(fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap());
    assert_eq!(super::satterthwaite(&mut ws, &mut df), Ok(()));

    // One NaN response: `fit_lmm` finds no finite endpoint and NaN-fills β̂.
    let mut y_nan = y.clone();
    y_nan[3] = f64::NAN;
    drop(fit_on(&mut ws, &Data::new(&x, &y_nan, n, p), None, &opts).unwrap());
    assert_eq!(
        super::satterthwaite(&mut ws, &mut df),
        Err(ContrastError::NoDf(NoDfReason::Failed))
    );
    assert!(df.iter().all(|v| v.is_nan()), "{df:?}");

    // The next clean draw carries nothing from the failed one.
    let y2: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, &v)| v + 0.2 * ((i % 7) as f64 - 3.0))
        .collect();
    drop(fit_on(&mut ws, &Data::new(&x, &y2, n, p), None, &opts).unwrap());
    super::satterthwaite(&mut ws, &mut df).unwrap();
    let mut clean = fresh();
    drop(fit_on(&mut clean, &Data::new(&x, &y2, n, p), None, &opts).unwrap());
    let mut df_clean = vec![0.0; p];
    super::satterthwaite(&mut clean, &mut df_clean).unwrap();
    assert_df_bits(&df, &df_clean, "the draw after the failed one");

    // `y ~ 0 + (1 | g)` on the dense kernel: at p = 0 `fit_lmm` has no
    // endpoint, and the dense kernel accumulates no rows.
    let (_, y0, n0, _, _, ids0, _) = lmm_slope_case();
    let model0 = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![],
        }),
    };
    let opts0 = FitOptions {
        se_for: SeFor::Only(vec![]),
        ..FitOptions::default()
    };
    let mut ws0 = build_workspace(&model0, &ids0, n0, 0, &opts0);
    assert!(!ws0.is_lmm_sparse());
    drop(fit_on(&mut ws0, &Data::new(&[], &y0, n0, 0), None, &opts0).unwrap());
    assert_eq!(
        super::satterthwaite(&mut ws0, &mut []),
        Err(ContrastError::NoDf(NoDfReason::Failed))
    );
}

#[test]
fn satterthwaite_nan_beta_is_no_df_failed() {
    use crate::inference::contrast::{ContrastError, NoDfReason};
    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    drop(fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap());
    // The no-endpoint mark on otherwise finite statistics: without the β̂ guard
    // the pass would run at this θ̂ and return finite df.
    ws.lmm_parts().expect("an LMM workspace").0.recovery.betas[0] = f64::NAN;
    let mut df = vec![0.0; p];
    assert_eq!(
        super::satterthwaite(&mut ws, &mut df),
        Err(ContrastError::NoDf(NoDfReason::Failed))
    );
    assert!(df.iter().all(|v| v.is_nan()), "{df:?}");
}

/// Repeated loop-tier Satterthwaite calls cost a fixed allocation count, the
/// same whichever θ the draw pins while one stays free: after a first `fit_on`
/// plus `satterthwaite` on each of three draws (two free θ with Λ's slope
/// column pinned, three, and none), the count over `N_CALLS` further warm
/// `fit_on` plus `satterthwaite` calls on each is pinned at the measurement
/// with no slack, as
/// `fit_on_theta_marshalling_bounded_alloc` pins `fit_on`'s.
///
/// Run: `RAYON_NUM_THREADS=1 cargo test -p glmm --features alloc-tests
/// satterthwaite_repeat_calls_bounded_alloc -- --ignored --test-threads=1`
/// (`alloc-tests` installs the dhat allocator; `alloc_test_guard` serializes
/// test bodies, but libtest's own per-test thread spawn still needs
/// `--test-threads=1`).
#[cfg(feature = "alloc-tests")]
#[test]
#[ignore]
fn satterthwaite_repeat_calls_bounded_alloc() {
    let _serial = crate::test_support::alloc_test_guard();
    const N_CALLS: usize = 100;
    // Measured 6 blocks (2026-11-15) per `satterthwaite` call under this
    // test's own `RAYON_NUM_THREADS=1` + `--test-threads=1` protocol, on the two
    // draws with a free θ: the pseudo-inverse's blocks (its eigendecomposition's
    // workspace, eigenvalues and their copy, eigenvectors, the kept eigenvectors
    // scaled by 1/λ, the inverse); the pass's other buffers live on the
    // workspace from the first call. Measured 0 blocks per call on the all-pinned draw (the pseudo-inverse of an
    // empty `H_p` allocates nothing). None come from the warm `fit_on` calls.
    // Pinned at the measurement with no slack: if a count moves, re-measure and
    // update, do not relax.
    const PER_CALL: u64 = 6;
    const PER_CALL_NONE_FREE: u64 = 0;

    let (x, y, n, p, model, ids, opts) = lmm_slope_case();
    let y_free = slope_free_response(&x, &y);
    let y_pinned = all_pinned_response(&x);
    // Two valid pairs: their df come from the pass's own buffers.
    const PAIRS: [(u32, u32); 2] = [(1, 0), (0, 1)];
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let mut df = vec![0.0; p];
    let mut cdf = vec![0.0; PAIRS.len()];
    let mut pilot = |ws: &mut super::FitWorkspace, y: &[f64], free: usize| {
        let start = {
            let v = fit_on(ws, &Data::new(&x, y, n, p), None, &opts).unwrap();
            crate::StartValues {
                beta: v.betas().to_vec(),
                theta: v.theta().to_vec(),
                dispersion: None,
            }
        };
        assert_eq!(n_free(ws), free, "free θ");
        super::satterthwaite_with_contrasts(ws, &mut df, &PAIRS, &mut cdf).unwrap();
        start
    };
    let start = pilot(&mut ws, &y, 2);
    let start_free = pilot(&mut ws, &y_free, 3);
    let start_pinned = pilot(&mut ws, &y_pinned, 0);
    crate::test_support::settle_background_allocs();

    let profiler = dhat::Profiler::builder().testing().build();
    let mut window = |ws: &mut super::FitWorkspace, y: &[f64], start: &crate::StartValues| {
        for _ in 0..N_CALLS {
            drop(fit_on(ws, &Data::new(&x, y, n, p), Some(start), &opts).unwrap());
            std::hint::black_box(super::satterthwaite_with_contrasts(
                ws, &mut df, &PAIRS, &mut cdf,
            ))
            .unwrap();
        }
        dhat::HeapStats::get().total_blocks
    };
    let two_free = window(&mut ws, &y, &start);
    let three_free = window(&mut ws, &y_free, &start_free) - two_free;
    let none_free = window(&mut ws, &y_pinned, &start_pinned) - two_free - three_free;
    drop(profiler);
    assert!(df.iter().all(|v| v.is_finite()), "{df:?}");
    assert!(cdf.iter().all(|v| v.is_finite()), "{cdf:?}");
    let (bound, bound_none) = (
        N_CALLS as u64 * PER_CALL,
        N_CALLS as u64 * PER_CALL_NONE_FREE,
    );
    assert_eq!(
        (two_free, three_free, none_free),
        (bound, bound, bound_none),
        "{N_CALLS} fit_on plus satterthwaite calls on each draw allocated these blocks"
    );
}

// --- the `reml` option and the frozen criterion ---

/// Every field of two fits equal, each `f64` by its bits.
pub(in crate::fit) fn assert_fits_bitwise_equal(a: &crate::Fit, b: &crate::Fit, ctx: &str) {
    let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        fit_bits(a),
        fit_bits(b),
        "{ctx}: β, SE, vcov, τ², varcorr, φ, deviance"
    );
    for (name, u, v) in [
        ("stddev_se", &a.stddev_se, &b.stddev_se),
        ("fitted", &a.fitted, &b.fitted),
        ("ranef", &a.ranef, &b.ranef),
        ("coef_df", &a.coef_df, &b.coef_df),
    ] {
        assert_eq!(bits(u), bits(v), "{ctx}: {name}");
    }
    assert_eq!(a.loglik.to_bits(), b.loglik.to_bits(), "{ctx}: loglik");
    assert_eq!(
        (a.n_eval, a.df, a.reml, a.nobs, a.objective, &a.ranef_levels),
        (b.n_eval, b.df, b.reml, b.nobs, b.objective, &b.ranef_levels),
        "{ctx}: n_eval, df, reml, nobs, objective, ranef_levels"
    );
    assert_eq!(
        format!("{:?}", a.diagnostics),
        format!("{:?}", b.diagnostics),
        "{ctx}: diagnostics"
    );
    #[cfg(feature = "counters")]
    assert_eq!(
        format!("{:?}", a.counters),
        format!("{:?}", b.counters),
        "{ctx}: counters"
    );
    assert_eq!(
        a.satterthwaite.is_some(),
        b.satterthwaite.is_some(),
        "{ctx}: Satterthwaite state"
    );
}

/// `reml` is never read on a GLMM: an AGQ binomial fit under `Some(true)`
/// (ignored) and under `Some(false)` does not panic and is bitwise the
/// `None` fit.
#[test]
fn reml_on_an_agq_glmm_gives_the_none_fit() {
    let (x, y, primary, n) = crate::fit::glmm_tests::cbpp_design();
    let p = 4;
    let model = crate::fit::glmm_tests::cbpp_model();
    let ids = GroupIds {
        primary,
        extra: vec![],
    };
    let mut opts = FitOptions {
        se_for: SeFor::Only((0..p as u32).collect()),
        nagq: 5,
        ..FitOptions::default()
    };
    let base = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    assert!(base.converged());
    for reml in [Some(true), Some(false)] {
        opts.reml = reml;
        let fit = fit_cold(&x, &y, n, p, &model, &ids, &opts);
        assert_fits_bitwise_equal(&fit, &base, &format!("reml = {reml:?}"));
    }
}

/// The criterion is frozen at build, as `nagq` is: a Gaussian mixed
/// workspace built under `Some(false)` refuses a call under `None`.
#[test]
#[should_panic(expected = "fit_on: reml is frozen at build")]
fn fit_on_panics_when_the_criterion_moves_off_its_build() {
    let (x, y, n, p, model, ids, mut opts) = lmm_intercept_case();
    opts.reml = Some(false);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    opts.reml = None;
    let _ = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
}

/// `max_cores` is frozen at build, as `nagq` is.
#[test]
#[should_panic(expected = "fit_on: max_cores is frozen at build")]
fn fit_on_refuses_changed_max_cores() {
    let (x, y, n, p, model, ids, mut opts) = lmm_intercept_case();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    opts.max_cores = NonZeroUsize::new(2);
    let _ = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
}

/// The cores of the workspace's AGQ evaluations.
fn agq_cores(ws: &mut FitWorkspace) -> &mut AgqCores {
    match &mut ws.kind {
        FitKind::Glmm { ws } => &mut ws.cores,
        _ => panic!("a GLMM workspace"),
    }
}

/// cbpp's Bernoulli rows at AGQ order 5, the design of the `max_cores` tests.
fn cbpp_agq_case(max_cores: usize) -> (Vec<f64>, Vec<f64>, usize, ModelSpec, GroupIds, FitOptions) {
    let (x, y, primary, n) = crate::fit::glmm_tests::cbpp_design();
    let ids = GroupIds {
        primary,
        extra: vec![],
    };
    let opts = FitOptions {
        nagq: 5,
        max_cores: NonZeroUsize::new(max_cores),
        ..FitOptions::default()
    };
    (x, y, n, crate::fit::glmm_tests::cbpp_model(), ids, opts)
}

/// The threads an AGQ evaluation may use, by door and `max_cores` (0 stands
/// for `None`), for a caller in a rayon pool of 3. One thread means the
/// evaluation stays on the calling thread; more means it runs in a pool of
/// that size. A build without `parallel`, or for `wasm32`, is serial on
/// every row. The fit reaches the same bits on every row.
#[test]
fn max_cores_follows_the_table() {
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let (available, caller) = (
        std::thread::available_parallelism().unwrap().get(),
        rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap(),
    );
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    let available = 1;
    let caller_threads = if cfg!(all(feature = "parallel", not(target_arch = "wasm32"))) {
        3
    } else {
        1
    };
    let want_bits = std::sync::OnceLock::new();
    for (max_cores, stable, loop_tier) in [
        (0, caller_threads, 1),
        (1, 1, 1),
        (2, available.min(2), available.min(2)),
        // cbpp has nine blocks, and a pool has at most one thread per block.
        (100_000, available.min(9), available.min(9)),
    ] {
        let check = || {
            let (x, y, n, model, ids, opts) = cbpp_agq_case(max_cores);
            let (fit, mut ws) = crate::fit::fit_keep_workspace(
                &Data::new(&x, &y, n, 4).ids(&ids),
                &model,
                None,
                &opts,
            )
            .unwrap();
            let mut loop_ws = build_workspace(&model, &ids, n, 4, &opts);
            let data = Data::new(&x, &y, n, 4);
            let loop_dev = fit_on(&mut loop_ws, &data, None, &opts)
                .unwrap()
                .into_fit(&data, &model, &opts)
                .deviance;
            assert!(fit.converged());
            let bits = (fit.deviance.to_bits(), loop_dev.to_bits());
            assert_eq!(
                *want_bits.get_or_init(|| bits),
                bits,
                "{max_cores}: deviance"
            );
            for (door, ws, want) in [
                ("stable", &mut ws, stable),
                ("loop", &mut loop_ws, loop_tier),
            ] {
                let cores = agq_cores(ws);
                assert_eq!(cores.threads(3), want, "{door}, max_cores {max_cores}");
                let here = std::thread::current().id();
                let there = cores.run(|| std::thread::current().id());
                if want == 1 {
                    assert_eq!(here, there, "{door}, max_cores {max_cores}");
                }
                #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
                if want > 1 {
                    let ran_on = cores.run(rayon::current_num_threads);
                    assert_eq!(ran_on, want, "{door}, max_cores {max_cores}");
                }
            }
        };
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        caller.install(check);
        #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
        check();
    }
}

/// A workspace builds its own pool in its first AGQ fit and keeps it for the
/// next ones; a Laplace fit and an AGQ fit on one core build none.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[test]
fn pool_built_once_and_only_when_used() {
    let has_cores = std::thread::available_parallelism().unwrap().get() > 1;
    for (nagq, max_cores) in [(5, 2), (5, 1), (1, 2)] {
        let (x, y, n, model, ids, mut opts) = cbpp_agq_case(max_cores);
        opts.nagq = nagq;
        let mut ws = build_workspace(&model, &ids, n, 4, &opts);
        assert!(agq_cores(&mut ws).pool.is_none(), "built before a fit");
        // The pool's thread ids: another pool would have others.
        let mut fit = || {
            fit_on(&mut ws, &Data::new(&x, &y, n, 4), None, &opts).unwrap();
            let pool = agq_cores(&mut ws).pool.as_ref();
            pool.map(|p| p.broadcast(|_| std::thread::current().id()))
        };
        let first = fit();
        assert_eq!(
            first.is_some(),
            nagq > 1 && max_cores > 1 && has_cores,
            "nagq {nagq}, max_cores {max_cores}"
        );
        assert_eq!(first, fit(), "nagq {nagq}, max_cores {max_cores}");
    }
}

/// `condvar` picks the Gaussian kernel at build: a crossed tail of 65
/// levels that each family touches once (fill far below
/// `DENSE_KERNEL_MIN_FILL`) builds the sparse kernel with `condvar` off and
/// the dense one, which forms conditional variances, with it on.
#[test]
fn build_workspace_picks_the_gaussian_kernel_by_condvar() {
    let (model, ids) = crate::fit::common_tests::rotating_crossed_design(Family::Gaussian, 65, 1);
    let n = ids.primary.len();
    for condvar in [false, true] {
        let opts = FitOptions {
            condvar,
            ..FitOptions::default()
        };
        let ws = build_workspace(&model, &ids, n, 1, &opts);
        assert_eq!(ws.is_lmm_dense(), condvar, "condvar {condvar}");
    }
}

/// `condvar` is frozen at build, as `nagq` is, since the kernel depends on
/// it: a workspace built with it off refuses a call with it on.
#[test]
#[should_panic(expected = "fit_on: condvar is frozen at build")]
fn fit_on_refuses_a_changed_condvar() {
    let (x, y, n, p, model, ids, mut opts) = lmm_intercept_case();
    opts.condvar = false;
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    opts.condvar = true;
    let _ = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
}

/// On a Gaussian mixed spec `reml` resolves to REML for `None` and
/// `Some(true)` and to ML for `Some(false)`, and the LMM kernel carries it,
/// dense and sparse.
#[test]
fn reml_resolves_to_the_criterion_the_lmm_kernel_carries() {
    use crate::lmm::Criterion;
    let cases = [
        ("dense", lmm_intercept_case()),
        ("sparse", crossed_extra_case(vec![1])),
    ];
    for (tag, (x, y, n, p, model, ids, mut opts)) in cases {
        for (reml, want) in [
            (None, Criterion::Reml),
            (Some(true), Criterion::Reml),
            (Some(false), Criterion::Ml),
        ] {
            opts.reml = reml;
            let mut ws = build_workspace(&model, &ids, n, p, &opts);
            assert_eq!(ws.criterion, Some(want), "{tag}, reml = {reml:?}: build");
            let _ = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
            assert_eq!(
                ws.kernel_criterion(),
                Some(want),
                "{tag}, reml = {reml:?}: kernel"
            );
        }
    }
}

/// What is frozen is the resolved criterion, not the raw option: a workspace
/// built under `None` takes `Some(true)` and `Some(false)` on a GLM and a GLMM,
/// and `Some(true)` on a Gaussian mixed model, without the frozen-option panic,
/// and gives the fit of a call under `None`, bit for bit.
#[test]
fn reml_values_resolving_alike_pass_the_frozen_check() {
    let cases = [
        ("glm", glm_case(), vec![Some(true), Some(false)]),
        (
            "glmm",
            glmm_binomial_intercept_case(),
            vec![Some(true), Some(false)],
        ),
        ("lmm", lmm_intercept_case(), vec![Some(true)]),
    ];
    for (tag, (x, y, n, p, model, ids, opts), calls) in cases {
        let fit = |call: &FitOptions| {
            let mut ws = build_workspace(&model, &ids, n, p, &opts);
            fit_on(&mut ws, &Data::new(&x, &y, n, p), None, call)
                .unwrap()
                .into_fit(&Data::new(&x, &y, n, p), &model, call)
        };
        let base = fit(&opts);
        for reml in calls {
            let call = FitOptions {
                reml,
                ..opts.clone()
            };
            assert_fits_bitwise_equal(&fit(&call), &base, &format!("{tag}, reml = {reml:?}"));
        }
    }
}

/// On OLS `reml` is read when the `Fit` is assembled, from the `opts` handed to
/// `into_fit`, and nothing is frozen at build: the solve does not depend on it.
/// A workspace built under one value and called under another gives the fit of
/// a workspace built under the called value, bit for bit.
#[test]
fn ols_workspace_reads_reml_at_assembly() {
    let (x, y, n, p, model, ids, opts) = ols_case();
    let fit = |built: Option<bool>, called: Option<bool>| {
        let mut ws = build_workspace(
            &model,
            &ids,
            n,
            p,
            &FitOptions {
                reml: built,
                ..opts.clone()
            },
        );
        let call = FitOptions {
            reml: called,
            ..opts.clone()
        };
        fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &call)
            .unwrap()
            .into_fit(&Data::new(&x, &y, n, p), &model, &call)
    };
    for (built, called) in [
        (None, Some(true)),
        (Some(true), None),
        (Some(false), Some(true)),
    ] {
        let got = fit(built, called);
        assert_eq!(
            got.reml,
            called == Some(true),
            "built {built:?}, called {called:?}"
        );
        assert_fits_bitwise_equal(
            &got,
            &fit(called, called),
            &format!("built {built:?}, called {called:?}"),
        );
    }
}

/// A random slope read from a random-effect-only column (`Data::re_columns`)
/// fits exactly the model whose slope reads the same values from a column of
/// `X`. The slope variable `x` is ±1, so its root mean square is exactly 1
/// with or without weights, and on a prestandardized workspace both specs fit
/// the same numbers: every output is bit-equal. One shape per slope reader:
/// the dense LMM accumulator and its response-only rebuild (unweighted and
/// weighted), the sparse LMM on a crossed extra slope, the GLMM blocked layout
/// with Rx SEs, the vector AGQ, and the packed layout with Hessian SEs.
#[test]
fn re_column_copy_matches_the_fixed_column_slope() {
    let (g1, g2, n, p) = (8usize, 5usize, 120usize, 3usize);
    let mut st = 4242u64;
    let mut x = vec![0.0f64; n * p];
    let mut xs = vec![0.0f64; n];
    let (mut pid, mut eid) = (vec![0u32; n], vec![0u32; n]);
    let u: Vec<f64> = (0..g1).map(|_| 0.5 * lcg(&mut st)).collect();
    let b: Vec<f64> = (0..g1.max(g2)).map(|_| 0.4 * lcg(&mut st)).collect();
    let mut eta = vec![0.0f64; n];
    for i in 0..n {
        let (c1, c2) = (i % g1, (i / 3) % g2);
        pid[i] = c1 as u32;
        eid[i] = c2 as u32;
        let s = if lcg(&mut st) > 0.0 { 1.0 } else { -1.0 };
        let w2 = lcg(&mut st);
        x[i * p..(i + 1) * p].copy_from_slice(&[1.0, s, w2]);
        xs[i] = s;
        eta[i] = 0.2 + 0.5 * s - 0.3 * w2 + u[c1] + (b[c1] + b[c2]) * s;
    }
    let noise: Vec<f64> = (0..n).map(|_| lcg(&mut st)).collect();
    let gaussian: Vec<f64> = (0..n).map(|i| eta[i] + 0.3 * noise[i]).collect();
    let gaussian2: Vec<f64> = (0..n).map(|i| eta[i] - 0.2 * noise[i]).collect();
    let binary: Vec<f64> = (0..n)
        .map(|i| f64::from(u8::from(eta[i] + 1.5 * noise[i] > 0.0)))
        .collect();
    let counts: Vec<f64> = (0..n)
        .map(|i| (eta[i].exp() * (1.0 + 0.6 * noise[i])).round())
        .collect();
    let w: Vec<f64> = (0..n).map(|i| 0.5 + (i % 3) as f64 * 0.5).collect();
    let primary = GroupIds::new(pid.clone());
    let crossed = GroupIds::new(pid).extra(eid);
    // The slope on the primary grouping, or on both it and a crossed extra
    // grouping (with the extra's slope the only one, the fit could put the
    // extra first).
    let spec = |family: Family, slope: u32, on_extra: bool| ModelSpec {
        family,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![slope],
            extra_groupings: if on_extra {
                vec![Grouping {
                    terms: Vec::new(),
                    relation: GroupingRelation::Crossed,
                    slopes: vec![slope],
                }]
            } else {
                vec![]
            },
        }),
    };
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let poisson = Family::Poisson {
        link: crate::PoissonLink::Log,
    };
    let rx = FitOptions {
        wald_se: crate::WaldSe::Rx,
        ..FitOptions::default()
    };
    let agq = FitOptions {
        nagq: 5,
        ..FitOptions::default()
    };
    let default = FitOptions::default();
    // (name, family, slope on the extra grouping, ids, responses, weights, options)
    let (ga, gb, bin, cnt) = (
        gaussian.as_slice(),
        gaussian2.as_slice(),
        binary.as_slice(),
        counts.as_slice(),
    );
    let shapes = [
        (
            "lmm, response rebuild",
            Family::Gaussian,
            false,
            &primary,
            vec![ga, gb],
            None,
            &default,
        ),
        (
            "lmm, weighted response rebuild",
            Family::Gaussian,
            false,
            &primary,
            vec![ga, gb],
            Some(w.as_slice()),
            &default,
        ),
        (
            "lmm, crossed extra slope",
            Family::Gaussian,
            true,
            &crossed,
            vec![ga],
            None,
            &default,
        ),
        (
            "binomial, blocked Rx",
            binomial,
            false,
            &primary,
            vec![bin],
            None,
            &rx,
        ),
        (
            "binomial, nagq 5",
            binomial,
            false,
            &primary,
            vec![bin],
            None,
            &agq,
        ),
        (
            "poisson, crossed extra slope, Hessian",
            poisson,
            true,
            &crossed,
            vec![cnt],
            None,
            &default,
        ),
    ];
    let mut ran = 0;
    for (name, family, on_extra, ids, ys, weights, opts) in shapes {
        let fits = |slope: u32, z: Option<&[f64]>| {
            let model = spec(family, slope, on_extra);
            let mut ws = build_workspace(&model, ids, n, p, opts);
            ws.set_prestandardized(true);
            ws.set_fixed_design(true);
            // The crossed extra slope takes the sparse LMM and the packed
            // GLMM layout; a primary slope the dense LMM and the blocked one.
            let layout = ws.glmm_parts().map(|(g, _)| g.layout);
            let want = if on_extra {
                crate::glmm::GlmmLayout::Packed
            } else {
                crate::glmm::GlmmLayout::Blocked
            };
            assert!(
                layout.map_or(ws.is_lmm_sparse() == on_extra, |l| l == want),
                "{name}: route"
            );
            ys.iter()
                .map(|y| {
                    let mut data = Data::new(&x, y, n, p);
                    if let Some(z) = z {
                        data = data.re_columns(z, 1);
                    }
                    if let Some(w) = weights {
                        data = data.weights(w);
                    }
                    fit_on(&mut ws, &data, None, opts)
                        .unwrap()
                        .into_fit(&data, &model, opts)
                })
                .collect::<Vec<_>>()
        };
        let from_x = fits(1, None);
        let from_z = fits(p as u32, Some(&xs));
        for (k, (a, b)) in from_x.iter().zip(&from_z).enumerate() {
            assert!(a.deviance.is_finite(), "{name}, y {k}: no endpoint");
            assert_fits_bitwise_equal(a, b, &format!("{name}, y {k}"));
        }
        ran += 1;
    }
    assert_eq!(ran, 6);
}

/// An aliased fixed column next to a random slope on a random-effect-only
/// column: the rank-deficiency salvage drops the column and keeps the slope,
/// so the fit is the fit of the design without the aliased column.
#[test]
fn aliased_column_next_to_a_re_only_slope() {
    let (g, n) = (6usize, 60usize);
    let mut st = 77u64;
    let u: Vec<f64> = (0..g).map(|_| 0.5 * lcg(&mut st)).collect();
    let b: Vec<f64> = (0..g).map(|_| 0.3 * lcg(&mut st)).collect();
    let (mut x3, mut x2, mut z, mut y, mut ids) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let c = i % g;
        let (x1, zi) = (lcg(&mut st), lcg(&mut st));
        x3.extend_from_slice(&[1.0, x1, 2.0 * x1]);
        x2.extend_from_slice(&[1.0, x1]);
        z.push(zi);
        y.push(0.4 + 0.6 * x1 + u[c] + b[c] * zi + 0.2 * lcg(&mut st));
        ids.push(c as u32);
    }
    let ids = GroupIds::new(ids);
    let model = |slope: u32| ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![slope],
            extra_groupings: vec![],
        }),
    };
    let opts = FitOptions::default();
    let full = Data::new(&x3, &y, n, 3).ids(&ids).re_columns(&z, 1);
    let reduced = Data::new(&x2, &y, n, 2).ids(&ids).re_columns(&z, 1);
    let a = crate::fit(&full, &model(3), &opts).expect("the full design fits");
    let b = crate::fit(&reduced, &model(2), &opts).expect("the reduced design fits");
    assert!(a.converged() && b.converged());
    assert_eq!(a.diagnostics.aliased, vec![false, false, true]);
    assert!(a.beta[2].is_nan());
    let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.beta[..2]), bits(&b.beta), "β");
    assert_eq!(a.deviance.to_bits(), b.deviance.to_bits(), "deviance");
    assert_eq!(
        bits(&a.varcorr.concat()),
        bits(&b.varcorr.concat()),
        "varcorr"
    );
}

// --- loop-tier pairwise contrasts ---

/// The random-effect structure of a [`contrast_case`].
#[derive(Clone, Copy)]
enum ContrastRe {
    /// Fixed effects only.
    None,
    /// A random intercept on 8 levels.
    Intercept,
    /// A random intercept and slope on `x1` plus a crossed 6-level grouping
    /// carrying a random slope on `x1` too (the sparse LMM route, the packed
    /// GLMM layout; with the crossed slope the only one, the fit could put the
    /// crossed grouping first).
    Crossed,
}

/// A deterministic n = 96, p = 3 design `[1, x1, x2]` with two continuous
/// columns (so the draw's column map centres and scales both), 8 primary
/// levels `i % 8`, and under [`ContrastRe::Crossed`] a random slope on `x1` on
/// them and on a crossed grouping `(i / 8) % 6`. The response is drawn per family
/// from `η = 0.3 + 0.5·x1 − 0.4·x2` (plus a level term with random effects)
/// with the deterministic noise `((i·3) % 7 − 3) / 3`.
fn contrast_case(
    family: Family,
    re: ContrastRe,
) -> (Vec<f64>, Vec<f64>, usize, usize, ModelSpec, GroupIds) {
    let (n, p) = (96usize, 3usize);
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    let mixed = !matches!(re, ContrastRe::None);
    for i in 0..n {
        let x1 = ((i * 7) % 13) as f64 / 6.0 - 1.0;
        let x2 = ((i * 5) % 11) as f64 / 5.0 - 1.0;
        x.extend_from_slice(&[1.0, x1, x2]);
        let g = (i % 8) as f64;
        let level = if mixed { 0.4 * (g - 3.5) / 3.5 } else { 0.0 };
        let eta = 0.3 + 0.5 * x1 - 0.4 * x2 + level;
        let noise = (((i * 3) % 7) as f64 - 3.0) / 3.0;
        y.push(match family {
            Family::Gaussian => eta + 0.3 * noise,
            Family::Poisson { .. } => eta.exp().round(),
            Family::Binomial { .. } => f64::from(eta + noise > 0.0),
            Family::Gamma { .. } | Family::InverseGaussian { .. } => {
                eta.exp() * (1.0 + 0.3 * noise)
            }
            Family::NegativeBinomial { .. } => (eta + 0.5 * noise).exp().round(),
        });
    }
    let primary: Vec<u32> = (0..n).map(|i| (i % 8) as u32).collect();
    let (re_spec, ids) = match re {
        ContrastRe::None => (None, GroupIds::default()),
        ContrastRe::Intercept => (
            Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![],
                extra_groupings: vec![],
            }),
            GroupIds {
                primary,
                extra: vec![],
            },
        ),
        ContrastRe::Crossed => (
            Some(ReStructure {
                terms: Vec::new(),
                slopes: vec![1],
                extra_groupings: vec![Grouping {
                    terms: Vec::new(),
                    relation: GroupingRelation::Crossed,
                    slopes: vec![1],
                }],
            }),
            GroupIds {
                primary,
                extra: vec![(0..n).map(|i| ((i / 8) % 6) as u32).collect()],
            },
        ),
    };
    let model = ModelSpec {
        family,
        re: re_spec,
    };
    (x, y, n, p, model, ids)
}

/// `e_a − e_b` over `p` columns.
fn pair_vector(p: usize, a: usize, b: usize) -> Vec<f64> {
    let mut l = vec![0.0; p];
    l[a] = 1.0;
    l[b] = -1.0;
    l
}

/// The loop tier's pairwise contrast against the stable path's covariance on
/// the same data and model: the loop side asks for one target (column 2), so
/// `(1, 0)` has neither column a target and `(2, 1)` one, and `(1, 0)` takes
/// in the intercept, whose row of the column map carries the centring shifts.
/// The Gamma and inverse-Gaussian GLMs report their contrast on the kernel's
/// φ = 1 scale, so the stable value is multiplied by the view's φ̂. The GLMM Gamma
/// (inverse) case also fits in search units on both SE arms.
#[test]
fn contrast_t_sq_matches_the_stable_vcov() {
    use crate::{GammaLink, InverseGaussianLink, NegBinomialLink, PoissonLink, WaldSe};
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let poisson = Family::Poisson {
        link: PoissonLink::Log,
    };
    let gamma_log = Family::Gamma {
        link: GammaLink::Log,
    };
    let gamma_inv = Family::Gamma {
        link: GammaLink::Inverse,
    };
    let inv_gauss = Family::InverseGaussian {
        link: InverseGaussianLink::InverseSquared,
    };
    let rx = WaldSe::Rx;
    let hess = WaldSe::Hessian;
    // (tag, family, re, reml, wald_se, also against `Fit::contrast_t`)
    let cases = [
        ("OLS", Family::Gaussian, ContrastRe::None, None, hess, true),
        (
            "GLM binomial",
            binomial,
            ContrastRe::None,
            None,
            hess,
            false,
        ),
        ("GLM Poisson", poisson, ContrastRe::None, None, hess, false),
        (
            "GLM Gamma log",
            gamma_log,
            ContrastRe::None,
            None,
            hess,
            true,
        ),
        (
            "GLM inverse-Gaussian",
            inv_gauss,
            ContrastRe::None,
            None,
            hess,
            true,
        ),
        (
            "LMM REML",
            Family::Gaussian,
            ContrastRe::Intercept,
            None,
            hess,
            true,
        ),
        (
            "LMM ML",
            Family::Gaussian,
            ContrastRe::Intercept,
            Some(false),
            hess,
            true,
        ),
        (
            "LMM crossed",
            Family::Gaussian,
            ContrastRe::Crossed,
            None,
            hess,
            true,
        ),
        (
            "GLMM binomial Rx",
            binomial,
            ContrastRe::Intercept,
            None,
            rx,
            false,
        ),
        (
            "GLMM binomial Hessian",
            binomial,
            ContrastRe::Intercept,
            None,
            hess,
            false,
        ),
        (
            "GLMM Poisson crossed Rx",
            poisson,
            ContrastRe::Crossed,
            None,
            rx,
            false,
        ),
        (
            "GLMM Poisson crossed Hessian",
            poisson,
            ContrastRe::Crossed,
            None,
            hess,
            false,
        ),
        (
            "GLMM Gamma inverse Rx",
            gamma_inv,
            ContrastRe::Intercept,
            None,
            rx,
            false,
        ),
        (
            "GLMM Gamma inverse Hessian",
            gamma_inv,
            ContrastRe::Intercept,
            None,
            hess,
            false,
        ),
        (
            "GLMM NB Hessian",
            Family::NegativeBinomial {
                link: NegBinomialLink::Log,
            },
            ContrastRe::Intercept,
            None,
            hess,
            false,
        ),
    ];
    let mut ran = 0;
    let mut scratch = vec![0.0; 3];
    for (tag, family, re, reml, wald_se, against_contrast_t) in cases {
        let (x, mut y, n, p, model, ids) = contrast_case(family, re);
        if family == gamma_inv {
            // Cluster η = 1/μ below 1/64, outside the band in which the first
            // search keeps y's units, so the fit runs on y/c and `vcov` is
            // mapped back by c² (asserted below).
            y.iter_mut().for_each(|v| *v *= 256.0);
        }
        let stable_opts = FitOptions {
            se_for: SeFor::All,
            reml,
            wald_se,
            ..FitOptions::default()
        };
        let loop_opts = FitOptions {
            se_for: SeFor::Only(vec![2]),
            ..stable_opts.clone()
        };
        let stable = fit_cold(&x, &y, n, p, &model, &ids, &stable_opts);
        let mut ws = build_workspace(&model, &ids, n, p, &loop_opts);
        let view = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &loop_opts).unwrap();
        assert!(stable.converged() && view.converged(), "{tag}");
        let phi = match (family, re) {
            (Family::Gamma { .. } | Family::InverseGaussian { .. }, ContrastRe::None) => {
                view.dispersion()
            }
            _ => 1.0,
        };
        for (a, b) in [(1usize, 0usize), (2, 1)] {
            let v = stable.vcov();
            let var = v[a * p + a] + v[b * p + b] - 2.0 * v[a * p + b];
            let want = (stable.beta[a] - stable.beta[b]).powi(2) / var * phi;
            let got = view.contrast_t_sq(a as u32, b as u32, &mut scratch);
            assert_exact(&[got], &[want], 1.0, &format!("{tag} ({a},{b})"));
            if against_contrast_t {
                let t = stable.contrast_t(&pair_vector(p, a, b)).unwrap();
                let want = t.t * t.t * phi;
                assert_exact(
                    &[got],
                    &[want],
                    1.0,
                    &format!("{tag} ({a},{b}) against contrast_t"),
                );
            }
        }
        drop(view);
        if family == Family::Gaussian && matches!(re, ContrastRe::Crossed) {
            assert!(ws.is_lmm_sparse(), "{tag}: the crossed LMM runs sparse");
        }
        if family == gamma_inv {
            let units = ws.glmm_parts().expect("a GLMM workspace").0.search_units;
            assert_ne!(units, 1.0, "{tag}: the search ran in y's units");
        }
        ran += 1;
    }
    assert_eq!(ran, 15);

    // The NB GLM returns an assembled `Fit` (the `Prebuilt` arm): its `vcov`
    // holds the target block only, so a pair outside it has no variance.
    let nb = Family::NegativeBinomial {
        link: NegBinomialLink::Log,
    };
    let (x, y, n, p, model, ids) = contrast_case(nb, ContrastRe::None);
    let all = FitOptions {
        se_for: SeFor::All,
        ..FitOptions::default()
    };
    let stable = fit_cold(&x, &y, n, p, &model, &ids, &all);
    let mut ws = build_workspace(&model, &ids, n, p, &all);
    let view = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &all).unwrap();
    assert!(stable.converged() && view.converged(), "NB");
    let v = stable.vcov();
    let want =
        (stable.beta[2] - stable.beta[1]).powi(2) / (v[2 * p + 2] + v[p + 1] - 2.0 * v[2 * p + 1]);
    let got = view.contrast_t_sq(2, 1, &mut scratch);
    assert_exact(&[got], &[want], 1.0, "NB");
    let one = FitOptions {
        se_for: SeFor::Only(vec![2]),
        ..FitOptions::default()
    };
    let mut ws = build_workspace(&model, &ids, n, p, &one);
    let view = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &one).unwrap();
    assert!(view.converged(), "NB, one target");
    assert!(
        view.contrast_t_sq(2, 1, &mut scratch).is_nan(),
        "NB, one target"
    );
}

/// The contract checks of `FitView::contrast_t_sq`: an index ≥ p on either
/// side, a zero contrast and a short scratch are NaN on a fit that otherwise
/// gives a finite value, and so is a draw that did not converge.
#[test]
fn contrast_t_sq_nan_contract() {
    let (x, y, n, p, model, ids) = contrast_case(Family::Gaussian, ContrastRe::None);
    let opts = FitOptions {
        se_for: SeFor::Only(vec![2]),
        ..FitOptions::default()
    };
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let view = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
    let mut checks = 0;
    for (a, b, len) in [(3u32, 0u32, 3usize), (0, 3, 3), (1, 1, 3), (2, 1, 2)] {
        assert!(
            view.contrast_t_sq(a, b, &mut vec![0.0; len]).is_nan(),
            "({a},{b}) with scratch {len}"
        );
        checks += 1;
    }
    assert!(view.contrast_t_sq(2, 1, &mut [0.0; 3]).is_finite());
    checks += 1;

    // Separated: `y = 1` exactly where `x1 > 0`.
    let binomial = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let (x, _, n, p, model, ids) = contrast_case(binomial, ContrastRe::None);
    let y: Vec<f64> = (0..n).map(|i| f64::from(x[i * p + 1] > 0.0)).collect();
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let view = fit_on(&mut ws, &Data::new(&x, &y, n, p), None, &opts).unwrap();
    assert!(!view.converged());
    assert!(view.contrast_t_sq(2, 1, &mut [0.0; 3]).is_nan());
    checks += 1;
    assert_eq!(checks, 6);
}

// --- fits pinned at a true zero variance ---

/// Gaussian `(1 + x | g)`: ten clusters of eight rows with a real random
/// intercept and a random slope of exactly 0. On this seed the REML fit pins
/// the slope column's diagonal.
fn true_zero_slope_case() -> (Vec<f64>, Vec<f64>, usize, usize, ModelSpec, GroupIds) {
    let (n_clusters, per, p) = (10usize, 8usize, 2usize);
    let n = n_clusters * per;
    let mut st = 1u64;
    let u: Vec<f64> = (0..n_clusters).map(|_| 0.8 * lcg(&mut st)).collect();
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    let mut ids_v = Vec::with_capacity(n);
    for i in 0..n {
        let c = i % n_clusters;
        let x1 = lcg(&mut st);
        x.extend_from_slice(&[1.0, x1]);
        y.push(0.5 + 0.4 * x1 + u[c] + 0.3 * lcg(&mut st));
        ids_v.push(c as u32);
    }
    let model = ModelSpec {
        family: Family::Gaussian,
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![1],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    (x, y, n, p, model, ids)
}

/// Poisson log `(1 | g) + (1 | h)`: `g` (8 levels) carries a real effect, the
/// crossed `h` (6 levels) none at all; two rows per cell. On this seed the
/// Laplace fit pins `h`.
fn true_zero_crossed_poisson_case() -> (Vec<f64>, Vec<f64>, usize, usize, ModelSpec, GroupIds) {
    let (g1, g2, p) = (8usize, 6usize, 2usize);
    let n = 2 * g1 * g2;
    let mut st = 3u64;
    let u: Vec<f64> = (0..g1).map(|_| 0.6 * lcg(&mut st)).collect();
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    let mut pid = Vec::with_capacity(n);
    let mut eid = Vec::with_capacity(n);
    for i in 0..n {
        let (c1, c2) = (i % g1, (i / g1) % g2);
        let x1 = lcg(&mut st);
        x.extend_from_slice(&[1.0, x1]);
        // Knuth's Poisson draw on the LCG's uniforms.
        let floor = (-(1.0 + 0.3 * x1 + u[c1]).exp()).exp();
        let mut prod = 1.0f64;
        let mut count = 0.0f64;
        loop {
            prod *= 0.5 * (lcg(&mut st) + 1.0);
            if prod <= floor {
                break;
            }
            count += 1.0;
        }
        y.push(count);
        pid.push(c1 as u32);
        eid.push(c2 as u32);
    }
    let model = ModelSpec {
        family: Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![],
            extra_groupings: vec![Grouping {
                terms: Vec::new(),
                relation: GroupingRelation::Crossed,
                slopes: vec![],
            }],
        }),
    };
    let ids = GroupIds {
        primary: pid,
        extra: vec![eid],
    };
    (x, y, n, p, model, ids)
}

/// A fit pinned at a variance whose true value is 0 stays pinned: singular,
/// converged, and the pinned component's `tau2` exactly 0. A trough polish
/// holds the pinned coordinates at 0, so the exact zero needs no recorded
/// tolerance. The shapes are the two the other zero-variance guards do not
/// cover (the Gaussian crossed fit and the binomial intercept fits have
/// theirs).
#[test]
fn true_zero_fits_do_not_move() {
    let opts = FitOptions {
        se_for: SeFor::Only(vec![1]),
        ..FitOptions::default()
    };
    // (case, θ index of the true-zero diagonal)
    let cases = [
        ("gaussian (1 + x | g)", true_zero_slope_case(), 2usize),
        (
            "poisson (1 | g) + (1 | h)",
            true_zero_crossed_poisson_case(),
            1,
        ),
    ];
    let mut ran = 0;
    for (tag, (x, y, n, p, model, ids), zero) in cases {
        let data = Data::new(&x, &y, n, p);
        let mut ws = build_workspace(&model, &ids, n, p, &opts);
        let fit = fit_on(&mut ws, &data, None, &opts)
            .unwrap()
            .into_fit(&data, &model, &opts);
        assert!(fit.converged(), "{tag}: not converged");
        assert!(fit.singular(), "{tag}: not singular");
        assert_eq!(fit.tau2[zero], 0.0, "{tag}: tau2 {:?}", fit.tau2);
        ran += 1;
    }
    assert_eq!(ran, 2);
}

// --- the trough polish of a pinned GLMM endpoint ---

/// Poisson log `y ~ x1 + x2 + (1 + x1 + x2 | g)`, 20 clusters of 10 rows,
/// log-mean about e¹⁴, simulated with a random-intercept SD of 0.5 and both
/// random-slope SDs exactly 0 (`sim_poisson_precise_two_zero_slopes.csv`,
/// written by `validation/tools/prep/gen_boundary_pin_data.R`, which records
/// the seed search that picked it). The search pins both slopes about 1.2 deviance
/// units above the optimum, and the trough polish takes the fit from there.
fn precise_two_zero_slopes_fixture() -> (Vec<f64>, Vec<f64>, usize, usize, ModelSpec, GroupIds) {
    precise_fixture(include_str!(
        "../../../validation/data/simulated/sim_poisson_precise_two_zero_slopes.csv"
    ))
}

/// One dataset of the precise `y ~ 1 + x1 + x2 + (1 + x1 + x2 | g)` design,
/// from its CSV.
fn precise_fixture(csv: &str) -> (Vec<f64>, Vec<f64>, usize, usize, ModelSpec, GroupIds) {
    let p = 3usize;
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut levels: Vec<&str> = Vec::new();
    let mut ids_v = Vec::new();
    for line in csv.lines().skip(1).filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split(',').collect();
        let num = |s: &str| s.parse::<f64>().expect("a numeric cell");
        y.push(num(f[0]));
        x.extend_from_slice(&[1.0, num(f[1]), num(f[2])]);
        let g = levels.iter().position(|&l| l == f[3]).unwrap_or_else(|| {
            levels.push(f[3]);
            levels.len() - 1
        });
        ids_v.push(g as u32);
    }
    let n = y.len();
    assert_eq!((n, levels.len()), (200, 20));
    let model = ModelSpec {
        family: Family::Poisson {
            link: crate::PoissonLink::Log,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![1, 2],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    (x, y, n, p, model, ids)
}

/// A gradient search capped at 200 iterations hands over and ends with a
/// finite endpoint. The model is the likelihood-ratio refit that drops x1 from
/// the fixed part and keeps its slope, started as that refit is; its deviance
/// lies along a long, flat valley whose minimum (709.16 at β0 near −33) the
/// cap stops far short of. Where the BOBYQA route ends after the hand-over is
/// round-off, so only the capped stop and a finite result are asserted.
#[test]
fn a_capped_gradient_search_hands_over_to_a_finite_endpoint() {
    use crate::{OuterStop, StartValues};
    let (x, y, n, p, model, ids) = precise_fixture(include_str!(
        "../../../validation/data/simulated/sim_poisson_precise_ridge.csv"
    ));
    let opts = FitOptions::default();
    let data = Data::new(&x, &y, n, p);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let view = fit_on(&mut ws, &data, None, &opts).unwrap();
    let theta = view.theta().to_vec();
    let full = view.into_fit(&data, &model, &opts);
    assert!(full.converged());

    let x_red: Vec<f64> = x.chunks_exact(p).flat_map(|r| [r[0], r[2]]).collect();
    let z: Vec<f64> = x.chunks_exact(p).map(|r| r[1]).collect();
    let mut reduced = model.clone();
    reduced.re.as_mut().expect("a mixed model").slopes = vec![2, 1];
    let data_red = Data::new(&x_red, &y, n, 2).re_columns(&z, 1);
    let mut opts_red = opts.clone();
    opts_red.se_for = SeFor::Only(vec![]);
    opts_red.wald_se = crate::WaldSe::Rx;
    let start = StartValues::new(vec![full.beta[0], full.beta[2]], theta);
    let mut ws_red = build_workspace(&reduced, &ids, n, 2, &opts_red);
    let FitKind::Glmm { ws: glmm } = &mut ws_red.kind else {
        panic!("a Poisson mixed model");
    };
    glmm.grad_cfg.max_iter = 200;
    let fit = fit_on(&mut ws_red, &data_red, Some(&start), &opts_red)
        .unwrap()
        .into_fit(&data_red, &reduced, &opts_red);

    let d = &fit.diagnostics;
    assert_eq!(d.outer_stop, Some(OuterStop::MaxIter));
    assert!(fit.deviance.is_finite(), "deviance {}", fit.deviance);
    assert!(
        fit.beta.iter().all(|b| b.is_finite()),
        "beta {:?}",
        fit.beta
    );
}

/// The gradient search's endpoint on `sim_poisson_precise_e30`'s refit
/// without x2, where BFGS stops on its noise floor before the final BOBYQA
/// polish. Recorded from glmm's own trace on x86_64 Linux, 2026-11-03.
#[cfg(target_arch = "x86_64")]
const PRECISE_E30_BFGS_ENDPOINT: f64 = 1351.5310966;

/// The likelihood-ratio refit that drops x2 from the fixed part and keeps its
/// slope, on counts about 1e13 (`sim_poisson_precise_e30.csv`, written by
/// `validation/tools/prep/gen_precise_e30_data.py`), started as that refit is,
/// ends with a finite deviance and finite coefficients. BFGS stops on its
/// noise floor and the final BOBYQA polish finishes the fit; where the fit
/// ends against the gradient search's endpoint is round-off, so it is
/// asserted on the platform it was measured on.
#[test]
fn a_precise_count_refit_after_a_gradient_polish_ends_finite() {
    #[cfg(target_arch = "x86_64")]
    use crate::Boundary;
    use crate::StartValues;
    let (x, y, n, p, model, ids) = precise_fixture(include_str!(
        "../../../validation/data/simulated/sim_poisson_precise_e30.csv"
    ));
    let opts = FitOptions::default();
    let data = Data::new(&x, &y, n, p);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let view = fit_on(&mut ws, &data, None, &opts).unwrap();
    let theta = view.theta().to_vec();
    let full = view.into_fit(&data, &model, &opts);
    assert!(full.converged());

    let x_red: Vec<f64> = x.chunks_exact(p).flat_map(|r| [r[0], r[1]]).collect();
    let z: Vec<f64> = x.chunks_exact(p).map(|r| r[2]).collect();
    let data_red = Data::new(&x_red, &y, n, 2).re_columns(&z, 1);
    let mut opts_red = opts.clone();
    opts_red.se_for = SeFor::Only(vec![]);
    opts_red.wald_se = crate::WaldSe::Rx;
    let start = StartValues::new(vec![full.beta[0], full.beta[1]], theta);
    // x2 leaves the fixed part; its slope reads it as the random-effect-only
    // column (slope index 2 = p_red + 0), so the slopes stay `[1, 2]`.
    let mut ws_red = build_workspace(&model, &ids, n, 2, &opts_red);
    let fit = fit_on(&mut ws_red, &data_red, Some(&start), &opts_red)
        .unwrap()
        .into_fit(&data_red, &model, &opts_red);

    assert!(fit.deviance.is_finite(), "deviance {}", fit.deviance);
    assert!(
        fit.beta.iter().all(|b| b.is_finite()),
        "beta {:?}",
        fit.beta
    );
    #[cfg(target_arch = "x86_64")]
    {
        assert!(fit.converged(), "the refit did not converge");
        assert_ne!(fit.diagnostics.boundary, Boundary::NoOptimum);
        assert!(
            fit.deviance <= PRECISE_E30_BFGS_ENDPOINT,
            "deviance {} above the gradient endpoint",
            fit.deviance
        );
    }
}

/// Each diagonal of each block, in `Diagnostics::pinned` order: (its pin
/// flag, its caller-scale θ, `√(tau2 / σ̂²)` with σ̂² the Gaussian residual
/// variance and 1 on the other families).
fn diagonal_pins(fit: &crate::Fit, gaussian: bool) -> Vec<(bool, f64)> {
    let scale = if gaussian { fit.dispersion } else { 1.0 };
    let mut out = Vec::new();
    let mut slot = 0usize;
    for (g, vech) in fit.varcorr.iter().enumerate() {
        let q = crate::fit::vech_q(vech.len());
        for c in 0..q {
            // (c, c) in the column-major lower-triangular vech
            let at = slot + c * q - c * c.saturating_sub(1) / 2;
            let flag = fit.diagnostics.pinned.get(g).is_some_and(|b| b[c]);
            out.push((flag, (fit.tau2[at] / scale).sqrt()));
        }
        slot += vech.len();
    }
    out
}

/// The fixture's optimum on glmm's deviance scale, from lme4 2.0-6 (`glmer`,
/// nAGQ = 1, `tolPwrss = 1e-10`): the last of a chain of tight bobyqa and
/// Nelder_Mead fits from lme4's own start, as
/// `validation/tools/prep/boundary_pin_lme4_reference.R` prints it on R 4.5.2
/// (aarch64 macOS), registered in `validation/manifest.json`
/// (`in_crate_references`).
const PRECISE_TWO_ZERO_SLOPES_LME4_DEVIANCE: f64 = 501.9295953724;

/// The trough polish of a pinned endpoint reaches the optimum under very
/// precise data, where the slopes' loadings are about 1e6 times stiffer than
/// the intercept's. On the fixture the search pins both slopes, and the fit
/// ends within the DEVIANCE band of the optimum (of a warm start from the
/// reported fit, and no worse than lme4's), with both slopes pinned and the fit
/// converged. The fit is polished once. Without the polish's θ scaling, or with the probe (whose
/// curvatures give the scaling) skipped when the pin's drop alone triggers the
/// polish, it stops 0.65 above the optimum on aarch64 macOS. The re-pin of
/// the polished endpoint is covered by `reported_pins_match_zero_diagonals`.
#[test]
fn trough_polish_reaches_the_optimum_on_precise_data() {
    let (x, y, n, p, model, ids) = precise_two_zero_slopes_fixture();
    let opts = FitOptions::default();
    let data = Data::new(&x, &y, n, p);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let v = fit_on(&mut ws, &data, None, &opts).unwrap();
    let start = crate::StartValues {
        beta: v.betas().to_vec(),
        theta: v.theta().to_vec(),
        dispersion: None,
    };
    let fit = v.into_fit(&data, &model, &opts);
    assert!(fit.converged());
    assert_eq!(fit.diagnostics.pinned, vec![vec![false, true, true]]);
    let warm = fit_warm_wo(&x, &y, n, p, &model, &ids, Some(&start), None, None, &opts);
    assert_dev_close(
        warm.deviance,
        fit.deviance,
        "warm start from the reported fit",
    );
    assert_loglik_not_worse(
        -0.5 * fit.deviance,
        -0.5 * PRECISE_TWO_ZERO_SLOPES_LME4_DEVIANCE,
        "vs lme4",
    );
}

/// Bernoulli logit `y ~ x1 + x2 + (1 + x1 + x2 | g)`: 50 clusters of 10 rows,
/// a random-intercept SD of 0.5, both random-slope SDs exactly 0, β
/// (0, 0.5, −0.3), the covariates and the intercepts standard normal by
/// Box–Muller on the shared `lcg`, the draw's stream seeded by `seed`.
fn bernoulli_two_zero_slopes_case(
    seed: u64,
) -> (Vec<f64>, Vec<f64>, usize, usize, ModelSpec, GroupIds) {
    let (g, per, p) = (50usize, 10usize, 3usize);
    let n = g * per;
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let normal = |st: &mut u64| {
        let u1 = 0.5 * (lcg(st) + 1.0);
        let u2 = 0.5 * (lcg(st) + 1.0);
        (-2.0 * u1.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };
    let b0: Vec<f64> = (0..g).map(|_| 0.5 * normal(&mut st)).collect();
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    let mut ids_v = Vec::with_capacity(n);
    for i in 0..n {
        let c = i / per;
        let x1 = normal(&mut st);
        let x2 = normal(&mut st);
        let pr = 1.0 / (1.0 + (-(0.5 * x1 - 0.3 * x2 + b0[c])).exp());
        y.push(f64::from(u8::from(0.5 * (lcg(&mut st) + 1.0) < pr)));
        x.extend_from_slice(&[1.0, x1, x2]);
        ids_v.push(c as u32);
    }
    let model = ModelSpec {
        family: Family::Binomial {
            link: BinomialLink::Logit,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![1, 2],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary: ids_v,
        extra: vec![],
    };
    (x, y, n, p, model, ids)
}

/// The pin rule on converged Laplace and LMM fits: on the kernel θ every zero
/// diagonal's whole column is exactly 0 and no diagonal lies in
/// (0, `PIN_THETA`]; a diagonal's pin flag is set exactly when its caller θ
/// (`√(tau2/σ̂²)`) is 0.0; and each block has as many exact-zero caller
/// diagonals as kernel ones (the rank the map to the caller's coordinates
/// keeps).
///
/// Cases: the two true-zero shapes, the precise two-slope fixture (whose
/// polished endpoint is pinned again: without that re-pin its kernel θ keeps
/// a live entry of 5e-10 under a diagonal the polish held at 0), and
/// Bernoulli `(1 + x1 + x2 | g)`
/// draws. Seed 120 is the first of 1 to 3,000 on which the pin with a
/// Σ-preserving fold before the second pin left a zero diagonal above a live
/// entry (kernel θ `[0, 0, 0, 0, −1.1e-7, 0]`), on aarch64 macOS, x86_64
/// Linux and wasm32-wasip1 (plain and simd128); seeds 188 and 1559 are the
/// others. Seed 1942
/// has a centered slope whose caller θ keeps a diagonal of 1.9e-7, nonzero
/// and unflagged, above a live entry of 3.1e-4, while the kernel θ pins the
/// diagonal above it with its column 0: the rank and the flags hold; the
/// small caller diagonal comes from the map to the caller's coordinates, not
/// from the pin.
///
/// The incumbent check undoes a pin that raises the deviance by more than
/// `PIN_DEVIANCE_SLACK`, and then a diagonal at or below `PIN_THETA` is
/// reported as it is, unflagged (on the design of the precise two-slope
/// fixture, Poisson log-mean e¹⁴, on 121 of 300 datasets). No case here
/// takes that branch (checked when the test was written); the undo after a
/// polish is `undone_pin_of_a_polished_endpoint_keeps_the_polish_and_its_zero`.
/// No AGQ case: on AGQ the flags describe Σ̂ and the reported Λ is the
/// search's own.
#[test]
fn reported_pins_match_zero_diagonals() {
    let opts = FitOptions::default();
    let cases = [
        ("gaussian (1 + x | g)", true_zero_slope_case(), true),
        (
            "poisson (1 | g) + (1 | h)",
            true_zero_crossed_poisson_case(),
            false,
        ),
        (
            "poisson (1 + x1 + x2 | g)",
            precise_two_zero_slopes_fixture(),
            false,
        ),
        (
            "bernoulli (1 + x1 + x2 | g), seed 120",
            bernoulli_two_zero_slopes_case(120),
            false,
        ),
        (
            "bernoulli (1 + x1 + x2 | g), seed 1942",
            bernoulli_two_zero_slopes_case(1942),
            false,
        ),
    ];
    let mut fits = 0;
    let mut pins = 0;
    for (tag, (x, y, n, p, model, ids), gaussian) in cases {
        let data = Data::new(&x, &y, n, p);
        let mut ws = build_workspace(&model, &ids, n, p, &opts);
        let view = fit_on(&mut ws, &data, None, &opts).unwrap();
        let kernel = view.kernel_theta().to_vec();
        let slots_in_order = view.perm.is_identity();
        let g = view.kernel_groupings().expect("a mixed model").clone();
        let fit = view.into_fit(&data, &model, &opts);
        assert!(fit.converged(), "{tag}: not converged");
        let caller = diagonal_pins(&fit, gaussian);
        // The kernel walks its blocks in slot order (primary, then extras) and
        // `diagonal_pins` walks `varcorr` in declaration order. They pair up
        // here because every case declares its primary grouping first and has
        // no slot reorder.
        assert!(slots_in_order, "{tag}: slots reordered");
        let (mut start, mut k) = (0usize, 0usize);
        for q in std::iter::once(g.primary_q).chain(g.extra_q.iter().copied()) {
            let (mut kernel_zeros, mut caller_zeros) = (0, 0);
            let mut off = start;
            for d in 0..q {
                let t = kernel[off];
                if t == 0.0 {
                    kernel_zeros += 1;
                    assert!(
                        kernel[off..off + q - d].iter().all(|&v| v == 0.0),
                        "{tag}: kernel θ {kernel:?}: zero diagonal above a live entry"
                    );
                }
                assert!(
                    t == 0.0 || t > crate::lmm::PIN_THETA,
                    "{tag}: kernel θ {kernel:?}: diagonal {k} at or below the pin level"
                );
                let (flag, theta) = caller[k];
                assert_eq!(flag, theta == 0.0, "{tag}: diagonal {k}: caller θ {theta}");
                caller_zeros += usize::from(theta == 0.0);
                pins += usize::from(flag);
                off += q - d;
                k += 1;
            }
            assert_eq!(caller_zeros, kernel_zeros, "{tag}: kernel θ {kernel:?}");
            start += q * (q + 1) / 2;
        }
        assert_eq!(k, caller.len(), "{tag}");
        fits += 1;
    }
    assert_eq!((fits, pins), (5, 8));
}

/// The incumbent check undoes the pin of the polish's endpoint. The precise
/// two-slope fixture, its `x1` slope tilted per level by `t·(g − 9.5)/5.77`,
/// with the iteration cap cut to 200, gives a slope variance whose first
/// search stops about 0.1 short on σ_g with the `x1` diagonal just above
/// `PIN_THETA` and the `x2` diagonal at 0, so the first pin is kept and the
/// polish runs; the polish lowers that diagonal below `PIN_THETA`, where it
/// is a real variance that pinning would lose. Where the search stops moves
/// with `t` (7 of these 24 reach the undo on x86_64 Linux, and some end not
/// converged), so a small grid is walked, and only those fits are read:
/// no other path leaves a diagonal in (0, `PIN_THETA`] on a fit that is at the
/// boundary, as the undo of the first pin clears the flags. Such a fit keeps
/// the polish's diagonal, unflagged, and its held zero, flagged.
#[test]
fn undone_pin_of_a_polished_endpoint_keeps_the_polish_and_its_zero() {
    let opts = FitOptions::default();
    let (x, base, n, p, model, ids) = precise_two_zero_slopes_fixture();
    let (mut fits, mut undone) = (0, 0);
    for step in 0..24 {
        let t = 8.3e-5 + f64::from(step) * 1e-7;
        let y: Vec<f64> = base
            .iter()
            .zip(&ids.primary)
            .enumerate()
            .map(|(i, (&v, &g))| v * (t * (f64::from(g) - 9.5) / 5.77 * x[i * p + 1]).exp())
            .collect();
        let data = Data::new(&x, &y, n, p);
        let mut ws = build_workspace(&model, &ids, n, p, &opts);
        let FitKind::Glmm { ws: g } = &mut ws.kind else {
            panic!("a Poisson mixed model builds a GLMM workspace")
        };
        g.grad_cfg.max_iter = 200;
        let view = fit_on(&mut ws, &data, None, &opts).unwrap();
        let kernel = view.kernel_theta().to_vec();
        let fit = view.into_fit(&data, &model, &opts);
        fits += 1;
        let (d1, d2) = (kernel[3], kernel[5]);
        if !fit.converged()
            || fit.diagnostics.boundary != crate::Boundary::AtBoundary
            || d1 <= 0.0
            || d1 > crate::lmm::PIN_THETA
        {
            continue;
        }
        undone += 1;
        assert_eq!(d2, 0.0, "t = {t}: kernel θ {kernel:?}");
        assert_eq!(
            fit.diagnostics.pinned,
            vec![vec![false, false, true]],
            "t = {t}: kernel θ {kernel:?}"
        );
        let caller = diagonal_pins(&fit, false);
        assert!(caller[1].1 > 0.0, "t = {t}: {caller:?}");
        assert_eq!(caller[2].1, 0.0, "t = {t}: {caller:?}");
    }
    assert_eq!(fits, 24);
    assert!(undone > 0, "no fit reached the undo");
}

/// A polish stopped by its evaluation budget reports its best point as not
/// converged: that point is not a minimum. On the precise two-slope fixture,
/// with the iteration cap cut to 200, the gradient search hands over to the
/// θ-only stage-1 search, which has a solver of its own, so the joint solver
/// runs only the polishes. A fit whose search runs out is searched once more
/// from its endpoint (`capped_restart`), on the same joint solver, so the
/// budget is cut to 62 evaluations, short of what the first search's polish
/// and the restart's polish take (measured on x86_64 Linux and wasm32-wasip1,
/// plain and with simd128: every budget from 50 to 78 leaves the fit not
/// converged; from 79 or 80, by platform, the restart's polish can fit in the
/// budget and the fit converges). The budget also scales BOBYQA's restart
/// cycle, so `n_eval` is not monotone in it. The premise is checked, not
/// assumed: from budget 61 to 62 `n_eval` grows by exactly two on all three,
/// so exactly two searches, the two polishes, ran to the budget at both (one
/// would add one; a converged restart, which `n_eval` also counts, would not
/// leave the fit capped). A search whose need equals its budget also stops
/// there, so the step is taken below the tested budget, not above it.
/// Re-pinned 2026-11-20 from budgets 57/58 to 61/62: the exactly symmetric
/// BFGS inverse update moved the counts, and 57 to 58 grew by four on x86_64.
/// x86_64 Linux and wasm32-wasip1 (plain and simd128) were re-measured over
/// budgets 50 to 89; aarch64 macOS was not re-measured.
#[test]
fn polish_out_of_budget_is_not_converged() {
    let (x, y, n, p, model, ids) = precise_two_zero_slopes_fixture();
    let opts = FitOptions::default();
    let data = Data::new(&x, &y, n, p);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    let full = fit_on(&mut ws, &data, None, &opts)
        .unwrap()
        .into_fit(&data, &model, &opts);
    assert!(full.converged());
    assert_eq!(full.diagnostics.pinned, vec![vec![false, true, true]]);
    let mut fit_at = |budget: usize| {
        let FitKind::Glmm { ws: g } = &mut ws.kind else {
            panic!("a Poisson mixed model builds a GLMM workspace")
        };
        let mut config = g.config;
        config.max_fun = budget;
        g.solver = bobyqa::Bobyqa::new(g.n_theta + p, config).expect("a legal config");
        g.grad_cfg.max_iter = 200;
        fit_on(&mut ws, &data, None, &opts)
            .unwrap()
            .into_fit(&data, &model, &opts)
    };
    let one_less = fit_at(61);
    let capped = fit_at(62);
    assert_eq!(
        capped.n_eval,
        one_less.n_eval + 2,
        "not exactly two searches ran to the budget"
    );
    assert!(
        !capped.converged(),
        "a polish out of budget reported converged"
    );
    assert!(capped.deviance.is_finite());
    assert!(!capped.diagnostics.pinned.iter().flatten().any(|&b| b));
}

// --- a predictor column at the top of the data range ---

/// A predictor column at the top of the data range (scale `MAX_DATA_ABS`, so
/// |x| up to 5e99) fits as the same column at scale 1: the alias check keeps
/// it, and the fit gives the scale-1 log-likelihood, flags and notes with its
/// coefficient divided by the scale. GLM and GLMM `(1 | g)`, on logit,
/// Poisson, negative binomial and a separated logit, which keeps its
/// `Separated` note. n = 60, `x = scale·t` with `t` on a fixed irregular grid
/// in [-0.5, 0.5], six groups.
#[test]
fn a_predictor_near_the_data_bound_fits_as_at_scale_1() {
    use crate::{NegBinomialLink, Note, PoissonLink};
    let n = 60usize;
    let t: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.618_033_988_749_895).fract() - 0.5)
        .collect();
    let bin: Vec<f64> = (0..n)
        .map(|i| {
            let p = 1.0 / (1.0 + (-(0.3 + 1.5 * t[i])).exp());
            f64::from((i as f64 * 0.754_877_666).fract() < p)
        })
        .collect();
    let sep: Vec<f64> = t.iter().map(|&v| f64::from(v > 0.0)).collect();
    let cnt: Vec<f64> = (0..n)
        .map(|i| ((0.3 + 1.5 * t[i]).exp() * 3.0 + (i % 3) as f64).round())
        .collect();
    let logit = Family::Binomial {
        link: BinomialLink::Logit,
    };
    let cases = [
        ("logit", logit, &bin),
        ("separated logit", logit, &sep),
        (
            "poisson",
            Family::Poisson {
                link: PoissonLink::Log,
            },
            &cnt,
        ),
        (
            "nb",
            Family::NegativeBinomial {
                link: NegBinomialLink::Log,
            },
            &cnt,
        ),
    ];
    let ids = GroupIds {
        primary: (0..n).map(|i| (i % 6) as u32).collect(),
        extra: vec![],
    };
    let intercept = ReStructure {
        terms: Vec::new(),
        slopes: vec![],
        extra_groupings: vec![],
    };
    let opts = FitOptions::default();
    let mut ran = 0;
    for (name, family, y) in cases {
        for re in [None, Some(intercept.clone())] {
            let tag = format!("{name} {}", if re.is_some() { "GLMM" } else { "GLM" });
            let model = ModelSpec { family, re };
            let fit_at = |s: f64| {
                let x: Vec<f64> = t.iter().flat_map(|&v| [1.0, s * v]).collect();
                fit_cold(&x, y, n, 2, &model, &ids, &opts)
            };
            let base = fit_at(1.0);
            let separated = |f: &crate::Fit| {
                f.diagnostics
                    .notes
                    .iter()
                    .any(|m| matches!(m, Note::Separated))
            };
            assert_eq!(separated(&base), name == "separated logit", "{tag}");
            let s = crate::limits::MAX_DATA_ABS;
            let f = fit_at(s);
            let ctx = format!("{tag} at {s:e}");
            assert_eq!(f.aliased(), [false, false], "{ctx}");
            assert_eq!(f.converged(), base.converged(), "{ctx}");
            assert_eq!(separated(&f), separated(&base), "{ctx}");
            // The GLM's IRLS runs the same steps on the rescaled column; the
            // GLMM's and the NB's outer searches stop apart.
            let search = model.re.is_some() || name == "nb";
            let beta = [f.beta[0], f.beta[1] * s];
            if search && base.se.iter().all(|s| s.is_finite() && *s > 0.0) {
                assert_within_se_own(&beta, &base.beta, &base.se, &format!("{ctx}: β"));
            } else if search {
                // A separated GLMM has no finite SE.
                assert_no_se(&beta, &base.beta, &format!("{ctx}: β"));
            } else {
                assert_exact(&beta, &base.beta, 1.0, &format!("{ctx}: β"));
            }
            // NaN on both sides where the fit has no value (a separated GLM's loglik).
            if base.loglik.is_nan() {
                assert!(f.loglik.is_nan(), "{ctx}: loglik {}", f.loglik);
            } else if search {
                assert_dev_close(
                    -2.0 * f.loglik,
                    -2.0 * base.loglik,
                    &format!("{ctx}: loglik"),
                );
            } else {
                assert_exact(&[f.loglik], &[base.loglik], 1.0, &format!("{ctx}: loglik"));
            }
            ran += 1;
        }
    }
    assert_eq!(ran, 8);
}

/// Gaussian and binomial: two crossed intercept-only groupings, a (4 levels, no
/// variance) declared before b (40 levels): the fit makes b, the grouping with
/// the most columns, the kernel's primary. The view's pinned mask must follow `theta()` into declaration
/// order, and agree with the stable `Fit`.
#[test]
fn view_pinned_mask_follows_declaration_order_when_groupings_are_reordered() {
    let (n, p) = (800, 2);
    let mut st = 99u64;
    let ua: Vec<f64> = (0..4).map(|_| 0.0 * lcg(&mut st)).collect();
    let ub: Vec<f64> = (0..40).map(|_| lcg(&mut st)).collect();
    let (mut x, mut y, mut a, mut b) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let ia = ((lcg(&mut st) + 1.0) * 0.5 * 4.0) as usize % 4;
        let ib = ((lcg(&mut st) + 1.0) * 0.5 * 40.0) as usize % 40;
        let x1 = lcg(&mut st);
        x.extend([1.0, x1]);
        y.push(0.3 + 0.5 * x1 + ua[ia] + ub[ib] + 0.8 * lcg(&mut st));
        a.push(ia as u32);
        b.push(ib as u32);
    }
    let model = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept().extra(Grouping::crossed()),
    );
    let opts = FitOptions::default();
    let data = Data::new(&x, &y, n, p);

    let ab = GroupIds::new(a.clone()).extra(b.clone());
    let mut ws = build_workspace(&model, &ab, n, p, &opts);
    let view = fit_on(&mut ws, &data, None, &opts).unwrap();
    assert!(!view.perm.is_identity());
    assert!(view.diagnostics().converged);
    assert_eq!(view.theta()[0], 0.0);
    assert_eq!(view.diagnostics().pinned_components, 0b01);
    let fit = view.into_fit(&data, &model, &opts);
    assert_eq!(fit.diagnostics().pinned, vec![vec![true], vec![false]]);

    let mut ws = build_workspace(&model, &GroupIds::new(b).extra(a), n, p, &opts);
    let view = fit_on(&mut ws, &data, None, &opts).unwrap();
    assert!(view.perm.is_identity());
    assert_eq!(view.theta()[1], 0.0);
    assert_eq!(view.diagnostics().pinned_components, 0b10);

    // Binomial: a fully crossed with b, one aggregated row per cell, and the
    // same successes in every a level, so the a margins are equal.
    let (n, p, trials) = (160, 1, 20.0);
    let (a, b): (Vec<u32>, Vec<u32>) = (0..n as u32).map(|i| (i / 40, i % 40)).unzip();
    let y: Vec<f64> = b
        .iter()
        .map(|&ib| {
            let eta = 0.3 + 0.8 * (1.3 * ib as f64 + 0.2).sin();
            (trials / (1.0 + (-eta).exp())).round() / trials
        })
        .collect();
    let x = vec![1.0; n];
    let w = vec![trials; n];
    let model = ModelSpec::mixed(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        ReStructure::intercept().extra(Grouping::crossed()),
    );
    let data = Data::new(&x, &y, n, p).weights(&w);

    let mut ws_ab = build_workspace(
        &model,
        &GroupIds::new(a.clone()).extra(b.clone()),
        n,
        p,
        &opts,
    );
    let view_ab = fit_on(&mut ws_ab, &data, None, &opts).unwrap();
    assert!(!view_ab.perm.is_identity());
    assert!(view_ab.diagnostics().converged);
    assert_eq!(view_ab.diagnostics().pinned_components, 0b01);

    let mut ws_ba = build_workspace(&model, &GroupIds::new(b).extra(a), n, p, &opts);
    let view_ba = fit_on(&mut ws_ba, &data, None, &opts).unwrap();
    assert!(view_ba.perm.is_identity());
    assert_eq!(view_ba.diagnostics().pinned_components, 0b10);
    let bits = |t: &[f64]| -> Vec<u64> { t.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(
        bits(view_ab.theta()),
        bits(&[view_ba.theta()[1], view_ba.theta()[0]])
    );

    let fit = view_ab.into_fit(&data, &model, &opts);
    assert_eq!(fit.diagnostics().pinned, vec![vec![true], vec![false]]);
}

/// Two crossed intercept-only groupings, a (6 levels) declared before b (40
/// levels): the fit makes b, the grouping with the most columns, the kernel's
/// primary. The stored
/// Satterthwaite state must list its free θ coordinates in declaration order,
/// so it is the state of the fit declared b-first with a and b swapped. The
/// same for a lone slope grouping written last, whose θ block is three wide.
#[test]
fn satterthwaite_state_follows_declaration_order_when_groupings_are_reordered() {
    let (n, p) = (600, 2);
    let mut st = 7u64;
    let ua: Vec<f64> = (0..6).map(|_| 2.0 * lcg(&mut st)).collect();
    let ub: Vec<f64> = (0..40).map(|_| 0.3 * lcg(&mut st)).collect();
    let (mut x, mut y, mut a, mut b) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let ia = ((lcg(&mut st) + 1.0) * 0.5 * 6.0) as usize % 6;
        let ib = ((lcg(&mut st) + 1.0) * 0.5 * 40.0) as usize % 40;
        let x1 = lcg(&mut st);
        x.extend([1.0, x1]);
        y.push(0.3 + 0.5 * x1 + ua[ia] + ub[ib] + lcg(&mut st));
        a.push(ia as u32);
        b.push(ib as u32);
    }
    let model = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept().extra(Grouping::crossed()),
    );
    let opts = FitOptions::default();
    let s = fit_cold(
        &x,
        &y,
        n,
        p,
        &model,
        &GroupIds::new(a.clone()).extra(b.clone()),
        &opts,
    );
    let u = fit_cold(&x, &y, n, p, &model, &GroupIds::new(b).extra(a), &opts);
    assert!(s.converged() && u.converged());
    let us = u.satterthwaite.as_ref().unwrap();
    let bits = |m: &faer::Mat<f64>| -> Vec<u64> {
        (0..m.ncols())
            .flat_map(|j| (0..m.nrows()).map(move |i| m[(i, j)].to_bits()))
            .collect()
    };
    assert_eq!(us.jac_theta.len(), 2);
    assert_ne!(bits(&us.jac_theta[0]), bits(&us.jac_theta[1]));

    assert_satterthwaite_mirror(&s, &u, &[1, 0, 2], "rule 1");

    // `(1 | h) + (1 + x | g)` against `(1 + x | g) + (1 | h)`: the free θ of
    // the first spelling, h then g's three, sit at 3, 0, 1, 2 in the second.
    let (x, y, n, h, g) = lone_slope_case(0.6);
    let (last, first) = lone_slope_spellings(Family::Gaussian, vec![1]);
    let s = fit_cold(
        &x,
        &y,
        n,
        p,
        &last,
        &GroupIds::new(h.clone()).extra(g.clone()),
        &opts,
    );
    let u = fit_cold(&x, &y, n, p, &first, &GroupIds::new(g).extra(h), &opts);
    assert!(s.converged() && u.converged());
    assert_eq!(u.satterthwaite.as_ref().unwrap().jac_theta.len(), 4);
    assert_satterthwaite_mirror(&s, &u, &[3, 0, 1, 2, 4], "rule 2");

    // The same with h nested in g once g moves first.
    let (x, y, _, n, h, g) = nested_slope_case(false);
    let (last, first) = nested_slope_spellings(Family::Gaussian);
    let s = fit_cold(
        &x,
        &y,
        n,
        p,
        &last,
        &GroupIds::new(h.clone()).extra(g.clone()),
        &opts,
    );
    let u = fit_cold(&x, &y, n, p, &first, &GroupIds::new(g).extra(h), &opts);
    assert!(s.converged() && u.converged());
    assert_satterthwaite_mirror(&s, &u, &[3, 0, 1, 2, 4], "rule 2, nested");
}

/// `s`'s Satterthwaite state is `u`'s with free θ coordinate `k` of `s` at
/// `pi[k]` of `u` (τ last): bit for bit, and `coef_df` EXACT.
fn assert_satterthwaite_mirror(s: &crate::Fit, u: &crate::Fit, pi: &[usize], ctx: &str) {
    let (ss, us) = (
        s.satterthwaite.as_ref().unwrap(),
        u.satterthwaite.as_ref().unwrap(),
    );
    let bits = |m: &faer::Mat<f64>| -> Vec<u64> {
        (0..m.ncols())
            .flat_map(|j| (0..m.nrows()).map(move |i| m[(i, j)].to_bits()))
            .collect()
    };
    let m = pi.len();
    assert_eq!(ss.jac_theta.len(), m - 1, "{ctx}");
    for (k, &pk) in pi[..m - 1].iter().enumerate() {
        assert_eq!(
            bits(&ss.jac_theta[k]),
            bits(&us.jac_theta[pk]),
            "{ctx}: jac_theta[{k}]"
        );
    }
    assert_eq!((ss.a_eff.nrows(), ss.a_eff.ncols()), (m, m), "{ctx}");
    for i in 0..m {
        for j in 0..m {
            assert_eq!(
                ss.a_eff[(i, j)].to_bits(),
                us.a_eff[(pi[i], pi[j])].to_bits(),
                "{ctx}: a_eff[({i}, {j})]"
            );
        }
    }
    assert_eq!(bits(&ss.c), bits(&us.c), "{ctx}");
    assert_eq!(ss.tau.to_bits(), us.tau.to_bits(), "{ctx}");
    assert_eq!(ss.nu.to_bits(), us.nu.to_bits(), "{ctx}");
    assert!(
        s.coef_df.iter().chain(&u.coef_df).all(|d| d.is_finite()),
        "{ctx}: coef_df {:?} vs {:?}",
        s.coef_df,
        u.coef_df
    );
    assert_exact(&s.coef_df, &u.coef_df, 1.0, &format!("{ctx}: coef_df"));
}

/// `(1 | h) + (1 + x | g)` data: h of 8 levels with intercept SD `h_sd`, g of
/// 12 levels with a correlated intercept and slope on `x`. Each run of 8 rows
/// holds every h level once at one g level and one `x`, and the noise sums to
/// zero within each h level, so at `h_sd = 0` the h-level means of `y` are
/// equal and h's variance estimate is 0. Returns `(x, y, n, h, g)`, `x`
/// row-major `n × 2` with an intercept column.
fn lone_slope_case(h_sd: f64) -> (Vec<f64>, Vec<f64>, usize, Vec<u32>, Vec<u32>) {
    let n = 480;
    let mut st = 31u64;
    let uh: Vec<f64> = (0..8).map(|_| h_sd * lcg(&mut st)).collect();
    let ug: Vec<(f64, f64)> = (0..12)
        .map(|_| (0.8 * lcg(&mut st), 0.4 * lcg(&mut st)))
        .collect();
    let xb: Vec<f64> = (0..n / 8).map(|_| lcg(&mut st)).collect();
    let mut e: Vec<f64> = (0..n).map(|_| 0.5 * lcg(&mut st)).collect();
    for ih in 0..8 {
        let m = (ih..n).step_by(8).map(|i| e[i]).sum::<f64>() / (n / 8) as f64;
        (ih..n).step_by(8).for_each(|i| e[i] -= m);
    }
    let (mut x, mut y, mut h, mut g) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let (ih, ig, x1) = (i % 8, (i / 8) % 12, xb[i / 8]);
        x.extend([1.0, x1]);
        y.push(0.3 + 0.5 * x1 + uh[ih] + ug[ig].0 + ug[ig].1 * x1 + e[i]);
        h.push(ih as u32);
        g.push(ig as u32);
    }
    (x, y, n, h, g)
}

/// The two spellings of a model with one slope grouping, slope last
/// `(1 | h) + (1 + x | g)` and slope first `(1 + x | g) + (1 | h)`, with
/// `slopes` the slope grouping's columns.
fn lone_slope_spellings(family: Family, slopes: Vec<u32>) -> (ModelSpec, ModelSpec) {
    (
        ModelSpec::mixed(
            family,
            ReStructure::intercept().extra(Grouping::crossed().slopes(slopes.clone())),
        ),
        ModelSpec::mixed(
            family,
            ReStructure::intercept()
                .slopes(slopes)
                .extra(Grouping::crossed()),
        ),
    )
}

/// `v` cut into one slice per grouping, block g `width(g)` long.
fn grouping_blocks(v: &[f64], n_groupings: usize, width: impl Fn(usize) -> usize) -> Vec<&[f64]> {
    let mut out = Vec::new();
    let mut at = 0;
    for g in 0..n_groupings {
        out.push(&v[at..at + width(g)]);
        at += width(g);
    }
    assert_eq!(at, v.len(), "the blocks cover the vector");
    out
}

/// `a` (slope last) and `b` (slope first) are bit for bit the same fit, with
/// each per-grouping field of `a` in the reverse grouping order of `b`'s.
fn assert_two_grouping_mirror(a: &crate::Fit, b: &crate::Fit, ctx: &str) {
    let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        a.deviance.to_bits(),
        b.deviance.to_bits(),
        "{ctx}: deviance"
    );
    assert_eq!(bits(&a.beta), bits(&b.beta), "{ctx}: beta");
    assert_eq!(bits(&a.se), bits(&b.se), "{ctx}: se");
    assert_eq!(
        a.ranef_levels,
        [b.ranef_levels[1], b.ranef_levels[0]],
        "{ctx}"
    );
    assert_eq!(
        a.diagnostics.pinned,
        [
            b.diagnostics.pinned[1].clone(),
            b.diagnostics.pinned[0].clone()
        ],
        "{ctx}: pinned"
    );
    let p = a.beta.len();
    let fields = |f: &crate::Fit| -> Vec<(&str, Vec<Vec<u64>>)> {
        let lv = &f.ranef_levels;
        let vc = |g: usize| f.varcorr[g].len();
        let q = |g: usize| crate::fit::vech_q(vc(g));
        let split = |v: &[f64], w: &dyn Fn(usize) -> usize| {
            grouping_blocks(v, 2, w)
                .into_iter()
                .map(bits)
                .collect::<Vec<_>>()
        };
        vec![
            ("varcorr", f.varcorr.iter().map(|b| bits(b)).collect()),
            ("tau2", split(&f.tau2, &vc)),
            ("stddev_se", split(&f.stddev_se, &vc)),
            ("ranef", split(&f.ranef, &|g| lv[g] * q(g))),
            (
                "condvar",
                split(&f.condvar, &|g| lv[g] * q(g) * (q(g) + 1) / 2),
            ),
            ("condvar_x", split(&f.condvar_x, &|g| lv[g] * q(g) * p)),
        ]
    };
    for ((name, fa), (_, fb)) in fields(a).into_iter().zip(fields(b)) {
        assert!(
            !fa[0].is_empty() && !fa[1].is_empty(),
            "{ctx}: {name} is filled"
        );
        assert_eq!(fa[0], fb[1], "{ctx}: {name} of the slope grouping");
        assert_eq!(fa[1], fb[0], "{ctx}: {name} of the intercept-only grouping");
    }
}

/// A lone slope grouping written after an intercept-only one is fitted as if
/// written first: the same kernel input both ways, so every reported number
/// matches bit for bit in declaration order, and the slope-last spelling gets
/// the conditional variances and conditional standard errors of the dense
/// route. Gaussian LMM and Gamma log GLMM (the `sim_sparse_gamma` data, its
/// q = 5 slope grouping written last), and a Gaussian LMM whose slope
/// grouping has no random intercept, `(1 | h) + (0 + x | g)`.
#[test]
fn lone_slope_grouping_written_last_fits_as_if_written_first() {
    let opts = FitOptions {
        condvar: true,
        ..FitOptions::default()
    };
    let (xg, yg, ng, h, g) = lone_slope_case(0.6);
    let (xs, ys, ns, ps, sparse_model, sids) = crate::sparse::tests::sparse_gamma_design();
    let gamma_slopes = sparse_model.re.as_ref().unwrap().extra_groupings[0]
        .slopes
        .clone();
    let slope_only = [crate::ReTerm::no_intercept().slopes([1])];
    let cases = [
        (
            "gaussian",
            lone_slope_spellings(Family::Gaussian, vec![1]),
            (&xg, &yg, ng, 2),
            (h.clone(), g.clone()),
        ),
        (
            "gamma",
            lone_slope_spellings(sparse_model.family, gamma_slopes),
            (&xs, &ys, ns, ps),
            (sids.primary.clone(), sids.extra[0].clone()),
        ),
        (
            "gaussian, no slope-grouping intercept",
            (
                ModelSpec::mixed(
                    Family::Gaussian,
                    ReStructure::intercept().extra(Grouping::crossed().terms(slope_only.clone())),
                ),
                ModelSpec::mixed(
                    Family::Gaussian,
                    ReStructure::intercept()
                        .terms(slope_only)
                        .extra(Grouping::crossed()),
                ),
            ),
            (&xg, &yg, ng, 2),
            (h, g),
        ),
    ];
    for (name, (last, first), (x, y, n, p), (h, g)) in cases {
        let ids_last = GroupIds::new(h.clone()).extra(g.clone());
        let ids_first = GroupIds::new(g).extra(h);
        let a = crate::fit(&Data::new(x, y, n, p).ids(&ids_last), &last, &opts).unwrap();
        let b = crate::fit(&Data::new(x, y, n, p).ids(&ids_first), &first, &opts).unwrap();
        assert!(a.converged() && b.converged(), "{name}");
        assert_two_grouping_mirror(&a, &b, name);

        let popts = crate::PredictOptions {
            se: true,
            ..crate::PredictOptions::default()
        };
        let pa = crate::predict(
            &a,
            &last,
            &crate::Design::new(x, n, p).ids(&ids_last),
            &popts,
        )
        .unwrap_or_else(|e| panic!("{name}: slope-last predict: {e}"));
        let pb = crate::predict(
            &b,
            &first,
            &crate::Design::new(x, n, p).ids(&ids_first),
            &popts,
        )
        .unwrap();
        for (what, va, vb) in [("fit", &pa.fit, &pb.fit), ("se", &pa.se, &pb.se)] {
            assert_eq!(va.len(), n, "{name}: {what}");
            assert!(vb.iter().all(|v| v.is_finite()), "{name}: {what} {vb:?}");
            assert_exact(va, vb, 1.0, &format!("{name}: {what}"));
        }
    }
}

/// `f` with its intercept-only grouping's per-level rows (the second block of
/// `ranef`, `condvar` and `condvar_x`) gathered from slot `slot_of[l]` into
/// row `l`, and that grouping's level count set to `slot_of.len()`: a fit of
/// the nested slope-first spelling in the slope-last spelling's level order.
fn gather_nested_rows(mut f: crate::Fit, slot_of: &[usize]) -> crate::Fit {
    let (p, lg) = (f.beta.len(), f.ranef_levels[0]);
    for (v, head, w) in [
        (&mut f.ranef, lg * 2, 1),
        (&mut f.condvar, lg * 3, 1),
        (&mut f.condvar_x, lg * 2 * p, p),
    ] {
        let rows: Vec<f64> = slot_of
            .iter()
            .flat_map(|&s| v[head + s * w..head + (s + 1) * w].to_vec())
            .collect();
        v.truncate(head);
        v.extend(rows);
    }
    f.ranef_levels[1] = slot_of.len();
    f
}

/// A lone slope grouping written after a grouping nested in it is fitted as
/// the slope-first spelling, which the fit nests: the same
/// kernel input both ways, so every reported number matches bit for bit,
/// each nested level's rows read off its padded slot. Gaussian LMM and
/// Poisson GLMM (the structured layout: slope block 2 plus 3 child slots), on
/// a balanced nesting and on one with padding and declared levels out of slot
/// order. The loop tier's view maps back the same way.
#[test]
fn nested_slope_grouping_written_last_fits_as_if_written_first() {
    let opts = FitOptions {
        condvar: true,
        ..FitOptions::default()
    };
    let popts = crate::PredictOptions {
        se: true,
        ..crate::PredictOptions::default()
    };
    let poisson = Family::Poisson {
        link: crate::PoissonLink::Log,
    };
    for shuffled in [false, true] {
        let (x, y, counts, n, h, g) = nested_slope_case(shuffled);
        let p = 2;
        let padded = crate::fit::common::nested_padded_ids(&g, &h).0;
        let mut slot_of = vec![0usize; *h.iter().max().unwrap() as usize + 1];
        for (&l, &s) in h.iter().zip(&padded) {
            slot_of[l as usize] = s as usize;
        }
        let ids_last = GroupIds::new(h.clone()).extra(g.clone());
        let ids_first = GroupIds::new(g.clone()).extra(padded);
        for (family, resp) in [(Family::Gaussian, &y), (poisson, &counts)] {
            let ctx = format!("{family:?}, shuffled {shuffled}");
            let (last, first) = nested_slope_spellings(family);
            let a = crate::fit(&Data::new(&x, resp, n, p).ids(&ids_last), &last, &opts).unwrap();
            let b = crate::fit(&Data::new(&x, resp, n, p).ids(&ids_first), &first, &opts).unwrap();
            assert!(a.converged() && b.converged(), "{ctx}");
            assert_eq!(a.ranef_levels, [slot_of.len(), 12], "{ctx}");
            assert_eq!(b.ranef_levels, [12, 36], "{ctx}");
            let pa = crate::predict(
                &a,
                &last,
                &crate::Design::new(&x, n, p).ids(&ids_last),
                &popts,
            )
            .unwrap_or_else(|e| panic!("{ctx}: slope-last predict: {e}"));
            let pb = crate::predict(
                &b,
                &first,
                &crate::Design::new(&x, n, p).ids(&ids_first),
                &popts,
            )
            .unwrap();
            for (what, va, vb) in [("fit", &pa.fit, &pb.fit), ("se", &pa.se, &pb.se)] {
                assert_eq!(va.len(), n, "{ctx}: {what}");
                assert!(vb.iter().all(|v| v.is_finite()), "{ctx}: {what} {vb:?}");
                assert_exact(va, vb, 1.0, &format!("{ctx}: {what}"));
            }
            assert!(
                !a.condvar_cross.as_ref().unwrap().nested_slots.is_empty(),
                "{ctx}: the map rides on condvar_cross"
            );
            assert_two_grouping_mirror(&a, &gather_nested_rows(b, &slot_of), &ctx);

            if !(shuffled && matches!(family, Family::Gaussian)) {
                continue;
            }
            // The loop tier on the slope-last spelling.
            let data = Data::new(&x, resp, n, p);
            let mut ws_first = build_workspace(&first, &ids_first, n, p, &opts);
            let theta_first = fit_on(&mut ws_first, &data, None, &opts)
                .unwrap()
                .theta()
                .to_vec();
            let mut ws = build_workspace(&last, &ids_last, n, p, &opts);
            let view = fit_on(&mut ws, &data, None, &opts).unwrap();
            let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
            let mirrored: Vec<f64> = [&theta_first[3..], &theta_first[..3]].concat();
            assert_eq!(bits(view.theta()), bits(&mirrored), "{ctx}: view theta");
            let v = view.into_fit(&data, &last, &opts);
            assert_eq!(v.ranef_levels, a.ranef_levels, "{ctx}: view ranef_levels");
            for (what, u, w) in [
                ("ranef", &v.ranef, &a.ranef),
                ("condvar", &v.condvar, &a.condvar),
                ("condvar_x", &v.condvar_x, &a.condvar_x),
            ] {
                assert_eq!(bits(u), bits(w), "{ctx}: view {what}");
            }
            let cross_bits = |c: &crate::fit::CondvarCross| {
                (
                    c.family_grouping,
                    bits(&c.family),
                    bits(&c.tail),
                    c.coupling_at.clone(),
                    c.coupling_cols.clone(),
                    bits(&c.coupling),
                    c.nested_grouping,
                    c.nested_slots.clone(),
                )
            };
            assert_eq!(
                v.condvar_cross.as_ref().map(cross_bits),
                a.condvar_cross.as_ref().map(cross_bits),
                "{ctx}: view condvar_cross"
            );
        }
    }
}

/// A nest found away from the declared primary maps back:
/// `(1 | a) + (1 | h) + (1 | g)` with h nested in g reaches the kernel input
/// of the spelling primary g, h nested on padded ids, a crossed, so every
/// per-grouping result matches that spelling's bit for bit in this
/// spelling's declaration order, h's rows read off their slots, and `predict`
/// agrees to round-off. Gaussian LMM and Poisson GLMM (the structured
/// layout).
#[test]
fn a_nest_away_from_the_primary_maps_back() {
    let opts = FitOptions {
        condvar: true,
        ..FitOptions::default()
    };
    let popts = crate::PredictOptions {
        se: true,
        ..crate::PredictOptions::default()
    };
    let (x, y, counts, n, a, h, g) = crate::fit::common_tests::nest_away_case();
    let p = 2;
    let padded = crate::fit::common::nested_padded_ids(&g, &h).0;
    let mut slot_of = vec![0usize; 36];
    for (&l, &s) in h.iter().zip(&padded) {
        slot_of[l as usize] = s as usize;
    }
    let ids = GroupIds::new(a.clone()).extra(h.clone()).extra(g.clone());
    let ids_ref = GroupIds::new(g).extra(padded).extra(a);
    let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
    let poisson = Family::Poisson {
        link: crate::PoissonLink::Log,
    };
    for (family, resp) in [(Family::Gaussian, &y), (poisson, &counts)] {
        let ctx = format!("{family:?}");
        let three = ModelSpec::mixed(
            family,
            ReStructure::intercept()
                .extra(Grouping::crossed())
                .extra(Grouping::crossed()),
        );
        let reference = ModelSpec::mixed(
            family,
            ReStructure::intercept()
                .extra(Grouping::nested())
                .extra(Grouping::crossed()),
        );
        let f = crate::fit(&Data::new(&x, resp, n, p).ids(&ids), &three, &opts).unwrap();
        let r = crate::fit(&Data::new(&x, resp, n, p).ids(&ids_ref), &reference, &opts).unwrap();
        assert!(f.converged() && r.converged(), "{ctx}");
        assert_eq!(f.ranef_levels, [5, 36, 12], "{ctx}");
        assert_eq!(r.ranef_levels, [12, 36, 5], "{ctx}");
        assert_eq!(f.deviance.to_bits(), r.deviance.to_bits(), "{ctx}");
        // Grouping `d` of `f` is grouping `2 − d` of `r`; every block is one
        // column wide, so a level's row is 1 value (`condvar_x`: p).
        for d in 0..3 {
            assert_eq!(
                bits(&f.varcorr[d]),
                bits(&r.varcorr[2 - d]),
                "{ctx}: varcorr {d}"
            );
        }
        for (what, fv, rv, w) in [
            ("ranef", &f.ranef, &r.ranef, 1),
            ("condvar", &f.condvar, &r.condvar, 1),
            ("condvar_x", &f.condvar_x, &r.condvar_x, p),
        ] {
            assert_eq!(fv.len(), 53 * w, "{ctx}: {what}");
            let (fa, fh, fg) = (&fv[..5 * w], &fv[5 * w..41 * w], &fv[41 * w..]);
            let (rg, rh, ra) = (&rv[..12 * w], &rv[12 * w..48 * w], &rv[48 * w..]);
            assert_eq!(bits(fa), bits(ra), "{ctx}: {what} of a");
            assert_eq!(bits(fg), bits(rg), "{ctx}: {what} of g");
            let rh_declared: Vec<f64> = slot_of
                .iter()
                .flat_map(|&s| rh[s * w..(s + 1) * w].to_vec())
                .collect();
            assert_eq!(bits(fh), bits(&rh_declared), "{ctx}: {what} of h");
        }
        let c = f.condvar_cross.as_ref().unwrap();
        assert_eq!((c.family_grouping, c.nested_grouping), (2, 1), "{ctx}");
        assert_eq!(c.nested_slots.len(), 36, "{ctx}");
        let pf = crate::predict(&f, &three, &crate::Design::new(&x, n, p).ids(&ids), &popts)
            .unwrap_or_else(|e| panic!("{ctx}: predict: {e}"));
        let pr = crate::predict(
            &r,
            &reference,
            &crate::Design::new(&x, n, p).ids(&ids_ref),
            &popts,
        )
        .unwrap();
        for (what, u, v) in [("fit", &pf.fit, &pr.fit), ("se", &pf.se, &pr.se)] {
            assert_eq!(u.len(), n, "{ctx}: {what}");
            assert!(v.iter().all(|v| v.is_finite()), "{ctx}: {what} {v:?}");
            assert_exact(u, v, 1.0, &format!("{ctx}: {what}"));
        }
    }
}

/// The loop tier under a slope swap: `(1 | h) + (1 + x | g)` with h of zero
/// variance. The view's θ̂ and pinned mask come back in declaration order (h's
/// intercept bit first, then g's two diagonal bits, as the stable `Fit`'s
/// `pinned` says), and a warm start handed back in declaration order lands on
/// the same fit.
#[test]
fn view_and_warm_start_follow_declaration_order_under_a_slope_swap() {
    let (x, y, n, h, g) = lone_slope_case(0.0);
    let p = 2;
    let (last, first) = lone_slope_spellings(Family::Gaussian, vec![1]);
    let opts = FitOptions::default();
    let data = Data::new(&x, &y, n, p);
    let ids_last = GroupIds::new(h.clone()).extra(g.clone());
    let ids_first = GroupIds::new(g).extra(h);

    let mut ws_first = build_workspace(&first, &ids_first, n, p, &opts);
    let vf = fit_on(&mut ws_first, &data, None, &opts).unwrap();
    assert!(vf.perm.is_identity());
    let theta_first = vf.theta().to_vec();
    assert_eq!(vf.diagnostics().pinned_components, 0b100);
    let start_first = crate::StartValues {
        beta: vf.betas().to_vec(),
        theta: theta_first.clone(),
        dispersion: None,
    };

    let mut ws = build_workspace(&last, &ids_last, n, p, &opts);
    let view = fit_on(&mut ws, &data, None, &opts).unwrap();
    assert!(!view.perm.is_identity());
    let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
    let mirrored: Vec<f64> = [&theta_first[3..], &theta_first[..3]].concat();
    assert_eq!(bits(view.theta()), bits(&mirrored));
    assert_eq!(view.theta()[0], 0.0);
    let mask = view.diagnostics().pinned_components;
    let start = crate::StartValues {
        beta: view.betas().to_vec(),
        theta: view.theta().to_vec(),
        dispersion: None,
    };
    let fit = view.into_fit(&data, &last, &opts);
    // g's block has an intercept, so both of its diagonals carry a bit.
    let flat: Vec<bool> = fit.diagnostics().pinned.iter().flatten().copied().collect();
    let from_fit = flat
        .iter()
        .enumerate()
        .fold(0u64, |m, (i, &b)| m | (u64::from(b) << i));
    assert_eq!(flat.len(), 3);
    assert_eq!(mask, from_fit);
    assert_eq!(mask, 0b001);

    let warm = fit_on(&mut ws, &data, Some(&start), &opts)
        .unwrap()
        .into_fit(&data, &last, &opts);
    assert_dev_close(warm.deviance(), fit.deviance(), "warm vs cold");
    assert_eq!(
        (
            warm.converged(),
            warm.singular(),
            &warm.diagnostics().pinned
        ),
        (fit.converged(), fit.singular(), &fit.diagnostics().pinned)
    );
    // The slope-first workspace warm-started from its own θ̂ gets the same
    // kernel input, so a start moved to the wrong slots shows here.
    let warm_first = fit_on(&mut ws_first, &data, Some(&start_first), &opts)
        .unwrap()
        .into_fit(&data, &first, &opts);
    assert_eq!(warm.deviance().to_bits(), warm_first.deviance().to_bits());
    assert_eq!(warm.n_eval(), warm_first.n_eval());
}

/// Per observed pair of `pairs`, its slot in `padded` (row-aligned ids).
fn slot_of_pair(padded: &[u32], pairs: &[u32]) -> Vec<usize> {
    let mut slot_of = vec![0usize; *pairs.iter().max().unwrap() as usize + 1];
    for (&s, &l) in padded.iter().zip(pairs) {
        slot_of[l as usize] = s as usize;
    }
    slot_of
}

/// `a`, a fit with grouping `d` declared nested on padded slots, against `b`,
/// the same model with `d` crossed on its observed pairs, pair `l` at slot
/// `slot_of[l]` of `a`: bit for bit the same fit, every other grouping's rows
/// equal and `d`'s rows scattered to their slots. A slot no pair names holds
/// a zero mode, `d`'s variance block as its conditional variance and no
/// covariance with β̂, which is what a nested fit reports for a slot with no
/// rows.
fn assert_pairs_scattered(a: &crate::Fit, b: &crate::Fit, d: usize, slot_of: &[usize], ctx: &str) {
    let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
    let n_groupings = a.ranef_levels.len();
    assert!(a.converged() && b.converged(), "{ctx}");
    assert_eq!(
        a.deviance.to_bits(),
        b.deviance.to_bits(),
        "{ctx}: deviance"
    );
    assert_eq!(bits(&a.beta), bits(&b.beta), "{ctx}: beta");
    assert_eq!(bits(&a.se), bits(&b.se), "{ctx}: se");
    for g in 0..n_groupings {
        assert_eq!(
            bits(&a.varcorr[g]),
            bits(&b.varcorr[g]),
            "{ctx}: varcorr {g}"
        );
        if g != d {
            assert_eq!(a.ranef_levels[g], b.ranef_levels[g], "{ctx}: levels {g}");
        }
    }
    assert_eq!(b.ranef_levels[d], slot_of.len(), "{ctx}: pairs");
    let p = a.beta.len();
    let q = |g: usize| crate::fit::vech_q(a.varcorr[g].len());
    let qs: Vec<usize> = (0..n_groupings).map(q).collect();
    // Per field: the per-grouping row width, and an empty slot's row.
    let fields = [
        ("ranef", &a.ranef, &b.ranef, qs.clone(), vec![0.0; q(d)]),
        (
            "condvar",
            &a.condvar,
            &b.condvar,
            qs.iter().map(|q| q * (q + 1) / 2).collect(),
            a.varcorr[d].clone(),
        ),
        (
            "condvar_x",
            &a.condvar_x,
            &b.condvar_x,
            qs.iter().map(|q| q * p).collect(),
            vec![0.0; q(d) * p],
        ),
    ];
    for (name, av, bv, w, empty) in fields {
        assert_eq!(av.is_empty(), bv.is_empty(), "{ctx}: {name}");
        if av.is_empty() {
            continue;
        }
        let ab = grouping_blocks(av, n_groupings, |g| a.ranef_levels[g] * w[g]);
        let bb = grouping_blocks(bv, n_groupings, |g| b.ranef_levels[g] * w[g]);
        for g in (0..n_groupings).filter(|&g| g != d) {
            assert_eq!(bits(ab[g]), bits(bb[g]), "{ctx}: {name} of grouping {g}");
        }
        let wd = w[d];
        let mut expected: Vec<f64> = empty.repeat(a.ranef_levels[d]);
        for (l, &s) in slot_of.iter().enumerate() {
            expected[s * wd..(s + 1) * wd].copy_from_slice(&bb[d][l * wd..(l + 1) * wd]);
        }
        assert_eq!(
            bits(ab[d]),
            bits(&expected),
            "{ctx}: {name} of grouping {d}"
        );
    }
}

/// A declared nest wider than K fits as its crossed spelling on the observed
/// (parent, child) pairs: both reach one kernel input, so the fit matches bit
/// for bit with the child's rows on their padded slots, and `predict` agrees
/// to round-off. Gaussian with 8 children per parent and Poisson with 6 (K + 1
/// each), and an unbalanced Gaussian nest whose widest parent alone is past
/// K, so every other parent's block has empty slots.
#[test]
fn a_wide_declared_nest_fits_as_its_crossed_spelling() {
    let opts = FitOptions {
        condvar: true,
        ..FitOptions::default()
    };
    let popts = crate::PredictOptions {
        se: true,
        ..crate::PredictOptions::default()
    };
    let poisson = Family::Poisson {
        link: crate::PoissonLink::Log,
    };
    let mut unbalanced = vec![4usize; 30];
    unbalanced[7] = 8;
    let cases = [
        ("gaussian", Family::Gaussian, vec![8usize; 30]),
        ("poisson", poisson, vec![6usize; 30]),
        ("unbalanced gaussian", Family::Gaussian, unbalanced),
    ];
    for (ctx, family, children) in cases {
        let (x, y, counts, n, g, padded, pairs) =
            crate::fit::common_tests::declared_nest_case(&children);
        let resp = if family == Family::Gaussian {
            &y
        } else {
            &counts
        };
        let p = 2;
        let nested = ModelSpec::mixed(family, ReStructure::intercept().extra(Grouping::nested()));
        let crossed = ModelSpec::mixed(family, ReStructure::intercept().extra(Grouping::crossed()));
        let ids_n = GroupIds::new(g.clone()).extra(padded.clone());
        let ids_c = GroupIds::new(g.clone()).extra(pairs.clone());
        let a = crate::fit(&Data::new(&x, resp, n, p).ids(&ids_n), &nested, &opts).unwrap();
        let b = crate::fit(&Data::new(&x, resp, n, p).ids(&ids_c), &crossed, &opts).unwrap();
        let w = *children.iter().max().unwrap();
        assert_eq!(a.ranef_levels, [30, 30 * w], "{ctx}");
        let slot_of = slot_of_pair(&padded, &pairs);
        assert_pairs_scattered(&a, &b, 1, &slot_of, ctx);
        let slots: Vec<usize> = (a.condvar_cross.as_ref().unwrap().pair_slots.iter())
            .map(|&s| s as usize)
            .collect();
        assert_eq!(slots, slot_of, "{ctx}: the map rides on condvar_cross");
        let pa = crate::predict(
            &a,
            &nested,
            &crate::Design::new(&x, n, p).ids(&ids_n),
            &popts,
        )
        .unwrap_or_else(|e| panic!("{ctx}: declared predict: {e}"));
        let pb = crate::predict(
            &b,
            &crossed,
            &crate::Design::new(&x, n, p).ids(&ids_c),
            &popts,
        )
        .unwrap();
        for (what, va, vb) in [("fit", &pa.fit, &pb.fit), ("se", &pa.se, &pb.se)] {
            assert_eq!(va.len(), n, "{ctx}: {what}");
            assert!(vb.iter().all(|v| v.is_finite()), "{ctx}: {what} {vb:?}");
            assert_exact(va, vb, 1.0, &format!("{ctx}: {what}"));
        }
    }
}

/// An unbalanced nest whose widest parent (6 children) is within K is fitted on
/// its nested reading, so the kernel itself leaves the other parents' last two
/// slots without rows. Such a slot holds a zero mode, the grouping's variance
/// as its conditional variance and no covariance with β̂: the values
/// [`assert_pairs_scattered`] expects of a slot the scatter fills.
#[test]
fn an_empty_nested_slot_holds_the_prior() {
    let opts = FitOptions {
        condvar: true,
        ..FitOptions::default()
    };
    let mut children = vec![4usize; 30];
    children[7] = 6;
    let (x, y, _, n, g, padded, _) = crate::fit::common_tests::declared_nest_case(&children);
    let p = 2;
    let spec = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept().extra(Grouping::nested()),
    );
    let ids = GroupIds::new(g).extra(padded);
    let fit = crate::fit(&Data::new(&x, &y, n, p).ids(&ids), &spec, &opts).unwrap();
    assert!(fit.converged());
    assert_eq!(fit.ranef_levels, [30, 180]);
    assert!(fit
        .condvar_cross
        .as_ref()
        .is_none_or(|c| c.pair_slots.is_empty()));
    // Width-1 blocks: ranef and condvar one value per level, condvar_x `p`.
    let var = fit.varcorr[1][0];
    for slot in (0..30)
        .filter(|&f| f != 7)
        .flat_map(|f| [6 * f + 4, 6 * f + 5])
    {
        let at = 30 + slot;
        assert_eq!(fit.ranef[at], 0.0, "ranef of slot {slot}");
        assert_eq!(
            fit.condvar[at].to_bits(),
            var.to_bits(),
            "condvar of slot {slot}"
        );
        assert!(
            fit.condvar_x[at * p..(at + 1) * p]
                .iter()
                .all(|&v| v == 0.0),
            "condvar_x of slot {slot}"
        );
    }
}

/// Through the matrix door (the formula refuses a slope on a nested
/// grouping): a declared nest with a slope on x, 8 children per parent (past
/// K), fits as the child crossed with the same slope on its observed pairs,
/// bit for bit. Gaussian and Poisson log.
#[test]
fn a_wide_sloped_nest_fits_as_its_crossed_spelling() {
    let opts = FitOptions {
        condvar: true,
        ..FitOptions::default()
    };
    let poisson = Family::Poisson {
        link: crate::PoissonLink::Log,
    };
    let (x, y, counts, n, g, padded, pairs) =
        crate::fit::common_tests::declared_nest_case(&[8; 30]);
    let p = 2;
    let slot_of = slot_of_pair(&padded, &pairs);
    for (family, resp) in [(Family::Gaussian, &y), (poisson, &counts)] {
        let ctx = format!("{family:?}");
        let nested = ModelSpec::mixed(
            family,
            ReStructure::intercept().extra(Grouping::nested().slopes([1])),
        );
        let crossed = ModelSpec::mixed(
            family,
            ReStructure::intercept().extra(Grouping::crossed().slopes([1])),
        );
        let ids_n = GroupIds::new(g.clone()).extra(padded.clone());
        let ids_c = GroupIds::new(g.clone()).extra(pairs.clone());
        let a = crate::fit(&Data::new(&x, resp, n, p).ids(&ids_n), &nested, &opts).unwrap();
        let b = crate::fit(&Data::new(&x, resp, n, p).ids(&ids_c), &crossed, &opts).unwrap();
        assert_eq!(a.ranef_levels, [30, 240], "{ctx}");
        assert_pairs_scattered(&a, &b, 1, &slot_of, &ctx);
    }
}

/// Three-level ids, school, class within school (one school with 2 classes,
/// the rest with 3) and student within class, every nest within K, declared
/// `(1 | school)` with class nested and student crossed. The kept nest is the
/// one whose parent has the most columns, student in class; the declared one
/// is read crossed, so the fit is the spelling that declares class crossed on
/// its observed pairs, bit for bit, and the kernel input holds one nest.
#[test]
fn a_nest_that_loses_to_another_nest_is_read_crossed() {
    let opts = FitOptions {
        condvar: true,
        ..FitOptions::default()
    };
    let mut st = 113u64;
    let (mut x, mut y) = (vec![], vec![]);
    let (mut school, mut padded, mut pairs, mut student) = (vec![], vec![], vec![], vec![]);
    let (mut pair, mut stu) = (0u32, 0u32);
    for s in 0..6u32 {
        let us = 0.6 * lcg(&mut st);
        for c in 0..if s == 2 { 2 } else { 3 } {
            let uc = 0.5 * lcg(&mut st);
            for _ in 0..4 {
                let ut = 0.4 * lcg(&mut st);
                for _ in 0..3 {
                    let x1 = lcg(&mut st);
                    x.extend([1.0, x1]);
                    y.push(0.3 + 0.5 * x1 + us + uc + ut + 0.5 * lcg(&mut st));
                    school.push(s);
                    padded.push(s * 3 + c);
                    pairs.push(pair);
                    student.push(stu);
                }
                stu += 1;
            }
            pair += 1;
        }
    }
    let (n, p) = (y.len(), 2);
    let declared = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept()
            .extra(Grouping::nested())
            .extra(Grouping::crossed()),
    );
    let crossed = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept()
            .extra(Grouping::crossed())
            .extra(Grouping::crossed()),
    );
    let ids_n = GroupIds::new(school.clone())
        .extra(padded.clone())
        .extra(student.clone());
    let ids_c = GroupIds::new(school).extra(pairs.clone()).extra(student);
    let (sized, kernel_ids, _) = spec_sized_from_ids(&declared, &ids_n, true);
    let re = sized.spec.re.as_ref().unwrap();
    let relations: Vec<GroupingRelation> = re.extra_groupings.iter().map(|g| g.relation).collect();
    assert_eq!(
        relations,
        [GroupingRelation::Crossed, GroupingRelation::NestedWithin],
        "class first, school crossed, student nested"
    );
    assert_eq!(
        kernel_ids.primary, pairs,
        "class first on its observed pairs"
    );
    crate::fit::common::check_model_shape(&sized.spec, 1).unwrap();
    let (sized_c, kernel_ids_c, _) = spec_sized_from_ids(&crossed, &ids_c, true);
    assert_eq!((&sized, &*kernel_ids), (&sized_c, &*kernel_ids_c));

    let a = crate::fit(&Data::new(&x, &y, n, p).ids(&ids_n), &declared, &opts).unwrap();
    let b = crate::fit(&Data::new(&x, &y, n, p).ids(&ids_c), &crossed, &opts).unwrap();
    assert_eq!(a.ranef_levels, [6, 18, 68]);
    assert_pairs_scattered(&a, &b, 1, &slot_of_pair(&padded, &pairs), "three levels");
}

/// A draw after one that took both retries of the Gaussian mixed fit (the QR
/// kernel and a rescale: the δ dataset at its own weights) gives the same
/// view, bit for bit, as that draw on a fresh workspace, with and without
/// the fixed-design promise. The second draw (the same rows, homoscedastic
/// noise) takes no retry, so it must start at the plain weight scale on the
/// Gram kernel and, after the retried draw, re-accumulate in full.
#[test]
fn a_draw_after_a_retried_draw_matches_a_fresh_workspace() {
    use crate::fit::delta_tests::dataset;
    let a = dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let b = dataset(13, 150, 10, 1.0, 1e16, 0.0);
    assert!(a.x == b.x && a.w == b.w && a.ids.primary == b.ids.primary);
    let (model, opts, p) = (a.spec(), FitOptions::default(), 2);
    let data_a = Data::new(&a.x, &a.y, a.n, p).weights(&a.w);
    let data_b = Data::new(&b.x, &b.y, b.n, p).weights(&b.w);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let draw_b = |ws: &mut super::FitWorkspace| {
        let v = fit_on(ws, &data_b, None, &opts).unwrap();
        let r = (
            bits(v.betas()),
            bits(v.theta()),
            v.dispersion().to_bits(),
            v.n_eval(),
        );
        (r, v.into_fit(&data_b, &model, &opts).loglik.to_bits())
    };
    let mut fresh = build_workspace(&model, &a.ids, a.n, p, &opts);
    let want = draw_b(&mut fresh);
    assert!(!fresh.lmm_parts().unwrap().0.retried());
    for fixed in [false, true] {
        let mut ws = build_workspace(&model, &a.ids, a.n, p, &opts);
        ws.set_fixed_design(fixed);
        let _ = fit_on(&mut ws, &data_a, None, &opts).unwrap();
        let lmm = ws.lmm_parts().unwrap().0;
        assert!(lmm.kernel.qr_on() && lmm.rescale_exp != 0, "fixed {fixed}");
        assert_eq!(draw_b(&mut ws), want, "fixed {fixed}");
    }
}

/// `FitView::theta` on a fit the rescale retry moved off the plain weight
/// scale (MIXED of the ports' warning tests, unweighted, so `s = 1` there and
/// the kernel θ̂ at the plain scale is the caller's) is the caller's θ̂ of
/// the assembled fit, `√(τ̂²/σ̂²)`, not the kernel θ̂ at the moved scale.
#[test]
fn a_retried_view_reports_theta_at_the_plain_scale() {
    let (x, y, n, ids) = crate::fit::lmm_tests::ports_mixed_data(false);
    let model = crate::test_support::intercept_only_spec();
    let opts = FitOptions::default();
    let data = Data::new(&x, &y, n, 2);
    let mut ws = build_workspace(&model, &ids, n, 2, &opts);
    let v = fit_on(&mut ws, &data, None, &opts).unwrap();
    let theta = v.theta()[0];
    let f = v.into_fit(&data, &model, &opts);
    assert_ne!(ws.lmm_parts().unwrap().0.rescale_exp, 0);
    assert_exact(
        &[theta],
        &[(f.tau2[0] / f.dispersion).sqrt()],
        1.0,
        "θ̂ at the plain scale",
    );
}

/// The Gaussian mixed fit's retries allocate nothing per draw once the
/// workspace has taken them: the δ dataset at its own weights takes the QR
/// kernel and a rescale on every draw, and after one warm-up draw (which
/// builds the QR kernel's buffers and the warm BOBYQA instance) 100 more
/// draws allocate no block. Measured exactly 0 (2026-11-15) under the run
/// protocol below: the QR refill, the rescale rounds and their searches add
/// nothing. Pinned at the measurement with no slack.
///
/// Run: `RAYON_NUM_THREADS=1 cargo test -p glmm --features
/// alloc-tests,loop_advanced lmm_qr_refill_bounded_alloc -- --ignored
/// --test-threads=1`.
#[cfg(all(feature = "alloc-tests", feature = "loop_advanced"))]
#[test]
#[ignore]
fn lmm_qr_refill_bounded_alloc() {
    let _serial = crate::test_support::alloc_test_guard();
    const N_CALLS: usize = 100;
    const BOUND: u64 = 0;
    let a = crate::fit::delta_tests::dataset(13, 150, 10, 1.0, 1e16, 1.5);
    let (model, opts) = (a.spec(), FitOptions::default());
    let data = Data::new(&a.x, &a.y, a.n, 2).weights(&a.w);
    let mut ws = build_workspace(&model, &a.ids, a.n, 2, &opts);
    std::hint::black_box(fit_on(&mut ws, &data, None, &opts).unwrap().theta()[0]);
    let lmm = ws.lmm_parts().unwrap().0;
    assert!(lmm.kernel.qr_on() && lmm.rescale_exp != 0);

    let profiler = dhat::Profiler::builder().testing().build();
    for _ in 0..N_CALLS {
        let v = fit_on(&mut ws, &data, None, &opts).unwrap();
        std::hint::black_box(std::hint::black_box(&v).theta());
    }
    let stats = dhat::HeapStats::get();
    drop(profiler);
    assert_eq!(
        stats.total_blocks, BOUND,
        "{} blocks across {N_CALLS} draws",
        stats.total_blocks
    );
}
