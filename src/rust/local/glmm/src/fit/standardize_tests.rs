//! Internal standardization of the design, end to end: unit invariance on
//! every route (one table), the intercept found wherever it sits, a reused
//! workspace, a carried θ̂, and a pinned block with a centered slope.

use super::common_tests::{
    assert_dev_close, assert_exact, assert_exact_on_scale, assert_no_se, assert_no_se_on_scale,
    assert_within_se_own, lcg, sim_clustered,
};
use super::core::{build_workspace, fit_on};
use super::*;
use crate::test_support::{fit_cold, fit_warm_wo};
use crate::ReStructure;

/// One route under test: design, response, spec, ids, prior weights and
/// offset, options, and which column the arms act on.
#[derive(Clone)]
struct Case {
    name: &'static str,
    x: Vec<f64>,
    y: Vec<f64>,
    n: usize,
    p: usize,
    model: ModelSpec,
    ids: GroupIds,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
    opts: FitOptions,
    col: usize,
}

impl Case {
    /// The design `x` (the case's own or a transform of it) with the case's
    /// response, prior weights and offset, and no ids: the loop tier's data.
    fn data<'a>(&'a self, x: &'a [f64]) -> Data<'a> {
        let mut data = Data::new(x, &self.y, self.n, self.p);
        if let Some(w) = &self.weights {
            data = data.weights(w);
        }
        if let Some(o) = &self.offset {
            data = data.offset(o);
        }
        data
    }
}

/// `cluster,x,grp,y` fixture with the given family and random structure.
fn clustered(
    name: &'static str,
    csv: &str,
    family: Family,
    slopes: Vec<u32>,
    re: bool,
    nagq: u8,
) -> Case {
    let (x, y, cids, _) = sim_clustered(csv);
    let n = y.len();
    Case {
        name,
        x,
        y,
        n,
        p: 3,
        model: ModelSpec {
            family,
            re: re.then(|| ReStructure {
                terms: Vec::new(),
                slopes,
                extra_groupings: vec![],
            }),
        },
        ids: if re {
            GroupIds {
                primary: cids,
                extra: vec![],
            }
        } else {
            GroupIds::default()
        },
        weights: None,
        offset: None,
        opts: FitOptions {
            se_for: SeFor::Only(vec![0, 1, 2]),
            nagq,
            ..FitOptions::default()
        },
        col: 1,
    }
}

/// `y,x,g` fixtures (sim_binomial_slope1, sim_poisson_slope1): X = [1, x].
fn yxg(name: &'static str, csv: &str, family: Family, slopes: Vec<u32>, nagq: u8) -> Case {
    let mut x = vec![];
    let mut y = vec![];
    let mut raw = vec![];
    for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split(',').map(|s| s.trim_matches('"')).collect();
        y.push(f[0].parse::<f64>().unwrap());
        x.extend_from_slice(&[1.0, f[1].parse::<f64>().unwrap()]);
        raw.push(f[2].to_string());
    }
    let mut levels: Vec<String> = raw.clone();
    levels.sort();
    levels.dedup();
    let ids: Vec<u32> = raw
        .iter()
        .map(|r| levels.binary_search(r).unwrap() as u32)
        .collect();
    let n = y.len();
    Case {
        name,
        x,
        y,
        n,
        p: 2,
        model: ModelSpec {
            family,
            re: Some(ReStructure {
                terms: Vec::new(),
                slopes,
                extra_groupings: vec![],
            }),
        },
        ids: GroupIds {
            primary: ids,
            extra: vec![],
        },
        weights: None,
        offset: None,
        opts: FitOptions {
            se_for: SeFor::Only(vec![0, 1]),
            nagq,
            ..FitOptions::default()
        },
        col: 1,
    }
}

fn cases() -> Vec<Case> {
    let gamma = include_str!("../../../validation/data/simulated/sim_gamma.csv");
    let nb = include_str!("../../../validation/data/simulated/sim_nb.csv");
    let bin = include_str!("../../../validation/data/simulated/sim_binomial_slope1.csv");
    let logit = Family::Binomial {
        link: crate::BinomialLink::Logit,
    };
    let nbf = Family::NegativeBinomial {
        link: crate::NegBinomialLink::Log,
    };
    let mut v = vec![
        clustered("ols", gamma, Family::Gaussian, vec![], false, 1),
        clustered(
            "glm",
            gamma,
            Family::Gamma {
                link: crate::GammaLink::Log,
            },
            vec![],
            false,
            1,
        ),
        clustered("lmm_dense", gamma, Family::Gaussian, vec![1], true, 1),
        yxg("glmm_laplace", bin, logit, vec![1], 1),
        yxg("glmm_scalar_agq", bin, logit, vec![], 5),
        yxg("glmm_vector_agq", bin, logit, vec![1], 5),
        clustered("nb_glm", nb, nbf, vec![], false, 1),
        clustered("nb_glmm", nb, nbf, vec![], true, 1),
    ];
    // The sparse Gamma design's `(1 | gp) + (1 + x1 + x2 + x3 + x4 | ge)` with a
    // slope on `x1` on `gp` too, so the crossed slope is not the only one and
    // the fit keeps the sparse route.
    let (x, y, n, p, mut model, ids) = crate::sparse::tests::sparse_gamma_design();
    model.re.as_mut().unwrap().slopes = vec![1];
    v.push(Case {
        name: "lmm_sparse",
        x,
        y,
        n,
        p,
        model: ModelSpec {
            family: Family::Gaussian,
            ..model
        },
        ids,
        weights: None,
        offset: None,
        opts: FitOptions {
            se_for: SeFor::Only((0..p as u32).collect()),
            ..FitOptions::default()
        },
        col: 1,
    });
    v
}

fn with_column(c: &Case, s: f64, a: f64) -> Vec<f64> {
    let mut x = c.x.clone();
    for row in x.chunks_exact_mut(c.p) {
        row[c.col] = row[c.col] * s + a;
    }
    x
}

fn fit(c: &Case, x: &[f64]) -> Fit {
    fit_warm_wo(
        x,
        &c.y,
        c.n,
        c.p,
        &c.model,
        &c.ids,
        None,
        c.weights.as_deref(),
        c.offset.as_deref(),
        &c.opts,
    )
}

/// `cases()` plus the routes and inputs only the unit-invariance table needs:
/// Gamma GLMM (Laplace and scalar AGQ), the `Rx` Wald arm, a sparse GLMM on
/// binomial trial weights, and precision weights (with an offset on the GLMM).
fn invariance_cases() -> Vec<Case> {
    let gamma = include_str!("../../../validation/data/simulated/sim_gamma.csv");
    let gammaf = Family::Gamma {
        link: crate::GammaLink::Log,
    };
    let mut v = cases();
    v.push(clustered("glmm_gamma", gamma, gammaf, vec![], true, 1));
    v.push(clustered("glmm_gamma_agq", gamma, gammaf, vec![], true, 5));
    let named = |v: &[Case], name: &str| v.iter().find(|c| c.name == name).unwrap().clone();
    let mut rx = named(&v, "glmm_laplace");
    rx.name = "glmm_rx";
    rx.opts.wald_se = WaldSe::Rx;
    v.push(rx);
    let (x, y, n, p, model, ids, w) = crate::sparse::tests::sparse_glmm_slope_crossed_design();
    v.push(Case {
        name: "glmm_sparse",
        x,
        y,
        n,
        p,
        model,
        ids,
        weights: Some(w),
        offset: None,
        opts: FitOptions {
            se_for: SeFor::Only(vec![0, 1]),
            ..FitOptions::default()
        },
        col: 1,
    });
    for (from, name) in [
        ("ols", "ols_weighted"),
        ("lmm_dense", "lmm_weighted"),
        ("glmm_laplace", "glmm_weighted_offset"),
    ] {
        let mut c = named(&v, from);
        c.name = name;
        let mut st = 7u64;
        // `lcg` is U(−1, 1): weights in (0.5, 1.5).
        c.weights = Some((0..c.n).map(|_| 1.0 + 0.5 * lcg(&mut st)).collect());
        if c.model.re.is_some() && !matches!(c.model.family, Family::Gaussian) {
            c.offset = Some((0..c.n).map(|_| 0.2 * lcg(&mut st)).collect());
        }
        v.push(c);
    }
    v
}

/// Whether the route has no outer search (OLS, GLM), so a reparameterized
/// arm is the same math (EXACT). On the others each arm's search stops
/// elsewhere inside its tolerance: twin fits, at the SEARCH bands.
fn closed(c: &Case) -> bool {
    c.model.re.is_none() && !matches!(c.model.family, Family::NegativeBinomial { .. })
}

/// The arm `x → s·x + a` on the acted-on column fits the same model, with
/// every coefficient vector `v` whose entry 0 is the intercept and entry `k`
/// the column's coefficient read as `T·v`: `v₀ − (a/s)·v_k` and `v_k/s`.
fn reparam(v: &mut [f64], k: usize, s: f64, a: f64) {
    v[0] -= a / s * v[k];
    v[k] /= s;
}

/// `T·M·Tᵀ` of a symmetric matrix given by rows.
fn congruent(m: &[Vec<f64>], k: usize, s: f64, a: f64) -> Vec<Vec<f64>> {
    let mut m = m.to_vec();
    for row in m.iter_mut() {
        reparam(row, k, s, a);
    }
    for c in 0..m.len() {
        let mut col: Vec<f64> = m.iter().map(|r| r[c]).collect();
        reparam(&mut col, k, s, a);
        for (r, v) in m.iter_mut().zip(col) {
            r[c] = v;
        }
    }
    m
}

/// Column-major lower vech (the `varcorr` layout) to the full symmetric block.
fn unvech(v: &[f64]) -> Vec<Vec<f64>> {
    let q = (1..=v.len()).find(|q| q * (q + 1) / 2 == v.len()).unwrap();
    let mut m = vec![vec![0.0; q]; q];
    let slots = (0..q).flat_map(|c| (c..q).map(move |r| (r, c)));
    for ((r, c), &x) in slots.zip(v) {
        m[r][c] = x;
        m[c][r] = x;
    }
    m
}

/// The lower triangle of `m` in vech order.
fn vech(m: &[Vec<f64>]) -> Vec<f64> {
    let q = m.len();
    (0..q).flat_map(|c| (c..q).map(move |r| m[r][c])).collect()
}

/// The entrywise squares of the lower Cholesky factor of `m`, in vech order:
/// what `tau2` reports for a block whose covariance is `m`. A pivot that
/// rounds below zero is a zero (a rank-deficient block), and a zero pivot's
/// column is zero below it, as in the canonical factor the fit reports.
fn chol_squared(m: &[Vec<f64>]) -> Vec<f64> {
    let q = m.len();
    let mut l = vec![vec![0.0; q]; q];
    for c in 0..q {
        let pivot = m[c][c] - (0..c).map(|k| l[c][k] * l[c][k]).sum::<f64>();
        l[c][c] = pivot.max(0.0).sqrt();
        for r in c + 1..q {
            let below = m[r][c] - (0..c).map(|k| l[r][k] * l[c][k]).sum::<f64>();
            l[r][c] = if l[c][c] > 0.0 { below / l[c][c] } else { 0.0 };
        }
    }
    vech(&l).iter().map(|v| v * v).collect()
}

/// Per grouping, in declaration order: the block width and the acted-on
/// column's row in the block (`None` when the block does not read it).
fn blocks(c: &Case) -> Vec<(usize, Option<usize>)> {
    let Some(re) = &c.model.re else {
        return vec![];
    };
    std::iter::once(&re.slopes)
        .chain(re.extra_groupings.iter().map(|g| &g.slopes))
        .map(|sl| {
            let row = sl.iter().position(|&s| s as usize == c.col).map(|i| i + 1);
            (1 + sl.len(), row)
        })
        .collect()
}

/// Rescaling or shifting a column refits the same model on every route: each
/// caller-unit result moves exactly as the reparameterization `T` predicts.
/// β → T·β and vcov → T·V·Tᵀ, se its diagonal (under a shift the intercept's
/// reads the full V). Each random-effect block that reads the column moves as
/// D → T·D·Tᵀ, its tau2 the squared Cholesky factor of that, and each level's
/// modes as b → T·b. On a rescale the GLMM stddev SEs of the column's rows
/// divide by s; a shift moves the intercept's stddev nonlinearly, so its
/// block's SEs are not predicted there. Fitted values, dispersion and the ML
/// criteria do not move; through log|X'V⁻¹X| the REML deviance moves by
/// 2·ln s and the REML loglik by −ln s.
#[test]
fn unit_invariance_on_every_route() {
    // Entrywise on a stated scale, since entries can sit at or near 0:
    // `scale`, or 1 + |want| where it is `None`. An entry with no value is NaN
    // on both sides.
    #[track_caller]
    fn on_scale(
        exact: bool,
        arm: &str,
        what: &str,
        got: &[f64],
        want: &[f64],
        scale: Option<&[f64]>,
    ) {
        assert_eq!(got.len(), want.len(), "{arm}: {what} length");
        if want.is_empty() {
            return;
        }
        let scale: Vec<f64> = match scale {
            Some(sc) => sc
                .iter()
                .map(|v| if v.is_finite() { *v } else { 1.0 })
                .collect(),
            None => want
                .iter()
                .map(|w| if w.is_nan() { 1.0 } else { 1.0 + w.abs() })
                .collect(),
        };
        let what = format!("{arm}: {what}");
        if exact {
            assert_exact_on_scale(got, want, &scale, &what);
        } else {
            assert_no_se_on_scale(got, want, &scale, &what);
        }
    }
    // Relative, for quantities that are strictly positive where they exist
    // (SEs, dispersion): these shrink with the column's scale. Empty or all
    // NaN on routes that do not report them.
    #[track_caller]
    fn relative(exact: bool, arm: &str, what: &str, got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "{arm}: {what} length");
        if want.iter().all(|w| w.is_nan()) {
            assert!(
                got.iter().all(|g| g.is_nan()),
                "{arm}: {what} is NaN on the base fit only: {got:?}"
            );
            return;
        }
        let what = format!("{arm}: {what}");
        if exact {
            assert_exact(got, want, 1.0, &what);
        } else {
            assert_no_se(got, want, &what);
        }
    }
    // The SE of each fitted value on the response scale and of each
    // conditional mode, from `predict` and `Fit::condvar`: the twin searches'
    // fitted values and modes are held at SEARCH_SE_OWN in those units. None
    // where a route forms no conditional variances or an SE is 0 (a pinned
    // block), and those keep the no-SE band.
    let fitted_se = |c: &Case, f: &Fit, x: &[f64]| -> Option<Vec<f64>> {
        let mut d = crate::Design::new(x, c.n, c.p);
        if c.model.re.is_some() {
            d = d.ids(&c.ids);
        }
        if let Some(o) = &c.offset {
            d = d.offset(o);
        }
        let popts = crate::PredictOptions {
            se: true,
            scale: crate::Scale::Response,
            ..crate::PredictOptions::default()
        };
        let se = crate::predict(f, &c.model, &d, &popts).ok()?.se;
        se.iter().all(|v| v.is_finite() && *v > 0.0).then_some(se)
    };
    let ranef_se = |f: &Fit, blocks: &[(usize, Option<usize>)]| -> Option<Vec<f64>> {
        let mut se = Vec::new();
        for (g, &(q, _)) in blocks.iter().enumerate() {
            let cv = f.condvar(g);
            if cv.is_empty() {
                return None;
            }
            let w = q * (q + 1) / 2;
            for level in cv.chunks_exact(w) {
                // vech column k opens at k·q − k(k−1)/2, its diagonal first.
                se.extend((0..q).map(|k| level[k * q - k * k.saturating_sub(1) / 2].sqrt()));
            }
        }
        (!se.is_empty() && se.iter().all(|v| v.is_finite() && *v > 0.0)).then_some(se)
    };
    for mut c in invariance_cases() {
        c.opts.condvar = true;
        let exact = closed(&c);
        let base = fit(&c, &c.x);
        assert!(base.converged(), "{}: base", c.name);
        let blocks = blocks(&c);
        assert_eq!(base.varcorr.len(), blocks.len(), "{}: blocks", c.name);
        for (s, a) in [(1e3, 0.0), (1e-3, 0.0), (1.0, 1000.0)] {
            let xa = with_column(&c, s, a);
            let f = fit(&c, &xa);
            let arm = format!("{} x·{s:e}+{a}", c.name);
            assert!(f.converged(), "{arm}");
            let mut beta = base.beta.clone();
            reparam(&mut beta, c.col, s, a);
            let v = congruent(&base.vcov_rows(), c.col, s, a);
            let se: Vec<f64> = (0..c.p).map(|k| v[k][k].sqrt()).collect();
            if exact {
                on_scale(exact, &arm, "β", &f.beta, &beta, None);
            } else {
                assert_within_se_own(&f.beta, &beta, &se, &format!("{arm}: β"));
            }
            relative(exact, &arm, "se", &f.se, &se);
            // vcov on the scale √(V_aa·V_bb): an off-diagonal can be near zero.
            let vcov: Vec<f64> = (0..c.p * c.p).map(|i| v[i / c.p][i % c.p]).collect();
            let vcov_scale: Vec<f64> = (0..c.p * c.p).map(|i| se[i / c.p] * se[i % c.p]).collect();
            on_scale(exact, &arm, "vcov", f.vcov(), &vcov, Some(&vcov_scale[..]));
            let reml = if f.reml { s.ln() } else { 0.0 };
            let criteria = [
                ("deviance", f.deviance, base.deviance + 2.0 * reml),
                ("loglik", -2.0 * f.loglik, -2.0 * (base.loglik - reml)),
            ];
            for (what, got, want) in criteria.into_iter().filter(|r| r.2.is_finite()) {
                if exact {
                    on_scale(exact, &arm, what, &[got], &[want], None);
                } else {
                    assert_dev_close(got, want, &format!("{arm}: {what}"));
                }
            }
            relative(
                exact,
                &arm,
                "dispersion",
                &[f.dispersion],
                &[base.dispersion],
            );
            match fitted_se(&c, &f, &xa).filter(|_| !exact) {
                Some(se) => {
                    assert_within_se_own(&f.fitted, &base.fitted, &se, &format!("{arm}: fitted"))
                }
                None => on_scale(exact, &arm, "fitted", &f.fitted, &base.fitted, None),
            }
            let (mut t, mut r) = (0, 0);
            let (mut tau2, mut ranef, mut sd_se) = (vec![], vec![], vec![]);
            let mut at_boundary = vec![];
            for (g, &(q, row)) in blocks.iter().enumerate() {
                let d = unvech(&base.varcorr[g]);
                let d = match row {
                    Some(k) => congruent(&d, k, s, a),
                    None => d,
                };
                let what = format!("varcorr[{g}]");
                on_scale(exact, &arm, &what, &f.varcorr[g], &vech(&d), None);
                tau2.extend(chol_squared(&d));
                // vech column c holds the squares of Λ's column c, which a
                // pinned diagonal c zeroes.
                for c in 0..q {
                    let pinned = base.diagnostics.pinned[g][c] || f.diagnostics.pinned[g][c];
                    at_boundary.extend(std::iter::repeat_n(pinned, q - c));
                }
                let levels = base.ranef_levels[g];
                for b in base.ranef[r..r + levels * q].chunks_exact(q) {
                    let mut b = b.to_vec();
                    if let Some(k) = row {
                        reparam(&mut b, k, s, a);
                    }
                    ranef.extend(b);
                }
                r += levels * q;
                let len = q * (q + 1) / 2;
                // Empty on the LMM routes.
                if let Some(se) = base.stddev_se.get(t..t + len) {
                    let mut se = se.to_vec();
                    match row {
                        // Row k's diagonal slot: column k opens at k·q − k(k−1)/2.
                        Some(k) if a == 0.0 => se[k * q - k * (k - 1) / 2] /= s,
                        // Not predicted under a shift: the fit's own values.
                        Some(_) => se.copy_from_slice(&f.stddev_se[t..t + len]),
                        None => {}
                    }
                    sd_se.extend(se);
                }
                t += len;
            }
            // τ² relative, except where an entry sits at zero: either fit pinned
            // its column, or either fit's τ² entry is below `RHO_END²·σ̂²` (θ
            // below `RHO_END` on the caller's scale). There both sides are
            // round-off about 0 or a search stop, which no relative check holds, so the scale is the
            // fit's largest τ². τ² is θ²·σ̂² per entry, σ̂² ≡ 1 on a GLMM.
            let theta_zero = |fit: &Fit, i: usize| {
                let s2 = if matches!(c.model.family, Family::Gaussian) {
                    fit.dispersion
                } else {
                    1.0
                };
                fit.tau2
                    .get(i)
                    .is_some_and(|t| *t < crate::lmm::RHO_END.powi(2) * s2)
            };
            for (i, b) in at_boundary.iter_mut().enumerate() {
                *b |= theta_zero(&base, i) || theta_zero(&f, i);
            }
            let tau2_max = f.tau2.iter().fold(0.0f64, |m, v| m.max(*v));
            let split = |boundary: bool, v: &[f64]| -> Vec<f64> {
                v.iter()
                    .zip(&at_boundary)
                    .filter(|(_, &b)| b == boundary)
                    .map(|(x, _)| *x)
                    .collect()
            };
            if !f.tau2.is_empty() {
                assert_eq!(at_boundary.len(), tau2.len(), "{arm}: tau2 layout");
                relative(
                    exact,
                    &arm,
                    "tau2",
                    &split(false, &f.tau2),
                    &split(false, &tau2),
                );
                let (got, want) = (split(true, &f.tau2), split(true, &tau2));
                let scale = vec![tau2_max; want.len()];
                on_scale(
                    exact,
                    &arm,
                    "tau2 at the boundary",
                    &got,
                    &want,
                    Some(&scale),
                );
            }
            match ranef_se(&f, &blocks).filter(|_| !exact) {
                Some(se) => assert_within_se_own(&f.ranef, &ranef, &se, &format!("{arm}: ranef")),
                None => on_scale(exact, &arm, "ranef", &f.ranef, &ranef, None),
            }
            relative(exact, &arm, "stddev_se", &f.stddev_se, &sd_se);
        }
    }
}

/// The intercept found wherever it sits: moving it from column 0 to the last
/// column changes no caller-unit result.
#[test]
fn intercept_position_does_not_change_the_fit() {
    for c in cases().into_iter().filter(|c| {
        c.model.re.is_none() || matches!(c.name, "glmm_laplace" | "lmm_dense" | "lmm_sparse")
    }) {
        // Move column 0 (the intercept) to the last position: new column
        // `new` holds old column `order[new]`.
        let p = c.p;
        let order: Vec<usize> = (1..p).chain(std::iter::once(0)).collect();
        let new_of = |old: usize| order.iter().position(|&o| o == old).unwrap();
        let mut c2 = c.clone();
        c2.x =
            c.x.chunks_exact(p)
                .flat_map(|r| order.iter().map(move |&j| r[j]))
                .collect();
        c2.col = new_of(c.col);
        if let Some(re) = c2.model.re.as_mut() {
            let remap = |sl: &mut Vec<u32>| {
                for s in sl.iter_mut() {
                    *s = new_of(*s as usize) as u32;
                }
            };
            remap(&mut re.slopes);
            for g in &mut re.extra_groupings {
                remap(&mut g.slopes);
            }
        }
        let (a, b) = (fit(&c, &c.x), fit(&c2, &c2.x));
        let beta: Vec<f64> = (0..p).map(|old| b.beta[new_of(old)]).collect();
        let se: Vec<f64> = (0..p).map(|old| b.se[new_of(old)]).collect();
        if closed(&c) {
            assert_exact(&beta, &a.beta, 1.0, &format!("{}: β", c.name));
            assert_exact(&se, &a.se, 1.0, &format!("{}: se", c.name));
        } else {
            assert_within_se_own(&beta, &a.beta, &a.se, &format!("{}: β", c.name));
            assert_no_se(&se, &a.se, &format!("{}: se", c.name));
        }
    }
}

/// A reused loop-tier workspace recomputes the statistics per draw, including
/// a draw where the acted-on column turns 0/1: each draw equals `fit_cold`.
#[test]
fn fit_on_reuse_recomputes_statistics_per_draw() {
    for c in cases()
        .into_iter()
        .filter(|c| matches!(c.name, "ols" | "lmm_dense" | "glmm_laplace"))
    {
        let mut ws = build_workspace(&c.model, &c.ids, c.n, c.p, &c.opts);
        let draws = [
            with_column(&c, 1e3, 0.0),
            with_column(&c, 1.0, 1000.0),
            c.x.clone(),
            {
                // the acted-on column turned 0/1
                let mut x = c.x.clone();
                for (i, row) in x.chunks_exact_mut(c.p).enumerate() {
                    row[c.col] = (i % 2) as f64;
                }
                x
            },
        ];
        let mut joint = vec![];
        for (d, x) in draws.iter().enumerate() {
            let view = fit_on(&mut ws, &c.data(x), None, &c.opts).unwrap();
            joint.push(view.joint_t_sq());
            let got = view.into_fit(&c.data(x), &c.model, &c.opts);
            let want = fit(&c, x);
            assert_exact(
                &got.beta,
                &want.beta,
                1.0,
                &format!("{} draw {d}: β", c.name),
            );
        }
        // The joint Wald statistic over every coefficient is invariant under
        // the reparameterizations of draws 0 and 1 (NaN on OLS, which has none).
        for d in 0..2 {
            let what = format!("{} draw {d}: joint Wald", c.name);
            if joint[2].is_nan() {
                assert!(joint[d].is_nan(), "{what} {}", joint[d]);
            } else {
                assert_no_se(&[joint[d]], &[joint[2]], &what);
            }
        }
    }
}

/// θ̂ carried from draw k (caller units, declaration order)
/// into draw k+1 whose statistics differ; a wrong-width start is dropped,
/// whatever the scaling.
#[test]
fn warm_theta_carry_across_draws_matches_cold() {
    for c in cases()
        .into_iter()
        .filter(|c| matches!(c.name, "lmm_dense" | "glmm_laplace"))
    {
        let mut ws = build_workspace(&c.model, &c.ids, c.n, c.p, &c.opts);
        // The evaluation-count check below is a property of the BOBYQA route,
        // whose search length follows its start. The gradient search
        // restarts its curvature from the identity on every fit, so a start
        // at θ̂ with the GLM β₀ is not reliably shorter there (16 against 10
        // on this fixture, 2026-10-07).
        super::core::force_bobyqa_route(&mut ws);
        let x1 = with_column(&c, 1.0, 1000.0);
        let theta = fit_on(&mut ws, &c.data(&c.x), None, &c.opts)
            .unwrap()
            .theta()
            .to_vec();
        let start = StartValues {
            beta: vec![],
            theta,
            dispersion: None,
        };
        let warm = fit_on(&mut ws, &c.data(&x1), Some(&start), &c.opts)
            .unwrap()
            .into_fit(&c.data(&x1), &c.model, &c.opts);
        // The cold reference on the same route as the warm fits above.
        let cold = {
            let mut wc = build_workspace(&c.model, &c.ids, c.n, c.p, &c.opts);
            super::core::force_bobyqa_route(&mut wc);
            fit_on(&mut wc, &c.data(&x1), None, &c.opts)
                .unwrap()
                .into_fit(&c.data(&x1), &c.model, &c.opts)
        };
        assert_dev_close(
            warm.deviance,
            cold.deviance,
            &format!("{}: warm vs cold", c.name),
        );
        // θ̂ of the draw x + 1000 carried into the same draw: mapped into the
        // standardized design it is the optimum the search starts at, where
        // read in the wrong units (the intercept variance at x = 0 taken as the
        // one at the mean) it is far from it.
        let theta1 = fit_on(&mut ws, &c.data(&x1), None, &c.opts)
            .unwrap()
            .theta()
            .to_vec();
        let again = fit_on(
            &mut ws,
            &c.data(&x1),
            Some(&StartValues {
                beta: vec![],
                theta: theta1,
                dispersion: None,
            }),
            &c.opts,
        )
        .unwrap()
        .into_fit(&c.data(&x1), &c.model, &c.opts);
        assert_dev_close(
            again.deviance,
            cold.deviance,
            &format!("{}: carried into the same draw", c.name),
        );
        // On the GLMM route the search's length follows its start (measured
        // 2026-10-01: 22 evaluations from the carry, 39 cold). The LMM's does
        // not (48 against 47): BOBYQA's trust-region schedule fixes its cost
        // there, so its map is checked by the θ round trip in `lmm::re_map`.
        if c.name == "glmm_laplace" {
            assert!(
                3 * again.n_eval < 2 * cold.n_eval,
                "{}: the carried θ̂ took {} evaluations, the cold fit {}",
                c.name,
                again.n_eval,
                cold.n_eval
            );
        }
        // A θ start of the wrong width is dropped to a cold θ start: the fit is
        // the one a fresh workspace makes with no start at all, bit for bit.
        let short = StartValues {
            beta: vec![],
            theta: vec![0.5],
            dispersion: None,
        };
        let s = fit_on(&mut ws, &c.data(&x1), Some(&short), &c.opts)
            .unwrap()
            .into_fit(&c.data(&x1), &c.model, &c.opts);
        let mut fresh = build_workspace(&c.model, &c.ids, c.n, c.p, &c.opts);
        super::core::force_bobyqa_route(&mut fresh);
        let f0 = fit_on(&mut fresh, &c.data(&x1), None, &c.opts)
            .unwrap()
            .into_fit(&c.data(&x1), &c.model, &c.opts);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&s.beta), bits(&f0.beta), "{}: short θ start β", c.name);
        assert_eq!(
            s.deviance.to_bits(),
            f0.deviance.to_bits(),
            "{}: short θ start deviance",
            c.name
        );
        assert_eq!(s.n_eval, f0.n_eval, "{}: short θ start evaluations", c.name);
        // The rule does not depend on the scaling: on a workspace that fits the
        // design as given, a β and a θ start of the wrong width are dropped
        // too, with the previous fit's θ̂ still in the workspace.
        ws.set_prestandardized(true);
        fresh.set_prestandardized(true);
        let short = StartValues {
            beta: vec![0.1],
            theta: vec![0.5],
            dispersion: None,
        };
        let s = fit_on(&mut ws, &c.data(&x1), Some(&short), &c.opts)
            .unwrap()
            .into_fit(&c.data(&x1), &c.model, &c.opts);
        let f0 = fit_on(&mut fresh, &c.data(&x1), None, &c.opts)
            .unwrap()
            .into_fit(&c.data(&x1), &c.model, &c.opts);
        assert_eq!(bits(&s.beta), bits(&f0.beta), "{}: as given, β", c.name);
        assert_eq!(
            s.deviance.to_bits(),
            f0.deviance.to_bits(),
            "{}: as given, deviance",
            c.name
        );
    }
}

/// A start with non-finite entries (a failed draw's NaN β, θ, dispersion carried
/// into the next draw) is dropped to a cold start, standardized or as given.
#[test]
fn non_finite_start_is_dropped_to_a_cold_start() {
    let names = ["lmm_dense", "glmm_laplace", "nb_glmm", "glmm_gamma"];
    let picked: Vec<Case> = invariance_cases()
        .into_iter()
        .filter(|c| names.contains(&c.name))
        .collect();
    assert_eq!(picked.len(), names.len());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for c in picked {
        let data = c.data(&c.x);
        let new_ws = || {
            let mut ws = build_workspace(&c.model, &c.ids, c.n, c.p, &c.opts);
            super::core::force_bobyqa_route(&mut ws);
            ws
        };
        let mut ws = new_ws();
        let mut fresh = new_ws();
        let n_theta = fit_on(&mut ws, &data, None, &c.opts).unwrap().theta().len();
        let nan = StartValues {
            beta: vec![f64::NAN; c.p],
            theta: vec![f64::NAN; n_theta],
            dispersion: Some(f64::NAN),
        };
        for as_given in [false, true] {
            ws.set_prestandardized(as_given);
            fresh.set_prestandardized(as_given);
            let s = fit_on(&mut ws, &data, Some(&nan), &c.opts)
                .unwrap()
                .into_fit(&data, &c.model, &c.opts);
            let f0 = fit_on(&mut fresh, &data, None, &c.opts)
                .unwrap()
                .into_fit(&data, &c.model, &c.opts);
            let at = format!("{} (as given: {as_given})", c.name);
            assert_eq!(bits(&s.beta), bits(&f0.beta), "{at}: NaN start β");
            assert_eq!(
                s.deviance.to_bits(),
                f0.deviance.to_bits(),
                "{at}: NaN start deviance"
            );
            assert_eq!(s.n_eval, f0.n_eval, "{at}: NaN start evaluations");
        }
    }
}

/// A pinned block with a centered slope: the pinned-diagonal fixture of
/// `glmm::tests` (the data of
/// `fit_glmm_vector_agq_keeps_search_lambda_at_pinned_diagonal`), x shifted
/// far from zero, through `fit_cold`.
#[test]
fn pinned_fixture_reports_caller_coordinates() {
    let n = 400usize;
    let (x, y, primary) = crate::glmm::tests::pinned_diagonal_fixture(278, 1000.0);
    let spec = ModelSpec {
        family: Family::Binomial {
            link: crate::BinomialLink::Logit,
        },
        re: Some(ReStructure {
            terms: Vec::new(),
            slopes: vec![1],
            extra_groupings: vec![],
        }),
    };
    let ids = GroupIds {
        primary,
        extra: vec![],
    };
    let f = fit_cold(
        &x,
        &y,
        n,
        2,
        &spec,
        &ids,
        &FitOptions {
            se_for: SeFor::Only(vec![0, 1]),
            nagq: 7,
            ..FitOptions::default()
        },
    );
    assert!(f.converged());
    // Seed 278 lands on the face with the slope diagonal pinned in the
    // caller's coordinates (on the centered design the search pinned the
    // intercept diagonal, so the zero moved with the map).
    let pinned: Vec<bool> = f.diagnostics.pinned.iter().flatten().copied().collect();
    assert_eq!(pinned, vec![false, true], "pinned {pinned:?}");
    assert!(f.diagnostics.singular);
    // The loop tier reports the same exact zero at the slope diagonal of θ̂
    // (column-major vech: entry 2).
    let opts = FitOptions {
        se_for: SeFor::Only(vec![0, 1]),
        nagq: 7,
        ..FitOptions::default()
    };
    let mut ws = build_workspace(&spec, &ids, n, 2, &opts);
    let view = fit_on(&mut ws, &Data::new(&x, &y, n, 2), None, &opts).unwrap();
    assert_eq!(view.theta()[2], 0.0, "θ̂ {:?}", view.theta());
    assert_eq!(view.diagnostics().pinned_components, 0b10);
    // varcorr is PSD and finite (no false zero from the map).
    let d = &f.varcorr[0];
    assert!(
        d.iter().all(|v| v.is_finite())
            && d[0] >= 0.0
            && d[2] >= 0.0
            && d[1] * d[1] <= d[0] * d[2] * (1.0 + 1e-9)
    );
}

/// The loop tier's GLMM `dispersion()` is D̂₀₀ in the caller's units: the
/// intercept variance `varcorr` reports, not the one at the column mean.
/// `varcorr` sums row 0 of N·Λ̃ squared; `dispersion()` squares Λ₀₀ of the
/// caller's lower factor, √ of that sum, so the two agree to round-off.
#[test]
fn glmm_view_dispersion_is_the_caller_intercept_variance() {
    let c = cases()
        .into_iter()
        .find(|c| c.name == "glmm_laplace")
        .unwrap();
    let x = with_column(&c, 1.0, 1000.0);
    let mut ws = build_workspace(&c.model, &c.ids, c.n, c.p, &c.opts);
    let view = fit_on(&mut ws, &c.data(&x), None, &c.opts).unwrap();
    let d = view.dispersion();
    let f = view.into_fit(&c.data(&x), &c.model, &c.opts);
    let v = f.varcorr[0][0];
    assert_exact(&[d], &[v], 1.0, "view dispersion vs varcorr");
}

/// A column that is a centered slope in one grouping and an uncorrelated
/// slope in another is not centered: `x` in `(1 + x | g1) + (1 + x || g2)` on
/// `sim_slope_extra`. Centering it would move `−m·b_x` onto `g2`'s intercept,
/// which `||` keeps uncorrelated with its slope, so the centered fit would be
/// another model. `x` is scaled about zero instead, as with `standardize` off,
/// and the fit's deviance is that fit's.
#[test]
fn uncorrelated_slope_is_not_centered() {
    let csv = include_str!("../../../validation/data/simulated/sim_slope_extra.csv");
    let (mut x, mut y, mut g1, mut g2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split(',').map(|s| s.trim_matches('"')).collect();
        y.push(f[0].parse::<f64>().unwrap());
        x.extend_from_slice(&[1.0, f[1].parse::<f64>().unwrap()]);
        g1.push(f[2].parse::<u32>().unwrap());
        g2.push(f[3].parse::<u32>().unwrap());
    }
    let (n, p) = (y.len(), 2);
    let rms = (x.iter().skip(1).step_by(2).map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    let mut kept = crate::standardize::ColumnScaling::with_re_slopes(p, [1, 1], [1]);
    kept.compute(&x, n, p, None, true);
    assert_eq!(kept.center(1), 0.0);
    assert_exact(
        &[kept.scale(1)],
        &[rms],
        1.0,
        "uncentered slope scale vs RMS",
    );
    let mut centered = crate::standardize::ColumnScaling::with_re_slopes(p, [1, 1], []);
    centered.compute(&x, n, p, None, true);
    assert_ne!(centered.center(1), 0.0);

    let ids = GroupIds {
        primary: super::common_tests::dense_ids(&g1).0,
        extra: vec![super::common_tests::dense_ids(&g2).0],
    };
    let model = ModelSpec::mixed(
        Family::Gaussian,
        ReStructure::intercept()
            .slopes([1])
            .extra(crate::Grouping::crossed().slopes([1]).uncorrelated()),
    );
    let opts = FitOptions::default();
    let standardized = fit_cold(&x, &y, n, p, &model, &ids, &opts);
    let data = Data::new(&x, &y, n, p);
    let mut ws = build_workspace(&model, &ids, n, p, &opts);
    ws.set_prestandardized(true);
    let as_given = fit_on(&mut ws, &data, None, &opts)
        .unwrap()
        .into_fit(&data, &model, &opts);
    assert!(standardized.converged() && as_given.converged());
    assert_eq!(
        standardized.deviance.to_bits(),
        as_given.deviance.to_bits(),
        "standardized {} vs as given {}",
        standardized.deviance,
        as_given.deviance
    );
}
