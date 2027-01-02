//! The levels of a survey fit read from the ids, the Gaussian reduction at
//! three and four levels and the binomial and Poisson nested rule at three
//! levels on `Groups` and `Layout` built directly, and three- and four-level
//! survey fits end to end.

use super::counts::{count_terms, count_terms_dual, CountWork, LIFT_STEPS};
use super::gaussian::{gaussian_ranef, gaussian_terms, gaussian_terms_at};
use super::levels::{chain, constant_within, DesignError};
use super::sandwich::{information, steps};
use super::tests::{assert_scaling_matches_prescaled, count_terms_at_fit, seeded, H12};
use super::{Groups, KernelMap, KernelTerms, Layout};
use crate::dual::HyperDual;
use crate::fit::common_tests::{
    assert_dev_close, assert_exact, assert_exact_on_scale, assert_no_se, assert_no_se_on_scale,
    assert_within_se_own, inf_plateau_lcg_next, inf_plateau_normal, inf_plateau_poisson, lcg,
};
#[cfg(feature = "formula")]
use crate::formula::{lower, Column, Table};
use crate::scalar::Scalar;
use crate::standardize::ColumnScaling;
use crate::{
    BinomialLink, Data, Family, FitOptions, GroupIds, Grouping, ModelSpec, PoissonLink, Re,
};

/// Rows in classes in schools, class ids unique across schools, in a
/// scrambled row order: `x = [1, x₁]`, `y`, the ids, and the unconditional
/// weights of rows, classes and schools, unequal, non-integer and constant
/// within their units.
#[derive(Clone)]
struct Three {
    x: Vec<f64>,
    y: Vec<f64>,
    school: Vec<u32>,
    class: Vec<u32>,
    w: [Vec<f64>; 3],
    n: usize,
}

/// `schools` schools of 3 classes of `per` rows, `y = 2 + 0.5x₁` plus a
/// random intercept and slope per school and per class and a unit residual.
fn three(schools: u32, per: usize, seed: u64) -> Three {
    let mut st = seed;
    let mut draw = || lcg(&mut st);
    let mut gen = Three {
        x: vec![],
        y: vec![],
        school: vec![],
        class: vec![],
        w: [vec![], vec![], vec![]],
        n: 0,
    };
    for s in 0..schools {
        let (u0, u1) = (draw() + draw() + draw(), 0.4 * (draw() + draw() + draw()));
        let w3 = 3.0 + draw();
        for c in 0..3 {
            let (v0, v1) = (0.7 * (draw() + draw()), 0.6 * (draw() + draw()));
            let w2 = w3 * (1.5 + 0.5 * draw());
            for _ in 0..per {
                let x1 = 1.5 * (draw() + draw() + draw());
                let e = draw() + draw() + draw();
                gen.x.extend([1.0, x1]);
                gen.y.push(2.0 + 0.5 * x1 + u0 + u1 * x1 + v0 + v1 * x1 + e);
                gen.school.push(s);
                gen.class.push(3 * s + c);
                gen.w[0].push(w2 * (1.5 + 0.5 * draw()));
                gen.w[1].push(w2);
                gen.w[2].push(w3);
            }
        }
    }
    scramble(gen)
}

/// The rows of `gen` in a scrambled order: row `7i mod n` comes `i`-th.
fn scramble(gen: Three) -> Three {
    let n = gen.y.len();
    assert_ne!(n % 7, 0, "the scramble needs n coprime to 7");
    let mut t = Three {
        x: vec![],
        y: vec![],
        school: vec![],
        class: vec![],
        w: [vec![], vec![], vec![]],
        n: 0,
    };
    for i in (0..n).map(|i| (7 * i) % n) {
        t.push(&gen, i, gen.school[i], gen.class[i]);
    }
    t
}

impl Three {
    /// Appends row `i` of `from` with the ids `school` and `class`.
    fn push(&mut self, from: &Three, i: usize, school: u32, class: u32) {
        self.x.extend_from_slice(&from.x[2 * i..2 * i + 2]);
        self.y.push(from.y[i]);
        self.school.push(school);
        self.class.push(class);
        for (w, f) in self.w.iter_mut().zip(&from.w) {
            w.push(f[i]);
        }
        self.n += 1;
    }

    fn data<'a>(&'a self, ids: &'a GroupIds) -> Data<'a> {
        Data::new(&self.x, &self.y, self.n, 2).ids(ids)
    }
}

/// `y ~ 1 + x₁` with random intercepts on schools and classes and a slope on
/// `x₁` at the levels asked for; `school_first` makes the school the primary
/// grouping. The classes enter as a crossed grouping: with labels unique
/// across schools that is the nested model.
fn model(
    t: &Three,
    school_first: bool,
    slope_class: bool,
    slope_school: bool,
) -> (ModelSpec, GroupIds) {
    let slope = |on: bool| if on { vec![1] } else { vec![] };
    let (first, second, s1, s2) = if school_first {
        (&t.school, &t.class, slope_school, slope_class)
    } else {
        (&t.class, &t.school, slope_class, slope_school)
    };
    let re = Re::intercept()
        .slopes(slope(s1))
        .extra(Grouping::crossed().slopes(slope(s2)));
    (
        ModelSpec::mixed(Family::Gaussian, re),
        GroupIds::new(first.clone()).extra(second.clone()),
    )
}

/// The groups and layout of `t` on `spec` and `ids`, on the design as given.
fn pieces(t: &Three, spec: &ModelSpec, ids: &GroupIds) -> (Groups, Layout) {
    let data = t.data(ids).survey_weights(&t.w);
    (
        Groups::new(&data, spec, ColumnScaling::IDENTITY),
        Layout::new(spec, ids),
    )
}

/// The terms of `t` at `theta` (every block, the caller's units), `beta` and
/// `sigma2`, one per school.
fn terms(
    t: &Three,
    spec: &ModelSpec,
    ids: &GroupIds,
    theta: &[f64],
    beta: &[f64],
    s2: f64,
) -> Vec<f64> {
    let (g, lay) = pieces(t, spec, ids);
    let mut out = vec![0.0; g.n_groups()];
    gaussian_terms_at(&g, &lay.lambda(theta), beta, s2, &mut out);
    out
}

/// The column-major vech of the lower Cholesky factor of the `q × q` `v`
/// (row-major, `q ≤ 2`) divided by `s`.
fn chol_vech(v: &[f64], s: f64) -> Vec<f64> {
    let l00 = (v[0] / s).sqrt();
    if v.len() == 1 {
        return vec![l00];
    }
    let l10 = v[2] / s / l00;
    vec![l00, l10, (v[3] / s - l10 * l10).sqrt()]
}

/// A θ with slopes at both levels: the school's block, then the class's.
const THETA: [f64; 6] = [0.9, 0.2, 0.4, 0.7, -0.1, 0.3];
const BETA: [f64; 2] = [1.8, 0.45];
const SIGMA2: f64 = 1.3;

#[test]
fn chain_orders_by_count_and_padded_ids() {
    let t = three(5, 4, 1);
    let (_, ids) = model(&t, true, false, false);
    assert_eq!(chain(&ids, 2, t.n), Ok(vec![1, 0]));
    let (_, ids) = model(&t, false, false, false);
    assert_eq!(chain(&ids, 2, t.n), Ok(vec![0, 1]));
    // A declared nest: the class ids are `school·4 + within`, so slot 3 of
    // every school is empty and `max + 1` is 20, not 15.
    let padded = t
        .school
        .iter()
        .zip(&t.class)
        .map(|(&s, &c)| 4 * s + c % 3)
        .collect();
    let ids = GroupIds::new(t.school.clone()).extra(padded);
    assert_eq!(chain(&ids, 2, t.n), Ok(vec![1, 0]));
}

#[test]
fn chain_refuses_crossed_and_equal() {
    // Five groups of 12 rows against three that cut across them.
    let n = 60;
    let ids = GroupIds::new((0..n as u32).map(|i| i / 12).collect())
        .extra((0..n as u32).map(|i| i % 3).collect());
    assert_eq!(
        chain(&ids, 2, n),
        Err(DesignError::NotNested {
            child: 0,
            parent: 1,
            level: 0,
            parents: (0, 1),
            rows: (0, 1),
        })
    );
    // One padded child slot per parent: five units each, though the
    // child's `max + 1` is 13.
    let ids = GroupIds::new((0..n as u32).map(|i| i / 12).collect())
        .extra((0..n as u32).map(|i| 3 * (i / 12)).collect());
    assert_eq!(
        chain(&ids, 2, n),
        Err(DesignError::SameGrouping { a: 0, b: 1 })
    );
}

/// Check 1 at three levels (EXACT: the same closed form through other code):
/// at unit weights and the θ of the ordinary ML fit, the survey `−2ℓ` is the
/// fit's `−2·loglik`, and β̂(θ̂) and σ̂²(θ̂) are its estimates.
#[test]
fn gaussian3_unit_weights_match_ml_deviance() {
    let mut t = three(8, 8, 3);
    t.w = [vec![1.0; t.n], vec![1.0; t.n], vec![1.0; t.n]];
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    for (slope_class, slope_school) in [(false, false), (true, false), (false, true)] {
        let what = format!("class slope {slope_class}, school slope {slope_school}");
        let (spec, ids) = model(&t, true, slope_class, slope_school);
        let ml = crate::fit(&t.data(&ids), &spec, &opts).unwrap();
        assert!(ml.converged() && !ml.singular(), "{what}: the ML fit");
        let s2 = ml.dispersion();
        let theta = [chol_vech(&ml.varcorr(0), s2), chol_vech(&ml.varcorr(1), s2)].concat();
        let (g, lay) = pieces(&t, &spec, &ids);
        let prof = gaussian_terms(&g, &lay, &theta);
        let mut out = vec![0.0; g.n_groups()];
        gaussian_terms_at(&g, &lay.lambda(&theta), &prof.beta, prof.sigma2, &mut out);
        let sum: f64 = out.iter().sum();
        let want = -2.0 * ml.loglik();
        assert_exact(
            &[prof.neg2ll, -2.0 * sum],
            &[want, want],
            1.0,
            &format!("{what}: -2ℓ"),
        );
        assert_exact(&prof.beta, ml.beta(), 1.0, &format!("{what}: β̂(θ̂)"));
        assert_exact(&[prof.sigma2], &[s2], 1.0, &format!("{what}: σ̂²(θ̂)"));
    }
}

/// Check 3's pairs: a row, a class and a school of `t` whose conditional
/// weight is 2, each with `t` where that unit is given twice.
fn duplicated(t: &Three) -> [(&'static str, Three, Three); 3] {
    let next_class = t.class.iter().max().unwrap() + 1;
    // a_i = 2: the row's own weight doubles.
    let i0 = 7;
    let mut row_weighted = t.clone();
    row_weighted.w[0][i0] *= 2.0;
    let mut row_twice = t.clone();
    row_twice.push(t, i0, t.school[i0], t.class[i0]);
    // b_j = 2: the class's weight doubles, and its rows' with it.
    let c0 = t.class[3];
    let mut class_weighted = t.clone();
    let mut class_twice = t.clone();
    for i in (0..t.n).filter(|&i| t.class[i] == c0) {
        class_weighted.w[0][i] *= 2.0;
        class_weighted.w[1][i] *= 2.0;
        class_twice.push(t, i, t.school[i], next_class);
    }
    // c_k = 2: every weight of the school doubles.
    let s0 = t.school[5];
    let next_school = t.school.iter().max().unwrap() + 1;
    let mut school_weighted = t.clone();
    let mut school_twice = t.clone();
    for i in (0..t.n).filter(|&i| t.school[i] == s0) {
        for w in &mut school_weighted.w {
            w[i] *= 2.0;
        }
        school_twice.push(t, i, next_school, next_class + t.class[i]);
    }
    [
        ("a_i = 2", row_weighted, row_twice),
        ("b_j = 2", class_weighted, class_twice),
        ("c_k = 2", school_weighted, school_twice),
    ]
}

/// Check 3 at three levels, Gaussian (EXACT): a row, a class or a school
/// whose conditional weight is 2 gives the objective that unit given twice.
#[test]
fn gaussian3_duplication() {
    let sum = |t: &Three| -> f64 {
        let (spec, ids) = model(t, true, true, true);
        terms(t, &spec, &ids, &THETA, &BETA, SIGMA2).iter().sum()
    };
    for (what, weighted, twice) in duplicated(&three(5, 4, 5)) {
        assert_exact(&[sum(&weighted)], &[sum(&twice)], 1.0, what);
    }
}

/// Check 4 at fixed parameters (EXACT): all three weight columns times 3
/// multiply every school's term by 3.
#[test]
fn gaussian3_scaling_fixed_parameters() {
    let t = three(5, 4, 5);
    let (spec, ids) = model(&t, true, true, true);
    let mut times3 = t.clone();
    for w in times3.w.iter_mut().flatten() {
        *w *= 3.0;
    }
    let one = terms(&t, &spec, &ids, &THETA, &BETA, SIGMA2);
    let three_times: Vec<f64> = one.iter().map(|v| 3.0 * v).collect();
    let got = terms(&times3, &spec, &ids, &THETA, &BETA, SIGMA2);
    assert_exact(&got, &three_times, 1.0, "T_k");
}

/// The modes of the loop against the nested closed form, formed densely
/// (EXACT on each level's largest mode): `û_k = Λ3 M_k⁻¹ Λ3ᵀ g`, `g = Σ_j
/// b_j Z3_jᵀ P_j e_j`, `M_k = I + Λ3ᵀ(Σ_j b_j Z3_jᵀ P_j Z3_j)Λ3`, with
/// `P_j = A_j − A_jZ2_jΛ2 M_j⁻¹ Λ2ᵀZ2_jᵀA_j`, then
/// `v̂_j = Λ2 M_j⁻¹ Λ2ᵀZ2_jᵀA_j(e_j − Z3_jû_k)`.
#[test]
fn gaussian3_modes_match_closed_form() {
    use faer::linalg::solvers::Solve;
    use faer::{Mat, Scale};
    let t = three(4, 4, 9);
    let (spec, ids) = model(&t, true, true, true);
    let (g, lay) = pieces(&t, &spec, &ids);
    let modes = gaussian_ranef(&g, &lay, &THETA, &BETA);
    let (classes, schools) = (&g.levels[0], &g.levels[1]);
    assert_eq!((classes.grouping, schools.grouping), (1, 0));
    let lam = lay.lambda(&THETA);
    let l3 = Mat::<f64>::from_fn(2, 2, |r, c| lam[r * 2 + c]);
    let l2 = Mat::<f64>::from_fn(2, 2, |r, c| lam[4 + r * 2 + c]);
    let inv = |m: &Mat<f64>| m.partial_piv_lu().solve(Mat::<f64>::identity(2, 2));
    let at3 = classes.id.len() * 2;
    let mut want = vec![f64::NAN; modes.len()];
    for (k, &school) in schools.id.iter().enumerate() {
        let mut cls: Vec<u32> = (0..t.n)
            .filter(|&i| t.school[i] == school)
            .map(|i| t.class[i])
            .collect();
        cls.sort_unstable();
        cls.dedup();
        let (mut gv, mut h) = (Mat::<f64>::zeros(2, 1), Mat::<f64>::zeros(2, 2));
        let mut per_class = Vec::new();
        for &cl in &cls {
            let rows: Vec<usize> = (0..t.n).filter(|&i| t.class[i] == cl).collect();
            let nj = rows.len();
            let z = Mat::<f64>::from_fn(nj, 2, |r, c| t.x[rows[r] * 2 + c]);
            let a = Mat::<f64>::from_fn(nj, nj, |r, c| {
                if r == c {
                    t.w[0][rows[r]] / t.w[1][rows[r]]
                } else {
                    0.0
                }
            });
            let b = t.w[1][rows[0]] / t.w[2][rows[0]];
            let e = Mat::<f64>::from_fn(nj, 1, |r, _| {
                t.y[rows[r]] - BETA[0] - BETA[1] * t.x[rows[r] * 2 + 1]
            });
            let mj = l2.transpose() * z.transpose() * &a * &z * &l2 + Mat::<f64>::identity(2, 2);
            let mj_inv = inv(&mj);
            let p = &a - &a * &z * &l2 * &mj_inv * l2.transpose() * z.transpose() * &a;
            gv += (z.transpose() * &p * &e) * Scale(b);
            h += (z.transpose() * &p * &z) * Scale(b);
            per_class.push((cl, z, a, e, mj_inv));
        }
        let mk = l3.transpose() * &h * &l3 + Mat::<f64>::identity(2, 2);
        let u = &l3 * inv(&mk) * l3.transpose() * &gv;
        want[at3 + 2 * k] = u[(0, 0)];
        want[at3 + 2 * k + 1] = u[(1, 0)];
        for (cl, z, a, e, mj_inv) in per_class {
            let v = &l2 * &mj_inv * l2.transpose() * z.transpose() * &a * (&e - &z * &u);
            let j = classes.id.iter().position(|&id| id == cl).unwrap();
            want[2 * j] = v[(0, 0)];
            want[2 * j + 1] = v[(1, 0)];
        }
    }
    let largest = |m: &[f64]| m.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
    let scale: Vec<f64> = (0..modes.len())
        .map(|i| largest(if i < at3 { &want[..at3] } else { &want[at3..] }))
        .collect();
    assert_exact_on_scale(&modes, &want, &scale, "the modes");
}

/// The terms on a dual scalar with no seeded lanes are the `f64` terms, bit
/// for bit: the two run the same expressions.
#[test]
fn gaussian3_terms_are_generic() {
    type H = HyperDual<4, 10>;
    let t = three(5, 4, 5);
    let (spec, ids) = model(&t, true, true, true);
    let (g, lay) = pieces(&t, &spec, &ids);
    let lam = lay.lambda(&THETA);
    let mut want = vec![0.0; g.n_groups()];
    gaussian_terms_at(&g, &lam, &BETA, SIGMA2, &mut want);
    let lift = |v: &[f64]| v.iter().map(|&x| H::from_f64(x)).collect::<Vec<H>>();
    let mut got = vec![H::from_f64(0.0); g.n_groups()];
    gaussian_terms_at(&g, &lift(&lam), &lift(&BETA), H::from_f64(SIGMA2), &mut got);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    let got: Vec<f64> = got.iter().map(|h| h.v).collect();
    assert_eq!(bits(&got), bits(&want));
}

/// The ordinary ML fit of `t` on `spec` and `ids`, without survey weights.
fn ml(t: &Three, spec: &ModelSpec, ids: &GroupIds) -> crate::Fit {
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    let fit = crate::fit(&t.data(ids), spec, &opts).unwrap();
    assert!(fit.converged() && !fit.singular(), "the ML fit");
    fit
}

/// The survey fit of `t` on `spec` and `ids` with its weights.
fn survey(t: &Three, spec: &ModelSpec, ids: &GroupIds) -> crate::Fit {
    let fit = crate::fit(
        &t.data(ids).survey_weights(&t.w),
        spec,
        &FitOptions::default(),
    )
    .unwrap();
    assert!(fit.converged(), "the survey fit");
    fit
}

/// `t` with every weight 1.
fn unit(mut t: Three) -> Three {
    t.w = [vec![1.0; t.n], vec![1.0; t.n], vec![1.0; t.n]];
    t
}

/// Check 1 at three levels, the fit: at unit weights the survey fit is the
/// ordinary ML fit (SEARCH, glmm against glmm), deviance in the DEVIANCE
/// band, β within its share of the ML fit's SE, the variances within 1e-3.
#[test]
fn gaussian3_unit_weights_equal_ml_fit() {
    let t = unit(three(12, 6, 21));
    for (slope_class, slope_school) in [(false, false), (true, false)] {
        let what = format!("class slope {slope_class}, school slope {slope_school}");
        let (spec, ids) = model(&t, true, slope_class, slope_school);
        let ml = ml(&t, &spec, &ids);
        let fit = survey(&t, &spec, &ids);
        assert_dev_close(
            fit.deviance(),
            -2.0 * ml.loglik(),
            &format!("{what}: deviance"),
        );
        assert_within_se_own(fit.beta(), ml.beta(), ml.se(), &format!("{what}: β"));
        for g in 0..2 {
            assert_no_se(
                &fit.varcorr(g),
                &ml.varcorr(g),
                &format!("{what}: varcorr({g})"),
            );
        }
    }
}

/// The table of `t` for the formula frontend: `y`, `x`, the school, and the
/// class labelled within its school (`0..3`, repeated across schools).
#[cfg(feature = "formula")]
fn table(t: &Three) -> Table {
    let labels = |v: Vec<u32>| v.iter().map(|l| l.to_string()).collect::<Vec<String>>();
    Table {
        n: t.n,
        columns: vec![
            ("y".into(), Column::Numeric(t.y.clone())),
            (
                "x".into(),
                Column::Numeric((0..t.n).map(|i| t.x[2 * i + 1]).collect()),
            ),
            (
                "school".into(),
                Column::factor_from_labels(&labels(t.school.clone())),
            ),
            (
                "class".into(),
                Column::factor_from_labels(&labels(t.class.iter().map(|c| c % 3).collect())),
            ),
        ],
    }
}

/// The levels come from the ids, not the spelling: the school first or the
/// class first, as crossed groupings with labels unique across schools, and
/// the declared nest `(1 | school/class)`, give one fit. Each is its own
/// search in its own θ order, so glmm against glmm: deviance in the DEVIANCE
/// band, β in SEARCH.
#[cfg(feature = "formula")]
#[test]
fn gaussian3_spellings_give_one_fit() {
    let t = three(12, 6, 22);
    let (spec, ids) = model(&t, true, false, false);
    let want = survey(&t, &spec, &ids);
    let (spec, ids) = model(&t, false, false, false);
    let class_first = survey(&t, &spec, &ids);
    let mut lo = lower("y ~ x + (1 | school/class)", &table(&t), Family::Gaussian).unwrap();
    lo.survey = Some(t.w.to_vec());
    let nested = crate::fit(&lo.data(), lo.spec(), &FitOptions::default()).unwrap();
    assert!(nested.converged());
    for (fit, what) in [(&class_first, "class first"), (&nested, "school/class")] {
        assert_dev_close(
            fit.deviance(),
            want.deviance(),
            &format!("{what}: deviance"),
        );
        assert_within_se_own(fit.beta(), want.beta(), want.se(), &format!("{what}: β"));
    }
    assert_eq!(class_first.survey().unwrap().levels(), [0, 1]);
    assert_eq!(nested.survey().unwrap().levels(), [1, 0]);
}

/// Check 4, the fit: all weights times 3 leave the estimates (SEARCH, glmm
/// against glmm) and give `ℓ̂/3` (DEVIANCE, half band for a log-likelihood).
#[test]
fn gaussian3_scaling_leaves_estimates() {
    let t = three(12, 6, 23);
    let (spec, ids) = model(&t, true, true, false);
    let one = survey(&t, &spec, &ids);
    let mut times3 = t.clone();
    for w in times3.w.iter_mut().flatten() {
        *w *= 3.0;
    }
    let three_times = survey(&times3, &spec, &ids);
    assert_within_se_own(three_times.beta(), one.beta(), one.se(), "β");
    assert_dev_close(2.0 * three_times.loglik() / 3.0, 2.0 * one.loglik(), "ℓ̂/3");
}

/// The scaling of the row weights within each class, at three levels:
/// Gaussian with a class slope, and binomial.
#[test]
fn survey3_scaling_matches_prescaled() {
    let t = three(12, 6, 23);
    let (spec, ids) = model(&t, true, true, false);
    assert_scaling_matches_prescaled(t.data(&ids), &spec, &t.w, &t.class, "Gaussian");
    let t = three_counts(binomial(), 15, 6, 44);
    let (spec, ids) = count_model(&t, binomial(), false, false);
    assert_scaling_matches_prescaled(t.data(&ids), &spec, &t.w, &t.class, "binomial");
}

/// Check 6, Gaussian: the exact hyper-dual pass against finite differences
/// (SEARCH with no SE) on a three-level fit with a slope at level 2.
#[test]
fn gaussian3_exact_pass_matches_fd() {
    let t = three(12, 6, 24);
    let (spec, ids) = model(&t, true, true, false);
    let d = t.data(&ids).survey_weights(&t.w);
    let pc = super::tests::pieces(&d, &spec, 1);
    super::tests::assert_exact_matches_fd(
        &pc,
        Family::Gaussian,
        1,
        "(1 | school) + (1 + x | class)",
    );
}

/// On `(1 | school/class)` at unit weights the survey fit lays out `ranef`
/// as the ordinary ML fit does (padded nested slots included), with its
/// values within 1e-3 of the block's largest (SEARCH with no SE).
#[cfg(feature = "formula")]
#[test]
fn gaussian3_ranef_layout_matches_ordinary_fit() {
    let t = unit(three(12, 6, 25));
    let mut lo = lower("y ~ x + (1 | school/class)", &table(&t), Family::Gaussian).unwrap();
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    let ml = crate::fit(&lo.data(), lo.spec(), &opts).unwrap();
    lo.survey = Some(t.w.to_vec());
    let fit = crate::fit(&lo.data(), lo.spec(), &FitOptions::default()).unwrap();
    assert!(ml.converged() && fit.converged());
    assert_eq!(fit.ranef_levels(), ml.ranef_levels());
    for g in 0..2 {
        let want = ml.ranef(g);
        let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert_no_se_on_scale(
            fit.ranef(g),
            want,
            &vec![scale; want.len()],
            &format!("ranef({g})"),
        );
    }
}

/// The text of the survey fit's refusal of `t` on `spec` and `ids`, with
/// weight vectors `w`.
fn refusal_text(t: &Three, spec: &ModelSpec, ids: &GroupIds, w: &[Vec<f64>]) -> String {
    match crate::fit(&t.data(ids).survey_weights(w), spec, &FitOptions::default()) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("the fit was not refused"),
    }
}

/// Check 7, the refusals of a three-level design.
#[test]
fn refuses_three_level_design_errors() {
    let t = three(5, 4, 1);
    let (spec, ids) = model(&t, true, false, false);
    assert_eq!(
        refusal_text(&t, &spec, &ids, &t.w[..2]),
        "survey_weights has 2 columns, so the model needs 1 nested grouping factor; it has 2"
    );
    // A grouping that cuts across the schools.
    let crossed = GroupIds::new(t.school.clone()).extra((0..t.n as u32).map(|i| i % 7).collect());
    let text = refusal_text(&t, &spec, &crossed, &t.w);
    assert!(
        text.starts_with(
            "survey_weights need nested grouping factors: grouping 1 is not nested in grouping 0"
        ),
        "{text}"
    );
    // The same partition under other ids.
    let same = GroupIds::new(t.school.clone()).extra(t.school.iter().map(|s| 2 * s + 1).collect());
    assert_eq!(
        refusal_text(&t, &spec, &same, &t.w),
        "survey_weights need grouping factors that group the rows differently; groupings 0 and 1 \
         group them the same way"
    );
    // A level-3 weight that differs within its school.
    let mut bad = t.clone();
    let i = (1..t.n).find(|&i| t.school[i] == t.school[0]).unwrap();
    bad.w[2][i] *= 1.5;
    let text = refusal_text(&bad, &spec, &ids, &bad.w);
    assert!(
        text.starts_with(&format!(
            "survey_weights level3 must be the same on every row of a group (group {}: ",
            t.school[0]
        )),
        "{text}"
    );
    // One school: every row in school 0, the classes as they are.
    let one = GroupIds::new(vec![0; t.n]).extra(t.class.clone());
    let mut flat = t.clone();
    flat.w[2] = vec![4.0; t.n];
    flat.w[1] = (0..t.n).map(|i| 4.0 * t.w[1][i] / t.w[2][i]).collect();
    flat.w[0] = (0..t.n).map(|i| 4.0 * t.w[0][i] / t.w[2][i]).collect();
    assert_eq!(
        refusal_text(&flat, &spec, &one, &flat.w),
        "survey weights need at least two groups"
    );
    // A short extra id vector is refused, not a panic in the chain.
    let short = GroupIds::new(t.school.clone()).extra(t.class[..t.n - 1].to_vec());
    assert!(crate::fit(
        &t.data(&short).survey_weights(&t.w),
        &spec,
        &FitOptions::default()
    )
    .is_err());
}

/// What a three-level fit reports about its design: the units of each
/// grouping in declaration order, the grouping of each level, and the
/// per-grouping parameter names.
#[test]
fn three_level_survey_info() {
    let t = three(12, 6, 26);
    let (spec, ids) = model(&t, true, false, false);
    let fit = survey(&t, &spec, &ids);
    let info = fit.survey().unwrap();
    assert_eq!(info.n_groups(), [12, 36]);
    assert_eq!(info.levels(), [1, 0]);
    assert_eq!(
        info.names(),
        ["beta[0]", "beta[1]", "cov[0][0,0]", "cov[1][0,0]", "sigma2"]
    );
    assert_eq!(fit.ranef_levels(), [12, 36]);
    assert!(fit.fitted().iter().all(|v| v.is_finite()));
}

fn binomial() -> Family {
    Family::Binomial {
        link: BinomialLink::Logit,
    }
}

fn poisson() -> Family {
    Family::Poisson {
        link: PoissonLink::Log,
    }
}

/// `schools` schools of 3 classes of `per` rows laid out as [`three`] lays
/// them out, with a count response. Binomial: `η = −0.2 + 0.5x₁ + u + v`,
/// school SD 0.8, class SD 0.5, a 0/1 `y`. Poisson:
/// `η = 0.3 + 0.3x₁ + u + v + v₁x₁`, SDs 0.5, 0.4 and 0.2.
fn three_counts(family: Family, schools: u32, per: usize, seed: u64) -> Three {
    let mut st = seed;
    let mut gen = Three {
        x: vec![],
        y: vec![],
        school: vec![],
        class: vec![],
        w: [vec![], vec![], vec![]],
        n: 0,
    };
    for s in 0..schools {
        let u = inf_plateau_normal(&mut st);
        let w3 = 3.0 + lcg(&mut st);
        for c in 0..3 {
            let (v0, v1) = (inf_plateau_normal(&mut st), inf_plateau_normal(&mut st));
            let w2 = w3 * (1.5 + 0.5 * lcg(&mut st));
            for _ in 0..per {
                let x1 = inf_plateau_normal(&mut st);
                let y = if family == binomial() {
                    let eta = -0.2 + 0.5 * x1 + 0.8 * u + 0.5 * v0;
                    let mu = 1.0 / (1.0 + (-eta).exp());
                    f64::from(u8::from(inf_plateau_lcg_next(&mut st) < mu))
                } else {
                    let eta = 0.3 + 0.3 * x1 + 0.5 * u + 0.4 * v0 + 0.2 * v1 * x1;
                    inf_plateau_poisson(&mut st, eta.exp())
                };
                gen.x.extend([1.0, x1]);
                gen.y.push(y);
                gen.school.push(s);
                gen.class.push(3 * s + c);
                gen.w[0].push(w2 * (1.5 + 0.5 * lcg(&mut st)));
                gen.w[1].push(w2);
                gen.w[2].push(w3);
            }
        }
    }
    scramble(gen)
}

/// [`model`] with the school first on `family`.
fn count_model(
    t: &Three,
    family: Family,
    slope_class: bool,
    slope_school: bool,
) -> (ModelSpec, GroupIds) {
    let (mut spec, ids) = model(t, true, slope_class, slope_school);
    spec.family = family;
    (spec, ids)
}

/// The count terms of `t` at `theta` (the school's block first, the
/// caller's units) and `beta` at `nagq` nodes, one per school, with the
/// modes and the groups they are laid out on.
fn count_at(
    t: &Three,
    spec: &ModelSpec,
    ids: &GroupIds,
    theta: &[f64],
    beta: &[f64],
    nagq: u8,
) -> (Vec<f64>, Vec<f64>, Groups) {
    let (g, lay) = pieces(t, spec, ids);
    let (mut modes, mut out) = (vec![0.0; g.n_modes()], vec![0.0; g.n_groups()]);
    assert!(count_terms(
        &g,
        &mut CountWork::new(&g, &lay, spec.family, nagq),
        &lay.lambda(theta),
        beta,
        &mut modes,
        &mut out
    ));
    (out, modes, g)
}

/// `t` with every weight times `gamma`.
fn scaled(t: &Three, gamma: f64) -> Three {
    let mut s = t.clone();
    for w in s.w.iter_mut().flatten() {
        *w *= gamma;
    }
    s
}

/// Check 2: at unit weights and one node, `−2 Σ_k T_k` at the ordinary
/// Laplace fit's estimates is that fit's `−2·loglik`. Both sides solve the
/// modes, so the DEVIANCE band, two-sided.
#[test]
fn counts3_unit_weights_match_laplace() {
    for (family, slope_class) in [(binomial(), false), (poisson(), false), (poisson(), true)] {
        let what = format!("{}, class slope {slope_class}", family.words());
        let t = unit(three_counts(family, 15, 6, 48));
        let (spec, ids) = count_model(&t, family, slope_class, false);
        let fit = crate::fit(&t.data(&ids), &spec, &FitOptions::default()).unwrap();
        assert!(fit.converged(), "{what}: the fit");
        let sum = count_terms_at_fit(&t.data(&ids).survey_weights(&t.w), &spec, &fit, 1);
        assert_dev_close(
            -2.0 * sum,
            -2.0 * fit.loglik(),
            &format!("{what}: -2 Σ T_k"),
        );
    }
}

/// At one node, `T_k = c_k[h(ŝ, t̂) − ½ ln H_s − ½ Σ_j b_j ln H_j]`, formed
/// here at the returned modes on a Poisson model with intercepts at both
/// levels: `H_j = 1 + σ₂²Σ_i a_iμ_i`, `C_j = σ₂σ₃Σ_i a_iμ_i`,
/// `H_s = 1 + Σ_j b_j(σ₃²Σ_i a_iμ_i − C_j²/H_j)` (EXACT, the same modes).
#[test]
fn counts3_nagq1_is_nested_laplace() {
    let t = three_counts(poisson(), 6, 5, 31);
    let (spec, ids) = count_model(&t, poisson(), false, false);
    let (s3, s2, beta) = (0.6, 0.45, [0.3, 0.3]);
    let (out, modes, g) = count_at(&t, &spec, &ids, &[s3, s2], &beta, 1);
    let (classes, schools) = (&g.levels[0], &g.levels[1]);
    let ln_fact = |y: f64| (2..=y as u64).map(|k| (k as f64).ln()).sum::<f64>();
    let mut want = vec![0.0; schools.id.len()];
    for (k, &school) in schools.id.iter().enumerate() {
        let s = modes[classes.id.len() + k];
        let (mut h, mut hs, mut ld, mut c) = (-0.5 * s * s, 1.0, 0.0, 0.0);
        for (j, &class) in classes.id.iter().enumerate() {
            let rows: Vec<usize> = (0..t.n).filter(|&i| t.class[i] == class).collect();
            if t.school[rows[0]] != school {
                continue;
            }
            let tj = modes[j];
            let (mut lj, mut av) = (-0.5 * tj * tj, 0.0);
            for &i in &rows {
                let a = t.w[0][i] / t.w[1][i];
                let eta = beta[0] + beta[1] * t.x[2 * i + 1] + s3 * s + s2 * tj;
                lj += a * (t.y[i] * eta - eta.exp() - ln_fact(t.y[i]));
                av += a * eta.exp();
            }
            let b = t.w[1][rows[0]] / t.w[2][rows[0]];
            c = t.w[2][rows[0]];
            let (hj, cj) = (1.0 + s2 * s2 * av, s2 * s3 * av);
            h += b * lj;
            hs += b * (s3 * s3 * av - cj * cj / hj);
            ld += b * hj.ln();
        }
        want[k] = c * (h - 0.5 * hs.ln() - 0.5 * ld);
    }
    assert_exact(&out, &want, 1.0, "T_k");
}

/// `ln ∫ exp(f(z)) dz` over `[−12, 12]` by the trapezoid rule on 601 points,
/// summed as a log-sum-exp.
fn ln_trapezoid(f: impl Fn(f64) -> f64) -> f64 {
    let m = 601;
    let h = 24.0 / (m - 1) as f64;
    let logs: Vec<f64> = (0..m)
        .map(|i| {
            let end = if i == 0 || i == m - 1 { 0.5 } else { 1.0 };
            f(-12.0 + i as f64 * h) + (end * h).ln()
        })
        .collect();
    let top = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    top + logs.iter().map(|l| (l - top).exp()).sum::<f64>().ln()
}

/// Two schools of two classes of three rows, unequal weights at every
/// level, intercepts at both levels: each `T_k` at 25 nodes
/// (`consts::MAX_NAGQ`) against `c_k ln ∫ φ(s) Π_j [∫ φ(t) Π_i
/// f(y_i | η_i)^{a_i} dt]^{b_j} ds`, both integrals on the standardized
/// effects by the trapezoid rule ([`ln_trapezoid`]).
#[test]
fn counts3_matches_brute_force() {
    let x1 = [
        0.3, -0.8, 1.2, 0.1, -0.4, 0.9, 0.5, -1.1, 0.2, 0.7, -0.3, 1.4,
    ];
    let (w3, b, a) = (
        [2.0, 3.5],
        [1.5, 1.2, 1.8, 1.3],
        [1.0, 3.0, 0.5, 2.0, 1.5, 1.0, 2.5, 0.7, 1.2, 1.0, 2.0, 0.8],
    );
    let ln_phi = |z: f64| -0.5 * (std::f64::consts::TAU.ln() + z * z);
    let ln_fact = |y: f64| (2..=y as u64).map(|k| (k as f64).ln()).sum::<f64>();
    for (family, y) in [
        (
            binomial(),
            [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        ),
        (
            poisson(),
            [2.0, 0.0, 5.0, 1.0, 3.0, 0.0, 1.0, 2.0, 0.0, 4.0, 1.0, 2.0],
        ),
    ] {
        let mut t = Three {
            x: x1.iter().flat_map(|&v| [1.0, v]).collect(),
            y: y.to_vec(),
            school: (0..12).map(|i| i / 6).collect(),
            class: (0..12).map(|i| i / 3).collect(),
            w: [vec![], vec![], vec![]],
            n: 12,
        };
        for i in 0..12 {
            let w2 = b[i / 3] * w3[i / 6];
            t.w[0].push(a[i] * w2);
            t.w[1].push(w2);
            t.w[2].push(w3[i / 6]);
        }
        let (spec, ids) = count_model(&t, family, false, false);
        let (s3, s2, beta) = (0.8, 0.6, [0.2, 0.4]);
        let out = count_at(&t, &spec, &ids, &[s3, s2], &beta, crate::consts::MAX_NAGQ).0;
        let ln_f = |i: usize, eta: f64| {
            if family == binomial() {
                let z = (1.0 - 2.0 * y[i]) * eta;
                -(z.max(0.0) + (-z.abs()).exp().ln_1p())
            } else {
                y[i] * eta - eta.exp() - ln_fact(y[i])
            }
        };
        for (k, &got) in out.iter().enumerate() {
            let inner = |j: usize, s: f64| {
                ln_trapezoid(|tt| {
                    ln_phi(tt)
                        + (3 * j..3 * j + 3)
                            .map(|i| a[i] * ln_f(i, beta[0] + beta[1] * x1[i] + s3 * s + s2 * tt))
                            .sum::<f64>()
                })
            };
            let brute = w3[k]
                * ln_trapezoid(|s| {
                    ln_phi(s) + (2 * k..2 * k + 2).map(|j| b[j] * inner(j, s)).sum::<f64>()
                });
            assert_dev_close(
                -2.0 * got,
                -2.0 * brute,
                &format!("{}: -2 T_{k}", family.words()),
            );
        }
    }
}

/// Check 3 at three levels, binomial and Poisson at one and five nodes
/// (DEVIANCE: both sides solve the modes): a row, a class or a school whose
/// conditional weight is 2 gives the objective that unit given twice.
#[test]
fn counts3_duplication() {
    for (family, nagq) in [
        (binomial(), 1),
        (binomial(), 5),
        (poisson(), 1),
        (poisson(), 5),
    ] {
        let sum = |t: &Three| -> f64 {
            let (spec, ids) = count_model(t, family, false, false);
            count_at(t, &spec, &ids, &[0.8, 0.6], &[-0.1, 0.4], nagq)
                .0
                .iter()
                .sum()
        };
        for (what, weighted, twice) in duplicated(&three_counts(family, 5, 4, 41)) {
            assert_dev_close(
                -2.0 * sum(&weighted),
                -2.0 * sum(&twice),
                &format!("{}, nagq {nagq}: {what}", family.words()),
            );
        }
    }
}

/// Check 4 on binomial and Poisson: all weights times 3 multiply every
/// school's term by 3 at fixed parameters (EXACT: the conditional weights
/// and so the modes do not move), and on a binomial fit leave β (SEARCH,
/// glmm against glmm) and give `ℓ̂/3` (DEVIANCE, half band for a
/// log-likelihood).
#[test]
fn counts3_scaling() {
    for (family, nagq) in [(binomial(), 5), (poisson(), 1)] {
        let t = three_counts(family, 5, 4, 43);
        let (spec, ids) = count_model(&t, family, false, false);
        let at = |t: &Three| count_at(t, &spec, &ids, &[0.8, 0.6], &[-0.1, 0.4], nagq).0;
        let three_times: Vec<f64> = at(&t).iter().map(|v| 3.0 * v).collect();
        assert_exact(
            &at(&scaled(&t, 3.0)),
            &three_times,
            1.0,
            &format!("{}: T_k", family.words()),
        );
    }
    let t = three_counts(binomial(), 15, 6, 44);
    let (spec, ids) = count_model(&t, binomial(), false, false);
    let one = survey(&t, &spec, &ids);
    let three_times = survey(&scaled(&t, 3.0), &spec, &ids);
    assert_within_se_own(three_times.beta(), one.beta(), one.se(), "β");
    assert_dev_close(2.0 * three_times.loglik() / 3.0, 2.0 * one.loglik(), "ℓ̂/3");
}

/// Check 6 on binomial and Poisson: the exact hyper-dual pass against finite
/// differences (SEARCH with no SE) on three-level fits.
#[test]
fn counts3_exact_pass_matches_fd() {
    for (family, slope_class, nagq) in [
        (binomial(), false, 1),
        (binomial(), false, 5),
        (poisson(), true, 1),
    ] {
        let t = three_counts(family, 15, 6, 45);
        let (spec, ids) = count_model(&t, family, slope_class, false);
        let d = t.data(&ids).survey_weights(&t.w);
        let pc = super::tests::pieces(&d, &spec, nagq);
        let what = format!("{}, class slope {slope_class}, nagq {nagq}", family.words());
        super::tests::assert_exact_matches_fd(&pc, family, nagq, &what);
    }
}

/// [`count_terms_dual`] at [`LIFT_STEPS`] joint Newton steps against one
/// more: every lane of every `T_k` within rounding (EXACT, on the largest
/// lane of each order).
#[test]
fn counts3_lift_is_exact() {
    for (family, slope_class, nagq) in [(binomial(), false, 5), (poisson(), true, 1)] {
        let t = three_counts(family, 15, 6, 45);
        let (spec, ids) = count_model(&t, family, slope_class, false);
        let d = t.data(&ids).survey_weights(&t.w);
        let pc = super::tests::pieces(&d, &spec, nagq);
        let psi = &pc.psi;
        let (lam, beta, _) = KernelMap::new(psi, &pc.lay, &pc.map)
            .at(psi, &seeded(psi))
            .unwrap();
        let run = |steps: usize| {
            let mut work = CountWork::new(&pc.g, &pc.lay, family, nagq);
            let mut modes = vec![0.0; pc.g.n_modes()];
            let mut out = vec![H12::ZERO; pc.g.n_groups()];
            assert!(count_terms_dual(
                &pc.g, &mut work, &lam, &beta, &mut modes, &mut out, steps
            ));
            out
        };
        let (got, want) = (run(LIFT_STEPS), run(LIFT_STEPS + 1));
        for (order, lanes) in [
            ("first", (|t: &H12| t.d.to_vec()) as fn(&H12) -> Vec<f64>),
            ("second", |t: &H12| t.h.to_vec()),
        ] {
            let g: Vec<f64> = got.iter().flat_map(lanes).collect();
            let w: Vec<f64> = want.iter().flat_map(lanes).collect();
            let top = w.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let what = format!("{}: {order}-order lanes", family.words());
            assert_exact_on_scale(&g, &w, &vec![top; w.len()], &what);
        }
    }
}

/// Check 7, the AGQ cap: `nagq > 1` on a binomial model with a slope at
/// both levels (four random effects) is refused; the same model fits at one
/// node; a Gaussian model is not capped.
#[test]
fn refuses_survey_agq_cap() {
    let opts = |nagq| FitOptions {
        nagq,
        ..FitOptions::default()
    };
    let t = three_counts(binomial(), 8, 5, 47);
    let (spec, ids) = count_model(&t, binomial(), true, true);
    let d = t.data(&ids).survey_weights(&t.w);
    match crate::fit(&d, &spec, &opts(3)) {
        Err(e) => assert_eq!(
            e.to_string(),
            "nagq>1 on a survey-weighted binomial or Poisson model takes at most 3 random \
             effects over all levels; this model has 4"
        ),
        Ok(_) => panic!("the fit was not refused"),
    }
    assert!(crate::fit(&d, &spec, &opts(1)).is_ok());
    let g = three(8, 5, 47);
    let (spec, ids) = model(&g, true, true, true);
    assert!(crate::fit(&g.data(&ids).survey_weights(&g.w), &spec, &opts(13)).is_ok());
}

/// Rows in classes in schools in districts, ids unique in the whole data
/// set, in a scrambled row order: `x = [1, x₁, …]` with `p` columns, `y`,
/// the ids, and the unconditional weights of rows, classes, schools and
/// districts, unequal, non-integer and constant within their units.
#[derive(Clone)]
struct Four {
    x: Vec<f64>,
    y: Vec<f64>,
    p: usize,
    district: Vec<u32>,
    school: Vec<u32>,
    class: Vec<u32>,
    w: [Vec<f64>; 4],
    n: usize,
}

/// `districts` districts of 3 schools of 3 classes of `per` rows, `p ≥ 2`
/// columns of `x`: `y = 2 + 0.5x₁ + 0.1(x₂ + … + x_{p−1})` plus a random
/// intercept per district, school and class, a class slope on `x₁` and a
/// unit residual.
fn four(districts: u32, per: usize, p: usize, seed: u64) -> Four {
    let mut st = seed;
    let mut draw = || lcg(&mut st);
    let empty = Four {
        x: vec![],
        y: vec![],
        p,
        district: vec![],
        school: vec![],
        class: vec![],
        w: Default::default(),
        n: 0,
    };
    let mut gen = empty.clone();
    for d in 0..districts {
        let u = draw() + draw() + draw();
        let w4 = 3.0 + draw();
        for s in 0..3 {
            let k = 3 * d + s;
            let v = 0.8 * (draw() + draw());
            let w3 = w4 * (1.5 + 0.5 * draw());
            for c in 0..3 {
                let (t0, t1) = (0.7 * (draw() + draw()), 0.5 * (draw() + draw()));
                let w2 = w3 * (1.5 + 0.5 * draw());
                for _ in 0..per {
                    let x1 = 1.5 * (draw() + draw() + draw());
                    gen.x.extend([1.0, x1]);
                    let mut mean = 2.0 + 0.5 * x1 + u + v + t0 + t1 * x1;
                    for _ in 2..p {
                        let xk = draw() + draw();
                        gen.x.push(xk);
                        mean += 0.1 * xk;
                    }
                    gen.y.push(mean + draw() + draw() + draw());
                    gen.district.push(d);
                    gen.school.push(k);
                    gen.class.push(3 * k + c);
                    gen.w[0].push(w2 * (1.5 + 0.5 * draw()));
                    gen.w[1].push(w2);
                    gen.w[2].push(w3);
                    gen.w[3].push(w4);
                    gen.n += 1;
                }
            }
        }
    }
    assert_ne!(gen.n % 7, 0, "the scramble needs n coprime to 7");
    let mut t = empty;
    for i in (0..gen.n).map(|i| (7 * i) % gen.n) {
        t.push(&gen, i, [gen.district[i], gen.school[i], gen.class[i]]);
    }
    t
}

impl Four {
    /// Appends row `i` of `from` with the ids `[district, school, class]`.
    fn push(&mut self, from: &Four, i: usize, ids: [u32; 3]) {
        let p = self.p;
        self.x.extend_from_slice(&from.x[p * i..p * (i + 1)]);
        self.y.push(from.y[i]);
        self.district.push(ids[0]);
        self.school.push(ids[1]);
        self.class.push(ids[2]);
        for (w, f) in self.w.iter_mut().zip(&from.w) {
            w.push(f[i]);
        }
        self.n += 1;
    }

    fn data<'a>(&'a self, ids: &'a GroupIds) -> Data<'a> {
        Data::new(&self.x, &self.y, self.n, self.p).ids(ids)
    }
}

/// `y ~ x` with random intercepts on districts, schools and classes,
/// declared in that order as crossed groupings (with ids unique in the whole
/// data set that is the nested model), and a slope on `x₁` per class when
/// asked.
fn model4(t: &Four, slope_class: bool) -> (ModelSpec, GroupIds) {
    let slopes = if slope_class { vec![1] } else { vec![] };
    let re = Re::intercept()
        .extra(Grouping::crossed())
        .extra(Grouping::crossed().slopes(slopes));
    (
        ModelSpec::mixed(Family::Gaussian, re),
        GroupIds::new(t.district.clone())
            .extra(t.school.clone())
            .extra(t.class.clone()),
    )
}

fn pieces4(t: &Four, spec: &ModelSpec, ids: &GroupIds) -> (Groups, Layout) {
    let data = t.data(ids).survey_weights(&t.w);
    (
        Groups::new(&data, spec, ColumnScaling::IDENTITY),
        Layout::new(spec, ids),
    )
}

/// The terms of `t` at `theta` (every block in declaration order, the
/// caller's units), `beta` and `s2`, one per district.
fn terms4(
    t: &Four,
    spec: &ModelSpec,
    ids: &GroupIds,
    theta: &[f64],
    beta: &[f64],
    s2: f64,
) -> Vec<f64> {
    let (g, lay) = pieces4(t, spec, ids);
    let mut out = vec![0.0; g.n_groups()];
    gaussian_terms_at(&g, &lay.lambda(theta), beta, s2, &mut out);
    out
}

/// A θ of [`model4`] with the class slope: the district's block, the
/// school's, then the class's.
const THETA4: [f64; 5] = [0.8, 0.6, 0.7, -0.1, 0.3];

/// `t` with every weight 1.
fn unit4(mut t: Four) -> Four {
    t.w = std::array::from_fn(|_| vec![1.0; t.n]);
    t
}

#[test]
fn chain_three_groupings_any_order() {
    let t = four(3, 2, 2, 1);
    let levels = [&t.class, &t.school, &t.district];
    // Declared nests: class `school·4 + within`, school `district·4 +
    // within`, so slot 3 of every parent is empty.
    let padded = [
        t.school
            .iter()
            .zip(&t.class)
            .map(|(&s, &c)| 4 * s + c % 3)
            .collect(),
        t.district
            .iter()
            .zip(&t.school)
            .map(|(&d, &s)| 4 * d + s % 3)
            .collect(),
        t.district.clone(),
    ];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for (what, cols) in [
            ("unique ids", levels.map(|v| v.clone())),
            ("padded ids", padded.clone()),
        ] {
            let ids = GroupIds::new(cols[order[0]].clone())
                .extra(cols[order[1]].clone())
                .extra(cols[order[2]].clone());
            let got = chain(&ids, 3, t.n).unwrap();
            // Declaration position `g` holds level `order[g]` (0 is class).
            let as_levels: Vec<usize> = got.iter().map(|&g| order[g]).collect();
            assert_eq!(as_levels, [0, 1, 2], "{what}, order {order:?}");
        }
    }
}

#[test]
fn chain_three_groupings_refusals() {
    // Two districts of 12 rows, each with 3 classes and 2 schools that cut
    // across them: row `i` of district `d` is in class `3d + i mod 3` and
    // school `2d + i / 6`.
    let n = 24;
    let district: Vec<u32> = (0..n as u32).map(|i| i / 12).collect();
    let class: Vec<u32> = (0..n as u32).map(|i| 3 * (i / 12) + i % 3).collect();
    let school: Vec<u32> = (0..n as u32).map(|i| 2 * (i / 12) + (i % 12) / 6).collect();
    let ids = GroupIds::new(class.clone())
        .extra(school)
        .extra(district.clone());
    assert_eq!(
        chain(&ids, 3, n),
        Err(DesignError::NotNested {
            child: 0,
            parent: 1,
            level: 0,
            parents: (0, 1),
            rows: (0, 6),
        })
    );
    // Schools that are the districts under other ids.
    let same = GroupIds::new(class.clone())
        .extra(district.iter().map(|d| 2 * d + 1).collect())
        .extra(district.clone());
    assert_eq!(
        chain(&same, 3, n),
        Err(DesignError::SameGrouping { a: 1, b: 2 })
    );
    // Classes of 4 rows in schools of 8, one school across both districts.
    let class: Vec<u32> = (0..n as u32).map(|i| i / 4).collect();
    let school: Vec<u32> = (0..n as u32).map(|i| i / 8).collect();
    let ids = GroupIds::new(class).extra(school).extra(district);
    assert_eq!(
        chain(&ids, 3, n),
        Err(DesignError::NotNested {
            child: 1,
            parent: 2,
            level: 1,
            parents: (0, 1),
            rows: (8, 12),
        })
    );
}

#[test]
fn constant_within_four_levels() {
    let t = four(3, 4, 2, 1);
    let (_, ids) = model4(&t, false);
    let levels = chain(&ids, 3, t.n).unwrap();
    assert_eq!(levels, [2, 1, 0]);
    assert_eq!(constant_within(&ids, &levels, &t.w), Ok(()));
    let mut bad = t.clone();
    let i = (1..t.n).find(|&i| t.district[i] == t.district[0]).unwrap();
    bad.w[3][i] *= 1.5;
    let err = constant_within(&ids, &levels, &bad.w).unwrap_err();
    assert_eq!(
        err,
        DesignError::NotConstant {
            level: 4,
            unit_grouping: 0,
            unit: t.district[0],
            rows: (0, i),
        }
    );
    let text = err.refusal(&bad.w).to_string();
    assert!(
        text.starts_with(&format!(
            "survey_weights level4 must be the same on every row of a group (group {}: ",
            t.district[0]
        )),
        "{text}"
    );
}

/// Check 1 at four levels (EXACT: the same closed form through other code):
/// at unit weights and the θ of the ordinary ML fit, the survey `−2ℓ` is the
/// fit's `−2·loglik`, and β̂(θ̂) and σ̂²(θ̂) are its estimates.
#[test]
fn gaussian4_unit_weights_match_ml_deviance() {
    let t = unit4(four(6, 5, 2, 3));
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    for slope_class in [false, true] {
        let what = format!("class slope {slope_class}");
        let (spec, ids) = model4(&t, slope_class);
        let ml = crate::fit(&t.data(&ids), &spec, &opts).unwrap();
        assert!(ml.converged() && !ml.singular(), "{what}: the ML fit");
        let s2 = ml.dispersion();
        let theta: Vec<f64> = (0..3).flat_map(|g| chol_vech(&ml.varcorr(g), s2)).collect();
        let (g, lay) = pieces4(&t, &spec, &ids);
        let prof = gaussian_terms(&g, &lay, &theta);
        let mut out = vec![0.0; g.n_groups()];
        gaussian_terms_at(&g, &lay.lambda(&theta), &prof.beta, prof.sigma2, &mut out);
        let sum: f64 = out.iter().sum();
        let want = -2.0 * ml.loglik();
        assert_exact(
            &[prof.neg2ll, -2.0 * sum],
            &[want, want],
            1.0,
            &format!("{what}: -2ℓ"),
        );
        assert_exact(&prof.beta, ml.beta(), 1.0, &format!("{what}: β̂(θ̂)"));
        assert_exact(&[prof.sigma2], &[s2], 1.0, &format!("{what}: σ̂²(θ̂)"));
    }
}

/// Check 2 at four levels, Gaussian (EXACT): a row, a class, a school or a
/// district whose conditional weight is 2 gives the objective that unit
/// given twice inside its parent.
#[test]
fn gaussian4_duplication() {
    let t = four(4, 3, 2, 5);
    let next = |v: &[u32]| v.iter().max().unwrap() + 1;
    let (nd, ns, nc) = (next(&t.district), next(&t.school), next(&t.class));
    let ids = |i: usize| [t.district[i], t.school[i], t.class[i]];
    // A unit's rows given twice under new ids from `level` up to the class.
    let doubled = |level: usize, of: &[u32], unit: u32| {
        let (mut weighted, mut twice) = (t.clone(), t.clone());
        for i in (0..t.n).filter(|&i| of[i] == unit) {
            for w in &mut weighted.w[..=level] {
                w[i] *= 2.0;
            }
            let mut id = ids(i);
            for (k, new) in [(0, nd), (1, ns + t.school[i]), (2, nc + t.class[i])] {
                if k + level >= 3 {
                    id[k] = new;
                }
            }
            twice.push(&t, i, id);
        }
        (weighted, twice)
    };
    let rows: Vec<u32> = (0..t.n as u32).collect();
    let sum = |t: &Four| -> f64 {
        let (spec, ids) = model4(t, true);
        terms4(t, &spec, &ids, &THETA4, &BETA, SIGMA2).iter().sum()
    };
    for (what, (weighted, twice)) in [
        ("row", doubled(0, &rows, 7)),
        ("class", doubled(1, &t.class, t.class[3])),
        ("school", doubled(2, &t.school, t.school[5])),
        ("district", doubled(3, &t.district, t.district[6])),
    ] {
        assert_exact(&[sum(&weighted)], &[sum(&twice)], 1.0, what);
    }
}

/// Check 3 at fixed parameters (EXACT): all four weight columns times 3
/// multiply every district's term by 3.
#[test]
fn gaussian4_scaling_fixed_parameters() {
    let t = four(4, 3, 2, 5);
    let (spec, ids) = model4(&t, true);
    let mut times3 = t.clone();
    for w in times3.w.iter_mut().flatten() {
        *w *= 3.0;
    }
    let one = terms4(&t, &spec, &ids, &THETA4, &BETA, SIGMA2);
    let three_times: Vec<f64> = one.iter().map(|v| 3.0 * v).collect();
    let got = terms4(&times3, &spec, &ids, &THETA4, &BETA, SIGMA2);
    assert_exact(&got, &three_times, 1.0, "T_d");
}

/// The modes of the loop against one dense solve per district (EXACT on
/// each level's largest mode). The pseudo-likelihood of a district is, up
/// to constants, `−1/(2σ²)` times `Σ_i w_i (e_i − z_iᵀr)² + Σ_u w_u |s_u|²`
/// over its rows and units (`r_u = Λ_u s_u`, weights relative to the
/// district's): each unit's prior carries its own weight, so the joint mode
/// solves `(ΛᵀZᵀWZΛ + D) s = ΛᵀZᵀW e` with `W` the row weights and `D` the
/// unit weights, not the plain weighted GLS system with `D = I`.
#[test]
fn gaussian4_modes_match_dense_solve() {
    use faer::linalg::solvers::Solve;
    use faer::Mat;
    let t = four(3, 4, 2, 9);
    let (spec, ids) = model4(&t, true);
    let (g, lay) = pieces4(&t, &spec, &ids);
    let modes = gaussian_ranef(&g, &lay, &THETA4, &BETA);
    let lam = lay.lambda(&THETA4);
    // Level `ℓ − 2`'s grouping ids per row and its weight column.
    let of = [&t.class, &t.school, &t.district];
    assert_eq!(
        g.levels.iter().map(|l| l.grouping).collect::<Vec<_>>(),
        [2, 1, 0]
    );
    let mut at = vec![0];
    for l in &g.levels {
        at.push(at.last().unwrap() + l.id.len() * l.q);
    }
    let mut want = vec![f64::NAN; modes.len()];
    for &d in &g.levels[2].id {
        let rows: Vec<usize> = (0..t.n).filter(|&i| t.district[i] == d).collect();
        // The district's units: (level, unit index in `g.levels`, column).
        let mut units = Vec::new();
        let mut k = 0;
        for (l, level) in g.levels.iter().enumerate() {
            for (j, &id) in level.id.iter().enumerate() {
                if rows.iter().any(|&i| of[l][i] == id) {
                    units.push((l, j, k));
                    k += level.q;
                }
            }
        }
        let zl = Mat::<f64>::from_fn(rows.len(), k, |r, col| {
            let i = rows[r];
            let &(l, j, k0) = units
                .iter()
                .find(|u| u.2 <= col && col < u.2 + g.levels[u.0].q)
                .unwrap();
            let level = &g.levels[l];
            if of[l][i] != level.id[j] {
                return 0.0;
            }
            let z = [1.0, t.x[2 * i + 1]];
            (0..level.q)
                .map(|rr| z[rr] * lam[level.lam_off + rr * level.q + (col - k0)])
                .sum()
        });
        let wrow = Mat::<f64>::from_fn(rows.len(), rows.len(), |r, c| {
            if r == c {
                t.w[0][rows[r]]
            } else {
                0.0
            }
        });
        let e = Mat::<f64>::from_fn(rows.len(), 1, |r, _| {
            let i = rows[r];
            t.y[i] - BETA[0] - BETA[1] * t.x[2 * i + 1]
        });
        let mut m = zl.transpose() * &wrow * &zl;
        for &(l, j, k0) in &units {
            let i = rows
                .iter()
                .copied()
                .find(|&i| of[l][i] == g.levels[l].id[j])
                .unwrap();
            for c in 0..g.levels[l].q {
                m[(k0 + c, k0 + c)] += t.w[l + 1][i];
            }
        }
        let s = m.partial_piv_lu().solve(zl.transpose() * &wrow * &e);
        for &(l, j, k0) in &units {
            let level = &g.levels[l];
            for rr in 0..level.q {
                want[at[l] + j * level.q + rr] = (0..level.q)
                    .map(|c| lam[level.lam_off + rr * level.q + c] * s[(k0 + c, 0)])
                    .sum();
            }
        }
    }
    let largest = |m: &[f64]| m.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
    let scale: Vec<f64> = (0..modes.len())
        .map(|i| {
            let l = (0..3).find(|&l| i < at[l + 1]).unwrap();
            largest(&want[at[l]..at[l + 1]])
        })
        .collect();
    assert_exact_on_scale(&modes, &want, &scale, "the modes");
}

fn ml4(t: &Four, spec: &ModelSpec, ids: &GroupIds) -> crate::Fit {
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    let fit = crate::fit(&t.data(ids), spec, &opts).unwrap();
    assert!(fit.converged() && !fit.singular(), "the ML fit");
    fit
}

fn survey4(t: &Four, spec: &ModelSpec, ids: &GroupIds) -> crate::Fit {
    let fit = crate::fit(
        &t.data(ids).survey_weights(&t.w),
        spec,
        &FitOptions::default(),
    )
    .unwrap();
    assert!(fit.converged(), "the survey fit");
    fit
}

/// Check 1 at four levels, the fit: at unit weights the survey fit is the
/// ordinary ML fit (SEARCH, glmm against glmm), deviance in the DEVIANCE
/// band, β within its share of the ML fit's SE, the variances within 1e-3.
#[test]
fn gaussian4_unit_weights_equal_ml_fit() {
    let t = unit4(four(8, 6, 2, 21));
    for slope_class in [false, true] {
        let what = format!("class slope {slope_class}");
        let (spec, ids) = model4(&t, slope_class);
        let ml = ml4(&t, &spec, &ids);
        let fit = survey4(&t, &spec, &ids);
        assert_dev_close(
            fit.deviance(),
            -2.0 * ml.loglik(),
            &format!("{what}: deviance"),
        );
        assert_within_se_own(fit.beta(), ml.beta(), ml.se(), &format!("{what}: β"));
        for g in 0..3 {
            assert_no_se(
                &fit.varcorr(g),
                &ml.varcorr(g),
                &format!("{what}: varcorr({g})"),
            );
        }
    }
}

/// Check 3 at four levels, the fit: all weights times 3 leave the estimates
/// (SEARCH, glmm against glmm) and give `ℓ̂/3` (DEVIANCE, half band for a
/// log-likelihood).
#[test]
fn gaussian4_scaling_leaves_estimates() {
    let t = four(8, 6, 2, 23);
    let (spec, ids) = model4(&t, true);
    let one = survey4(&t, &spec, &ids);
    let mut times3 = t.clone();
    for w in times3.w.iter_mut().flatten() {
        *w *= 3.0;
    }
    let three_times = survey4(&times3, &spec, &ids);
    assert_within_se_own(three_times.beta(), one.beta(), one.se(), "β");
    assert_dev_close(2.0 * three_times.loglik() / 3.0, 2.0 * one.loglik(), "ℓ̂/3");
}

/// Check 4 at four levels (SEARCH with no SE). With intercepts only and
/// `p = 8`, ψ has 12 free coordinates, the most the exact hyper-dual pass
/// takes: the exact pass against the finite differences. With a class slope
/// it has 14, so the sandwich runs on finite differences: those at the
/// fit's steps against those at half the steps.
#[test]
fn gaussian4_exact_pass_matches_fd() {
    let t = four(8, 6, 8, 24);
    let (spec, ids) = model4(&t, false);
    let d = t.data(&ids).survey_weights(&t.w);
    let pc = super::tests::pieces(&d, &spec, 1);
    assert_eq!(pc.psi.held.iter().filter(|&&h| !h).count(), 12);
    super::tests::assert_exact_matches_fd(&pc, Family::Gaussian, 1, "four levels, intercepts");

    let (spec, ids) = model4(&t, true);
    let d = t.data(&ids).survey_weights(&t.w);
    let pc = super::tests::pieces(&d, &spec, 1);
    let psi = &pc.psi;
    let k = psi.hat.len();
    assert!(
        k == 14 && psi.held.iter().all(|&h| !h),
        "the free coordinates"
    );
    let n = pc.g.n_groups();
    let fd = |h: &[f64]| {
        let modes = vec![0.0; pc.g.n_modes()];
        let mut kt = KernelTerms::new(&pc.g, &pc.lay, &pc.map, psi, Family::Gaussian, 1, modes);
        information(&mut kt, &psi.hat, &psi.held, h, n)
    };
    let h = steps(&psi.hat, &psi.held, &psi.kinds, &psi.beta_unit);
    let (fi, fs) = fd(&h);
    let (hi, hs) = fd(&h.iter().map(|v| v / 2.0).collect::<Vec<_>>());
    let scale: Vec<f64> = (0..k * k)
        .map(|i| (fi[(i / k) * (k + 1)] * fi[(i % k) * (k + 1)]).sqrt())
        .collect();
    assert_no_se_on_scale(&hi, &fi, &scale, "slope: I");
    for a in 0..k {
        let e: Vec<f64> = (0..n).map(|j| hs[j * k + a]).collect();
        let f: Vec<f64> = (0..n).map(|j| fs[j * k + a]).collect();
        let rms = (f.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        assert_no_se_on_scale(&e, &f, &vec![rms; n], &format!("slope: s_·{a}"));
    }
}

/// What a four-level fit reports about its design: the units of each
/// grouping in declaration order, the grouping of each level, lowest first,
/// and the per-grouping parameter names.
#[test]
fn gaussian4_survey_info() {
    let t = four(8, 6, 2, 26);
    let (spec, ids) = model4(&t, false);
    let fit = survey4(&t, &spec, &ids);
    let info = fit.survey().unwrap();
    assert_eq!(info.n_groups(), [8, 24, 72]);
    assert_eq!(info.levels(), [2, 1, 0]);
    assert_eq!(
        info.names(),
        [
            "beta[0]",
            "beta[1]",
            "cov[0][0,0]",
            "cov[1][0,0]",
            "cov[2][0,0]",
            "sigma2"
        ]
    );
    assert_eq!(fit.ranef_levels(), [8, 24, 72]);
}

/// Binomial and Poisson take three levels at most.
#[test]
fn refuses_counts_above_three_levels() {
    let mut t = four(3, 4, 2, 1);
    t.y = (0..t.n).map(|i| f64::from(u8::from(i % 3 == 0))).collect();
    let (mut spec, ids) = model4(&t, false);
    for family in [binomial(), poisson()] {
        spec.family = family;
        match crate::fit(
            &t.data(&ids).survey_weights(&t.w),
            &spec,
            &FitOptions::default(),
        ) {
            Err(e) => assert_eq!(
                e.to_string(),
                "survey_weights on a binomial or Poisson model take at most three levels (two \
                 grouping factors), as in WeMix; this model has 4",
                "{}",
                family.words()
            ),
            Ok(_) => panic!("{}: the fit was not refused", family.words()),
        }
    }
}

/// The nested rule against the independent R evaluator
/// (`validation/tools/goldens_survey3_eval.R`, which writes
/// `validation/goldens/survey/svy3_eval.json`): on the data of the
/// three-level binomial and Poisson cells, at the evaluator's fixed
/// parameters, `Σ_k T_k` at 1, 5 and 13 nodes. Both sides solve the modes,
/// so the DEVIANCE band. The evaluator's brute-force integral over its
/// first three schools is printed beside glmm's terms there, not asserted.
#[cfg(feature = "oracle-tests")]
#[test]
fn nested_rule_matches_r_evaluator() {
    use std::collections::BTreeMap;
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../validation");
    let raw = std::fs::read_to_string(format!("{dir}/goldens/survey/svy3_eval.json")).unwrap();
    let eval: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let cells = eval["cells"].as_array().unwrap();
    assert_eq!(cells.len(), 2, "the evaluator's cells");
    let mut checked = 0;
    for cell in cells {
        let name = cell["dataset"].as_str().unwrap();
        let family = match cell["family"].as_str().unwrap() {
            "binomial" => binomial(),
            "poisson" => poisson(),
            other => panic!("{name}: family {other}"),
        };
        let csv = std::fs::read_to_string(format!("{dir}/data/simulated/{name}.csv")).unwrap();
        let mut lines = csv.lines();
        let header: Vec<&str> = lines
            .next()
            .unwrap()
            .split(',')
            .map(|h| h.trim_matches('"'))
            .collect();
        let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
        let col = |h: &str| -> Vec<f64> {
            let j = header.iter().position(|&c| c == h).unwrap();
            rows.iter()
                .map(|r| r[j].trim_matches('"').parse().unwrap())
                .collect()
        };
        let (y, x1, class, school) = (col("y"), col("x"), col("class"), col("school"));
        let n = y.len();
        // Class labels may repeat across schools: one id per (school, class).
        let mut class_id = BTreeMap::new();
        let class: Vec<u32> = (0..n)
            .map(|i| {
                let next = class_id.len() as u32;
                *class_id
                    .entry((school[i] as u32, class[i] as u32))
                    .or_insert(next)
            })
            .collect();
        let school: Vec<u32> = school.iter().map(|&s| s as u32).collect();
        let x: Vec<f64> = x1.iter().flat_map(|&v| [1.0, v]).collect();
        let w = [col("w1"), col("w2"), col("w3")];
        let ids = GroupIds::new(class).extra(school);
        let spec = ModelSpec::mixed(family, Re::intercept().extra(Grouping::crossed()));
        let data = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&w);
        let g = Groups::new(&data, &spec, ColumnScaling::IDENTITY);
        let lay = Layout::new(&spec, &ids);
        let beta: Vec<f64> = cell["beta"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_f64().unwrap())
            .collect();
        let sd = |k: &str| cell[k].as_f64().unwrap().sqrt();
        let lam = lay.lambda(&[sd("var_class"), sd("var_school")]);
        let first3: Vec<u32> = cell["first3"]["schools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_u64().unwrap() as u32)
            .collect();
        let top = g.levels.last().unwrap();
        for nagq in [1u8, 5, 13] {
            let (mut modes, mut out) = (vec![0.0; g.n_modes()], vec![0.0; g.n_groups()]);
            let mut work = CountWork::new(&g, &lay, family, nagq);
            assert!(count_terms(
                &g, &mut work, &lam, &beta, &mut modes, &mut out
            ));
            let want = cell["terms"][nagq.to_string()].as_f64().unwrap();
            let got: f64 = out.iter().sum();
            assert_dev_close(
                -2.0 * got,
                -2.0 * want,
                &format!("{name}, nagq {nagq}: -2 Σ T_k"),
            );
            let got3: f64 = (0..out.len())
                .filter(|&k| first3.contains(&top.id[k]))
                .map(|k| out[k])
                .sum();
            eprintln!(
                "{name}, nagq {nagq}: Σ T_k glmm {got} R {want} (diff {:.2e}); schools {first3:?} glmm {got3} R {} brute force {}",
                got - want,
                cell["first3"]["terms"][nagq.to_string()],
                cell["first3"]["brute"],
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 6, "the evaluator's sums checked");
}
