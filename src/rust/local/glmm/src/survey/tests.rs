use super::counts::{count_terms, count_terms_dual, CountWork, LIFT_STEPS};
use super::gaussian::{gaussian_terms, gaussian_terms_at, GaussProfile};
use super::sandwich::{
    cov_from, exact, information, meat, names, sandwich, steps, ParamKind, Sandwich, Terms,
};
use super::{
    apply_sandwich, column_scaling, pin_pass, start_theta, Groups, KernelMap, KernelTerms, Layout,
    Psi,
};
use crate::dual::HyperDual;
use crate::fit::common_tests::{
    assert_dev_close, assert_exact, assert_exact_on_scale, assert_no_se, assert_no_se_on_scale,
    assert_within_se_own, inf_plateau_lcg_next, inf_plateau_normal, inf_plateau_poisson, lcg,
    vech_cov_scale,
};
use crate::scalar::Scalar;
use crate::standardize::ColumnScaling;
use crate::{
    BinomialLink, Data, Family, FitError, FitOptions, GammaLink, GroupIds, ModelSpec, PoissonLink,
    Re, SeType, StartValues, SurveyScaling, WeightPower,
};

/// Four groups of three rows, `x = [1, x₁]`, a 0/1 response.
struct Toy {
    x: Vec<f64>,
    y: Vec<f64>,
    ids: GroupIds,
    /// The row and group weights, as [`Data::survey_weights`] takes them.
    w: [Vec<f64>; 2],
}

const N: usize = 12;

fn toy() -> Toy {
    let x1 = [
        0.3, -1.2, 0.8, 1.5, -0.4, 0.1, -0.9, 0.6, 1.1, -1.4, 0.2, 0.7,
    ];
    let x = x1.iter().flat_map(|&v| [1.0, v]).collect();
    let y = vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let ids = GroupIds::new((0..N as u32).map(|i| i / 3).collect());
    let w2: Vec<f64> = (0..N).map(|i| 1.0 + (i / 3) as f64).collect();
    let w1 = w2
        .iter()
        .enumerate()
        .map(|(i, w)| w * (0.5 + 0.25 * (i % 3) as f64))
        .collect();
    Toy {
        x,
        y,
        ids,
        w: [w1, w2],
    }
}

fn gaussian() -> ModelSpec {
    ModelSpec::mixed(Family::Gaussian, Re::intercept())
}

fn data(t: &Toy) -> Data<'_> {
    Data::new(&t.x, &t.y, N, 2).ids(&t.ids).survey_weights(&t.w)
}

/// The refusal of `data` on `spec` with `opts`.
fn refusal(data: &Data<'_>, spec: &ModelSpec, opts: &FitOptions) -> FitError {
    match crate::fit(data, spec, opts) {
        Err(e) => e,
        Ok(_) => panic!("the fit was not refused"),
    }
}

#[track_caller]
fn assert_names(e: &FitError, parts: &[&str]) {
    for part in ["survey_weights"].iter().chain(parts) {
        assert!(e.to_string().contains(part), "{e:?} does not name {part:?}");
    }
}

#[test]
fn refuses_nonpositive_level1() {
    let mut t = toy();
    t.w[0][3] = 0.0;
    let e = refusal(&data(&t), &gaussian(), &FitOptions::default());
    assert!(matches!(e, FitError::Weights(_)), "{e:?}");
    assert_names(&e, &["row 3"]);
    assert_eq!(e.row(), Some(3));
}

#[test]
fn refuses_nonfinite_level1_and_nonpositive_level2() {
    let mut t = toy();
    t.w[0][3] = f64::NAN;
    let e = refusal(&data(&t), &gaussian(), &FitOptions::default());
    assert!(matches!(e, FitError::Weights(_)), "{e:?}");
    assert_names(&e, &["level1", "row 3"]);
    let mut t = toy();
    t.w[1][3..6].fill(-1.0);
    let e = refusal(&data(&t), &gaussian(), &FitOptions::default());
    assert!(matches!(e, FitError::Weights(_)), "{e:?}");
    assert_names(&e, &["level2", "row 3"]);
}

/// Survey weights take the range of `Data::weights`: a weight past 1e100 or
/// below 1e-100 is refused, not fitted to an all-NaN or zero-SE result.
#[test]
fn refuses_survey_weight_outside_the_data_range() {
    for v in [1e101, 1e-101] {
        let mut t = toy();
        t.w[0][3] = v;
        let e = refusal(&data(&t), &gaussian(), &FitOptions::default());
        assert!(matches!(e, FitError::Weights(_)), "{e:?}");
        assert_names(&e, &["level1", "row 3", "MAX_DATA_ABS"]);
    }
}

#[test]
fn refuses_level2_not_constant_in_group() {
    let mut t = toy();
    t.w[1][4] = 9.0;
    let e = refusal(&data(&t), &gaussian(), &FitOptions::default());
    assert!(matches!(e, FitError::Weights(_)), "{e:?}");
    assert_names(&e, &["group 1"]);
}

#[test]
fn refuses_wrong_length() {
    let t = toy();
    let levels = [t.w[0].to_vec(), t.w[1][..N - 1].to_vec()];
    let d = Data::new(&t.x, &t.y, N, 2)
        .ids(&t.ids)
        .survey_weights(&levels);
    let e = refusal(&d, &gaussian(), &FitOptions::default());
    assert!(matches!(e, FitError::Weights(_)), "{e:?}");
    assert_names(&e, &["level2"]);
}

#[test]
fn refuses_no_grouping() {
    let t = toy();
    // One vector, the row level, so the count passes and the grouping is refused.
    let d = Data::new(&t.x, &t.y, N, 2).survey_weights(&t.w[..1]);
    let e = refusal(
        &d,
        &ModelSpec::fixed(Family::Gaussian),
        &FitOptions::default(),
    );
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_names(&e, &["one grouping factor"]);
}

/// One vector, or three, on a one-grouping model: the count of weight vectors
/// must be the number of grouping factors plus one.
#[test]
fn refuses_wrong_column_count() {
    let t = toy();
    let one = [t.w[0].clone()];
    let three = [t.w[0].clone(), t.w[1].clone(), t.w[1].clone()];
    for (levels, text) in [
        (
            &one[..],
            "survey_weights has 1 column, so the model needs 0 nested grouping factors; it has 1",
        ),
        (
            &three[..],
            "survey_weights has 3 columns, so the model needs 2 nested grouping factors; it has 1",
        ),
    ] {
        let d = Data::new(&t.x, &t.y, N, 2)
            .ids(&t.ids)
            .survey_weights(levels);
        let e = refusal(&d, &gaussian(), &FitOptions::default());
        assert!(matches!(e, FitError::Weights(_)), "{e:?}");
        assert_eq!(e.to_string(), text);
    }
}

/// One group: `J`'s factor `n/(n − 1)` is infinite there.
#[test]
fn refuses_one_group() {
    let t = toy();
    let ids = GroupIds::new(vec![0; N]);
    let levels = [t.w[0].clone(), vec![2.0; N]];
    let d = Data::new(&t.x, &t.y, N, 2)
        .ids(&ids)
        .survey_weights(&levels);
    let e = refusal(&d, &gaussian(), &FitOptions::default());
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_eq!(e.to_string(), "survey weights need at least two groups");
}

#[test]
fn refuses_other_family() {
    let t = toy();
    for family in [
        Family::Gamma {
            link: GammaLink::Log,
        },
        Family::Binomial {
            link: BinomialLink::Probit,
        },
    ] {
        let e = refusal(
            &data(&t),
            &ModelSpec::mixed(family, Re::intercept()),
            &FitOptions::default(),
        );
        assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
        assert_names(&e, &[&family.words()]);
    }
}

/// `nagq > 1` with more random effects per group than `MAX_AGQ_Q` meets the
/// survey fit's own cap, before any survey work.
#[test]
fn refuses_agq_above_its_q_cap() {
    let t = toy();
    let x: Vec<f64> =
        t.x.chunks(2)
            .flat_map(|r| [1.0, r[1], r[1] * r[1], r[1].powi(3)])
            .collect();
    let d = Data::new(&x, &t.y, N, 4).ids(&t.ids).survey_weights(&t.w);
    let spec = ModelSpec::mixed(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        Re::intercept().slopes([1, 2, 3]),
    );
    let opts = FitOptions {
        nagq: 3,
        ..FitOptions::default()
    };
    let e = refusal(&d, &spec, &opts);
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_eq!(
        e.to_string(),
        "nagq>1 on a survey-weighted binomial or Poisson model takes at most 3 random effects \
         over all levels; this model has 4"
    );
}

/// The bits of a fit's deviance, β, variance components and SEs.
fn fit_bits(fit: &crate::Fit) -> Vec<u64> {
    [fit.deviance()]
        .iter()
        .chain(fit.beta())
        .chain(&fit.tau2)
        .chain(fit.se())
        .map(|v| v.to_bits())
        .collect()
}

/// The automatic `nagq` (the default, 0) runs 25 nodes on a binomial survey
/// fit with at most 3 random effects, with no note. It starts from the
/// Laplace fit, an explicit `nagq = 25` from the fit at 25 nodes: two glmm
/// searches of one objective from two starts, so SEARCH_SE_OWN and DEVIANCE.
#[test]
fn auto_nagq_survey_runs_25_nodes() {
    let c = count_cell(binomial());
    let (w1, w2) = unequal_weights(&c.ids.primary);
    let levels = [w1, w2];
    let d = cell_data(&c, binomial()).survey_weights(&levels);
    let spec = count_spec(binomial());
    assert_eq!(FitOptions::default().nagq, 0);
    let auto = crate::fit(&d, &spec, &FitOptions::default()).unwrap();
    let explicit = FitOptions {
        nagq: crate::consts::MAX_NAGQ,
        ..FitOptions::default()
    };
    let at_25 = crate::fit(&d, &spec, &explicit).unwrap();
    assert!(auto.converged());
    assert_eq!(
        auto.objective(),
        crate::inference::Objective::Agq { nodes: 25 }
    );
    assert_dev_close(auto.deviance(), at_25.deviance(), "deviance");
    assert_within_se_own(auto.beta(), at_25.beta(), at_25.se(), "β");
    assert!(
        auto.diagnostics.notes.is_empty(),
        "{:?}",
        auto.diagnostics.notes
    );
}

/// The automatic `nagq` on a binomial survey fit with more than 3 random
/// effects runs the Laplace approximation, the fit an explicit `nagq = 1`
/// gives bit for bit, and says so in a note naming the count.
#[test]
fn auto_nagq_survey_over_cap_runs_laplace_with_note() {
    let t = toy();
    let x: Vec<f64> =
        t.x.chunks(2)
            .flat_map(|r| [1.0, r[1], r[1] * r[1], r[1].powi(3)])
            .collect();
    let d = Data::new(&x, &t.y, N, 4).ids(&t.ids).survey_weights(&t.w);
    let spec = ModelSpec::mixed(binomial(), Re::intercept().slopes([1, 2, 3]));
    let auto = crate::fit(&d, &spec, &FitOptions::default()).unwrap();
    let laplace = FitOptions {
        nagq: 1,
        ..FitOptions::default()
    };
    let at_1 = crate::fit(&d, &spec, &laplace).unwrap();
    assert_eq!(auto.objective(), crate::inference::Objective::Laplace);
    assert_eq!(fit_bits(&auto), fit_bits(&at_1));
    let count = |f: &crate::Fit| {
        let notes = f.diagnostics.notes.iter();
        notes
            .filter(|n| matches!(n, crate::Note::SurveyAgqNotUsed { random_effects: 4 }))
            .count()
    };
    assert_eq!((count(&auto), count(&at_1)), (1, 0));
}

/// A separated survey binomial fit is reported as the ordinary GLMM reports
/// it: not converged, NaN deviance and SEs, and `Note::Separated`. An
/// all-zero response and `y = 1[x₁ > 0]` both separate.
#[test]
fn survey_binomial_reports_separation() {
    let mut zero = toy();
    zero.y.fill(0.0);
    let mut split = toy();
    split.y = split
        .x
        .chunks(2)
        .map(|r| f64::from(u8::from(r[1] > 0.0)))
        .collect();
    for t in [zero, split] {
        let spec = ModelSpec::mixed(binomial(), Re::intercept());
        let f = crate::fit(&data(&t), &spec, &FitOptions::default()).unwrap();
        assert!(!f.converged());
        assert!(f.deviance().is_nan() && f.se().iter().all(|v| v.is_nan()));
        assert!(
            f.diagnostics()
                .notes
                .iter()
                .any(|n| matches!(n, crate::Note::Separated)),
            "{:?}",
            f.diagnostics().notes
        );
        assert!(f.survey().is_some());
    }
}

/// A `(0 + x1 + x2 + x3 | g)` block counts 3 random effects toward the AGQ
/// cap: the survey grid skips its hidden intercept column.
#[test]
fn hidden_intercept_not_counted_toward_survey_agq_cap() {
    let hidden = Re::intercept().terms([crate::ReTerm::no_intercept().slopes([1, 2, 3])]);
    let spec = ModelSpec::mixed(binomial(), hidden);
    assert_eq!(super::random_effect_count(&spec), 3);
    let full = ModelSpec::mixed(binomial(), Re::intercept().slopes([1, 2, 3]));
    assert_eq!(super::random_effect_count(&full), 4);
}

/// The automatic `nagq` off a survey fit is the Laplace approximation: the
/// fit an explicit `nagq = 1` gives, bit for bit.
#[test]
fn auto_nagq_without_survey_weights_is_laplace() {
    let c = count_cell(binomial());
    let d = cell_data(&c, binomial());
    let spec = count_spec(binomial());
    let auto = crate::fit(&d, &spec, &FitOptions::default()).unwrap();
    let laplace = FitOptions {
        nagq: 1,
        ..FitOptions::default()
    };
    let at_1 = crate::fit(&d, &spec, &laplace).unwrap();
    assert_eq!(auto.objective(), crate::inference::Objective::Laplace);
    assert_eq!(fit_bits(&auto), fit_bits(&at_1));
}

#[test]
fn refuses_binomial_non_01() {
    let mut t = toy();
    t.y[5] = 0.5;
    let spec = ModelSpec::mixed(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        Re::intercept(),
    );
    let e = refusal(&data(&t), &spec, &FitOptions::default());
    assert!(matches!(e, FitError::ResponseOutOfSupport(_)), "{e:?}");
    assert_names(&e, &["row 5"]);
    // The family's check comes before the `weights` one, so trial counts in
    // `weights` meet this refusal.
    let w = vec![2.0; N];
    let e = refusal(&data(&t).weights(&w), &spec, &FitOptions::default());
    assert!(matches!(e, FitError::ResponseOutOfSupport(_)), "{e:?}");
}

#[test]
fn refuses_weights_with_survey() {
    let t = toy();
    let w = vec![1.0; N];
    let e = refusal(&data(&t).weights(&w), &gaussian(), &FitOptions::default());
    assert!(matches!(e, FitError::Weights(_)), "{e:?}");
    assert_names(&e, &["combined with weights"]);
}

#[test]
fn refuses_reml() {
    let t = toy();
    let opts = FitOptions {
        reml: Some(true),
        ..FitOptions::default()
    };
    let e = refusal(&data(&t), &gaussian(), &opts);
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_names(&e, &["REML"]);
}

#[test]
fn refuses_weight_power() {
    let t = toy();
    let opts = FitOptions {
        weight_power: Some(WeightPower::Fixed(1.0)),
        ..FitOptions::default()
    };
    let e = refusal(&data(&t), &gaussian(), &opts);
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_names(&e, &["weight_power"]);
}

#[test]
fn refuses_model_se() {
    let t = toy();
    let opts = FitOptions {
        se_type: Some(SeType::Model),
        ..FitOptions::default()
    };
    let e = refusal(&data(&t), &gaussian(), &opts);
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_names(&e, &["se_type"]);
}

#[test]
fn refuses_start() {
    let t = toy();
    let start = StartValues::new(vec![], vec![]);
    let Err(e) = crate::fit_with_start(&data(&t), &gaussian(), &start, &FitOptions::default())
    else {
        panic!("the fit was not refused");
    };
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_names(&e, &["start"]);
}

#[test]
fn refuses_aliased_column() {
    let t = toy();
    let x: Vec<f64> = t.x.chunks(2).flat_map(|r| [r[0], r[1], r[1]]).collect();
    let d = Data::new(&x, &t.y, N, 3).ids(&t.ids).survey_weights(&t.w);
    let e = refusal(&d, &gaussian(), &FitOptions::default());
    assert!(matches!(e, FitError::Shape(_)), "{e:?}");
    assert_names(&e, &["column 2"]);
}

#[test]
fn refuses_scaling_without_weights() {
    let t = toy();
    let d = Data::new(&t.x, &t.y, N, 2).ids(&t.ids);
    let opts = FitOptions::default();
    let e = refusal(&d.survey_scaling(SurveyScaling::Size), &gaussian(), &opts);
    assert!(matches!(e, FitError::Weights(_)), "{e:?}");
    assert_eq!(e.to_string(), "survey_scaling needs survey_weights");
    let fit = crate::fit(&d.survey_scaling(SurveyScaling::None), &gaussian(), &opts).unwrap();
    assert!(
        fit.survey().is_none(),
        "the default scaling alone is an ordinary fit"
    );
}

#[test]
fn survey_is_none_on_ordinary_fit() {
    let t = toy();
    let d = Data::new(&t.x, &t.y, N, 2).ids(&t.ids);
    let spec = ModelSpec::mixed(
        Family::Poisson {
            link: PoissonLink::Log,
        },
        Re::intercept(),
    );
    let fit = crate::fit(&d, &spec, &FitOptions::default()).unwrap();
    assert!(fit.survey().is_none());
}

/// `sleepstudy`, `Reaction ~ 1 + Days + (1 + Days | Subject)`: `x`, `y` and
/// the subject ids in file order.
struct Sleep {
    x: Vec<f64>,
    y: Vec<f64>,
    ids: GroupIds,
    n: usize,
}

fn sleepstudy() -> Sleep {
    let csv = include_str!("../../../validation/data/empirical/sleepstudy.csv");
    let (mut x, mut y, mut subjects, mut ids) = (vec![], vec![], Vec::<String>::new(), vec![]);
    for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split(',').map(|s| s.trim_matches('"')).collect();
        y.push(f[0].parse().unwrap());
        x.extend([1.0, f[1].parse().unwrap()]);
        let at = subjects.iter().position(|s| s == f[2]).unwrap_or_else(|| {
            subjects.push(f[2].to_string());
            subjects.len() - 1
        });
        ids.push(at as u32);
    }
    let n = y.len();
    Sleep {
        x,
        y,
        ids: GroupIds::new(ids),
        n,
    }
}

fn slope_model() -> ModelSpec {
    ModelSpec::mixed(Family::Gaussian, Re::intercept().slopes([1]))
}

/// Unequal weights on `ids`: `level2` in [1, 4) per group, `level1` that
/// times a factor in [0.5, 1.5) per row.
fn unequal_weights(ids: &[u32]) -> (Vec<f64>, Vec<f64>) {
    let mut st = 7u64;
    let groups = 1 + *ids.iter().max().unwrap() as usize;
    let per_group: Vec<f64> = (0..groups).map(|_| 2.5 + 1.5 * lcg(&mut st)).collect();
    let w2: Vec<f64> = ids.iter().map(|&g| per_group[g as usize]).collect();
    let w1 = w2.iter().map(|w| w * (1.0 + 0.5 * lcg(&mut st))).collect();
    (w1, w2)
}

/// The column-major vech of the lower Cholesky factor of the 2 × 2 `v`
/// (row-major) divided by `s`.
fn chol_vech_2(v: &[f64], s: f64) -> Vec<f64> {
    let l00 = (v[0] / s).sqrt();
    let l10 = v[2] / s / l00;
    vec![l00, l10, (v[3] / s - l10 * l10).sqrt()]
}

/// The Gaussian terms at `theta` of `data` on `spec`, and their profile.
/// The design is used as given, so `theta` is in the caller's units.
fn terms_at(data: &Data<'_>, spec: &ModelSpec, theta: &[f64]) -> (Vec<f64>, GaussProfile) {
    let g = Groups::new(data, spec, ColumnScaling::IDENTITY);
    let lay = Layout::new(spec, data.design.ids.unwrap());
    let mut out = vec![0.0; g.n_groups()];
    let prof = gaussian_terms(&g, &lay, theta);
    gaussian_terms_at(&g, &lay.lambda(theta), &prof.beta, prof.sigma2, &mut out);
    (out, prof)
}

#[test]
fn gaussian_unit_weights_match_ml_deviance() {
    let s = sleepstudy();
    let ones = vec![1.0; s.n];
    let plain = Data::new(&s.x, &s.y, s.n, 2).ids(&s.ids);
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    let ml = crate::fit(&plain, &slope_model(), &opts).unwrap();
    assert!(ml.converged());
    let theta = chol_vech_2(&ml.varcorr(0), ml.dispersion());
    let (out, prof) = terms_at(
        &plain.survey_weights(&[ones.to_vec(), ones.to_vec()]),
        &slope_model(),
        &theta,
    );
    let sum: f64 = out.iter().sum();
    // The ML fit's deviance strips n·(1 + ln 2π); its log-likelihood has it.
    let want = -2.0 * ml.loglik();
    assert_exact(&[prof.neg2ll, -2.0 * sum], &[want, want], 1.0, "-2 Σ T_j");
    assert_exact(&prof.beta, ml.beta(), 1.0, "β̂(θ̂)");
    assert_exact(&[prof.sigma2], &[ml.dispersion()], 1.0, "σ̂²(θ̂)");
}

/// 30 groups of 2 rows with 12 columns of `x`, the intercept first: `x`, `y`
/// (multiples of 2⁻²⁰, of SD about 40) and the ids. The kernel keeps a group's
/// rows of `E` as they are here, and as a triangle on `sleepstudy`.
fn pairs_many_columns() -> (Vec<f64>, Vec<f64>, GroupIds) {
    let mut st = 11u64;
    let (mut x, mut y, mut ids) = (vec![], vec![], vec![]);
    for j in 0..30u32 {
        let u = 20.0 * lcg(&mut st);
        for _ in 0..2 {
            let row: Vec<f64> = (0..11).map(|_| lcg(&mut st)).collect();
            let v = u + (30.0 + 10.0 * u.signum()) * row[0] + 40.0 * lcg(&mut st);
            y.push((v * 1_048_576.0).round() / 1_048_576.0);
            x.push(1.0);
            x.extend(row);
            ids.push(j);
        }
    }
    (x, y, GroupIds::new(ids))
}

/// The terms and their β scores at two θ against the closed form summed
/// directly over the rows of `x` (`p` columns, the intercept first), a random
/// intercept and slope on column 1 with unequal weights and an offset: with `U_i = z_iᵀΛ`, `M = I + Σ_i a_iU_iᵀU_i` and `c = Σ_i a_iU_iᵀe_i`,
/// `T_j = −½w_j[A_j ln 2πσ² + ln|M| + (Σ_i a_ie_i² − cᵀM⁻¹c)/σ²]` and
/// `∂T_j/∂β = w_j/σ²·Σ_i a_ix_i(e_i − U_iM⁻¹c)`. At the profile's β̂ and σ̂²
/// the terms sum to its `−2ℓ`.
fn assert_terms_match_rows(x: &[f64], y: &[f64], p: usize, ids: &GroupIds, what: &str) {
    let n = y.len();
    let (w1, w2) = unequal_weights(&ids.primary);
    let offset: Vec<f64> = (0..n).map(|i| 7.0 * (i % 5) as f64).collect();
    let levels = [w1.clone(), w2.clone()];
    let d = Data::new(x, y, n, p)
        .ids(ids)
        .offset(&offset)
        .survey_weights(&levels);
    let g = Groups::new(&d, &slope_model(), ColumnScaling::IDENTITY);
    let lay = Layout::new(&slope_model(), ids);
    let lift = |v: &[f64]| v.iter().map(|&x| H12::from_f64(x)).collect::<Vec<H12>>();
    for theta in [[0.9, 0.1, 0.25], [0.3, -0.2, 0.6]] {
        let prof = gaussian_terms(&g, &lay, &theta);
        let s2 = prof.sigma2;
        let mut beta = lift(&prof.beta);
        for (l, b) in beta.iter_mut().enumerate() {
            b.d[l] = 1.0;
        }
        let mut out = vec![H12::ZERO; g.n_groups()];
        let lam = lift(&lay.lambda(&theta));
        gaussian_terms_at(&g, &lam, &beta, H12::from_f64(s2), &mut out);
        let (mut terms, mut scores) = (vec![], vec![]);
        for j in 0..g.n_groups() {
            let rows: Vec<usize> = (0..n).filter(|&i| ids.primary[i] as usize == j).collect();
            let a = |i: usize| w1[i] / w2[i];
            let xb = |i: usize| (0..p).map(|l| x[i * p + l] * prof.beta[l]).sum::<f64>();
            let e = |i: usize| y[i] - offset[i] - xb(i);
            let u = |i: usize| [theta[0] + theta[1] * x[i * p + 1], theta[2] * x[i * p + 1]];
            let sum = |f: &dyn Fn(usize) -> f64| rows.iter().map(|&i| a(i) * f(i)).sum::<f64>();
            let m00 = 1.0 + sum(&|i| u(i)[0] * u(i)[0]);
            let m10 = sum(&|i| u(i)[1] * u(i)[0]);
            let m11 = 1.0 + sum(&|i| u(i)[1] * u(i)[1]);
            let (c0, c1) = (sum(&|i| u(i)[0] * e(i)), sum(&|i| u(i)[1] * e(i)));
            let det = m00 * m11 - m10 * m10;
            let v = [(m11 * c0 - m10 * c1) / det, (m00 * c1 - m10 * c0) / det];
            let r = sum(&|i| e(i) * (e(i) - u(i)[0] * v[0] - u(i)[1] * v[1]));
            let w = w2[rows[0]];
            let ln2pis = (std::f64::consts::TAU * s2).ln();
            terms.push(-0.5 * w * (sum(&|_| 1.0) * ln2pis + det.ln() + r / s2));
            let score = |l: usize| {
                w / s2 * sum(&|i| x[i * p + l] * (e(i) - u(i)[0] * v[0] - u(i)[1] * v[1]))
            };
            scores.push((0..p).map(score).collect::<Vec<f64>>());
        }
        let what = format!("{what}, θ = {theta:?}");
        let got: Vec<f64> = out.iter().map(|t| t.v).collect();
        assert_exact(&got, &terms, 1.0, &format!("{what}: T_j"));
        let dev = -2.0 * terms.iter().sum::<f64>();
        assert_exact(&[prof.neg2ll], &[dev], 1.0, &format!("{what}: −2ℓ"));
        for l in 0..p {
            let got: Vec<f64> = out.iter().map(|t| t.d[l]).collect();
            let want: Vec<f64> = scores.iter().map(|s| s[l]).collect();
            let largest = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let scale = vec![largest; want.len()];
            assert_exact_on_scale(&got, &want, &scale, &format!("{what}: ∂T_j/∂β_{l}"));
        }
    }
}

#[test]
fn gaussian_terms_match_sums_over_rows() {
    let s = sleepstudy();
    assert_terms_match_rows(&s.x, &s.y, 2, &s.ids, "sleepstudy");
    let (x, y, ids) = pairs_many_columns();
    assert_terms_match_rows(&x, &y, 12, &ids, "pairs");
}

/// 2²⁰ added to every response moves only the intercept: the profile's `−2ℓ`
/// and σ̂² and the terms are those of the responses as given (EXACT).
#[test]
fn gaussian_terms_keep_their_digits_at_a_large_response() {
    let s = sleepstudy();
    let (x, y, ids) = pairs_many_columns();
    for (what, x, y, p, ids) in [
        ("sleepstudy", &s.x, &s.y, 2, &s.ids),
        ("pairs", &x, &y, 12, &ids),
    ] {
        let (w1, w2) = unequal_weights(&ids.primary);
        let levels = [w1, w2];
        let at = |y: &[f64]| {
            let d = Data::new(x, y, y.len(), p).ids(ids);
            terms_at(
                &d.survey_weights(&levels),
                &slope_model(),
                &[0.9, 0.1, 0.25],
            )
        };
        let large: Vec<f64> = y.iter().map(|v| v + 1_048_576.0).collect();
        let ((want, want_prof), (got, prof)) = (at(y), at(&large));
        assert_exact(&got, &want, 1.0, &format!("{what}: T_j"));
        let pair = |p: &GaussProfile| [p.neg2ll, p.sigma2];
        assert_exact(
            &pair(&prof),
            &pair(&want_prof),
            1.0,
            &format!("{what}: −2ℓ and σ̂²"),
        );
    }
}

#[test]
fn gaussian_level1_only_matches_brute_force() {
    let x1 = [0.2, -0.5, 1.0, 0.7, -1.1, 0.3];
    let x: Vec<f64> = x1.iter().flat_map(|&v| [1.0, v]).collect();
    let y = [1.3, 0.4, 2.1, 1.9, 0.2, 1.5];
    let a = [1.0, 2.0, 0.5, 3.0, 1.0, 1.0];
    let b = [1.0; 6];
    let ids = GroupIds::new(vec![0, 0, 0, 1, 1, 1]);
    let levels = [a.to_vec(), b.to_vec()];
    let data = Data::new(&x, &y, 6, 2).ids(&ids).survey_weights(&levels);
    let spec = ModelSpec::mixed(Family::Gaussian, Re::intercept());
    let (theta, beta, sigma2) = ([0.8], [1.0, 0.5], 1.7_f64);
    let g = Groups::new(&data, &spec, ColumnScaling::IDENTITY);
    let lay = Layout::new(&spec, &ids);
    let mut out = vec![0.0; 2];
    gaussian_terms_at(&g, &lay.lambda(&theta), &beta, sigma2, &mut out);
    // log ∫ Π_i φ(y_i; x_iβ + u, σ²)^{a_i} φ(u; 0, σ_u²) du by the trapezoid
    // rule on 2001 points of [−12σ_u, 12σ_u], summed as log-sum-exp.
    let su = sigma2.sqrt() * theta[0];
    let (k, h) = (2001, 24.0 * su / 2000.0);
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    let brute: f64 = [0..3, 3..6]
        .into_iter()
        .map(|rows| {
            let logs: Vec<f64> = (0..k)
                .map(|m| {
                    let u = -12.0 * su + m as f64 * h;
                    let lik: f64 = rows
                        .clone()
                        .map(|i| {
                            let e = y[i] - beta[0] - beta[1] * x1[i] - u;
                            a[i] * (-0.5 * (ln2pi + sigma2.ln()) - e * e / (2.0 * sigma2))
                        })
                        .sum();
                    let end = if m == 0 || m == k - 1 { 0.5 } else { 1.0 };
                    lik - 0.5 * (ln2pi + 2.0 * su.ln()) - u * u / (2.0 * su * su) + (end * h).ln()
                })
                .collect();
            let top = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            top + logs.iter().map(|l| (l - top).exp()).sum::<f64>().ln()
        })
        .sum();
    assert_dev_close(-2.0 * out.iter().sum::<f64>(), -2.0 * brute, "-2 Σ T_j");
}

#[test]
fn gaussian_scaling_b_scales_ll() {
    let s = sleepstudy();
    let (w1, w2) = unequal_weights(&s.ids.primary);
    let (w1x4, w2x4): (Vec<f64>, Vec<f64>) = (
        w1.iter().map(|w| 4.0 * w).collect(),
        w2.iter().map(|w| 4.0 * w).collect(),
    );
    let theta = [1.0, 0.1, 0.2];
    let plain = Data::new(&s.x, &s.y, s.n, 2).ids(&s.ids);
    let (out1, p1) = terms_at(
        &plain.survey_weights(&[w1.to_vec(), w2.to_vec()]),
        &slope_model(),
        &theta,
    );
    let (out4, p4) = terms_at(
        &plain.survey_weights(&[w1x4.to_vec(), w2x4.to_vec()]),
        &slope_model(),
        &theta,
    );
    let four_times: Vec<f64> = out1.iter().map(|t| 4.0 * t).collect();
    assert_exact(&out4, &four_times, 1.0, "T_j");
    assert_exact(&[p4.neg2ll], &[4.0 * p1.neg2ll], 1.0, "-2ℓ");
    assert_exact(&p4.beta, &p1.beta, 1.0, "β̂(θ)");
    assert_exact(&[p4.sigma2], &[p1.sigma2], 1.0, "σ̂²(θ)");
}

/// Two-level data, `y = 2 + 0.5x + u₀ + u₁x + e` on 30 groups of 4 to 9 rows:
/// `x`, `y`, ids, `n`.
fn two_level() -> (Vec<f64>, Vec<f64>, GroupIds, usize) {
    let mut st = 11u64;
    // A sum of three uniforms on [−1, 1): mean 0, SD 1.
    let mut normal = || lcg(&mut st) + lcg(&mut st) + lcg(&mut st);
    let (mut x, mut y, mut ids) = (vec![], vec![], vec![]);
    for g in 0..30u32 {
        let (u0, u1) = (0.8 * normal(), 0.3 * normal());
        for _ in 0..4 + g % 6 {
            let xi = 2.0 * normal();
            x.extend([1.0, xi]);
            y.push(2.0 + 0.5 * xi + u0 + u1 * xi + normal());
            ids.push(g);
        }
    }
    let n = y.len();
    (x, y, GroupIds::new(ids), n)
}

/// The ML fit of `slope_model` on `x`, `y`, `ids`.
fn ml_fit(x: &[f64], y: &[f64], ids: &GroupIds, n: usize) -> crate::Fit {
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    let fit = crate::fit(&Data::new(x, y, n, 2).ids(ids), &slope_model(), &opts).unwrap();
    assert!(fit.converged());
    fit
}

#[test]
fn gaussian_survey_unit_weights_equal_ml_fit() {
    let s = sleepstudy();
    let ml = ml_fit(&s.x, &s.y, &s.ids, s.n);
    let ones = vec![1.0; s.n];
    let levels = [ones.to_vec(), ones.to_vec()];
    let d = Data::new(&s.x, &s.y, s.n, 2)
        .ids(&s.ids)
        .survey_weights(&levels);
    let fit = crate::fit(&d, &slope_model(), &FitOptions::default()).unwrap();
    assert!(fit.converged());
    // The ML fit's deviance strips n·(1 + ln 2π); its log-likelihood has it.
    assert_dev_close(fit.deviance(), -2.0 * ml.loglik(), "deviance");
    assert_within_se_own(fit.beta(), ml.beta(), ml.se(), "β");
    assert_no_se(&fit.varcorr(0), &ml.varcorr(0), "varcorr");
    let info = fit.survey().unwrap();
    assert_eq!((info.n_groups(), info.sum_weights()), (&[18][..], 180.0));
    assert_eq!(info.levels(), [0]);
}

/// The block shapes with structural zeros: `(0 + x | g)`, whose intercept
/// column is hidden, and `(x || g)`, whose terms split the block. All
/// weights 1, against the ordinary ML fit as in the test above.
#[test]
fn gaussian_survey_split_blocks_equal_ml_fit() {
    let (x, y, ids, n) = two_level();
    let ones = vec![1.0; n];
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    let shapes = [
        Re::intercept().terms([crate::ReTerm::no_intercept().slopes([1])]),
        Re::intercept().slopes([1]).uncorrelated(),
    ];
    for re in shapes {
        let spec = ModelSpec::mixed(Family::Gaussian, re);
        let d = Data::new(&x, &y, n, 2).ids(&ids);
        let ml = crate::fit(&d, &spec, &opts).unwrap();
        let fit = crate::fit(
            &d.survey_weights(&[ones.to_vec(), ones.to_vec()]),
            &spec,
            &opts,
        )
        .unwrap();
        assert!(ml.converged() && fit.converged());
        let what = |s: &str| format!("{:?}: {s}", spec.re.as_ref().unwrap().terms);
        assert_dev_close(fit.deviance(), -2.0 * ml.loglik(), &what("deviance"));
        assert_within_se_own(fit.beta(), ml.beta(), ml.se(), &what("β"));
        let scale = vech_cov_scale(&ml.varcorr[0]);
        assert_no_se_on_scale(&fit.varcorr[0], &ml.varcorr[0], &scale, &what("varcorr"));
    }
}

/// A slope that is not a fixed effect, `y ~ 1 + (1 + z | g)`: `z` is a
/// random-effect-only column ([`Design::re_columns`], index `p` in the
/// slopes). All weights 1, against the ordinary ML fit.
#[test]
fn gaussian_survey_re_only_slope_equals_ml_fit() {
    let (x2, y, ids, n) = two_level();
    let x = vec![1.0; n];
    let z: Vec<f64> = x2.chunks(2).map(|r| r[1]).collect();
    let ones = vec![1.0; n];
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    let spec = ModelSpec::mixed(Family::Gaussian, Re::intercept().slopes([1]));
    let d = Data::new(&x, &y, n, 1).ids(&ids).re_columns(&z, 1);
    let ml = crate::fit(&d, &spec, &opts).unwrap();
    let fit = crate::fit(
        &d.survey_weights(&[ones.to_vec(), ones.to_vec()]),
        &spec,
        &opts,
    )
    .unwrap();
    assert!(ml.converged() && fit.converged());
    assert_dev_close(fit.deviance(), -2.0 * ml.loglik(), "deviance");
    assert_within_se_own(fit.beta(), ml.beta(), ml.se(), "β");
    let scale = vech_cov_scale(&ml.varcorr[0]);
    assert_no_se_on_scale(&fit.varcorr[0], &ml.varcorr[0], &scale, "varcorr");
}

/// Survey weights times a power of two `c` leave the searched objective
/// bit for bit: the search divides it by the mean weight rounded to a power
/// of two, so ψ̂ is the same fit and ℓ scales by `c` exactly. 1024 is the
/// size of real survey weights (population counts per sampled unit).
#[test]
fn gaussian_survey_b_scale_leaves_estimates() {
    let (x, y, ids, n) = two_level();
    let (w1, w2) = unequal_weights(&ids.primary);
    let c = 1024.0;
    let (w1c, w2c): (Vec<f64>, Vec<f64>) = (
        w1.iter().map(|w| c * w).collect(),
        w2.iter().map(|w| c * w).collect(),
    );
    let d = Data::new(&x, &y, n, 2).ids(&ids);
    let opts = FitOptions::default();
    let f1 = crate::fit(
        &d.survey_weights(&[w1.to_vec(), w2.to_vec()]),
        &slope_model(),
        &opts,
    )
    .unwrap();
    let fc = crate::fit(
        &d.survey_weights(&[w1c.to_vec(), w2c.to_vec()]),
        &slope_model(),
        &opts,
    )
    .unwrap();
    assert!(f1.converged() && fc.converged());
    assert_exact(&[fc.deviance() / c], &[f1.deviance()], 1.0, "deviance / c");
    assert_exact(fc.beta(), f1.beta(), 1.0, "β");
    assert_exact(&fc.varcorr(0), &f1.varcorr(0), 1.0, "varcorr");
    assert_exact(&[fc.dispersion()], &[f1.dispersion()], 1.0, "σ̂²");
}

#[test]
fn gaussian_survey_reports_full_constants() {
    let (x, y, ids, n) = two_level();
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let fit = crate::fit(&d, &slope_model(), &FitOptions::default()).unwrap();
    assert!(fit.converged());
    assert_exact(&[fit.loglik()], &[-0.5 * fit.deviance()], 1.0, "ℓ = −dev/2");
    // N_w(1 + ln 2πσ̂²) + Σ_j b_j ln|M_j| at θ̂, M_j = I + ΛᵀZ_jᵀA Z_jΛ formed here.
    let s2 = fit.dispersion();
    let l = chol_vech_2(&fit.varcorr(0), s2);
    let mut sum = 0.0;
    for j in 0..30 {
        let (mut m00, mut m10, mut m11, mut b) = (1.0, 0.0, 1.0, 0.0);
        for i in (0..n).filter(|&i| ids.primary[i] == j) {
            let a = w1[i] / w2[i];
            let (u0, u1) = (l[0] + x[2 * i + 1] * l[1], x[2 * i + 1] * l[2]);
            m00 += a * u0 * u0;
            m10 += a * u1 * u0;
            m11 += a * u1 * u1;
            b = w2[i];
        }
        sum += b * (m00 * m11 - m10 * m10).ln();
    }
    let n_w: f64 = w1.iter().sum();
    let want = n_w * (1.0 + (2.0 * std::f64::consts::PI * s2).ln()) + sum;
    assert_exact(&[fit.deviance()], &[want], 1.0, "deviance");
}

/// Six groups of four rows, `y = 5 ± d` with each group's deviations summing
/// to 0, so every group mean is 5 and the between-group variance is 0:
/// `x` (intercept only), `y`, ids, `n`.
fn equal_means() -> (Vec<f64>, Vec<f64>, GroupIds, usize) {
    let d = [0.3, 1.1, 0.7, 0.2, 0.9, 1.4];
    let (mut y, mut ids) = (vec![], vec![]);
    for (g, &dg) in d.iter().enumerate() {
        y.extend([5.0 + dg, 5.0 - dg, 5.0 + 0.5 * dg, 5.0 - 0.5 * dg]);
        ids.extend([g as u32; 4]);
    }
    let n = y.len();
    (vec![1.0; n], y, GroupIds::new(ids), n)
}

#[test]
fn gaussian_survey_pinned_variance_is_zero() {
    let (x, y, ids, n) = equal_means();
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 1).ids(&ids).survey_weights(&levels);
    let fit = crate::fit(&d, &gaussian(), &FitOptions::default()).unwrap();
    assert!(fit.converged() && fit.singular());
    assert_eq!(fit.diagnostics.boundary, crate::Boundary::AtBoundary);
    assert_eq!(fit.diagnostics.pinned, vec![vec![true]]);
    assert_eq!((fit.varcorr(0)[0], fit.tau2[0]), (0.0, 0.0));
    assert!(fit.ranef.iter().all(|&b| b == 0.0));
    // At Σ = 0 the fit is weighted least squares: β̂ the weighted mean, σ̂²
    // the weighted mean square, −2ℓ = N_w(1 + ln 2πσ̂²).
    let n_w: f64 = w1.iter().sum();
    let mean = (0..n).map(|i| w1[i] * y[i]).sum::<f64>() / n_w;
    let s2 = (0..n).map(|i| w1[i] * (y[i] - mean).powi(2)).sum::<f64>() / n_w;
    let dev = n_w * (1.0 + (2.0 * std::f64::consts::PI * s2).ln());
    assert_exact(fit.beta(), &[mean], 1.0, "β");
    assert_exact(
        &[fit.dispersion(), fit.deviance()],
        &[s2, dev],
        1.0,
        "σ̂², −2ℓ",
    );
}

/// The pin pass on a variance below `PIN_THETA`, with an objective that
/// charges `cost` at the pinned θ = 0 against a search best of 10: a pin
/// within the slack is kept (θ = 0, bit 0 set); one past it is undone, back
/// to the sign-fixed search endpoint with nothing pinned.
fn pin_pass_at_cost(cost: f64) -> (u64, f64) {
    let ids = GroupIds::new(vec![0, 0, 1, 1]);
    let lay = Layout::new(&ModelSpec::mixed(Family::Gaussian, Re::intercept()), &ids);
    let mut theta = [-0.5 * crate::lmm::PIN_THETA];
    let mask = pin_pass(&lay, &mut theta, 10.0, |t: &[f64]| {
        10.0 + if t[0] == 0.0 { cost } else { 0.0 }
    });
    (mask, theta[0])
}

#[test]
fn pin_pass_keeps_a_free_pin() {
    assert_eq!(pin_pass_at_cost(0.0), (1, 0.0));
}

#[test]
fn pin_pass_undoes_a_pin_that_costs_more_than_the_slack() {
    assert_eq!(pin_pass_at_cost(1.0), (0, 0.5 * crate::lmm::PIN_THETA));
}

/// A between-group variance just above 0 that the pin pass sets to 0, on
/// 20 groups of 200 rows. Its pin costs a little deviance, which grows with
/// the weights; at weights the size of national population counts (×2²⁰)
/// the pin must still hold, so the fit is the same as at unit size.
#[test]
fn gaussian_survey_pin_holds_at_large_weights() {
    let (groups, per) = (20usize, 200usize);
    let n = groups * per;
    let mut st = 11u64;
    let e: Vec<f64> = (0..n).map(|_| lcg(&mut st) - 0.5).collect();
    let a: Vec<f64> = (0..groups).map(|_| lcg(&mut st) - 0.5).collect();
    let y: Vec<f64> = (0..n).map(|i| 5.0 + 0.0705 * a[i / per] + e[i]).collect();
    let ids = GroupIds::new((0..n as u32).map(|i| i / per as u32).collect());
    let x = vec![1.0; n];
    let (w1, w2) = unequal_weights(&ids.primary);
    let fit_at = |c: f64| {
        let w1: Vec<f64> = w1.iter().map(|w| c * w).collect();
        let w2: Vec<f64> = w2.iter().map(|w| c * w).collect();
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = Data::new(&x, &y, n, 1).ids(&ids).survey_weights(&levels);
        crate::fit(&d, &gaussian(), &FitOptions::default()).unwrap()
    };
    let (f1, fc) = (fit_at(1.0), fit_at(2f64.powi(20)));
    assert_eq!(f1.diagnostics.pinned, vec![vec![true]]);
    assert_eq!(fc.diagnostics.pinned, f1.diagnostics.pinned);
    assert!(fc.singular() && fc.varcorr(0)[0] == 0.0);
}

/// A rescaled or shifted slope column fits the same model: each caller-unit
/// result moves as the reparameterization `x → s·x + a` predicts, with
/// `T = [[1, −a/s], [0, 1/s]]`: β → Tβ, the block's covariance D → TDTᵀ and
/// each level's modes b → Tb. Fitted values, σ̂² and the deviance do not
/// move. Twin fits, so the SEARCH bands; β's SE is the ordinary ML fit's on
/// the arm's design, as the survey fit has none.
#[test]
fn gaussian_survey_slope_units_move_as_reparameterized() {
    let (x, y, ids, n) = two_level();
    let (w1, w2) = unequal_weights(&ids.primary);
    let fit = |x: &[f64]| {
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = Data::new(x, &y, n, 2).ids(&ids).survey_weights(&levels);
        let f = crate::fit(&d, &slope_model(), &FitOptions::default()).unwrap();
        assert!(f.converged());
        f
    };
    let base = fit(&x);
    let tf = |v: &[f64], s: f64, a: f64| [v[0] - a / s * v[1], v[1] / s];
    for (s, a) in [(1e3, 0.0), (1e-3, 0.0), (1.0, 1000.0)] {
        let arm = format!("x·{s:e}+{a}");
        let xa: Vec<f64> = x
            .chunks_exact(2)
            .flat_map(|r| [1.0, s * r[1] + a])
            .collect();
        let f = fit(&xa);
        let se = ml_fit(&xa, &y, &ids, n).se().to_vec();
        assert_within_se_own(f.beta(), &tf(base.beta(), s, a), &se, &format!("{arm}: β"));
        // D → TDTᵀ, D = [[d00, d10], [d10, d11]] in vech order.
        let v = &base.varcorr[0];
        let (d00, d10, d11) = (v[0], v[1], v[2]);
        let k = a / s;
        let want = [
            d00 - 2.0 * k * d10 + k * k * d11,
            (d10 - k * d11) / s,
            d11 / (s * s),
        ];
        let scale = vech_cov_scale(&want);
        assert_no_se_on_scale(&f.varcorr[0], &want, &scale, &format!("{arm}: varcorr"));
        let ranef: Vec<f64> = base
            .ranef
            .chunks_exact(2)
            .flat_map(|b| tf(b, s, a))
            .collect();
        let sd: Vec<f64> = (0..ranef.len())
            .map(|i| scale[[0, 2][i % 2]].sqrt())
            .collect();
        assert_no_se_on_scale(&f.ranef, &ranef, &sd, &format!("{arm}: ranef"));
        assert_dev_close(f.deviance(), base.deviance(), &format!("{arm}: deviance"));
        assert_no_se(
            &[f.dispersion()],
            &[base.dispersion()],
            &format!("{arm}: σ̂²"),
        );
        let sigma = vec![base.dispersion().sqrt(); n];
        assert_no_se_on_scale(&f.fitted, &base.fitted, &sigma, &format!("{arm}: fitted"));
    }
}

#[cfg(feature = "loop_advanced")]
#[test]
fn loop_tier_refuses_survey_weights() {
    let t = toy();
    let opts = FitOptions::default();
    let mut ws = crate::fit::build_workspace(&gaussian(), &t.ids, N, 2, &opts);
    let d = Data::new(&t.x, &t.y, N, 2).survey_weights(&t.w);
    let e = match crate::fit::fit_on(&mut ws, &d, None, &opts) {
        Err(e) => e,
        Ok(_) => panic!("the loop tier fitted survey weights"),
    };
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_names(&e, &["FitWorkspace", "glmm::fit"]);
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

/// A simulated count cell on 25 groups of 4 to 9 rows, `x = [1, x₁]` with
/// `x₁` standard normal. Binomial: `η = −0.3 + 0.6x₁ + u₀`, `u₀` SD 0.8, a
/// 0/1 response. Poisson: `η = o + 0.5 + 0.3x₁ + u₀ + u₁x₁`, SDs 0.5 and
/// 0.2, with the offset `o = ln t`, `t` in [0.5, 2). `x`, `y`, `o`, ids, `n`.
struct Cell {
    x: Vec<f64>,
    y: Vec<f64>,
    o: Vec<f64>,
    ids: GroupIds,
    n: usize,
}

fn count_cell(family: Family) -> Cell {
    let mut st = 23u64;
    let (mut x, mut y, mut o, mut ids) = (vec![], vec![], vec![], vec![]);
    for g in 0..25u32 {
        let (u0, u1) = (inf_plateau_normal(&mut st), inf_plateau_normal(&mut st));
        for _ in 0..4 + g % 6 {
            let xi = inf_plateau_normal(&mut st);
            x.extend([1.0, xi]);
            if family == binomial() {
                let eta = -0.3 + 0.6 * xi + 0.8 * u0;
                let mu = 1.0 / (1.0 + (-eta).exp());
                y.push(f64::from(u8::from(inf_plateau_lcg_next(&mut st) < mu)));
                o.push(0.0);
            } else {
                let off = (0.5 + 1.5 * inf_plateau_lcg_next(&mut st)).ln();
                let eta = off + 0.5 + 0.3 * xi + 0.5 * u0 + 0.2 * u1 * xi;
                y.push(inf_plateau_poisson(&mut st, eta.exp()));
                o.push(off);
            }
            ids.push(g);
        }
    }
    let n = y.len();
    Cell {
        x,
        y,
        o,
        ids: GroupIds::new(ids),
        n,
    }
}

/// The model of a count cell: `(1 | g)` on binomial, `(1 + x | g)` on Poisson.
fn count_spec(family: Family) -> ModelSpec {
    let re = if family == binomial() {
        Re::intercept()
    } else {
        Re::intercept().slopes([1])
    };
    ModelSpec::mixed(family, re)
}

/// The cell's data, with its offset on Poisson.
fn cell_data(c: &Cell, family: Family) -> Data<'_> {
    let d = Data::new(&c.x, &c.y, c.n, 2).ids(&c.ids);
    if family == poisson() {
        d.offset(&c.o)
    } else {
        d
    }
}

/// `Σ_j T_j` of `data` (survey weights set) on `spec` at `nagq` nodes, at the
/// estimates of the ordinary fit `fit`, on the standardized design the
/// ordinary fit searches.
pub(super) fn count_terms_at_fit(
    data: &Data<'_>,
    spec: &ModelSpec,
    fit: &crate::Fit,
    nagq: u8,
) -> f64 {
    let lay = Layout::new(spec, data.design.ids.unwrap());
    let map = column_scaling(data, spec);
    let g = Groups::new(data, spec, &map);
    let theta = start_theta(fit, &lay, 1.0, &map);
    let mut beta = fit.beta().to_vec();
    map.beta_to_internal(&mut beta);
    let (mut modes, mut out) = (vec![0.0; g.n_modes()], vec![0.0; g.n_groups()]);
    assert!(count_terms(
        &g,
        &mut CountWork::new(&g, &lay, spec.family, nagq),
        &lay.lambda(&theta),
        &beta,
        &mut modes,
        &mut out
    ));
    out.iter().sum()
}

/// At the ordinary fit's estimates with all weights 1, `−2 Σ T_j` is the
/// ordinary fit's `−2 loglik` (its deviance plus the family's full constant).
/// Both sides solve the modes, so the DEVIANCE band, two-sided.
fn assert_unit_terms_match(spec: ModelSpec, nagq: u8) {
    let family = spec.family;
    let c = count_cell(family);
    let opts = FitOptions {
        nagq,
        ..FitOptions::default()
    };
    let d = cell_data(&c, family);
    let fit = crate::fit(&d, &spec, &opts).unwrap();
    assert!(fit.converged());
    let ones = vec![1.0; c.n];
    let sum = count_terms_at_fit(
        &d.survey_weights(&[ones.to_vec(), ones.to_vec()]),
        &spec,
        &fit,
        nagq,
    );
    assert_dev_close(
        -2.0 * sum,
        -2.0 * fit.loglik(),
        &format!("{}, nagq {nagq}: -2 Σ T_j", family.words()),
    );
}

#[test]
fn counts_unit_weights_match_laplace_deviance() {
    assert_unit_terms_match(count_spec(binomial()), 1);
    assert_unit_terms_match(count_spec(poisson()), 1);
}

/// q = 1 on binomial, q = 2 on Poisson, and Poisson `(0 + x | g)`, whose
/// hidden intercept column the grid skips.
#[test]
fn counts_unit_weights_match_agq7_deviance() {
    assert_unit_terms_match(count_spec(binomial()), 7);
    assert_unit_terms_match(count_spec(poisson()), 7);
    let re = Re::intercept().terms([crate::ReTerm::no_intercept().slopes([1])]);
    assert_unit_terms_match(ModelSpec::mixed(poisson(), re), 7);
}

/// At one node, `T_j = b_j [−½ ln|H_j| + h_j(v̂_j)]`, with `h_j` and the 2 × 2
/// `H_j` formed here at the returned modes, on the caller's design.
#[test]
fn counts_nagq1_is_laplace() {
    let c = count_cell(poisson());
    let spec = count_spec(poisson());
    let (w1, w2) = unequal_weights(&c.ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = cell_data(&c, poisson()).survey_weights(&levels);
    let g = Groups::new(&d, &spec, ColumnScaling::IDENTITY);
    let lay = Layout::new(&spec, &c.ids);
    let (theta, beta) = ([0.5, 0.05, 0.2], [0.5, 0.3]);
    let (mut modes, mut out) = (vec![0.0; 25 * 2], vec![0.0; 25]);
    assert!(count_terms(
        &g,
        &mut CountWork::new(&g, &lay, poisson(), 1),
        &lay.lambda(&theta),
        &beta,
        &mut modes,
        &mut out
    ));
    let ln_fact = |y: f64| (2..=y as u64).map(|k| (k as f64).ln()).sum::<f64>();
    let mut want = vec![0.0; 25];
    for (j, w) in want.iter_mut().enumerate() {
        let v = &modes[2 * j..2 * j + 2];
        let (u0, u1) = (theta[0] * v[0], theta[1] * v[0] + theta[2] * v[1]);
        let (mut h, mut b, mut m00, mut m10, mut m11) =
            (-0.5 * (v[0] * v[0] + v[1] * v[1]), 0.0, 1.0, 0.0, 1.0);
        for i in (0..c.n).filter(|&i| c.ids.primary[i] == j as u32) {
            let (a, xi) = (w1[i] / w2[i], c.x[2 * i + 1]);
            let eta = c.o[i] + beta[0] + beta[1] * xi + u0 + u1 * xi;
            h += a * (c.y[i] * eta - eta.exp() - ln_fact(c.y[i]));
            // U_i = z_iᵀΛ = [θ₀ + x θ₁, x θ₂].
            let (z0, z1) = (theta[0] + xi * theta[1], xi * theta[2]);
            m00 += a * eta.exp() * z0 * z0;
            m10 += a * eta.exp() * z1 * z0;
            m11 += a * eta.exp() * z1 * z1;
            b = w2[i];
        }
        *w = b * (h - 0.5 * (m00 * m11 - m10 * m10).ln());
    }
    assert_exact(&out, &want, 1.0, "T_j");
}

/// One Poisson group of 4 rows, `a = [1, 3, 0.5, 2]`, `b = 1`, q = 1, at
/// `nagq = 25` (`consts::MAX_NAGQ`): `T_j` against
/// `ln ∫ Π_i f(y_i | η_i)^{a_i} φ(u; 0, σ²) du` by the trapezoid rule on 4001
/// points of `[−12σ, 12σ]`, summed as a log-sum-exp.
#[test]
fn counts_level1_matches_brute_force() {
    let x1 = [0.3, -0.8, 1.2, 0.1];
    let x: Vec<f64> = x1.iter().flat_map(|&v| [1.0, v]).collect();
    let y = [2.0, 0.0, 5.0, 1.0];
    let a = [1.0, 3.0, 0.5, 2.0];
    let b = [1.0; 4];
    let ids = GroupIds::new(vec![0; 4]);
    let levels = [a.to_vec(), b.to_vec()];
    let d = Data::new(&x, &y, 4, 2).ids(&ids).survey_weights(&levels);
    let spec = ModelSpec::mixed(poisson(), Re::intercept());
    let g = Groups::new(&d, &spec, ColumnScaling::IDENTITY);
    let lay = Layout::new(&spec, &ids);
    let (sigma, beta) = (0.7_f64, [0.2, 0.4]);
    let (mut modes, mut out) = (vec![0.0], vec![0.0]);
    assert!(count_terms(
        &g,
        &mut CountWork::new(&g, &lay, poisson(), crate::consts::MAX_NAGQ),
        &lay.lambda(&[sigma]),
        &beta,
        &mut modes,
        &mut out
    ));
    let (k, h) = (4001, 24.0 * sigma / 4000.0);
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    let ln_fact = |y: f64| (2..=y as u64).map(|k| (k as f64).ln()).sum::<f64>();
    let logs: Vec<f64> = (0..k)
        .map(|m| {
            let u = -12.0 * sigma + m as f64 * h;
            let lik: f64 = (0..4)
                .map(|i| {
                    let eta = beta[0] + beta[1] * x1[i] + u;
                    a[i] * (y[i] * eta - eta.exp() - ln_fact(y[i]))
                })
                .sum();
            let end = if m == 0 || m == k - 1 { 0.5 } else { 1.0 };
            lik - 0.5 * (ln2pi + 2.0 * sigma.ln()) - u * u / (2.0 * sigma * sigma) + (end * h).ln()
        })
        .collect();
    let top = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let brute = top + logs.iter().map(|l| (l - top).exp()).sum::<f64>().ln();
    assert_dev_close(-2.0 * out[0], -2.0 * brute, "-2 T_j");
}

/// A group of one row with `y = 0`: its mode is held finite by the
/// `−½‖v‖²` term, so its term is finite, at Laplace and at AGQ.
#[test]
fn counts_one_row_group_is_finite() {
    let x = [1.0, 0.4, 1.0, -0.2, 1.0, 0.9];
    let y = [0.0, 1.0, 0.0];
    let ids = GroupIds::new(vec![0, 1, 1]);
    let w = [1.0; 3];
    for family in [binomial(), poisson()] {
        let levels = [w.to_vec(), w.to_vec()];
        let d = Data::new(&x, &y, 3, 2).ids(&ids).survey_weights(&levels);
        let spec = ModelSpec::mixed(family, Re::intercept());
        let g = Groups::new(&d, &spec, ColumnScaling::IDENTITY);
        let lay = Layout::new(&spec, &ids);
        for nagq in [1, 7] {
            let (mut modes, mut out) = (vec![0.0; 2], vec![0.0; 2]);
            let ok = count_terms(
                &g,
                &mut CountWork::new(&g, &lay, family, nagq),
                &lay.lambda(&[2.0]),
                &[0.1, 0.3],
                &mut modes,
                &mut out,
            );
            assert!(ok && out[0].is_finite() && modes[0].is_finite(), "{out:?}");
        }
    }
}

#[test]
fn count_survey_unit_weights_equal_ordinary_fit() {
    for family in [binomial(), poisson()] {
        let c = count_cell(family);
        let spec = count_spec(family);
        let ones = vec![1.0; c.n];
        for nagq in [1, 7] {
            let what = |s: &str| format!("{}, nagq {nagq}: {s}", family.words());
            let opts = FitOptions {
                nagq,
                ..FitOptions::default()
            };
            let d = cell_data(&c, family);
            let ord = crate::fit(&d, &spec, &opts).unwrap();
            let fit = crate::fit(
                &d.survey_weights(&[ones.to_vec(), ones.to_vec()]),
                &spec,
                &opts,
            )
            .unwrap();
            assert!(ord.converged() && fit.converged(), "{}", what("converged"));
            assert_dev_close(fit.deviance(), -2.0 * ord.loglik(), &what("deviance"));
            assert_within_se_own(fit.beta(), ord.beta(), ord.se(), &what("β"));
            let scale = vech_cov_scale(&ord.varcorr[0]);
            assert_no_se_on_scale(&fit.varcorr[0], &ord.varcorr[0], &scale, &what("varcorr"));
            assert_eq!(fit.objective, ord.objective);
        }
    }
}

/// As `gaussian_survey_b_scale_leaves_estimates`, on the binomial cell.
#[test]
fn count_survey_b_scale_leaves_estimates() {
    let c = count_cell(binomial());
    let (w1, w2) = unequal_weights(&c.ids.primary);
    let k = 1024.0;
    let (w1c, w2c): (Vec<f64>, Vec<f64>) = (
        w1.iter().map(|w| k * w).collect(),
        w2.iter().map(|w| k * w).collect(),
    );
    let spec = count_spec(binomial());
    let d = cell_data(&c, binomial());
    let opts = FitOptions::default();
    let f1 = crate::fit(&d.survey_weights(&[w1.to_vec(), w2.to_vec()]), &spec, &opts).unwrap();
    let fc = crate::fit(
        &d.survey_weights(&[w1c.to_vec(), w2c.to_vec()]),
        &spec,
        &opts,
    )
    .unwrap();
    assert!(f1.converged() && fc.converged());
    assert_exact(&[fc.deviance() / k], &[f1.deviance()], 1.0, "deviance / c");
    assert_exact(fc.beta(), f1.beta(), 1.0, "β");
    assert_exact(&fc.varcorr(0), &f1.varcorr(0), 1.0, "varcorr");
}

/// Twelve binomial groups with the same rows (`x`, `y` and the conditional
/// weights `a_i`), group weights `b_j` in 1 to 4: every group's term is the
/// same function times `b_j`, and identical groups put the variance's
/// optimum at 0. The ordinary start fit is singular too, so the search
/// starts at 0, at the unweighted β, which the weights `a_i` move.
#[test]
fn count_survey_singular_start() {
    let xr = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
    let yr = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let groups = 12u32;
    let x: Vec<f64> = (0..groups)
        .flat_map(|_| xr.iter().flat_map(|&v| [1.0, v]))
        .collect();
    let y: Vec<f64> = (0..groups).flat_map(|_| yr).collect();
    let n = y.len();
    let ids = GroupIds::new((0..n as u32).map(|i| i / 6).collect());
    let ar = [1.0, 2.0, 1.0, 3.0, 2.0, 1.0];
    let w2: Vec<f64> = (0..n).map(|i| 1.0 + (i / 6 % 4) as f64).collect();
    let w: Vec<f64> = (0..n).map(|i| w2[i] * ar[i % 6]).collect();
    let levels = [w.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let fit = crate::fit(&d, &count_spec(binomial()), &FitOptions::default()).unwrap();
    assert!(fit.converged() && fit.singular());
    assert_eq!(fit.diagnostics.boundary, crate::Boundary::AtBoundary);
    assert_eq!(fit.diagnostics.pinned, vec![vec![true]]);
    assert_eq!((fit.varcorr(0)[0], fit.tau2[0]), (0.0, 0.0));
    assert!(fit.ranef.iter().all(|&b| b == 0.0));
    // At Σ = 0, T_j = b_j Σ_i a_i ln f(y_i | x_iβ): the binomial GLM with
    // prior weights level1, whose `ln C(w, wy)` is 0 on a 0/1 response. Two
    // glmm searches of one objective, so SEARCH_SE_OWN and DEVIANCE.
    let glm = crate::fit(
        &Data::new(&x, &y, n, 2).weights(&w),
        &ModelSpec::fixed(binomial()),
        &FitOptions::default(),
    )
    .unwrap();
    assert!(glm.converged());
    assert_dev_close(fit.deviance(), -2.0 * glm.loglik(), "deviance");
    assert_within_se_own(fit.beta(), glm.beta(), glm.se(), "β");
}

/// One binomial group with every `y` 1, and a group of one row: the mode
/// terms bound both groups' modes, so the fit converges.
#[test]
fn count_survey_all_equal_group() {
    let mut c = count_cell(binomial());
    let mut ids = c.ids.primary.clone();
    for i in 0..c.n {
        if ids[i] == 0 {
            c.y[i] = 1.0;
        }
    }
    ids[c.n - 1] = 25;
    c.ids = GroupIds::new(ids);
    let (w1, w2) = unequal_weights(&c.ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = cell_data(&c, binomial()).survey_weights(&levels);
    let fit = crate::fit(&d, &count_spec(binomial()), &FitOptions::default()).unwrap();
    assert!(fit.converged());
    assert!(fit.ranef.iter().all(|b| b.is_finite()));
}

/// A converged survey fit of `d` on `spec` at `nagq` nodes, with the pieces
/// its sandwich reads.
pub(super) struct Pieces {
    fit: crate::Fit,
    pub(super) g: Groups,
    pub(super) lay: Layout,
    pub(super) map: ColumnScaling,
    pub(super) psi: Psi,
}

pub(super) fn pieces(d: &Data<'_>, spec: &ModelSpec, nagq: u8) -> Pieces {
    let opts = FitOptions {
        nagq,
        ..FitOptions::default()
    };
    let fit = crate::fit(d, spec, &opts).unwrap();
    assert!(fit.converged());
    let lay = Layout::new(spec, d.design.ids.unwrap());
    let map = column_scaling(d, spec);
    let g = Groups::new(d, spec, &map);
    let scale = if spec.family == Family::Gaussian {
        fit.dispersion()
    } else {
        1.0
    };
    let psi = Psi::new(&fit, &lay, &map, &start_theta(&fit, &lay, scale, &map));
    Pieces {
        fit,
        g,
        lay,
        map,
        psi,
    }
}

impl Pieces {
    /// The terms as the fit's sandwich evaluates them, the modes starting at 0.
    fn terms(&self, family: Family, nagq: u8) -> KernelTerms<'_> {
        let modes = vec![0.0; self.g.n_modes()];
        KernelTerms::new(
            &self.g, &self.lay, &self.map, &self.psi, family, nagq, modes,
        )
    }

    /// `I` and the scores by finite differences at the fit's steps.
    fn finite_differences(&self, family: Family, nagq: u8) -> (Vec<f64>, Vec<f64>) {
        let psi = &self.psi;
        let h = steps(&psi.hat, &psi.held, &psi.kinds, &psi.beta_unit);
        let n = self.g.n_groups();
        information(&mut self.terms(family, nagq), &psi.hat, &psi.held, &h, n)
    }

    /// `I` and the scores from the hyper-dual pass.
    fn exact(&self, family: Family, nagq: u8) -> (Vec<f64>, Vec<f64>) {
        let psi = &self.psi;
        exact(
            &mut self.terms(family, nagq),
            &psi.hat,
            &psi.held,
            self.g.n_groups(),
        )
    }

    /// The free coordinates of ψ.
    fn free(&self) -> Vec<usize> {
        (0..self.psi.hat.len())
            .filter(|&a| !self.psi.held[a])
            .collect()
    }
}

/// The scale `√(M_aa·M_bb)` of each entry of the `k × k` row-major `m`.
fn cov_scale(m: &[f64], k: usize) -> Vec<f64> {
    (0..k * k)
        .map(|i| (m[(i / k) * (k + 1)] * m[(i % k) * (k + 1)]).sqrt())
        .collect()
}

/// `Σ_j T_j` at ψ̂ through the map from ψ to the kernel's point is the
/// fit's log-likelihood: the round trip through the caller's units moves
/// θ̂ and β̂ by rounding only.
#[test]
fn sandwich_terms_at_estimates_give_loglik() {
    let (x, y, ids, n) = two_level();
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let mut cases = vec![(pieces(&d, &slope_model(), 1), Family::Gaussian, 1)];
    let cells = [count_cell(poisson()), count_cell(binomial())];
    let weights: Vec<_> = cells
        .iter()
        .map(|c| unequal_weights(&c.ids.primary))
        .collect();
    for ((c, (w1, w2)), (family, nagq)) in cells
        .iter()
        .zip(&weights)
        .zip([(poisson(), 1), (binomial(), 7)])
    {
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = cell_data(c, family).survey_weights(&levels);
        cases.push((pieces(&d, &count_spec(family), nagq), family, nagq));
    }
    for (pc, family, nagq) in &cases {
        let mut out = vec![0.0; pc.g.n_groups()];
        assert!(pc.terms(*family, *nagq).eval(&pc.psi.hat, &mut out));
        let what = format!("{}, nagq {nagq}: Σ T_j(ψ̂)", family.words());
        assert_exact(&[out.iter().sum()], &[pc.fit.loglik()], 1.0, &what);
    }
}

/// With all weights 1 the β block of `I` is the ML information of β, so its
/// inverse is the ordinary ML fit's `vcov` (sleepstudy, `(1 | Subject)`).
/// Two searches: SEARCH, no SE.
#[test]
fn sandwich_bread_matches_ml_vcov() {
    let s = sleepstudy();
    let ones = vec![1.0; s.n];
    let plain = Data::new(&s.x, &s.y, s.n, 2).ids(&s.ids);
    let pc = pieces(
        &plain.survey_weights(&[ones.to_vec(), ones.to_vec()]),
        &gaussian(),
        1,
    );
    let (info, _) = pc.exact(Family::Gaussian, 1);
    let k = pc.psi.hat.len();
    let (a, b, c) = (info[0], info[1], info[k + 1]);
    let det = a * c - b * b;
    let inv = [c / det, -b / det, -b / det, a / det];
    let opts = FitOptions {
        reml: Some(false),
        ..FitOptions::default()
    };
    let ml = crate::fit(&plain, &gaussian(), &opts).unwrap();
    assert!(ml.converged());
    assert_no_se_on_scale(&inv, ml.vcov(), &cov_scale(ml.vcov(), 2), "(I_ββ)⁻¹");
}

/// Two groups, `(1 | g)`, every `a_i` 1 and `b = (2, 3)`, at a ψ that is not
/// the estimate. Then `T_j = b_j·ln N(y_j; X_jβ, V_j)`, `V_j = σ²I + σ_u²11ᵀ`,
/// whose score is, with `w = V⁻¹e` and `V⁻¹ = (I − c11ᵀ)/σ²`,
/// `c = σ_u²/(σ² + mσ_u²)`: `b·Xᵀw` on β, `b/2·((1ᵀw)² − 1ᵀV⁻¹1)` on σ_u² and
/// `b/2·(wᵀw − tr V⁻¹)` on σ². `J = n/(n − 1)·Σ_j s_j s_jᵀ` with
/// `n/(n − 1) = 2`. The exact scores against the closed form: EXACT.
#[test]
fn sandwich_meat_two_groups_by_hand() {
    let x1 = [0.4, -0.7, 1.1, 0.2, -1.3, 0.9, 0.5];
    let x: Vec<f64> = x1.iter().flat_map(|&v| [1.0, v]).collect();
    let y = [1.9, 0.3, 2.4, 0.8, -0.6, 2.2, 1.0];
    let grp = [0usize, 0, 0, 1, 1, 1, 1];
    let w: Vec<f64> = grp.iter().map(|&j| [2.0, 3.0][j]).collect();
    let ids = GroupIds::new(grp.iter().map(|&j| j as u32).collect());
    let levels = [w.to_vec(), w.to_vec()];
    let d = Data::new(&x, &y, 7, 2).ids(&ids).survey_weights(&levels);
    let spec = gaussian();
    let g = Groups::new(&d, &spec, ColumnScaling::IDENTITY);
    let lay = Layout::new(&spec, &ids);
    let psi = [1.0, 0.5, 0.6, 1.3];
    let kinds = [
        ParamKind::Beta,
        ParamKind::Beta,
        ParamKind::Var(0, 0),
        ParamKind::Sigma2,
    ];
    let held = [false; 4];
    // Λ = √(σ_u²/σ²) on the caller's design.
    struct Hand<'a>(&'a Groups);
    impl Terms for Hand<'_> {
        fn eval<T: Scalar>(&mut self, p: &[T], out: &mut [T]) -> bool {
            gaussian_terms_at(self.0, &[(p[2] / p[3]).sqrt()], &p[..2], p[3], out);
            out.iter().all(|t| t.value().is_finite())
        }
    }
    let _ = (&lay, &kinds);
    let (_, scores) = exact(&mut Hand(&g), &psi, &held, 2);
    let got = meat(&scores, 4, 2);
    let (su, s2) = (psi[2], psi[3]);
    let mut want = [0.0; 16];
    for j in 0..2 {
        let rows: Vec<usize> = (0..7).filter(|&i| grp[i] == j).collect();
        let m = rows.len() as f64;
        let c = su / (s2 + m * su);
        let e: Vec<f64> = rows
            .iter()
            .map(|&i| y[i] - psi[0] - psi[1] * x1[i])
            .collect();
        let sum_e: f64 = e.iter().sum();
        let wv: Vec<f64> = e.iter().map(|ei| (ei - c * sum_e) / s2).collect();
        let b = [2.0, 3.0][j];
        let sum_w: f64 = wv.iter().sum();
        let s = [
            b * sum_w,
            b * rows.iter().zip(&wv).map(|(&i, wi)| x1[i] * wi).sum::<f64>(),
            0.5 * b * (sum_w * sum_w - m * (1.0 - c * m) / s2),
            0.5 * b * (wv.iter().map(|v| v * v).sum::<f64>() - m * (1.0 - c) / s2),
        ];
        for a in 0..4 {
            for bb in 0..4 {
                want[a * 4 + bb] += 2.0 * s[a] * s[bb];
            }
        }
    }
    assert_exact_on_scale(&got, &want, &cov_scale(&want, 4), "J");
}

/// The finite differences evaluate the terms `1 + 2k + 2k(k − 1)` times for
/// `k` free coordinates: once at ψ̂, twice per coordinate (the scores and the
/// diagonal of `I` share them) and four times per pair. Binomial `(1 | g)`,
/// `k = 3`.
#[test]
fn sandwich_term_evaluation_count() {
    let c = count_cell(binomial());
    let (w1, w2) = unequal_weights(&c.ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = cell_data(&c, binomial()).survey_weights(&levels);
    let pc = pieces(&d, &count_spec(binomial()), 7);
    let psi = &pc.psi;
    let k = psi.held.iter().filter(|&&h| !h).count();
    assert_eq!(k, 3);
    let mut terms = Counted::new(pc.terms(binomial(), 7));
    let h = steps(&psi.hat, &psi.held, &psi.kinds, &psi.beta_unit);
    let (info, scores) = information(&mut terms, &psi.hat, &psi.held, &h, pc.g.n_groups());
    let sw = cov_from(&info, &scores, &psi.held, &psi.kinds, pc.g.n_groups());
    assert!(sw.information_pd);
    assert_eq!((terms.f64, terms.dual), (1 + 2 * k + 2 * k * (k - 1), 0));
}

/// [`Terms`] that counts its evaluations: on `f64` and on a dual scalar.
struct Counted<I> {
    inner: I,
    f64: usize,
    dual: usize,
}

impl<I: Terms> Counted<I> {
    fn new(inner: I) -> Self {
        Counted {
            inner,
            f64: 0,
            dual: 0,
        }
    }
}

impl<I: Terms> Terms for Counted<I> {
    fn eval<T: Scalar>(&mut self, psi: &[T], out: &mut [T]) -> bool {
        if T::IS_F64 {
            self.f64 += 1;
        } else {
            self.dual += 1;
        }
        self.inner.eval(psi, out)
    }
}

/// `(1 | g)` data on 30 groups of 8 rows, `y = 500·c + 0.8·x + u + e` with
/// `x` standard normal times `c`, `u` of variance 0.004·c² and `e` of SD
/// 0.1·c: `c` changes the units of `y` and `x` together. `x`, `y`, ids, `n`.
fn small_variance_cell(c: f64) -> (Vec<f64>, Vec<f64>, GroupIds, usize) {
    let mut st = 5u64;
    let (mut x, mut y, mut ids) = (vec![], vec![], vec![]);
    for j in 0..30u32 {
        let u = 0.004f64.sqrt() * inf_plateau_normal(&mut st);
        for _ in 0..8 {
            let xi = inf_plateau_normal(&mut st);
            x.extend([1.0, c * xi]);
            y.push(c * (500.0 + 0.8 * xi + u + 0.1 * inf_plateau_normal(&mut st)));
            ids.push(j);
        }
    }
    let n = y.len();
    (x, y, GroupIds::new(ids), n)
}

/// The SEs of every coordinate of a survey fit, the root diagonal of `V`.
fn survey_ses(fit: &crate::Fit) -> Vec<f64> {
    let info = fit.survey().unwrap();
    let k = info.names().len();
    (0..k).map(|a| info.vcov()[a * k + a].sqrt()).collect()
}

/// A variance of 0.004 and a σ² of 0.01 next to an intercept of 500. The
/// fit's SEs (the exact pass) match the Richardson extrapolation `(4·V(h/2) − V(h))/3` of the
/// sandwich at the fit's steps `h`, which cancels the `h²` truncation error
/// of the finite differences. `V(λh)` is the sandwich over
/// `φ = ψ̂ + (ψ − ψ̂)/λ`, whose steps are the fit's, times `λ²`. Finite
/// differences on both sides: SEARCH, no SE.
#[test]
fn sandwich_small_variance_large_beta() {
    let (x, y, ids, n) = small_variance_cell(1.0);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let pc = pieces(&d, &gaussian(), 1);
    assert!(!pc.fit.singular());
    let psi = &pc.psi;
    let k = psi.hat.len();
    // `ψ = ψ̂ + λ(φ − ψ̂)`.
    struct Scaled<'a> {
        inner: KernelTerms<'a>,
        hat: &'a [f64],
        lambda: f64,
    }
    impl Terms for Scaled<'_> {
        fn eval<T: Scalar>(&mut self, phi: &[T], out: &mut [T]) -> bool {
            let at: Vec<T> = phi
                .iter()
                .zip(self.hat)
                .map(|(&p, &h)| T::from_f64(h) + (p - T::from_f64(h)).scale(self.lambda))
                .collect();
            self.inner.eval(&at, out)
        }
    }
    let n = pc.g.n_groups();
    let v_at = |lambda: f64| {
        let mut scaled = Scaled {
            inner: pc.terms(Family::Gaussian, 1),
            hat: &psi.hat,
            lambda,
        };
        let h = steps(&psi.hat, &psi.held, &psi.kinds, &psi.beta_unit);
        let (info, scores) = information(&mut scaled, &psi.hat, &psi.held, &h, n);
        let sw = cov_from(&info, &scores, &psi.held, &psi.kinds, n);
        sw.v.iter()
            .map(|v| lambda * lambda * v)
            .collect::<Vec<f64>>()
    };
    let (full, half) = (v_at(1.0), v_at(0.5));
    let want: Vec<f64> = (0..k)
        .map(|a| ((4.0 * half[a * k + a] - full[a * k + a]) / 3.0).sqrt())
        .collect();
    assert_no_se(&survey_ses(&pc.fit), &want, "SE against Richardson");
}

/// The same survey fit with `y` and `x` in units 1000 times smaller: every
/// SE moves with its coordinate's units (`β₀` and the SDs by 1000, `β₁` not
/// at all), because each finite-difference step is a fraction of its
/// coordinate's own scale. Two searches and finite differences: SEARCH, no
/// SE.
#[test]
fn sandwich_steps_do_not_depend_on_units() {
    let fit_at = |c: f64| {
        let (x, y, ids, n) = small_variance_cell(c);
        let (w1, w2) = unequal_weights(&ids.primary);
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
        let fit = crate::fit(&d, &gaussian(), &FitOptions::default()).unwrap();
        assert!(fit.converged() && !fit.singular());
        survey_ses(&fit)
    };
    let (base, scaled) = (fit_at(1.0), fit_at(1000.0));
    let units = [1e3, 1.0, 1e6, 1e6];
    let rel: Vec<f64> = scaled.iter().zip(units).map(|(s, u)| s / u).collect();
    assert_no_se(&rel, &base, "SEs in the caller's units / 1000");
}

/// [`sandwich_steps_do_not_depend_on_units`] on the finite-difference
/// route: `steps`, `information` and `cov_from` at each fit's own steps.
#[test]
fn sandwich_fd_steps_do_not_depend_on_units() {
    let fd_at = |c: f64| {
        let (x, y, ids, n) = small_variance_cell(c);
        let (w1, w2) = unequal_weights(&ids.primary);
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
        let pc = pieces(&d, &gaussian(), 1);
        assert!(!pc.fit.singular());
        let (info, scores) = pc.finite_differences(Family::Gaussian, 1);
        let psi = &pc.psi;
        let sw = cov_from(&info, &scores, &psi.held, &psi.kinds, pc.g.n_groups());
        let k = psi.hat.len();
        (0..k).map(|a| sw.v[a * k + a].sqrt()).collect::<Vec<f64>>()
    };
    let (base, scaled) = (fd_at(1.0), fd_at(1000.0));
    let units = [1e3, 1.0, 1e6, 1e6];
    let rel: Vec<f64> = scaled.iter().zip(units).map(|(s, u)| s / u).collect();
    assert_no_se(&rel, &base, "FD SEs in the caller's units / 1000");
}

/// A term function whose `I` is indefinite: every entry of `V` is NaN, and
/// on a fit every SE, with `Note::SandwichInformationNotPd`.
#[test]
fn sandwich_information_not_pd_gives_nan_and_note() {
    let kinds = [ParamKind::Beta, ParamKind::Beta];
    struct Indefinite;
    impl Terms for Indefinite {
        fn eval<T: Scalar>(&mut self, p: &[T], out: &mut [T]) -> bool {
            out[0] = p[0] * p[0] - p[1] * p[1];
            out[1] = T::ZERO;
            true
        }
    }
    let sw = sandwich(
        &mut Indefinite,
        &[0.3, 0.2],
        &[false; 2],
        &kinds,
        &[1.0; 2],
        2,
    );
    assert!(!sw.information_pd && sw.v.iter().all(|v| v.is_nan()));
    let (x, y, ids, n) = two_level();
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let mut fit = crate::fit(&d, &slope_model(), &FitOptions::default()).unwrap();
    let kinds = fit.survey().unwrap().kinds().to_vec();
    let k = kinds.len();
    let sw = Sandwich {
        v: vec![f64::NAN; k * k],
        kinds,
        information_pd: false,
    };
    let estimate = fit.survey().unwrap().estimate().to_vec();
    apply_sandwich(&mut fit, sw, estimate, &crate::SeFor::All);
    assert!(fit.se().iter().chain(fit.vcov()).all(|v| v.is_nan()));
    let not_pd = |n: &crate::Note| matches!(n, crate::Note::SandwichInformationNotPd);
    assert!(fit.diagnostics.notes.iter().any(not_pd));
}

/// A Gaussian `(1 + x | g)` survey fit carries `V` over
/// `(β₀, β₁, σ₀₀, σ₁₀, σ₁₁, σ²)`; its β block is `vcov` and `se` its root
/// diagonal. Its `estimate` is β̂, the vech of Σ̂ and σ̂², and `variance`
/// flags σ₀₀, σ₁₁ and σ².
#[test]
fn survey_fit_carries_v() {
    let (x, y, ids, n) = two_level();
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let fit = crate::fit(&d, &slope_model(), &FitOptions::default()).unwrap();
    assert!(fit.converged() && !fit.singular());
    let info = fit.survey().unwrap();
    let want: Vec<String> = [
        "beta[0]",
        "beta[1]",
        "cov[0][0,0]",
        "cov[0][1,0]",
        "cov[0][1,1]",
        "sigma2",
    ]
    .map(String::from)
    .to_vec();
    assert_eq!(info.names(), want.as_slice());
    let k = want.len();
    assert_eq!(info.vcov().len(), k * k);
    assert!(info.vcov().iter().all(|v| v.is_finite()));
    for a in 0..2 {
        assert_eq!(fit.se()[a], info.vcov()[a * k + a].sqrt());
        for b in 0..2 {
            assert_eq!(fit.vcov()[a * 2 + b], info.vcov()[a * k + b]);
        }
    }
    let mut psi = fit.beta().to_vec();
    psi.extend(fit.varcorr(0).iter().enumerate().filter_map(|(i, &v)| {
        let (r, c) = (i / 2, i % 2);
        (r >= c).then_some(v)
    }));
    psi.push(fit.dispersion());
    assert_eq!(info.estimate(), psi.as_slice());
    assert_eq!(info.variance(), [false, false, true, false, true, true]);
    assert_eq!(
        names(&[ParamKind::Beta, ParamKind::Sigma2]),
        ["beta[0]", "sigma2"]
    );
}

/// `(1 + x | g)` data on 25 groups of 6 to 11 rows, `x` standard normal or
/// (`binary`) 0/1, group effects `u₀` (SD `sd0`) and `u₁ = slope·u₀ + sd1·z`:
/// the Poisson cell `η = 0.5 + 0.3x + u₀ + u₁x`, the binomial (0/1) one
/// `η = −0.3 + 0.6x + u₀ + u₁x`, or the Gaussian one
/// `y = 2 + 0.5x + u₀ + u₁x + e`, `e` SD 1. `x`, `y`, ids, `n`.
fn slope_cell(
    family: Family,
    (sd0, slope, sd1): (f64, f64, f64),
    binary: bool,
    seed: u64,
) -> (Vec<f64>, Vec<f64>, GroupIds, usize) {
    let mut st = seed;
    let (mut x, mut y, mut ids) = (vec![], vec![], vec![]);
    for j in 0..25u32 {
        let u0 = sd0 * inf_plateau_normal(&mut st);
        let u1 = slope * u0 + sd1 * inf_plateau_normal(&mut st);
        for _ in 0..6 + j % 6 {
            let xi = if binary {
                f64::from(u8::from(inf_plateau_lcg_next(&mut st) < 0.5))
            } else {
                inf_plateau_normal(&mut st)
            };
            x.extend([1.0, xi]);
            y.push(if family == Family::Gaussian {
                2.0 + 0.5 * xi + u0 + u1 * xi + inf_plateau_normal(&mut st)
            } else if family == binomial() {
                let mu = 1.0 / (1.0 + (0.3 - 0.6 * xi - u0 - u1 * xi).exp());
                f64::from(u8::from(inf_plateau_lcg_next(&mut st) < mu))
            } else {
                inf_plateau_poisson(&mut st, (0.5 + 0.3 * xi + u0 + u1 * xi).exp())
            });
            ids.push(j);
        }
    }
    let n = y.len();
    (x, y, GroupIds::new(ids), n)
}

/// The survey fit of a [`slope_cell`] on `(1 + x | g)` with unequal weights,
/// asserted converged and singular.
fn singular_slope_fit(family: Family, sds: (f64, f64, f64), binary: bool, seed: u64) -> crate::Fit {
    let (x, y, ids, n) = slope_cell(family, sds, binary, seed);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let spec = ModelSpec::mixed(family, Re::intercept().slopes([1]));
    let fit = crate::fit(&d, &spec, &FitOptions::default()).unwrap();
    assert!(fit.converged() && fit.singular(), "{:?}", fit.varcorr(0));
    fit
}

/// The rows of `V` named `held` are all NaN, every other entry finite, and
/// so is every SE.
#[track_caller]
fn assert_held(fit: &crate::Fit, held: &[&str]) {
    let info = fit.survey().unwrap();
    let k = info.names().len();
    let free: Vec<usize> = (0..k)
        .filter(|&b| !held.contains(&info.names()[b].as_str()))
        .collect();
    for (a, name) in info.names().iter().enumerate() {
        let row = &info.vcov()[a * k..(a + 1) * k];
        if held.contains(&name.as_str()) {
            assert!(row.iter().all(|v| v.is_nan()), "{name}: {row:?}");
        } else {
            assert!(free.iter().all(|&b| row[b].is_finite()), "{name}: {row:?}");
        }
    }
    assert!(fit.se().iter().all(|v| v.is_finite()), "{:?}", fit.se());
}

/// A slope with SD 0 under `(x || g)` (Poisson) that the fit pins at 0:
/// its variance is held, the rest of `V` is finite. The covariance is
/// structural, so it is not in ψ.
#[test]
fn singular_slope_variance_is_held() {
    let (x, y, ids, n) = slope_cell(poisson(), (0.5, 0.0, 0.0), false, 1);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let spec = ModelSpec::mixed(poisson(), Re::intercept().slopes([1]).uncorrelated());
    let fit = crate::fit(&d, &spec, &FitOptions::default()).unwrap();
    assert!(fit.converged() && fit.singular(), "{:?}", fit.varcorr(0));
    assert_eq!(fit.diagnostics.pinned, vec![vec![false, true]]);
    assert_eq!(fit.varcorr(0)[3], 0.0);
    let names = fit.survey().unwrap().names();
    assert_eq!(
        names,
        ["beta[0]", "beta[1]", "cov[0][0,0]", "cov[0][1,1]"].map(String::from)
    );
    assert_held(&fit, &["cov[0][1,1]"]);
}

/// The held rule on a correlated `(1 + x | g)` block, read off the caller's
/// Λ at a hand-set endpoint (a 0/1 slope, which the standardization does not
/// center, so the caller's zeros are the kernel's): a zero row holds its
/// variance and covariance; a zero diagonal under a non-zero entry, a
/// correlation at ±1, holds all of Σ.
#[test]
fn held_rule_reads_the_callers_lambda() {
    let (x, y, ids, n) = slope_cell(Family::Gaussian, (0.8, 0.0, 0.5), true, 2);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let pc = pieces(&d, &slope_model(), 1);
    let held = |theta: [f64; 3]| Psi::new(&pc.fit, &pc.lay, &pc.map, &theta).held;
    assert_eq!(held([0.5, 0.2, 0.3]), [false; 6]);
    assert_eq!(
        held([0.0, 0.0, 0.3]),
        [false, false, true, true, false, false]
    );
    assert_eq!(
        held([0.5, 0.2, 0.0]),
        [false, false, true, true, true, false]
    );
}

/// A slope effect of half the intercept effect: a correlation of 1, which
/// the fit pins with both variances positive, so all of Σ is held.
#[test]
fn singular_correlation_holds_the_block() {
    let fit = singular_slope_fit(Family::Gaussian, (0.8, 0.5, 0.0), false, 1);
    assert_eq!(fit.diagnostics.pinned, vec![vec![false, true]]);
    let vc = fit.varcorr(0);
    assert!(vc[0] > 0.0 && vc[3] > 0.0, "{vc:?}");
    assert_held(&fit, &["cov[0][0,0]", "cov[0][1,0]", "cov[0][1,1]"]);
}

/// A survey fit of a [`slope_cell`] with unequal weights on `(1 | g)` (on
/// Gaussian `(1 + x | g)`), converged.
fn survey_cell_fit(family: Family) -> crate::Fit {
    let (x, y, ids, n) = slope_cell(family, (0.6, 0.0, 0.2), false, 2);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let re = if family == Family::Gaussian {
        Re::intercept().slopes([1])
    } else {
        Re::intercept()
    };
    let fit = crate::fit(&d, &ModelSpec::mixed(family, re), &FitOptions::default()).unwrap();
    assert!(fit.converged());
    fit
}

/// `lᵀVl` for the `p × p` row-major `v`.
fn quad(l: &[f64], v: &[f64]) -> f64 {
    let p = l.len();
    (0..p)
        .map(|a| (0..p).map(|b| l[a] * v[a * p + b] * l[b]).sum::<f64>())
        .sum()
}

#[test]
fn survey_contrast_t_is_z() {
    let fit = survey_cell_fit(binomial());
    let t = fit.contrast_t(&[0.0, 1.0]).unwrap();
    assert_eq!(t.df, f64::INFINITY);
    assert!(t.notes.is_empty(), "{:?}", t.notes);
    let z = fit.beta()[1] / fit.se()[1];
    let p = commonstats::special::erfc(z.abs() * std::f64::consts::FRAC_1_SQRT_2);
    assert_exact(&[t.t, t.p_value], &[z, p], 1.0, "z, p");
}

#[test]
fn survey_contrast_f_one_row_is_t_sq() {
    let fit = survey_cell_fit(binomial());
    let l = [0.5, 2.0];
    let (t, f) = (fit.contrast_t(&l).unwrap(), fit.contrast_f(&l, 1).unwrap());
    assert_eq!((f.num_df, f.den_df), (1.0, f64::INFINITY));
    assert!(f.notes.is_empty(), "{:?}", f.notes);
    assert_exact(&[f.f, f.p_value], &[t.t * t.t, t.p_value], 1.0, "F, p");
}

/// Two rows: `f·2` is the Wald χ² `(Lβ̂)ᵀ(LVLᵀ)⁻¹(Lβ̂)` formed here, with no
/// model-based note.
#[test]
fn survey_contrast_f_two_rows_is_wald() {
    let fit = survey_cell_fit(Family::Gaussian);
    let (b, v) = (fit.beta(), fit.vcov());
    let l = [1.0, 0.0, 0.0, 1.0];
    let f = fit.contrast_f(&l, 2).unwrap();
    assert_eq!((f.num_df, f.den_df), (2.0, f64::INFINITY));
    assert!(f.notes.is_empty(), "{:?}", f.notes);
    let det = v[0] * v[3] - v[1] * v[2];
    let chi2 = (b[0] * b[0] * v[3] - 2.0 * b[0] * b[1] * v[1] + b[1] * b[1] * v[0]) / det;
    let p = crate::inference::tails::chisq_upper_p(chi2, 2.0);
    assert_exact(&[2.0 * f.f, f.p_value], &[chi2, p], 1.0, "χ², p");
}

/// Two equal rows: the rank is 1 and the χ² is the one row's.
#[test]
fn survey_contrast_f_rank_deficient() {
    let fit = survey_cell_fit(Family::Gaussian);
    let f = fit.contrast_f(&[0.0, 1.0, 0.0, 1.0], 2).unwrap();
    assert_eq!(f.num_df, 1.0);
    assert_eq!(
        f.notes,
        [crate::inference::contrast::ContrastNote::RankDeficientL { rank: 1, rows: 2 }]
    );
    let z2 = fit.beta()[1].powi(2) / quad(&[0.0, 1.0], fit.vcov());
    assert_exact(&[f.f], &[z2], 1.0, "χ²");
}

/// A prediction SE on a survey fit reads the sandwich `vcov`: no
/// `Note::PredictSeModelBased`.
#[test]
fn survey_prediction_se_has_no_model_based_note() {
    let (x, _, ids, n) = slope_cell(binomial(), (0.6, 0.0, 0.2), false, 2);
    let fit = survey_cell_fit(binomial());
    let spec = ModelSpec::mixed(binomial(), Re::intercept());
    let design = Data::new(&x, &x[..n], n, 2).ids(&ids).design;
    let opts = crate::PredictOptions {
        population: true,
        se: true,
        ..crate::PredictOptions::default()
    };
    let pred = crate::predict(&fit, &spec, &design, &opts).unwrap();
    assert!(pred.notes.is_empty(), "{:?}", pred.notes);
    let row = [x[0], x[1]];
    assert_exact(&[pred.se[0]], &[quad(&row, fit.vcov()).sqrt()], 1.0, "se");
}

/// A [`slope_cell`] lowered with `y ~ x + (1 | g)` (on Gaussian
/// `(1 + x | g)`), fitted with unequal survey weights: the lowering, its
/// options and the fit.
#[cfg(feature = "formula")]
fn survey_lowered(family: Family) -> (crate::formula::Lowered, FitOptions, crate::Fit) {
    use crate::formula::{lower, Column, Table};
    let (x, y, ids, n) = slope_cell(family, (0.6, 0.0, 0.2), false, 2);
    let table = Table {
        columns: vec![
            ("y".into(), Column::Numeric(y)),
            (
                "x".into(),
                Column::Numeric(x.chunks(2).map(|r| r[1]).collect()),
            ),
            (
                "g".into(),
                Column::Factor {
                    levels: (0..25).map(|j| j.to_string()).collect(),
                    codes: ids.primary.clone(),
                },
            ),
        ],
        n,
    };
    let formula = if family == Family::Gaussian {
        "y ~ x + (1 + x | g)"
    } else {
        "y ~ x + (1 | g)"
    };
    let lo = lower(formula, &table, family).unwrap();
    let (w1, w2) = unequal_weights(&lo.ids.primary);
    let opts = FitOptions::default();
    let fit = crate::fit(
        &lo.data().survey_weights(&[w1.to_vec(), w2.to_vec()]),
        &lo.model,
        &opts,
    )
    .unwrap();
    assert!(fit.converged() && fit.survey().is_some());
    (lo, opts, fit)
}

#[cfg(feature = "formula")]
fn survey_term_tests(
    family: Family,
    ss_type: crate::formula::anova::SsType,
    test: crate::formula::anova::TermTest,
) -> Result<crate::formula::anova::TermTable, crate::formula::anova::TermTestError> {
    use crate::formula::anova::{term_tests_cached, RefitCache, TermTestOptions};
    let (lo, opts, fit) = survey_lowered(family);
    let to = TermTestOptions { ss_type, test };
    term_tests_cached(&lo, &opts, &fit, &to, &mut RefitCache::default())
}

#[cfg(feature = "formula")]
#[test]
fn survey_anova_auto_is_wald() {
    use crate::formula::anova::{ChoiceReason, SsType, TermTest};
    let table = survey_term_tests(poisson(), SsType::Type3, TermTest::Auto).unwrap();
    assert_eq!(table.choice.reason, ChoiceReason::SurveyFit);
    assert_eq!(table.choice.test, crate::inference::LinearKind::ChiSquared);
    assert!(table.fixed.iter().all(|r| r.test.p_value.is_finite()));
}

#[cfg(feature = "formula")]
#[test]
fn survey_anova_lrt_refused() {
    use crate::formula::anova::{SsType, TermTest, TermTestError};
    let e = survey_term_tests(poisson(), SsType::Type3, TermTest::Lrt).unwrap_err();
    assert_eq!(e, TermTestError::SurveyFit);
    assert_eq!(e.to_string(), super::PSEUDO_LIKELIHOOD);
    assert_eq!(
        super::PSEUDO_LIKELIHOOD,
        "a survey-weighted fit has a pseudo-likelihood, so likelihood-ratio tests do not \
         apply; use the Wald tests"
    );
}

#[cfg(feature = "formula")]
#[test]
fn survey_anova_type2() {
    use crate::formula::anova::{SsType, TermTest, TermTestError};
    for test in [TermTest::Auto, TermTest::Wald] {
        let e = survey_term_tests(poisson(), SsType::Type2, test).unwrap_err();
        assert_eq!(e, TermTestError::SurveyType2);
        assert_eq!(
            e.to_string(),
            "Type II tests are not available on a binomial or Poisson survey-weighted fit; \
             use Type III"
        );
    }
    let e = survey_term_tests(poisson(), SsType::Type2, TermTest::Lrt).unwrap_err();
    assert_eq!(e, TermTestError::SurveyFit);
    let table = survey_term_tests(Family::Gaussian, SsType::Type2, TermTest::Auto).unwrap();
    assert_eq!(table.choice.test, crate::inference::LinearKind::ChiSquared);
    let row = &table.fixed[0];
    assert!(row.test.p_value.is_finite(), "{row:?}");
}

#[cfg(feature = "formula")]
#[test]
fn survey_compare_refused() {
    use crate::formula::anova::{compare_stored, CompareError, CompareOptions, Model};
    let (lo, opts, fit) = survey_lowered(poisson());
    let plain = crate::fit(&lo.data(), &lo.model, &opts).unwrap();
    let survey = Model::from_fit("y ~ x + (1 | g)", &lo, &opts, &fit);
    let ordinary = Model::from_fit("y ~ x + (1 | g)", &lo, &opts, &plain);
    assert!(survey.survey && !ordinary.survey);
    let co = CompareOptions { nsim: 10, seed: 1 };
    for (a, b) in [(&survey, &ordinary), (&ordinary, &survey)] {
        let e = compare_stored(a, b, &co).unwrap_err();
        assert_eq!(e, CompareError::SurveyFit);
        assert_eq!(e.to_string(), super::PSEUDO_LIKELIHOOD);
    }
}

/// A stored model with `survey` set is refused before any other check: the
/// pair here would otherwise fail as not nested.
#[cfg(feature = "formula")]
#[test]
fn survey_compare_stored_refused() {
    use crate::formula::anova::{compare_stored, CompareError, CompareOptions, Model};
    let (lo, opts, _) = survey_lowered(poisson());
    let plain = crate::fit(&lo.data(), &lo.model, &opts).unwrap();
    let a = Model::from_fit("y ~ x + (1 | g)", &lo, &opts, &plain);
    let mut b = Model::from_fit("y ~ x + (1 | g)", &lo, &opts, &plain);
    let co = CompareOptions { nsim: 10, seed: 1 };
    assert!(!matches!(
        compare_stored(&a, &b, &co),
        Err(CompareError::SurveyFit)
    ));
    b.survey = true;
    assert_eq!(
        compare_stored(&a, &b, &co).unwrap_err(),
        CompareError::SurveyFit
    );
}

#[test]
fn survey_profile_refused() {
    let (x, y, ids, n) = slope_cell(Family::Gaussian, (0.6, 0.0, 0.2), false, 2);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let fit = survey_cell_fit(Family::Gaussian);
    // The fit's own survey weights refuse too, on data given without them.
    let plain = Data::new(&x, &y, n, 2).ids(&ids);
    for d in [&d, &plain] {
        let e = fit
            .profile_intervals(d, &slope_model(), 0.95, None)
            .unwrap_err();
        match e {
            crate::inference::profile::ProfileError::Fit(FitError::Unsupported(m)) => {
                assert_eq!(m.to_string(), super::PSEUDO_LIKELIHOOD)
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn survey_simulate_refused() {
    let (x, y, ids, n) = slope_cell(poisson(), (0.6, 0.0, 0.2), false, 2);
    let fit = survey_cell_fit(poisson());
    let spec = ModelSpec::mixed(poisson(), Re::intercept());
    let design = Data::new(&x, &y, n, 2).ids(&ids).design;
    let e = match crate::Simulator::new(&fit, &spec, &design) {
        Err(e) => e,
        Ok(_) => panic!("a survey fit was simulated"),
    };
    assert!(matches!(e, FitError::Unsupported(_)), "{e:?}");
    assert_eq!(
        e.to_string(),
        "simulate is not available on a survey-weighted fit: a draw from the fitted model \
         ignores the sampling design"
    );
}

/// The `FitError::Unsupported` message of `r`.
#[track_caller]
fn unsupported<T: std::fmt::Debug>(r: Result<T, FitError>) -> String {
    match r {
        Err(FitError::Unsupported(m)) => m.to_string(),
        other => panic!("{other:?}"),
    }
}

#[test]
fn survey_r2_refused() {
    let (x, y, ids, n) = slope_cell(poisson(), (0.6, 0.0, 0.2), false, 2);
    let fit = survey_cell_fit(poisson());
    let d = Data::new(&x, &y, n, 2).ids(&ids);
    let spec = ModelSpec::mixed(poisson(), Re::intercept());
    assert_eq!(
        unsupported(fit.r2(&d, &spec)),
        "R2 is not available on a survey-weighted fit"
    );
}

#[test]
fn survey_icc_refused_with_random_slopes() {
    let (x, y, ids, n) = slope_cell(Family::Gaussian, (0.6, 0.0, 0.2), false, 2);
    let fit = survey_cell_fit(Family::Gaussian);
    let d = Data::new(&x, &y, n, 2).ids(&ids);
    assert_eq!(
        unsupported(fit.icc(&d, &slope_model())),
        "the ICC of a random-slope model is not available on a survey-weighted fit"
    );
}

#[test]
fn survey_icc_refused_on_poisson() {
    let (x, y, ids, n) = slope_cell(poisson(), (0.6, 0.0, 0.2), false, 2);
    let fit = survey_cell_fit(poisson());
    let d = Data::new(&x, &y, n, 2).ids(&ids);
    let spec = ModelSpec::mixed(poisson(), Re::intercept());
    assert_eq!(
        unsupported(fit.icc(&d, &spec)),
        "the ICC is not available on a Poisson survey-weighted fit"
    );
}

/// The random-intercept ICC reads no row weight, so a Gaussian survey fit
/// keeps it: `σ²_u / (σ²_u + σ²_e)` of its own estimates. The unadjusted ICC
/// divides by the unweighted `var(Xβ̂)` too, so it is NaN.
#[test]
fn survey_random_intercept_gaussian_icc_is_given() {
    let (x, y, ids, n) = slope_cell(Family::Gaussian, (0.6, 0.0, 0.2), false, 2);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let spec = ModelSpec::mixed(Family::Gaussian, Re::intercept());
    let fit = crate::fit(&d, &spec, &FitOptions::default()).unwrap();
    assert!(fit.converged() && fit.survey().is_some());
    let icc = fit.icc(&d, &spec).unwrap();
    let u = fit.varcorr(0)[0];
    assert!(u > 0.0, "{u}");
    assert_exact(&[icc.adjusted], &[u / (u + fit.dispersion())], 1.0, "icc");
    assert!(icc.unadjusted.is_nan(), "{icc:?}");
}

/// The binomial random-intercept ICC is given too, on the latent scale:
/// `σ²_u / (σ²_u + π²/3)`.
#[test]
fn survey_random_intercept_binomial_icc_is_given() {
    let (x, y, ids, n) = slope_cell(binomial(), (0.6, 0.0, 0.2), false, 2);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let spec = ModelSpec::mixed(binomial(), Re::intercept());
    let fit = crate::fit(&d, &spec, &FitOptions::default()).unwrap();
    assert!(fit.converged() && fit.survey().is_some());
    let icc = fit.icc(&d, &spec).unwrap();
    let u = fit.varcorr(0)[0];
    assert!(u > 0.0, "{u}");
    let latent = std::f64::consts::PI.powi(2) / 3.0;
    assert_exact(&[icc.adjusted], &[u / (u + latent)], 1.0, "icc");
    assert!(icc.unadjusted.is_nan(), "{icc:?}");
}

/// With `se_for` on column 1 only, column 0's SE and its `vcov` row are NaN,
/// while `SurveyInfo::vcov` keeps them; a contrast on column 1 reads only
/// that column, so it equals the full fit's, and one touching column 0 is
/// NaN.
#[test]
fn survey_se_for_masks_only_unselected_columns() {
    let (x, y, ids, n) = slope_cell(binomial(), (0.6, 0.0, 0.2), false, 2);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    let spec = ModelSpec::mixed(binomial(), Re::intercept());
    let fit_with = |se_for| {
        let opts = FitOptions {
            se_for,
            ..FitOptions::default()
        };
        crate::fit(&d, &spec, &opts).unwrap()
    };
    let (full, only) = (
        fit_with(crate::SeFor::All),
        fit_with(crate::SeFor::Only(vec![1])),
    );
    assert!(only.se()[0].is_nan() && only.vcov()[..3].iter().all(|v| v.is_nan()));
    let info = only.survey().unwrap();
    let k = info.names().len();
    assert_eq!(only.se()[1], info.vcov()[k + 1].sqrt());
    assert_eq!(info.vcov(), full.survey().unwrap().vcov());
    let e1 = [0.0, 1.0];
    let (t, tf) = (only.contrast_t(&e1).unwrap(), full.contrast_t(&e1).unwrap());
    let (f, ff) = (
        only.contrast_f(&e1, 1).unwrap(),
        full.contrast_f(&e1, 1).unwrap(),
    );
    assert!(t.p_value.is_finite() && f.p_value.is_finite());
    assert_exact(
        &[t.se, t.p_value, f.f, f.p_value],
        &[tf.se, tf.p_value, ff.f, ff.p_value],
        1.0,
        "e₁",
    );
    let two = [1.0, 0.0, 0.0, 1.0];
    assert!(only.contrast_t(&[1.0, 1.0]).unwrap().se.is_nan());
    assert!(only.contrast_f(&two, 2).unwrap().f.is_nan());
    assert!(full.contrast_f(&two, 2).unwrap().f.is_finite());
}

/// The largest-rung hyper-dual, which covers every `m ≤ 12`.
pub(super) type H12 = HyperDual<12, 78>;

/// `psi.hat` with each free coordinate seeded on its own lane, in order.
pub(super) fn seeded(psi: &Psi) -> Vec<H12> {
    let mut x: Vec<H12> = psi.hat.iter().map(|&v| H12::from_f64(v)).collect();
    let free = (0..x.len()).filter(|&a| !psi.held[a]);
    for (lane, a) in free.enumerate() {
        x[a].d[lane] = 1.0;
    }
    x
}

fn values(v: &[H12]) -> Vec<f64> {
    v.iter().map(|t| t.v).collect()
}

/// `KernelMap` at ψ̂ against `Psi::to_kernel`, the same map through other
/// code: EXACT on `max |Λ̃|` and on `max(|β̃_k|, 1)`. Its first-order lanes
/// against central differences of `Psi::to_kernel` at the sandwich's steps:
/// SEARCH, no SE, on the largest derivative in each direction.
fn assert_map_matches(pc: &Pieces, what: &str) {
    let (psi, lay, map) = (&pc.psi, &pc.lay, &pc.map);
    let kmap = KernelMap::new(psi, lay, map);
    let (lam, beta, _) = kmap.at(psi, &seeded(psi)).expect(what);
    let kernel = |x: &[f64]| {
        let (th, be, _) = psi.to_kernel(x, lay, map);
        [lay.lambda(&th), be].concat()
    };
    let want = kernel(&psi.hat);
    let nl = lam.len();
    let lam_scale = want[..nl].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let scale: Vec<f64> = (0..want.len())
        .map(|i| {
            if i < nl {
                lam_scale
            } else {
                want[i].abs().max(1.0)
            }
        })
        .collect();
    let got: Vec<H12> = [lam, beta].concat();
    assert_exact_on_scale(&values(&got), &want, &scale, &format!("{what}: Λ̃, β̃"));
    let h = steps(&psi.hat, &psi.held, &psi.kinds, &psi.beta_unit);
    for (lane, &a) in pc.free().iter().enumerate() {
        let at = |d: f64| {
            let mut x = psi.hat.clone();
            x[a] += d;
            kernel(&x)
        };
        let (up, down) = (at(h[a]), at(-h[a]));
        let fd: Vec<f64> = up
            .iter()
            .zip(&down)
            .map(|(u, d)| (u - d) / (2.0 * h[a]))
            .collect();
        let lanes: Vec<f64> = got.iter().map(|t| t.d[lane]).collect();
        let top = lanes.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let what = format!("{what}: ∂/∂ψ_{a}");
        assert_no_se_on_scale(&lanes, &fd, &vec![top; fd.len()], &what);
    }
}

/// The survey pieces of a [`slope_cell`] with unequal weights on `re`.
fn slope_pieces(family: Family, sds: (f64, f64, f64), seed: u64, re: Re, nagq: u8) -> Pieces {
    let (x, y, ids, n) = slope_cell(family, sds, false, seed);
    let (w1, w2) = unequal_weights(&ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&x, &y, n, 2).ids(&ids).survey_weights(&levels);
    pieces(&d, &ModelSpec::mixed(family, re), nagq)
}

/// The held coordinates of `pc`, by name.
fn held_names(pc: &Pieces) -> Vec<String> {
    let names = names(&pc.psi.kinds);
    (0..names.len())
        .filter(|&a| pc.psi.held[a])
        .map(|a| names[a].clone())
        .collect()
}

/// The map on each boundary a survey fit can end on, and on a model
/// without a random intercept.
#[test]
fn kernel_map_matches_f64_route() {
    // A slope variance at 0 in an uncorrelated block: one pivot dropped.
    let slope = Re::intercept().slopes([1]).uncorrelated();
    let pc = slope_pieces(binomial(), (0.8, 0.0, 0.0), 3, slope, 13);
    assert_eq!(held_names(&pc), ["cov[0][1,1]"]);
    assert_map_matches(&pc, "binomial, slope variance at 0");
    // A correlation at ±1: all of Σ held, Λ̃ divided by the dual σ.
    let pc = slope_pieces(
        Family::Gaussian,
        (0.8, 0.5, 0.0),
        1,
        Re::intercept().slopes([1]),
        1,
    );
    assert_eq!(
        held_names(&pc),
        ["cov[0][0,0]", "cov[0][1,0]", "cov[0][1,1]"]
    );
    assert_map_matches(&pc, "Gaussian, correlation at ±1");
    let pc = slope_pieces(
        binomial(),
        (0.8, 0.6, 0.0),
        1,
        Re::intercept().slopes([1]),
        13,
    );
    assert_eq!(
        held_names(&pc),
        ["cov[0][0,0]", "cov[0][1,0]", "cov[0][1,1]"]
    );
    assert_map_matches(&pc, "binomial, correlation at ±1");
    // No random intercept: Λ's column 0 is hidden.
    let c = count_cell(poisson());
    let (w1, w2) = unequal_weights(&c.ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = cell_data(&c, poisson()).survey_weights(&levels);
    let re = Re::intercept().terms([crate::ReTerm::no_intercept().slopes([1])]);
    let pc = pieces(&d, &ModelSpec::mixed(poisson(), re), 7);
    assert!(pc.lay.groupings.hidden[0] && held_names(&pc).is_empty());
    assert_map_matches(&pc, "Poisson, (0 + x | g)");
}

/// An intercept variance held at 0 under a centered slope, where the
/// standardization mixes the two, so the dropped pivot of Λ̃ is the slope's.
/// No fit ends here: a correlated block's pin in the standardized design
/// leaves a correlation at ±1 in the caller's units. So the point is set by
/// hand on a fitted ψ̂.
#[test]
fn kernel_map_matches_f64_route_with_mixed_pivot() {
    let mut pc = slope_pieces(
        binomial(),
        (0.8, 0.0, 0.5),
        2,
        Re::intercept().slopes([1]),
        1,
    );
    assert!(held_names(&pc).is_empty() && pc.map.shift(1) != 0.0);
    // ψ = (β₀, β₁, Σ₀₀, Σ₁₀, Σ₁₁).
    pc.psi.hat[2] = 0.0;
    pc.psi.hat[3] = 0.0;
    pc.psi.held = vec![false, false, true, true, false];
    pc.psi.rank = vec![1];
    let kmap = KernelMap::new(&pc.psi, &pc.lay, &pc.map);
    assert_eq!(kmap.dropped, [[false, true]]);
    assert_map_matches(
        &pc,
        "binomial, intercept variance at 0 under a centered slope",
    );
}

/// The map's check at the estimates scales its Λ̃ band with the condition of
/// Σ̃. At a correlation of `1 − 1e-14` (pivots near 0.7 and 1.1e-7) the two
/// maps differ by about 7e-10 of `max |Λ̃|`, rounding that a fixed 1e-10 band
/// would reject; the check passes. At a correlation of 0.5 the band stays
/// 1e-10, and a Λ̃ entry off by 1e-8 of `max |Λ̃|` fails it.
#[test]
fn kernel_map_check_band_follows_conditioning() {
    let mut pc = slope_pieces(
        binomial(),
        (0.8, 0.0, 0.5),
        2,
        Re::intercept().slopes([1]),
        1,
    );
    for (corr, nudge, want) in [
        (1.0 - 1e-14, 0.0, true),
        (0.5, 0.0, true),
        (0.5, 1e-8, false),
    ] {
        // ψ = (β₀, β₁, Σ₀₀, Σ₁₀, Σ₁₁).
        pc.psi.hat[2] = 0.5;
        pc.psi.hat[3] = 0.5 * corr;
        pc.psi.hat[4] = 0.5;
        let kmap = KernelMap::new(&pc.psi, &pc.lay, &pc.map);
        let (lam, beta, _) = kmap.at(&pc.psi, &seeded(&pc.psi)).unwrap();
        let mut lam = values(&lam);
        let top = lam.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        lam[0] += nudge * top;
        let got = kmap.matches(&pc.psi, &pc.lay, &pc.map, &pc.psi.hat, &lam, &values(&beta));
        assert_eq!(
            got, want,
            "correlation {corr}, Λ̃₀₀ nudged by {nudge} of max |Λ̃|"
        );
    }
}

/// [`count_terms_dual`] at [`LIFT_STEPS`] Newton steps against one more:
/// every lane of every `T_j` within rounding (EXACT, on the largest lane of
/// each order). Binomial and Poisson `(1 + x | g)` at 13 nodes.
#[test]
fn mode_lanes_settle_after_lift_steps() {
    let poi = {
        let c = count_cell(poisson());
        let (w1, w2) = unequal_weights(&c.ids.primary);
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = cell_data(&c, poisson()).survey_weights(&levels);
        pieces(&d, &count_spec(poisson()), 13)
    };
    let bin = slope_pieces(
        binomial(),
        (0.8, 0.0, 0.5),
        2,
        Re::intercept().slopes([1]),
        13,
    );
    for (pc, family) in [(&poi, poisson()), (&bin, binomial())] {
        let psi = &pc.psi;
        let (lam, beta, _) = KernelMap::new(psi, &pc.lay, &pc.map)
            .at(psi, &seeded(psi))
            .unwrap();
        let run = |steps: usize| {
            let mut work = CountWork::new(&pc.g, &pc.lay, family, 13);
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

/// The exact `I` and scores against the finite differences: SEARCH, no SE,
/// `I_ab` on `√(I_aa·I_bb)` and `s_ja` on the root mean square of `s_·a`
/// over the groups, both over the free coordinates.
pub(super) fn assert_exact_matches_fd(pc: &Pieces, family: Family, nagq: u8, what: &str) {
    let (fi, fs) = pc.finite_differences(family, nagq);
    let (ei, es) = pc.exact(family, nagq);
    let (free, k, n) = (pc.free(), pc.psi.hat.len(), pc.g.n_groups());
    let pick = |m: &[f64]| -> Vec<f64> {
        free.iter()
            .flat_map(|&a| free.iter().map(move |&b| m[a * k + b]))
            .collect()
    };
    let (ei, fi) = (pick(&ei), pick(&fi));
    assert_no_se_on_scale(&ei, &fi, &cov_scale(&ei, free.len()), &format!("{what}: I"));
    for &a in &free {
        let e: Vec<f64> = (0..n).map(|j| es[j * k + a]).collect();
        let f: Vec<f64> = (0..n).map(|j| fs[j * k + a]).collect();
        let rms = (e.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        assert_no_se_on_scale(&e, &f, &vec![rms; n], &format!("{what}: s_·{a}"));
    }
}

#[test]
fn exact_information_matches_finite_differences() {
    let poi = {
        let c = count_cell(poisson());
        let (w1, w2) = unequal_weights(&c.ids.primary);
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = cell_data(&c, poisson()).survey_weights(&levels);
        pieces(&d, &count_spec(poisson()), 13)
    };
    assert_exact_matches_fd(&poi, poisson(), 13, "Poisson (1 + x | g), 13 nodes");
    let bin = slope_pieces(
        binomial(),
        (0.8, 0.0, 0.5),
        2,
        Re::intercept().slopes([1]),
        13,
    );
    assert!(held_names(&bin).is_empty());
    assert_exact_matches_fd(&bin, binomial(), 13, "binomial (1 + x | g), 13 nodes");
    let lap = {
        let c = count_cell(binomial());
        let (w1, w2) = unequal_weights(&c.ids.primary);
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = cell_data(&c, binomial()).survey_weights(&levels);
        pieces(&d, &count_spec(binomial()), 1)
    };
    assert_exact_matches_fd(&lap, binomial(), 1, "binomial (1 | g), Laplace");
    let s = sleepstudy();
    let (w1, w2) = unequal_weights(&s.ids.primary);
    let levels = [w1.to_vec(), w2.to_vec()];
    let d = Data::new(&s.x, &s.y, s.n, 2)
        .ids(&s.ids)
        .survey_weights(&levels);
    let gau = pieces(&d, &slope_model(), 1);
    assert!(held_names(&gau).is_empty());
    assert_exact_matches_fd(&gau, Family::Gaussian, 1, "Gaussian (1 + Days | Subject)");
}

/// A binomial slope variance at 0 at 13 nodes: the exact pass on the free
/// coordinates against the finite differences.
#[test]
fn exact_information_matches_finite_differences_at_boundary() {
    let slope = Re::intercept().slopes([1]).uncorrelated();
    let pc = slope_pieces(binomial(), (0.8, 0.0, 0.0), 3, slope, 13);
    assert_eq!(held_names(&pc), ["cov[0][1,1]"]);
    assert_exact_matches_fd(&pc, binomial(), 13, "binomial, slope variance at 0");
}

/// `MAX_DUAL_N` free coordinates take one hyper-dual evaluation, one more
/// take `1 + 2k + 2k(k − 1)` finite-difference ones. Gaussian
/// `(1 + x₁ + x₂ | g)` (6 covariance coordinates and σ²) with 5 and with 6
/// fixed columns.
#[test]
fn sandwich_route_boundary() {
    let mut st = 11u64;
    let (mut x6, mut y, mut ids) = (vec![], vec![], vec![]);
    for j in 0..30u32 {
        let u: Vec<f64> = [0.8, 0.5, 0.4]
            .iter()
            .map(|s| s * inf_plateau_normal(&mut st))
            .collect();
        for _ in 0..10 {
            let row: Vec<f64> = (0..5).map(|_| inf_plateau_normal(&mut st)).collect();
            x6.push(1.0);
            x6.extend(&row);
            let eta = 1.0 + 0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] + 0.1 * row[3];
            y.push(eta + u[0] + u[1] * row[0] + u[2] * row[1] + inf_plateau_normal(&mut st));
            ids.push(j);
        }
    }
    let n = y.len();
    let ids = GroupIds::new(ids);
    let (w1, w2) = unequal_weights(&ids.primary);
    let spec = ModelSpec::mixed(Family::Gaussian, Re::intercept().slopes([1, 2]));
    for p in [5, 6] {
        let x: Vec<f64> = x6.chunks(6).flat_map(|r| r[..p].to_vec()).collect();
        let levels = [w1.to_vec(), w2.to_vec()];
        let d = Data::new(&x, &y, n, p).ids(&ids).survey_weights(&levels);
        let pc = pieces(&d, &spec, 1);
        let k = pc.free().len();
        assert_eq!((k, held_names(&pc).len()), (p + 7, 0));
        let psi = &pc.psi;
        let mut terms = Counted::new(pc.terms(Family::Gaussian, 1));
        let sw = sandwich(
            &mut terms,
            &psi.hat,
            &psi.held,
            &psi.kinds,
            &psi.beta_unit,
            30,
        );
        assert!(sw.information_pd);
        let want = if k <= crate::glmm::MAX_DUAL_N {
            (0, 1)
        } else {
            (1 + 2 * k + 2 * k * (k - 1), 0)
        };
        assert_eq!((terms.f64, terms.dual), want, "m = {k}");
    }
}

/// The row weights `w[0]` scaled as `scaling` scales them within each unit
/// of `unit`, the lowest grouping, whose weight is `w[1]`: `a = w[0] / w[1]`
/// times its unit's factor, times `w[1]`, summed over the units in the
/// caller's row order.
pub(super) fn prescaled(w: &[Vec<f64>], unit: &[u32], scaling: SurveyScaling) -> Vec<f64> {
    let units = 1 + *unit.iter().max().unwrap() as usize;
    let (mut rows, mut sum, mut sum_sq) = (vec![0.0; units], vec![0.0; units], vec![0.0; units]);
    for (i, &u) in unit.iter().enumerate() {
        let a = w[0][i] / w[1][i];
        rows[u as usize] += 1.0;
        sum[u as usize] += a;
        sum_sq[u as usize] += a * a;
    }
    let factor: Vec<f64> = (0..units)
        .map(|u| match scaling {
            SurveyScaling::Size => rows[u] / sum[u],
            SurveyScaling::Effective => sum[u] / sum_sq[u],
            SurveyScaling::None => 1.0,
        })
        .collect();
    (0..unit.len())
        .map(|i| w[0][i] / w[1][i] * factor[unit[i] as usize] * w[1][i])
        .collect()
}

/// Scaling the row weights `w[0]` inside (`survey_scaling`) against scaling
/// them before the call ([`prescaled`]), `unit` the lowest grouping's ids.
/// The weights the fit uses (`a_i`, `w_i`, `N_w`), inside against before and
/// scaled weights scaled again against them (idempotence): EXACT, the same
/// math through other code with no search. The fits, from either builder
/// order: SEARCH, glmm against glmm, since a weight one rounding apart moves
/// the search's endpoint by rounding too.
#[track_caller]
pub(super) fn assert_scaling_matches_prescaled(
    d: Data<'_>,
    spec: &ModelSpec,
    w: &[Vec<f64>],
    unit: &[u32],
    what: &str,
) {
    let opts = FitOptions::default();
    let weights = |d: &Data<'_>| {
        let g = Groups::new(d, spec, ColumnScaling::IDENTITY);
        [g.a, g.w, vec![g.n_w]].concat()
    };
    for scaling in [SurveyScaling::Size, SurveyScaling::Effective] {
        let what = format!("{what}, {scaling:?}");
        let mut pre = w.to_vec();
        pre[0] = prescaled(w, unit, scaling);
        let want = weights(&d.survey_weights(&pre));
        let inside = d.survey_weights(w).survey_scaling(scaling);
        let again = d.survey_scaling(scaling).survey_weights(&pre);
        assert_exact(
            &weights(&inside),
            &want,
            1.0,
            &format!("{what}: weights inside"),
        );
        assert_exact(
            &weights(&again),
            &want,
            1.0,
            &format!("{what}: weights again"),
        );
        let given = crate::fit(&d.survey_weights(&pre), spec, &opts).unwrap();
        assert!(given.converged(), "{what}: the fit");
        assert_eq!(given.survey().unwrap().scaling(), SurveyScaling::None);
        for (data, how) in [(inside, "inside"), (again, "again")] {
            let what = format!("{what}, scaled {how}");
            let fit = crate::fit(&data, spec, &opts).unwrap();
            let info = fit.survey().unwrap();
            assert_eq!(info.scaling(), scaling, "{what}");
            assert_exact(
                &[info.sum_weights()],
                &[given.survey().unwrap().sum_weights()],
                1.0,
                &format!("{what}: N_w"),
            );
            assert_dev_close(
                fit.deviance(),
                given.deviance(),
                &format!("{what}: deviance"),
            );
            assert_within_se_own(fit.beta(), given.beta(), given.se(), &format!("{what}: β"));
            assert_no_se(fit.se(), given.se(), &format!("{what}: SE"));
        }
    }
}

#[test]
fn gaussian_survey_scaling_matches_prescaled() {
    let (x, y, ids, n) = two_level();
    let (w1, w2) = unequal_weights(&ids.primary);
    let d = Data::new(&x, &y, n, 2).ids(&ids);
    assert_scaling_matches_prescaled(d, &slope_model(), &[w1, w2], &ids.primary, "Gaussian");
}

#[test]
fn count_survey_scaling_matches_prescaled() {
    let c = count_cell(binomial());
    let (w1, w2) = unequal_weights(&c.ids.primary);
    let d = cell_data(&c, binomial());
    let spec = count_spec(binomial());
    assert_scaling_matches_prescaled(d, &spec, &[w1, w2], &c.ids.primary, "binomial");
}
