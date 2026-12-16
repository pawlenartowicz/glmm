use super::ColumnScaling;
use crate::fit::common_tests::{assert_exact, assert_exact_on_scale};
use faer::Mat;

/// Row-major n×p from rows.
fn rows(r: &[&[f64]]) -> (Vec<f64>, usize, usize) {
    let p = r[0].len();
    (
        r.iter().flat_map(|row| row.iter().copied()).collect(),
        r.len(),
        p,
    )
}

/// One `ColumnScaling::compute` case: the design, its prior weights and
/// random-effect slope columns, and the statistics it must produce.
struct ComputeCase {
    name: &'static str,
    x: (Vec<f64>, usize, usize),
    weights: Option<Vec<f64>>,
    re_slopes: Vec<usize>,
    standardize: bool,
    intercept: Option<usize>,
    /// `(mⱼ, sⱼ)` per column.
    stats: Vec<(f64, f64)>,
    /// Whether `mⱼ` and `sⱼ` are exact; otherwise they meet the EXACT band.
    exact: bool,
    identity: bool,
}

/// `√(Σwᵢ(xᵢ − m)²/Σwᵢ)`, the spread `compute` documents, for one column.
fn spread(col: &[f64], w: &[f64], m: f64) -> f64 {
    let sw: f64 = w.iter().sum();
    (col.iter()
        .zip(w)
        .map(|(x, w)| w * (x - m).powi(2))
        .sum::<f64>()
        / sw)
        .sqrt()
}

#[test]
fn compute_finds_the_statistics_the_module_doc_states() {
    let ones = [1.0; 10];
    let weighted = |w: &[f64]| {
        let m = (1.0 * w[0] + 2.0 * w[1] + 6.0 * w[2]) / w.iter().sum::<f64>();
        ComputeCase {
            name: "statistics read the prior weights, not their scale",
            x: rows(&[&[1.0, 1.0], &[1.0, 2.0], &[1.0, 6.0]]),
            weights: Some(w.to_vec()),
            re_slopes: vec![],
            standardize: true,
            intercept: Some(0),
            stats: vec![(0.0, 1.0), (23.0 / 6.0, spread(&[1.0, 2.0, 6.0], w, m))],
            exact: false,
            identity: false,
        }
    };
    // 0/1 column 1 and constant column 3 read as slopes; 0/1 column 2 only by
    // the fixed effects. Σwx²/Σw: 7/8 on column 1, 72/8 on column 3.
    let slope_case = |standardize: bool| ComputeCase {
        name: "a 0/1 or constant slope column is scaled, not centered",
        x: rows(&[
            &[1.0, 0.0, 0.0, 3.0],
            &[1.0, 1.0, 1.0, 3.0],
            &[1.0, 1.0, 0.0, 3.0],
        ]),
        weights: Some(vec![1.0, 2.0, 5.0]),
        re_slopes: vec![1, 3],
        standardize,
        intercept: Some(0),
        stats: vec![
            (0.0, 1.0),
            (0.0, (7.0f64 / 8.0).sqrt()),
            (0.0, 1.0),
            (0.0, 3.0),
        ],
        exact: true,
        identity: false,
    };
    let cases = [
        ComputeCase {
            name: "intercept and 0/1 columns are left as they are",
            x: rows(&[&[1.0, 0.0, 2.0], &[1.0, 1.0, 4.0], &[1.0, 1.0, 9.0]]),
            weights: None,
            re_slopes: vec![],
            standardize: true,
            intercept: Some(0),
            stats: vec![
                (0.0, 1.0),
                (0.0, 1.0),
                (5.0, spread(&[2.0, 4.0, 9.0], &ones[..3], 5.0)),
            ],
            exact: false,
            identity: false,
        },
        ComputeCase {
            name: "the first all-ones column is the intercept, a second is left as is",
            x: rows(&[&[3.0, 1.0, 1.0], &[5.0, 1.0, 1.0], &[4.0, 1.0, 1.0]]),
            weights: None,
            re_slopes: vec![],
            standardize: true,
            intercept: Some(1),
            stats: vec![
                (4.0, spread(&[3.0, 5.0, 4.0], &ones[..3], 4.0)),
                (0.0, 1.0),
                (0.0, 1.0),
            ],
            exact: false,
            identity: false,
        },
        ComputeCase {
            name: "without an intercept nothing is centered and the scale is the RMS",
            x: rows(&[&[2.0, 0.5], &[4.0, 1.5], &[6.0, 3.0]]),
            weights: None,
            re_slopes: vec![],
            standardize: true,
            intercept: None,
            stats: vec![
                (0.0, spread(&[2.0, 4.0, 6.0], &ones[..3], 0.0)),
                (0.0, spread(&[0.5, 1.5, 3.0], &ones[..3], 0.0)),
            ],
            exact: false,
            identity: false,
        },
        ComputeCase {
            name: "a constant non-0/1 column next to an intercept is left as it is",
            x: rows(&[&[1.0, 7.0], &[1.0, 7.0], &[1.0, 7.0]]),
            weights: None,
            re_slopes: vec![],
            standardize: true,
            intercept: Some(0),
            stats: vec![(0.0, 1.0), (0.0, 1.0)],
            exact: true,
            identity: true,
        },
        // 0.1 ten times sums to 0.9999999999999999: the spread is round-off,
        // not data.
        ComputeCase {
            name: "a constant column is left as it is when its mean rounds",
            x: ((0..10).flat_map(|_| [1.0, 0.1]).collect(), 10, 2),
            weights: None,
            re_slopes: vec![],
            standardize: true,
            intercept: Some(0),
            stats: vec![(0.0, 1.0), (0.0, 1.0)],
            exact: true,
            identity: true,
        },
        // The loop tier does not screen x.
        ComputeCase {
            name: "a non-finite column is left as it is",
            x: rows(&[&[1.0, f64::NAN], &[1.0, 2.0]]),
            weights: None,
            re_slopes: vec![],
            standardize: true,
            intercept: Some(0),
            stats: vec![(0.0, 1.0), (0.0, 1.0)],
            exact: true,
            identity: true,
        },
        // The 0/1 rule at its edges: -0.0 is 0, so column 1 stays 0/1 and is
        // left as it is; one ULP above 1 (column 2), one ULP below 1
        // (column 3), the smallest subnormal (column 4), +inf (column 5) and
        // -inf (column 6) are not 0/1. Columns 2 to 4 are centered and
        // scaled; columns 5 and 6 are not finite and left as they are.
        ComputeCase {
            name: "-0.0 is a 0, a value one ULP off 0 or 1 is not",
            x: rows(&[
                &[
                    1.0,
                    -0.0,
                    1.0 + f64::EPSILON,
                    1.0 - f64::EPSILON / 2.0,
                    5e-324,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                ],
                &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                &[1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            ]),
            weights: None,
            re_slopes: vec![],
            standardize: true,
            intercept: Some(0),
            stats: vec![
                (0.0, 1.0),
                (0.0, 1.0),
                (
                    (2.0 + f64::EPSILON) / 3.0,
                    spread(
                        &[1.0 + f64::EPSILON, 0.0, 1.0],
                        &ones[..3],
                        (2.0 + f64::EPSILON) / 3.0,
                    ),
                ),
                (
                    (2.0 - f64::EPSILON / 2.0) / 3.0,
                    spread(
                        &[1.0 - f64::EPSILON / 2.0, 0.0, 1.0],
                        &ones[..3],
                        (2.0 - f64::EPSILON / 2.0) / 3.0,
                    ),
                ),
                (
                    (1.0 + 5e-324) / 3.0,
                    spread(&[5e-324, 0.0, 1.0], &ones[..3], (1.0 + 5e-324) / 3.0),
                ),
                (0.0, 1.0),
                (0.0, 1.0),
            ],
            exact: false,
            identity: false,
        },
        ComputeCase {
            name: "an empty design is the identity",
            x: (vec![], 0, 2),
            weights: None,
            re_slopes: vec![],
            standardize: true,
            intercept: None,
            stats: vec![(0.0, 1.0), (0.0, 1.0)],
            exact: true,
            identity: true,
        },
        weighted(&[1.0, 2.0, 3.0]),
        weighted(&[10.0, 20.0, 30.0]),
        slope_case(true),
        // The slopes are scaled the same way when the design is fitted as given.
        slope_case(false),
    ];
    for c in cases {
        let (x, n, p) = &c.x;
        let mut cs = ColumnScaling::with_re_slopes(*p, c.re_slopes.iter().copied(), []);
        cs.compute(x, *n, *p, c.weights.as_deref(), c.standardize);
        assert_eq!(cs.intercept(), c.intercept, "{}", c.name);
        assert_eq!(cs.is_identity(), c.identity, "{}", c.name);
        for (j, &(m, s)) in c.stats.iter().enumerate() {
            let got = (cs.center(j), cs.scale(j));
            if c.exact {
                assert_eq!(got, (m, s), "{}: column {j} (m, s)", c.name);
            } else {
                assert_exact(
                    &[got.0, got.1],
                    &[m, s],
                    1.0,
                    &format!("{}: column {j} (m, s)", c.name),
                );
            }
        }
    }
}

fn fixture() -> (ColumnScaling, usize) {
    // Intercept in column 1 (not 0) on purpose, one centered column, one binary.
    let (x, n, p) = rows(&[
        &[3.0, 1.0, 0.0],
        &[5.0, 1.0, 1.0],
        &[10.0, 1.0, 1.0],
        &[2.0, 1.0, 0.0],
    ]);
    let mut cs = ColumnScaling::identity(p);
    cs.compute(&x, n, p, None, true);
    (cs, p)
}

/// The β maps and the covariance congruence are `B` of the module doc: β = Bβ̃
/// both ways round, and Cov(β) = B·Cov(β̃)·Bᵀ.
#[test]
fn beta_and_covariance_maps_are_b() {
    let (map, p) = fixture();
    let bd = Mat::from_fn(p, p, |t, i| map.rhs(t, i));
    let bt = [0.7, -1.3, 0.4];
    let mut b = bt;
    map.beta_to_caller(&mut b);
    let want: Vec<f64> = (0..p)
        .map(|t| (0..p).map(|i| bd[(t, i)] * bt[i]).sum())
        .collect();
    let coef: Vec<f64> = (0..p).map(|t| map.beta_coef(t, &bt)).collect();
    // Entries are O(1) and can cancel to near 0, so read on scale 1.
    let unit = vec![1.0; p];
    assert_exact_on_scale(&b, &want, &unit, "β = Bβ̃");
    assert_exact_on_scale(&coef, &want, &unit, "beta_coef");
    map.beta_to_internal(&mut b);
    assert_exact_on_scale(&b, &bt, &unit, "round trip to internal");
    let m0 = Mat::from_fn(p, p, |a, b| if a == b { 2.0 + a as f64 } else { 0.3 });
    let mut m = m0.clone();
    map.congruence(m.as_mut());
    let want = &bd * &m0 * bd.transpose();
    let entries = |x: &Mat<f64>| -> Vec<f64> {
        (0..p)
            .flat_map(|a| (0..p).map(move |b| (a, b)))
            .map(|(a, b)| x[(a, b)])
            .collect()
    };
    let we = entries(&want);
    let scale: Vec<f64> = we.iter().map(|v| v.abs().max(1.0)).collect();
    assert_exact_on_scale(&entries(&m), &we, &scale, "Cov(β) = B·Cov(β̃)·Bᵀ");
}
