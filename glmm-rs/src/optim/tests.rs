use super::bfgs::{bfgs_minimize, BfgsConfig, BfgsState, BfgsStop};
use super::{bobyqa_minimize, GradObjective, Objective};
use crate::fit::common_tests::{assert_abs, assert_exact};
use bobyqa::{Bobyqa, Config, Status};

/// A closure pair as a [`GradObjective`]: the gradient is recomputed at the
/// last value point, which is what a state-reading objective returns.
struct Closed<F, G> {
    f: F,
    g: G,
    last: Vec<f64>,
}

impl<F: FnMut(&[f64]) -> f64, G: FnMut(&[f64], &mut [f64])> Objective for Closed<F, G> {
    fn value(&mut self, x: &[f64], _resolution: f64) -> Option<f64> {
        self.last.clear();
        self.last.extend_from_slice(x);
        Some((self.f)(x))
    }
}

impl<F: FnMut(&[f64]) -> f64, G: FnMut(&[f64], &mut [f64])> GradObjective for Closed<F, G> {
    fn gradient(&mut self, g: &mut [f64]) -> bool {
        (self.g)(&self.last, g);
        true
    }
}

fn closed<F, G>(f: F, g: G) -> Closed<F, G> {
    Closed {
        f,
        g,
        last: Vec::new(),
    }
}

#[test]
fn bfgs_solves_a_quadratic_and_certifies() {
    // f = ½ xᵀAx − bᵀx with A SPD; optimum A⁻¹b = (1, −2, 0.5).
    let a = [4.0, 1.0, 0.0, 1.0, 3.0, 0.5, 0.0, 0.5, 2.0];
    let xs = [1.0, -2.0, 0.5];
    let b: Vec<f64> = (0..3)
        .map(|i| (0..3).map(|j| a[i * 3 + j] * xs[j]).sum())
        .collect();
    let f = |x: &[f64]| {
        let mut v = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                v += 0.5 * x[i] * a[i * 3 + j] * x[j];
            }
            v -= b[i] * x[i];
        }
        v
    };
    let g = |x: &[f64], g: &mut [f64]| {
        for i in 0..3 {
            g[i] = (0..3).map(|j| a[i * 3 + j] * x[j]).sum::<f64>() - b[i];
        }
    };
    let mut obj = closed(f, g);
    let mut x = [0.3, 0.3, 0.3];
    let mut st = BfgsState::default();
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-10.0; 3],
        &[10.0; 3],
        &BfgsConfig::LMM,
        &mut st,
        None,
        &[],
        &None,
    );
    // The search stops once a decrease falls below the LMM floor 1e-9, and a
    // superlinear search leaves less than its last decrease; so x lies within
    // √(2·1e-9/λ_min(A)) = 3.4e-5 (λ_min = 1.708), rounded up.
    const BAND: f64 = 5e-5;
    assert_abs(&x, &xs, BAND, "endpoint");
    assert!(out.converged(), "{out:?}");
    assert!(out.certified(&x, &[0, 2]), "{out:?}");
}

/// A start outside the box is projected onto it before the first value.
/// From x = 3 on `(x − 5)²` over `[0, 1]`, unprojected, the start counts as
/// held on its upper bound (x ≥ 1 with a negative gradient), so the search
/// stops there at once, outside the box and below every value inside it.
#[test]
fn bfgs_projects_a_start_outside_the_box() {
    let mut obj = closed(
        |x: &[f64]| (x[0] - 5.0).powi(2),
        |x: &[f64], g: &mut [f64]| g[0] = 2.0 * (x[0] - 5.0),
    );
    let mut x = [3.0];
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[0.0],
        &[1.0],
        &BfgsConfig::LMM,
        &mut BfgsState::default(),
        None,
        &[],
        &None,
    );
    assert_eq!((x[0], out.f), (1.0, 16.0), "{out:?}");
}

/// The decrease floor (`Fdelta`, `NoiseFloor`) is per route: on a flat
/// quartic valley, whose decreases shrink geometrically while the gradient
/// stays above `pgrad_tol`, the GLMM route's 1e-10 searches past the LMM
/// route's 1e-9.
#[test]
fn bfgs_fdelta_floor_is_finer_on_the_glmm_route() {
    let f = |x: &[f64]| 1e5 * x[0].powi(4);
    let g = |x: &[f64], g: &mut [f64]| g[0] = 4e5 * x[0].powi(3);
    let run = |cfg: &BfgsConfig| {
        let mut obj = closed(f, g);
        let mut x = [0.05];
        let out = bfgs_minimize(
            &mut obj,
            &mut x,
            &[-1.0],
            &[1.0],
            cfg,
            &mut BfgsState::default(),
            None,
            &[],
            &None,
        );
        (out.stop, out.f)
    };
    let (lmm_stop, lmm_f) = run(&BfgsConfig::LMM);
    let (glmm_stop, glmm_f) = run(&BfgsConfig::GLMM);
    let floor_stop = |s| matches!(s, BfgsStop::Fdelta | BfgsStop::NoiseFloor);
    assert!(floor_stop(lmm_stop), "{lmm_stop:?} {lmm_f}");
    assert!(floor_stop(glmm_stop), "{glmm_stop:?} {glmm_f}");
    assert!(glmm_f < 0.5 * lmm_f, "GLMM {glmm_f} vs LMM {lmm_f}");
}

/// A [`Closed`] objective that seeds `seed`'s `(index, inverse curvature)`
/// entries, counting the asks and recording every value point.
struct Seeded<F, G> {
    inner: Closed<F, G>,
    seed: Vec<(usize, f64)>,
    asked: std::cell::Cell<usize>,
    points: Vec<Vec<f64>>,
}

impl<F: FnMut(&[f64]) -> f64, G: FnMut(&[f64], &mut [f64])> Objective for Seeded<F, G> {
    fn value(&mut self, x: &[f64], resolution: f64) -> Option<f64> {
        self.points.push(x.to_vec());
        self.inner.value(x, resolution)
    }
}

impl<F: FnMut(&[f64]) -> f64, G: FnMut(&[f64], &mut [f64])> GradObjective for Seeded<F, G> {
    fn gradient(&mut self, g: &mut [f64]) -> bool {
        self.inner.gradient(g)
    }
    fn start_curvature(&self, inv_curv: &mut [f64]) {
        self.asked.set(self.asked.get() + 1);
        for &(i, v) in &self.seed {
            inv_curv[i] = v;
        }
    }
}

/// The start-curvature seed, on `f = ½·Σ cᵢ(xᵢ − x*ᵢ)²` with `c = (1, 1,
/// 1e4)` and the stiff coordinate seeded with its exact `1/c₂`. The first step
/// takes coordinate 2 to its optimum unscaled while the 0.5 first-step cap
/// shrinks the other two (from `(3, −2)` to `(0.5, −1/3)`). Shanno's scale,
/// read over coordinates 0 and 1 only, is their own curvature 1, so the
/// second step is the Newton step to `x*`; read over all three it would be
/// about 1e-4. A caller's `h0` overrides the seed: the objective is not
/// asked, and the first trial is the uncapped `x₀ − h0·g`.
#[test]
fn bfgs_start_curvature_seeds_one_coordinate() {
    let (c, xs) = ([1.0, 1.0, 1e4], [3.0, -2.0, 0.5]);
    let run = |h0: Option<&[f64]>| {
        let mut obj = Seeded {
            inner: closed(
                |x: &[f64]| (0..3).map(|i| 0.5 * c[i] * (x[i] - xs[i]).powi(2)).sum(),
                |x: &[f64], g: &mut [f64]| (0..3).for_each(|i| g[i] = c[i] * (x[i] - xs[i])),
            ),
            seed: vec![(2, 1.0 / c[2])],
            asked: std::cell::Cell::new(0),
            points: Vec::new(),
        };
        let mut x = [0.0; 3];
        let out = bfgs_minimize(
            &mut obj,
            &mut x,
            &[-1e5; 3],
            &[1e5; 3],
            &BfgsConfig::GLMM,
            &mut BfgsState::default(),
            h0,
            &[],
            &None,
        );
        (x, out, obj.asked.get(), obj.points)
    };
    let (x, out, asked, points) = run(None);
    assert_eq!(asked, 1, "the seed is asked for once");
    assert_exact(&points[1], &[0.5, -1.0 / 3.0, 0.5], 1.0, "first trial");
    assert_exact(&points[2], &xs, 1.0, "second trial");
    assert_exact(&x, &xs, 1.0, "endpoint");
    assert_eq!(out.stop, BfgsStop::Pgrad, "{out:?}");
    let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let (_, _, asked, points) = run(Some(&eye));
    assert_eq!(asked, 0, "a hint keeps the seed out");
    assert_eq!(points[1], vec![3.0, -2.0, 5000.0], "hinted first trial");
}

/// Seeds that split the point into blocks: on `f = ½·Σ cᵢ(xᵢ − x*ᵢ)²` with
/// `c = (1, 1, 1e4, 100)` and coordinate 2 seeded with its exact `1/c₂`, the
/// unseeded coordinates form two runs, `{0, 1}` and `{3}`. The first step is
/// capped over coordinates 0, 1 and 3 (the largest, coordinate 3's 100, down
/// to 0.5). Shanno's scale, read per run, is each run's own curvature (1 and
/// 1/100), so the start is the exact inverse Hessian, the update keeps it,
/// and the second step is the Newton step to `x*`; one ratio over all three
/// unseeded coordinates (about 1/100) would leave coordinates 0 and 1 a
/// hundredth of their step.
#[test]
fn bfgs_start_curvature_rescales_each_unseeded_run_alone() {
    let (c, xs) = ([1.0, 1.0, 1e4, 100.0], [3.0, -2.0, 0.5, 1.0]);
    let mut obj = Seeded {
        inner: closed(
            |x: &[f64]| (0..4).map(|i| 0.5 * c[i] * (x[i] - xs[i]).powi(2)).sum(),
            |x: &[f64], g: &mut [f64]| (0..4).for_each(|i| g[i] = c[i] * (x[i] - xs[i])),
        ),
        seed: vec![(2, 1.0 / c[2])],
        asked: std::cell::Cell::new(0),
        points: Vec::new(),
    };
    let mut x = [0.0; 4];
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-1e5; 4],
        &[1e5; 4],
        &BfgsConfig::GLMM,
        &mut BfgsState::default(),
        None,
        &[],
        &None,
    );
    assert_exact(
        &obj.points[1],
        &[0.015, -0.01, 0.5, 0.5],
        1.0,
        "first trial",
    );
    assert_exact(&obj.points[2], &xs, 1.0, "second trial");
    assert_eq!(out.stop, BfgsStop::Pgrad, "{out:?}");
}

/// A first step across a concave stretch of the unseeded coordinates: on
/// `f = x₀⁴/4 − x₀² − x₀ + ½·1e4·(x₁ − 0.5)²`, coordinate 1 seeded with its
/// exact `1/c`, the first step takes x₁ to its optimum and the capped x₀ from
/// 0 to 0.5, where `f₀'' < 0`, so x₀'s pair has `s·y < 0`. The full
/// `sᵀy/yᵀy` (about 1e-4, coordinate 1's) and its update would shrink x₀'s
/// next step to about 6e-4; with no update the second step is capped at 0.5 again, to
/// x₀ = 1. The search still ends at the minimum `(1 + √5)/2`.
#[test]
fn bfgs_skips_the_first_update_on_a_concave_unseeded_step() {
    let mut obj = Seeded {
        inner: closed(
            |x: &[f64]| x[0].powi(4) / 4.0 - x[0] * x[0] - x[0] + 0.5 * 1e4 * (x[1] - 0.5).powi(2),
            |x: &[f64], g: &mut [f64]| {
                g[0] = x[0].powi(3) - 2.0 * x[0] - 1.0;
                g[1] = 1e4 * (x[1] - 0.5);
            },
        ),
        seed: vec![(1, 1e-4)],
        asked: std::cell::Cell::new(0),
        points: Vec::new(),
    };
    let mut x = [0.0; 2];
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-1e5; 2],
        &[1e5; 2],
        &BfgsConfig::GLMM,
        &mut BfgsState::default(),
        None,
        &[],
        &None,
    );
    assert_eq!(obj.points[1], vec![0.5, 0.5], "first trial");
    assert_eq!(obj.points[2], vec![1.0, 0.5], "second trial");
    assert_eq!(out.stop, BfgsStop::Pgrad, "{out:?}");
    let golden = (1.0 + 5f64.sqrt()) / 2.0;
    // The `Pgrad` stop leaves |g| below 1e-6, so each coordinate within
    // 1e-6 over its curvature: f₀''(golden) = 5.85 gives 1.7e-7, rounded up;
    // coordinate 1's 1e4 gives 1e-10.
    assert_abs(&x[..1], &[golden], 2e-7, "endpoint x₀");
    assert_abs(&x[1..], &[0.5], 1e-10, "endpoint x₁");
}

#[test]
fn bfgs_reaches_the_rosenbrock_minimum() {
    let f = |x: &[f64]| 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2);
    let g = |x: &[f64], g: &mut [f64]| {
        g[0] = -400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]);
        g[1] = 200.0 * (x[1] - x[0] * x[0]);
    };
    let mut obj = closed(f, g);
    let mut x = [-1.2, 1.0];
    let mut st = BfgsState::default();
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-5.0; 2],
        &[5.0; 2],
        &BfgsConfig::LMM,
        &mut st,
        None,
        &[],
        &None,
    );
    // f* = 0. The search stops once a decrease falls below the LMM floor
    // 1e-9, and a superlinear search leaves less than its last decrease; so
    // x lies within √(2·1e-9/λ_min) = 7.1e-5 (λ_min = 0.399), rounded up.
    assert_abs(&[out.f], &[0.0], 1e-9, "f at the endpoint");
    assert_abs(&x, &[1.0, 1.0], 1e-4, "endpoint");
}

/// The inverse update keeps `H` bitwise symmetric: the curvature callers read
/// it as a symmetric matrix.
#[test]
fn bfgs_inverse_hessian_stays_bitwise_symmetric() {
    let w = [0.7, -1.3, 2.1, 0.4];
    let f = |x: &[f64]| {
        let t: f64 = (0..4).map(|i| w[i] * x[i]).sum();
        (0..4)
            .map(|i| (x[i] * (1.0 + 0.3 * i as f64)).exp())
            .sum::<f64>()
            + 0.25 * t.powi(4)
    };
    let g = |x: &[f64], g: &mut [f64]| {
        let t: f64 = (0..4).map(|i| w[i] * x[i]).sum();
        for i in 0..4 {
            let a = 1.0 + 0.3 * i as f64;
            g[i] = a * (a * x[i]).exp() + t.powi(3) * w[i];
        }
    };
    let mut obj = closed(f, g);
    let mut x = [0.9, -0.4, 0.6, 1.1];
    let mut st = BfgsState::default();
    let cfg = BfgsConfig {
        max_iter: 3,
        ..BfgsConfig::LMM
    };
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-5.0; 4],
        &[5.0; 4],
        &cfg,
        &mut st,
        None,
        &[],
        &None,
    );
    assert_eq!(out.stop, BfgsStop::MaxIter, "{out:?}");
    let h = st.inv_hessian();
    assert!(h[1] != 0.0, "no off-diagonal update: {h:?}");
    for i in 0..4 {
        for j in 0..i {
            assert_eq!(
                h[i * 4 + j].to_bits(),
                h[j * 4 + i].to_bits(),
                "H[{i},{j}]: {h:?}"
            );
        }
    }
}

#[test]
fn bfgs_stops_on_an_active_bound() {
    // Unconstrained optimum (3, −2) lies outside [−1, 1]²; the box optimum is
    // the corner (1, −1), where both coordinates are held.
    let f = |x: &[f64]| (x[0] - 3.0).powi(2) + (x[1] + 2.0).powi(2);
    let g = |x: &[f64], g: &mut [f64]| {
        g[0] = 2.0 * (x[0] - 3.0);
        g[1] = 2.0 * (x[1] + 2.0);
    };
    let mut obj = closed(f, g);
    let mut x = [0.0, 0.0];
    let mut st = BfgsState::default();
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-1.0; 2],
        &[1.0; 2],
        &BfgsConfig::LMM,
        &mut st,
        None,
        &[],
        &None,
    );
    assert_eq!(x, [1.0, -1.0], "{out:?}");
    assert_eq!(out.stop, BfgsStop::Pgrad);
    assert_eq!(out.decrement, 0.0);
}

/// Contract: the gradient is asked for only right after a full-tolerance
/// value call that returned a finite value, and that point is where the
/// search goes next (or the start).
#[test]
fn bfgs_asks_for_the_gradient_only_at_the_last_finite_value() {
    #[derive(Default)]
    struct Recorder {
        last: Vec<f64>,
        last_finite: bool,
        calls: Vec<(char, Vec<f64>)>,
    }
    impl Objective for Recorder {
        fn value(&mut self, x: &[f64], resolution: f64) -> Option<f64> {
            assert_eq!(resolution, 0.0, "BFGS evaluates at full tolerance");
            self.last = x.to_vec();
            // A wall at x0 > 0.8 makes some trials fail.
            let v = if x[0] > 0.8 {
                f64::INFINITY
            } else {
                (x[0] - 2.0).powi(2) + 3.0 * (x[1] - 0.5).powi(2)
            };
            self.last_finite = v.is_finite();
            self.calls.push(('v', x.to_vec()));
            Some(v)
        }
    }
    impl GradObjective for Recorder {
        fn gradient(&mut self, g: &mut [f64]) -> bool {
            assert!(self.last_finite, "gradient after a failed value");
            assert!(
                matches!(self.calls.last(), Some(('v', _))),
                "gradient not right after a value call"
            );
            g[0] = 2.0 * (self.last[0] - 2.0);
            g[1] = 6.0 * (self.last[1] - 0.5);
            self.calls.push(('g', self.last.clone()));
            true
        }
    }
    let mut obj = Recorder::default();
    let mut x = [0.0, 0.0];
    let mut st = BfgsState::default();
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-5.0; 2],
        &[5.0; 2],
        &BfgsConfig::LMM,
        &mut st,
        None,
        &[],
        &None,
    );
    assert!(out.n_grad >= 2, "{out:?}");
    let last_g = obj.calls.iter().rev().find(|c| c.0 == 'g').unwrap();
    assert_eq!(
        last_g.1,
        x.to_vec(),
        "the incumbent is the last gradient point"
    );
    assert_eq!(out.n_val, obj.calls.iter().filter(|c| c.0 == 'v').count());
}

/// The search keeps nothing between runs: a second run on the same state is
/// bit-identical to a run on a fresh state.
#[test]
fn bfgs_state_reuse_is_bit_identical() {
    let f = |x: &[f64]| (x[0] - 1.0).powi(4) + (x[0] * x[1] - 2.0).powi(2) + x[2] * x[2];
    let g = |x: &[f64], g: &mut [f64]| {
        g[0] = 4.0 * (x[0] - 1.0).powi(3) + 2.0 * (x[0] * x[1] - 2.0) * x[1];
        g[1] = 2.0 * (x[0] * x[1] - 2.0) * x[0];
        g[2] = 2.0 * x[2];
    };
    let run = |st: &mut BfgsState, x0: [f64; 3]| {
        let mut obj = closed(f, g);
        let mut x = x0;
        let out = bfgs_minimize(
            &mut obj,
            &mut x,
            &[-9.0; 3],
            &[9.0; 3],
            &BfgsConfig::LMM,
            st,
            None,
            &[],
            &None,
        );
        (x, out.f, out.n_val, out.n_grad)
    };
    let mut reused = BfgsState::default();
    let _ = run(&mut reused, [3.0, -1.0, 2.0]);
    let a = run(&mut reused, [0.5, 0.5, 0.5]);
    let b = run(&mut BfgsState::default(), [0.5, 0.5, 0.5]);
    assert_eq!(a.0.map(f64::to_bits), b.0.map(f64::to_bits));
    assert_eq!((a.1.to_bits(), a.2, a.3), (b.1.to_bits(), b.2, b.3));
}

#[test]
fn bfgs_reports_a_non_finite_start() {
    let mut obj = closed(|_: &[f64]| f64::NAN, |_: &[f64], _: &mut [f64]| {});
    let mut x = [1.0];
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-1.0],
        &[2.0],
        &BfgsConfig::LMM,
        &mut BfgsState::default(),
        None,
        &[],
        &None,
    );
    assert_eq!(out.stop, BfgsStop::NonFinite);
    assert!(!out.certified(&x, &[]));
}

/// The BOBYQA wrapper runs exactly `Bobyqa::minimize`'s search and hands the
/// objective the trust radius.
#[test]
fn bobyqa_wrapper_matches_minimize_bit_for_bit() {
    let f = |x: &[f64]| (x[0] - 0.3).powi(2) + 2.0 * (x[1] + 0.7).powi(2) + x[0] * x[1];
    let cfg = Config::new(2);
    let mut x_ref = [1.0, 1.0];
    let ref_out = Bobyqa::new(2, cfg)
        .unwrap()
        .minimize(f, &mut x_ref, &[-3.0; 2], &[3.0; 2]);
    struct WithRho<F> {
        f: F,
        rhos: Vec<f64>,
    }
    impl<F: FnMut(&[f64]) -> f64> Objective for WithRho<F> {
        fn value(&mut self, x: &[f64], resolution: f64) -> Option<f64> {
            self.rhos.push(resolution);
            Some((self.f)(x))
        }
    }
    let mut obj = WithRho {
        f,
        rhos: Vec::new(),
    };
    let mut x = [1.0, 1.0];
    let mut solver = Bobyqa::new(2, cfg).unwrap();
    let out = bobyqa_minimize(
        &mut solver,
        &mut obj,
        &mut x,
        &[-3.0; 2],
        &[3.0; 2],
        &[],
        &None,
    );
    assert_eq!(x.map(f64::to_bits), x_ref.map(f64::to_bits));
    assert_eq!(out.f.to_bits(), ref_out.f.to_bits());
    assert_eq!(out.n_eval, ref_out.n_eval);
    assert_eq!(obj.rhos.len(), out.n_eval);
    assert_eq!(obj.rhos[0], cfg.rho_begin);
}

/// A hint replaces the identity start: on a quadratic, the exact inverse
/// Hessian takes the search to the optimum in one step.
#[test]
fn bfgs_with_the_exact_inverse_hessian_steps_to_the_optimum() {
    let f = |x: &[f64]| 2.0 * (x[0] - 1.0).powi(2) + 0.5 * (x[1] + 3.0).powi(2);
    let g = |x: &[f64], g: &mut [f64]| {
        g[0] = 4.0 * (x[0] - 1.0);
        g[1] = x[1] + 3.0;
    };
    let h =
        super::CurvatureHint::from_gradients(&[0.0, 0.0], &[-9.0; 2], &[9.0; 2], &[], |x, gg| {
            g(x, gg);
            true
        })
        .unwrap();
    let mut obj = closed(f, g);
    let mut x = [0.0, 0.0];
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-9.0; 2],
        &[9.0; 2],
        &BfgsConfig::LMM,
        &mut BfgsState::default(),
        Some(h.inv_hessian()),
        &[],
        &None,
    );
    assert_exact(&x, &[1.0, -3.0], 1.0, "endpoint");
    assert!(out.iters <= 2, "{out:?}");
}

#[test]
fn bfgs_does_not_land_on_an_exact_zero_of_an_even_objective() {
    // f = 1e4(x² − 0.01)², even in x, with minima at ±0.1. The capped first
    // step is exactly −0.5, and f'(0) = 0 would hold the search on the maximum
    // between them. From 0.5 the full step lands on 0; from 0.25 it lands on
    // −0.25, which is no decrease, and the first halving lands on 0.
    for start in [0.5, 0.25] {
        let f = |x: &[f64]| 1e4 * (x[0] * x[0] - 0.01).powi(2);
        let g = |x: &[f64], g: &mut [f64]| g[0] = 4e4 * x[0] * (x[0] * x[0] - 0.01);
        let mut obj = closed(f, g);
        let mut x = [start];
        let out = bfgs_minimize(
            &mut obj,
            &mut x,
            &[-9.0],
            &[9.0],
            &BfgsConfig::GLMM,
            &mut BfgsState::default(),
            None,
            &[],
            &None,
        );
        // The search stops once a decrease falls below the GLMM floor 1e-10,
        // and a superlinear search leaves less than its last decrease; so |x|
        // lies within √(2·1e-10/f'') = 5e-7 of 0.1 (f'' = 800); `Pgrad` within
        // 1.25e-9.
        assert_abs(
            &[x[0].abs()],
            &[0.1],
            5e-7,
            &format!("from {start}: {out:?}"),
        );
    }
}

#[test]
fn bfgs_restarts_from_the_start_matrix_after_a_failed_line_search() {
    // A hint 1e12 too large: 30 halvings do not bring its step inside the
    // quadratic's Armijo range, so only the restart reaches the minimum.
    let f = |x: &[f64]| 0.5 * (x[0] - 1.0).powi(2);
    let g = |x: &[f64], g: &mut [f64]| g[0] = x[0] - 1.0;
    let mut obj = closed(f, g);
    let mut x = [0.0];
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-1e13],
        &[1e13],
        &BfgsConfig::GLMM,
        &mut BfgsState::default(),
        Some(&[1e12]),
        &[],
        &None,
    );
    assert_eq!(out.stop, BfgsStop::Pgrad, "{out:?}");
    // The restart's unit-curvature step lands on the minimum and stops on
    // `Pgrad`: |g| = |x − 1| below 1e-6.
    assert_abs(&x, &[1.0], 1e-6, &format!("{out:?}"));
}

#[test]
fn bfgs_restart_that_cannot_move_is_not_a_noise_floor_stop() {
    // A flat x₀ (curvature 1e-6) with g₀ = 5e-6, and a hint that fails on x₁.
    // The identity's predicted decrease is below the floor, and its decrement
    // passes the certificate though 1.25e-5 of the deviance is left along x₀.
    let f = |x: &[f64]| 0.5e-6 * x[0] * x[0] + 0.5 * x[1] * x[1];
    let g = |x: &[f64], g: &mut [f64]| {
        g[0] = 1e-6 * x[0];
        g[1] = x[1];
    };
    let mut obj = closed(f, g);
    let mut x = [5.0, 1e-6];
    let out = bfgs_minimize(
        &mut obj,
        &mut x,
        &[-9.0; 2],
        &[9.0; 2],
        &BfgsConfig::GLMM,
        &mut BfgsState::default(),
        Some(&[1.0, 0.0, 0.0, 1e12]),
        &[],
        &None,
    );
    assert_eq!(out.stop, BfgsStop::LineSearch, "{out:?}");
}

#[test]
fn curvature_hint_refuses_an_indefinite_hessian() {
    // A saddle: ∂²f = diag(2, −2).
    let h =
        super::CurvatureHint::from_gradients(&[0.5, 0.5], &[-9.0; 2], &[9.0; 2], &[], |x, g| {
            g[0] = 2.0 * x[0];
            g[1] = -2.0 * x[1];
            true
        });
    assert!(h.is_none());
}

#[test]
fn curvature_hint_from_parts_refuses_bad_parts() {
    let from = super::CurvatureHint::from_parts;
    let ok = [2.0, 0.5, 0.5, 1.0];
    let h = from(2, &ok, 4.0).expect("good parts are accepted");
    assert_eq!(h.units(), 4.0);
    assert!(from(3, &ok, 1.0).is_none(), "wrong length");
    assert!(
        from(2, &[2.0, f64::NAN, 0.5, 1.0], 1.0).is_none(),
        "NaN entry"
    );
    assert!(from(2, &ok, 0.0).is_none(), "zero units");
    assert!(from(2, &ok, -1.0).is_none(), "negative units");
    // Eigenvalues 3 and −1.
    assert!(from(2, &[1.0, 2.0, 2.0, 1.0], 1.0).is_none(), "indefinite");
}

/// A search with a structural coordinate is the search of the reduced problem:
/// on `f = ½ xᵀAx − bᵀx` over three coordinates with coordinate 1 held at
/// zero, BOBYQA and BFGS end where they end on the two-coordinate quadratic
/// `f(z₀, 0, z₁)`, bit for bit, and the structural entry comes back exactly
/// `0.0` from a start that is not zero there.
#[test]
fn masked_search_matches_the_reduced_problem() {
    let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.5, 0.5, 0.5, 2.0];
    let b = [1.0, -2.0, 0.5];
    let f = |x: &[f64]| {
        let mut v = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                v += 0.5 * x[i] * a[i * 3 + j] * x[j];
            }
            v -= b[i] * x[i];
        }
        v
    };
    let g = |x: &[f64], g: &mut [f64]| {
        for i in 0..3 {
            g[i] = (0..3).map(|j| a[i * 3 + j] * x[j]).sum::<f64>() - b[i];
        }
    };
    let full = |z: &[f64]| [z[0], 0.0, z[1]];
    let f_red = |z: &[f64]| f(&full(z));
    let g_red = |z: &[f64], gz: &mut [f64]| {
        let mut gf = [0.0; 3];
        g(&full(z), &mut gf);
        gz[0] = gf[0];
        gz[1] = gf[2];
    };
    let (lo, hi) = ([-4.0, -5.0, -6.0], [4.0, 5.0, 6.0]);
    let (lo_red, hi_red) = ([lo[0], lo[2]], [hi[0], hi[2]]);

    let cfg = Config::new(2);
    let mut z = [0.3, -0.2];
    let red = bobyqa_minimize(
        &mut Bobyqa::new(2, cfg).unwrap(),
        &mut closed(f_red, g_red),
        &mut z,
        &lo_red,
        &hi_red,
        &[],
        &None,
    );
    let mut x = [0.3, 0.7, -0.2];
    let out = bobyqa_minimize(
        &mut Bobyqa::new(2, cfg).unwrap(),
        &mut closed(f, g),
        &mut x,
        &lo,
        &hi,
        &[1],
        &None,
    );
    assert_eq!(x[1].to_bits(), 0.0f64.to_bits(), "BOBYQA: {x:?}");
    assert_eq!([x[0], x[2]].map(f64::to_bits), z.map(f64::to_bits));
    assert_eq!(out.f.to_bits(), red.f.to_bits());
    assert_eq!(out.n_eval, red.n_eval);

    let mut z = [0.3, -0.2];
    let red = bfgs_minimize(
        &mut closed(f_red, g_red),
        &mut z,
        &lo_red,
        &hi_red,
        &BfgsConfig::LMM,
        &mut BfgsState::default(),
        None,
        &[],
        &None,
    );
    let mut x = [0.3, 0.7, -0.2];
    let out = bfgs_minimize(
        &mut closed(f, g),
        &mut x,
        &lo,
        &hi,
        &BfgsConfig::LMM,
        &mut BfgsState::default(),
        None,
        &[1],
        &None,
    );
    assert_eq!(x[1].to_bits(), 0.0f64.to_bits(), "BFGS: {x:?}");
    assert_eq!([x[0], x[2]].map(f64::to_bits), z.map(f64::to_bits));
    assert_eq!(out.f.to_bits(), red.f.to_bits());
    assert_eq!(
        (out.n_val, out.n_grad, out.stop),
        (red.n_val, red.n_grad, red.stop)
    );
    assert!(out.converged(), "{out:?}");
}

/// An objective that sets the stop flag at its evaluation `k` is not evaluated
/// again, and the search does not report convergence.
#[test]
fn a_set_flag_ends_both_searches_before_the_next_evaluation() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    for k in [1, 2, 7] {
        let mut calls = 0;
        let flag = Arc::new(AtomicBool::new(false));
        let stop = Some(Arc::clone(&flag));
        // Rosenbrock: both searches take more than 7 evaluations.
        let mut f = |x: &[f64]| {
            calls += 1;
            if calls == k {
                flag.store(true, Ordering::Relaxed);
            }
            (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
        };
        let g = |x: &[f64], g: &mut [f64]| {
            g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]);
            g[1] = 200.0 * (x[1] - x[0] * x[0]);
        };
        let (lo, hi) = ([-3.0; 2], [3.0; 2]);
        let out = bobyqa_minimize(
            &mut Bobyqa::new(2, Config::new(2)).unwrap(),
            &mut closed(&mut f, g),
            &mut [-1.2, 1.0],
            &lo,
            &hi,
            &[],
            &stop,
        );
        assert_eq!((out.f, out.status), (f64::INFINITY, Status::MaxFunReached));
        assert_eq!(calls, k, "BOBYQA");

        flag.store(false, Ordering::Relaxed);
        calls = 0;
        let mut f = |x: &[f64]| {
            calls += 1;
            if calls == k {
                flag.store(true, Ordering::Relaxed);
            }
            (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
        };
        let out = bfgs_minimize(
            &mut closed(&mut f, g),
            &mut [-1.2, 1.0],
            &lo,
            &hi,
            &BfgsConfig::LMM,
            &mut BfgsState::default(),
            None,
            &[],
            &stop,
        );
        assert_eq!(out.stop, BfgsStop::LineSearch);
        assert_eq!(calls, k, "BFGS");
    }
}
