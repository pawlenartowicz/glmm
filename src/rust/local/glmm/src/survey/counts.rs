//! The binomial (logit, 0/1) and Poisson (log) per-group term. With
//! `Σ = ΛΛᵀ`, `u = Λv`, `U_i = z_iᵀΛ` and `η_i = o_i + x_iβ + U_iv`,
//!
//! `h_j(v) = Σ_i a_i ln f(y_i | η_i) − ½‖v‖²`
//!
//! is maximized by Newton at the mode `v̂_j`, with gradient
//! `Σ_i a_i (y_i − μ_i) U_iᵀ − v` and, for these canonical links, Hessian
//! `−H_j`, `H_j = I + Σ_i a_i V(μ_i) U_iᵀU_i = R_jR_jᵀ`. With the
//! standard-normal Gauss-Hermite rule `(x_k, p_k)` on a product grid over the
//! `q` dimensions,
//!
//! `T_j = b_j [−½ ln|H_j| + ln Σ_k p_k exp(h_j(v̂_j + R_j⁻ᵀx_k) + ½‖x_k‖²)]`,
//!
//! the adaptive quadrature of `b_j ln ∫ Π_i f(y_i | η_i)^{a_i} φ(u; 0, Σ) du`.
//! At one node (`x = 0`, `p = 1`) it is the Laplace term
//! `b_j [−½ ln|H_j| + h_j(v̂_j)]`. The log-densities are full: Poisson keeps
//! `−ln y!`, and a 0/1 binomial response has no constant.
//!
//! At three levels (classes `j` in schools `k`, `η_i = o_i + x_iβ + U3_is +
//! U2_it_j` with standardized effects `s` of the school and `t_j` of the
//! class) each school has one joint mode of
//!
//! `h(s, t) = Σ_j b_j [Σ_i a_i ln f(y_i | η_i) − ½‖t_j‖²] − ½‖s‖²`,
//!
//! found by Newton on the block-arrow negative Hessian: class blocks `b_jH_j`,
//! `H_j = I + Σ_i a_iV_iU2_iᵀU2_i`, cross blocks `b_jC_j`,
//! `C_j = Σ_i a_iV_iU2_iᵀU3_i`, solved through the Schur complement
//! `H_s = I + Σ_j b_j[Σ_i a_iV_iU3_iᵀU3_i − C_jᵀH_j⁻¹C_j] = R_sR_sᵀ`. The
//! nested rule then puts the outer nodes at `s_m = ŝ + R_s⁻ᵀx_m` and each
//! class's inner nodes at `t̂_j − H_j⁻¹C_j(s_m − ŝ) + R_j⁻ᵀx_n` (the inner
//! centers move linearly with the outer node, with no inner mode search, as
//! WeMix's `makeAdaptedPts`):
//!
//! `T_k = c_k [−½ ln|H_s| − ½ Σ_j b_j ln|H_j| + lse_m(ln p_m + ½‖x_m‖² − ½‖s_m‖²
//!   + Σ_j b_j lse_n(ln p_n + ½‖x_n‖² + h_j(t_jmn; s_m)))]`,
//!
//! `h_j(t; s) = Σ_{i∈j} a_i ln f(y_i | η_i) − ½‖t‖²`. At one node it is the
//! nested Laplace term `c_k[h(ŝ, t̂) − ½ ln|H_s| − ½ Σ_j b_j ln|H_j|]`.

use super::gaussian::{backward, forward};
use super::{Groups, Layout};
use crate::consts::{GH_NODES, GH_OFFSETS, GH_WEIGHTS};
use crate::family::{clamp_eta, link_inv, variance};
use crate::linalg::block_chol_unit_shift;
use crate::scalar::Scalar;
use crate::simd_transcendental::{exp_fill, ln_gamma, log1pexp_fill};
use crate::Family;

/// Newton iterations per group before its mode search fails.
const MAX_NEWTON: usize = 50;
/// The mode search stops once the squared Newton decrement `gᵀH⁻¹g` is at or
/// below this times `1 + |h_j|`, then takes one closing step.
const NEWTON_TOL: f64 = 1e-12;
/// Step halvings per Newton step before the mode search fails.
const MAX_HALVINGS: usize = 40;
/// Newton steps [`count_terms_dual`] takes in the dual scalar from the `f64`
/// mode. With `H_j` the exact Hessian on these canonical links, one step from
/// the mode makes the first-order lanes of `v̂_j(ψ)` exact (the implicit
/// function theorem) and the second step the second-order lanes; a third
/// moves no lane beyond rounding (`survey::tests`).
pub(crate) const LIFT_STEPS: usize = 2;

/// What [`count_terms`] keeps across calls on one fit: the family, the
/// Gauss-Hermite rule at `nagq` nodes, each group's Poisson `−Σ_i a_i ln y_i!`
/// (0 on binomial), and the per-group buffers.
pub(crate) struct CountWork {
    family: Family,
    nagq: u8,
    /// The rule of each level, lowest first.
    rules: Vec<GhRule<'static>>,
    constant: Vec<f64>,
    s: Scratch,
    ur: Vec<f64>,
    /// The three-level buffers, with the school's modes and a trial point.
    joint: Option<(Joint<f64>, Vec<f64>, Vec<f64>)>,
}

impl CountWork {
    pub(crate) fn new(g: &Groups, lay: &Layout, family: Family, nagq: u8) -> Self {
        let lv = &g.levels[0];
        let q = lv.q;
        let block = usize::from(nagq.max(1) - 1) / 2;
        let ln_sqrt_pi = 0.5 * std::f64::consts::PI.ln();
        let rules = g
            .levels
            .iter()
            .map(|l| GhRule {
                nodes: &GH_NODES[GH_OFFSETS[block]..GH_OFFSETS[block + 1]],
                ln_p: GH_WEIGHTS[GH_OFFSETS[block]..GH_OFFSETS[block + 1]]
                    .iter()
                    .map(|w| w.ln() - ln_sqrt_pi)
                    .collect(),
                // A hidden intercept column is structural (`U_i[0] = 0`,
                // `H_00 = 1`), so its dimension integrates to 1 and the grid
                // skips it.
                first: usize::from(lay.groupings.hidden[l.grouping]),
            })
            .collect();
        let constant = (0..lv.id.len())
            .map(|j| {
                let mut c = 0.0;
                if let Family::Poisson { .. } = family {
                    for i in lv.start[j]..lv.start[j + 1] {
                        c -= g.a[i] * ln_gamma(g.y[i] + 1.0);
                    }
                }
                c
            })
            .collect();
        let longest = lv.start.windows(2).map(|s| s[1] - s[0]).max().unwrap_or(0);
        let s = Scratch {
            eta0: Vec::with_capacity(longest),
            u: Vec::with_capacity(longest * q),
            rows: vec![0.0; 2 * longest],
            h: vec![0.0; q * q],
            grad: vec![0.0; q],
            step: vec![0.0; q],
            trial: vec![0.0; q],
            x: vec![0.0; q],
        };
        let joint = (g.levels.len() == 2).then(|| {
            let j = Joint::new(g);
            let len = j.step.len();
            (j, vec![0.0; len], vec![0.0; len])
        });
        CountWork {
            family,
            nagq,
            rules,
            constant,
            s,
            ur: vec![0.0; q],
            joint,
        }
    }
}

/// `out[k] = T_k` of each top-level unit at `lam` ([`Layout::lambda`]) and
/// `beta` (on `g`'s standardized design) with the family and `nagq` nodes
/// per dimension of `work`, built on `g`. `modes` holds every unit's
/// standardized mode, level-major (level 2's units × `q_2`, then level 3's):
/// it is the start of the mode search (a top unit with an entry that is not
/// finite starts at 0) and holds the modes on return. False when a top
/// unit's mode search fails or its term is not finite; that unit's `out` is
/// NaN and its modes are reset to 0.
pub(crate) fn count_terms(
    g: &Groups,
    work: &mut CountWork,
    lam: &[f64],
    beta: &[f64],
    modes: &mut [f64],
    out: &mut [f64],
) -> bool {
    if g.levels.len() == 2 {
        return school_terms(g, work, lam, beta, modes, out);
    }
    let lv = &g.levels[0];
    let (p, q) = (g.p, lv.q);
    let CountWork {
        family,
        nagq,
        rules,
        constant,
        s,
        ur,
        ..
    } = work;
    let (family, nagq) = (*family, *nagq);
    let mut ok = true;
    for j in 0..lv.id.len() {
        let rows = lv.start[j]..lv.start[j + 1];
        s.eta0.clear();
        s.u.clear();
        for i in rows.clone() {
            let xb: f64 = (0..p).map(|l| g.x[i * p + l] * beta[l]).sum();
            s.eta0.push(g.o[i] + xb);
            g.u_row(0, i, lam, ur);
            s.u.extend_from_slice(ur);
        }
        let r = Rows {
            family,
            q,
            y: &g.y[rows.clone()],
            a: &g.a[rows],
            eta0: &s.eta0,
            u: &s.u,
        };
        let v = &mut modes[j * q..(j + 1) * q];
        if !v.iter().all(|t| t.is_finite()) {
            v.fill(0.0);
        }
        let t = mode(
            &r,
            v,
            &mut s.rows,
            &mut s.h,
            &mut s.grad,
            &mut s.step,
            &mut s.trial,
        )
        .map(|(hv, half)| {
            let ln_sum = if nagq <= 1 {
                hv
            } else {
                quadrature(
                    &r,
                    &rules[0],
                    v,
                    &mut s.rows,
                    &s.h,
                    &mut s.x,
                    &mut s.step,
                    &mut s.trial,
                )
            };
            lv.weight[j] * (constant[j] - half + ln_sum)
        });
        match t {
            Some(t) if t.is_finite() => out[j] = t,
            _ => {
                out[j] = f64::NAN;
                v.fill(0.0);
                ok = false;
            }
        }
    }
    ok
}

/// [`count_terms`] over a dual scalar: `lam` and `beta` carry the
/// derivatives of the kernel's point. The modes and every failure come from
/// [`count_terms`] on the value parts; then each group's mode is lifted to
/// `T` by `steps` Newton steps ([`LIFT_STEPS`] in production) and its term
/// taken there, so `v̂_j(ψ)`, `ln|H_j|` and the node positions carry their
/// derivatives.
pub(crate) fn count_terms_dual<T: Scalar>(
    g: &Groups,
    work: &mut CountWork,
    lam: &[T],
    beta: &[T],
    modes: &mut [f64],
    out: &mut [T],
    steps: usize,
) -> bool {
    let lv = &g.levels[0];
    let (p, q) = (g.p, lv.q);
    let lam_v: Vec<f64> = lam.iter().map(|t| t.value()).collect();
    let beta_v: Vec<f64> = beta.iter().map(|t| t.value()).collect();
    let mut out_v = vec![0.0; g.n_groups()];
    if !count_terms(g, work, &lam_v, &beta_v, modes, &mut out_v) {
        return false;
    }
    if g.levels.len() == 2 {
        return school_terms_dual(g, work, lam, beta, modes, out, steps);
    }
    let mut ur = vec![T::ZERO; q];
    for j in 0..lv.id.len() {
        let rows = lv.start[j]..lv.start[j + 1];
        let (mut eta0, mut u) = (
            Vec::with_capacity(rows.len()),
            Vec::with_capacity(rows.len() * q),
        );
        for i in rows.clone() {
            let xb = (0..p).fold(T::ZERO, |s, l| s + beta[l].scale(g.x[i * p + l]));
            eta0.push(T::from_f64(g.o[i]) + xb);
            g.u_row(0, i, lam, &mut ur);
            u.extend_from_slice(&ur);
        }
        let r = Rows {
            family: work.family,
            q,
            y: &g.y[rows.clone()],
            a: &g.a[rows],
            eta0: &eta0,
            u: &u,
        };
        let Some(t) = group_term(
            &r,
            &modes[j * q..(j + 1) * q],
            steps,
            &work.rules[0],
            work.nagq,
        ) else {
            return false;
        };
        out[j] = (T::from_f64(work.constant[j]) + t).scale(lv.weight[j]);
        if !out[j].value().is_finite() {
            return false;
        }
    }
    true
}

/// `ln Σ_k p_k exp(h_j(v + R⁻ᵀx_k) + ½‖x_k‖²) − ½ ln|H_j|` (the Laplace
/// `h_j(v) − ½ ln|H_j|` at one node, without the data-only constants) at
/// the end of `steps` Newton steps in `T` from the `f64` mode `v_hat`;
/// `None` when a factor fails.
fn group_term<T: Scalar>(
    r: &Rows<'_, T>,
    v_hat: &[f64],
    steps: usize,
    rule: &GhRule<'_>,
    nagq: u8,
) -> Option<T> {
    let q = r.q;
    let mut v: Vec<T> = v_hat.iter().map(|&t| T::from_f64(t)).collect();
    let (mut h, mut grad) = (vec![T::ZERO; q * q], vec![T::ZERO; q]);
    let (mut step, mut trial) = (vec![T::ZERO; q], vec![T::ZERO; q]);
    let mut buf = vec![T::ZERO; 2 * r.y.len()];
    for _ in 0..steps {
        curvature(r, &v, &mut h, &mut grad);
        block_chol_unit_shift(&mut h, q)?;
        step.copy_from_slice(&grad);
        forward(&h, q, &mut step, 1);
        backward(&h, q, &mut step);
        for (vk, &sk) in v.iter_mut().zip(step.iter()) {
            *vk += sk;
        }
    }
    curvature(r, &v, &mut h, &mut grad);
    let half = block_chol_unit_shift(&mut h, q)?;
    let ln_sum = if nagq <= 1 {
        r.h(&v, &mut buf)
    } else {
        let mut x = vec![0.0; q];
        quadrature(r, rule, &v, &mut buf, &h, &mut x, &mut step, &mut trial)
    };
    Some(ln_sum - half)
}

/// The per-group buffers of [`count_terms`].
struct Scratch {
    eta0: Vec<f64>,
    u: Vec<f64>,
    /// [`Rows::h`]'s row buffer, two entries per row of the longest group.
    rows: Vec<f64>,
    /// `H_j`'s lower triangle, then its Cholesky factor `R_j`, row-major.
    h: Vec<f64>,
    grad: Vec<f64>,
    step: Vec<f64>,
    trial: Vec<f64>,
    x: Vec<f64>,
}

/// One group's rows: `eta0_i = o_i + x_iβ` and `U_i` (row-major, `q` per row).
struct Rows<'a, T> {
    family: Family,
    q: usize,
    y: &'a [f64],
    a: &'a [f64],
    eta0: &'a [T],
    u: &'a [T],
}

impl<T: Scalar> Rows<'_, T> {
    fn eta(&self, k: usize, v: &[T]) -> T {
        let u = &self.u[k * self.q..(k + 1) * self.q];
        self.eta0[k] + u.iter().zip(v).fold(T::ZERO, |s, (&a, &b)| s + a * b)
    }

    /// `h_j(v)` without the data-only constants (Poisson's `−ln y!`). `buf`
    /// holds at least two entries per row. On `f64` the transcendentals run
    /// as one SIMD fill over the group's rows ([`h_f64`]); a dual `T` takes
    /// the same row terms one by one. The sum stays in row order.
    fn h(&self, v: &[T], buf: &mut [T]) -> T {
        if let (Some(eta0), Some(u), Some(vf), Some(bf)) = (
            T::as_f64s(self.eta0),
            T::as_f64s(self.u),
            T::as_f64s(v),
            T::as_f64s_mut(buf),
        ) {
            let r = Rows {
                family: self.family,
                q: self.q,
                y: self.y,
                a: self.a,
                eta0,
                u,
            };
            return T::from_f64(h_f64(&r, vf, bf));
        }
        let mut s = -v.iter().fold(T::ZERO, |s, &t| s + t * t).scale(0.5);
        for k in 0..self.y.len() {
            let eta = self.eta(k, v);
            match self.family {
                Family::Binomial { .. } => {
                    s -= eta.scale(1.0 - 2.0 * self.y[k]).log1pexp().scale(self.a[k])
                }
                _ => {
                    let e = clamp_eta(self.family, eta);
                    s += (e.scale(self.y[k]) - e.exp()).scale(self.a[k]);
                }
            }
        }
        s
    }
}

/// [`Rows::h`] on `f64`.
fn h_f64(r: &Rows<'_, f64>, v: &[f64], buf: &mut [f64]) -> f64 {
    let n = r.y.len();
    let (eta, mu) = buf[..2 * n].split_at_mut(n);
    let mut s = -0.5 * v.iter().map(|t| t * t).sum::<f64>();
    match r.family {
        // For a 0/1 `y`, `y η − ln(1 + e^η) = −ln(1 + e^{ση})` with
        // `σ = 1 − 2y`. `log1pexp_fill` is the softplus that neither
        // overflows nor loses a small `e^η`, and since `y η − max(η, 0)`
        // is exactly 0, `η` or `−η`, the term has the bits of the direct
        // form for the same `log1p` value.
        Family::Binomial { .. } => {
            for (k, e) in eta.iter_mut().enumerate() {
                *e = (1.0 - 2.0 * r.y[k]) * r.eta(k, v);
            }
            log1pexp_fill(eta);
            for (a, lp) in r.a.iter().zip(eta.iter()) {
                s -= a * lp;
            }
        }
        // `exp_fill` clamps to `±ETA_MAX`, as `link_inv` does for the log link.
        _ => {
            for (k, (e, m)) in eta.iter_mut().zip(mu.iter_mut()).enumerate() {
                *e = r.eta(k, v);
                *m = *e;
            }
            exp_fill(mu);
            for k in 0..n {
                s += r.a[k] * (r.y[k] * clamp_eta(r.family, eta[k]) - mu[k]);
            }
        }
    }
    s
}

/// Newton on `h_j` from `v`, with step halving, to the mode, left in `v`.
/// Returns `h_j(v̂_j)` (without the constants) and `½ ln|H_j|`, with `R_j` in
/// `h`'s lower triangle; `None` when the search fails.
///
/// Once the decrement passes [`NEWTON_TOL`] one more full step is taken,
/// without the halving test, and the mode is that step's end: `−½ ln|H_j|`
/// moves to first order with the mode, and the closing step squares the
/// mode's error in Newton's quadratic basin. Stopped without it, `−2 Σ T_j`
/// of a 25-group Poisson `(1 + x | g)` cell at Laplace is 6.1e-7 off its
/// value with the modes solved to a decrement of 1e-20, and 3e-13 off with
/// it. The step skips the halving test because its rise in `h_j` is below
/// `h_j`'s rounding.
fn mode(
    r: &Rows<'_, f64>,
    v: &mut [f64],
    buf: &mut [f64],
    h: &mut [f64],
    grad: &mut [f64],
    step: &mut [f64],
    trial: &mut [f64],
) -> Option<(f64, f64)> {
    let q = r.q;
    let mut hv = r.h(v, buf);
    for _ in 0..MAX_NEWTON {
        if !hv.is_finite() {
            return None;
        }
        curvature(r, v, h, grad);
        block_chol_unit_shift(h, q)?;
        step.copy_from_slice(grad);
        forward(h, q, step, 1);
        let decrement: f64 = step.iter().map(|t| t * t).sum();
        if !decrement.is_finite() {
            return None;
        }
        backward(h, q, step);
        if decrement <= NEWTON_TOL * (1.0 + hv.abs()) {
            for (vk, sk) in v.iter_mut().zip(step.iter()) {
                *vk += sk;
            }
            curvature(r, v, h, grad);
            let half = block_chol_unit_shift(h, q)?;
            let hv = r.h(v, buf);
            return hv.is_finite().then_some((hv, half));
        }
        let mut t = 1.0;
        let mut halvings = 0;
        loop {
            for ((tr, vk), sk) in trial.iter_mut().zip(v.iter()).zip(step.iter()) {
                *tr = vk + t * sk;
            }
            let ht = r.h(trial, buf);
            if ht >= hv {
                hv = ht;
                v.copy_from_slice(trial);
                break;
            }
            halvings += 1;
            if halvings > MAX_HALVINGS {
                return None;
            }
            t *= 0.5;
        }
    }
    None
}

/// The gradient of `h_j` at `v` into `grad`, and the lower triangle of
/// `H_j − I = Σ_i a_i V(μ_i) U_iᵀU_i` into `h`.
fn curvature<T: Scalar>(r: &Rows<'_, T>, v: &[T], h: &mut [T], grad: &mut [T]) {
    let q = r.q;
    for (gk, &vk) in grad.iter_mut().zip(v) {
        *gk = -vk;
    }
    h.fill(T::ZERO);
    for k in 0..r.y.len() {
        let mu = link_inv(r.family, r.eta(k, v));
        let wv = variance(r.family, f64::NAN, mu).scale(r.a[k]);
        let wr = (T::from_f64(r.y[k]) - mu).scale(r.a[k]);
        let u = &r.u[k * q..(k + 1) * q];
        for a in 0..q {
            grad[a] += wr * u[a];
            for b in 0..=a {
                h[a * q + b] += wv * u[a] * u[b];
            }
        }
    }
}

/// One order of the Gauss-Hermite table, physicists' (`e^{−z²}`) nodes and
/// the logs of the standard-normal weights `p = w/√π`, and the first
/// dimension the product grid runs over (the ones before it stay at `x = 0`).
struct GhRule<'a> {
    nodes: &'a [f64],
    ln_p: Vec<f64>,
    first: usize,
}

/// `ln Σ_k p_k exp(h_j(v̂ + R⁻ᵀx_k) + ½‖x_k‖²)` over the product grid, with
/// the standard-normal nodes `x = √2·z` and weights `p = w/√π`, summed as a
/// log-sum-exp whose top is picked by value. `v` is the mode and `r_fac`
/// holds `R` (lower, row-major).
#[allow(clippy::too_many_arguments)]
fn quadrature<T: Scalar>(
    r: &Rows<'_, T>,
    rule: &GhRule<'_>,
    v: &[T],
    buf: &mut [T],
    r_fac: &[T],
    x: &mut [f64],
    step: &mut [T],
    trial: &mut [T],
) -> T {
    let q = r.q;
    let mut lse = Lse::new();
    x.fill(0.0);
    for node in 0..rule.size(q) {
        let (ln_p, half_sq) = rule.point(node, x);
        for (sk, &xk) in step.iter_mut().zip(x.iter()) {
            *sk = T::from_f64(xk);
        }
        backward(r_fac, q, step);
        for ((tr, &vk), &sk) in trial.iter_mut().zip(v).zip(step.iter()) {
            *tr = vk + sk;
        }
        lse.add(T::from_f64(ln_p) + r.h(trial, buf) + T::from_f64(half_sq));
    }
    lse.value()
}

impl GhRule<'_> {
    /// The number of nodes of the product grid over `q` dimensions.
    fn size(&self, q: usize) -> usize {
        self.nodes.len().pow((q - self.first) as u32)
    }

    /// Node `node` of the product grid into `x[first..]` (standard-normal,
    /// `x = √2·z`), and its `(ln p, ½‖x‖²)`.
    fn point(&self, node: usize, x: &mut [f64]) -> (f64, f64) {
        let k = self.nodes.len();
        let (mut rest, mut ln_p, mut half_sq) = (node, 0.0, 0.0);
        for xd in x[self.first..].iter_mut() {
            let m = rest % k;
            rest /= k;
            *xd = std::f64::consts::SQRT_2 * self.nodes[m];
            ln_p += self.ln_p[m];
            half_sq += 0.5 * *xd * *xd;
        }
        (ln_p, half_sq)
    }
}

/// A log-sum-exp taken one term at a time, its top picked by value.
struct Lse<T> {
    top: T,
    sum: T,
    empty: bool,
}

impl<T: Scalar> Lse<T> {
    fn new() -> Self {
        Lse {
            top: T::ZERO,
            sum: T::ZERO,
            empty: true,
        }
    }

    fn add(&mut self, val: T) {
        // The first term seeds the top, so no `−∞` start meets a derivative
        // lane: `sum` is then exactly 1.
        if self.empty || val.value() > self.top.value() {
            self.sum = if self.empty {
                T::ONE
            } else {
                self.sum * (self.top - val).exp() + T::ONE
            };
            self.top = val;
            self.empty = false;
        } else {
            self.sum += (val - self.top).exp();
        }
    }

    fn value(&self) -> T {
        self.top + self.sum.ln()
    }
}

/// One school's buffers at three levels, sized for the largest school: its
/// rows' parts of `η` and `U` rows, and each class's factors. A school's
/// point is laid out as its modes are: `t_1 … t_J` (`q2` each), then `s`.
struct Joint<T> {
    q2: usize,
    q3: usize,
    /// `o_i + x_iβ` of the school's rows.
    base: Vec<T>,
    /// `base_i + U3_is` at the `s` last shifted to.
    eta: Vec<T>,
    /// `U2_i` and `U3_i`, row-major, `q2` and `q3` per row.
    u2: Vec<T>,
    u3: Vec<T>,
    /// Per class: `H_j − I`, then its factor `R_j` (`q2 × q2`); `C_j`, then
    /// `W_j = R_j⁻¹C_j` (`q2 × q3`); the class gradient
    /// `ĝ_j = Σ_i a_i(y_i − μ_i)U2_iᵀ − t_j`, then `R_j⁻¹ĝ_j`.
    h: Vec<T>,
    c: Vec<T>,
    g: Vec<T>,
    /// `H_s − I`, then `R_s`; the school's gradient, then the Newton step of
    /// `s`.
    hs: Vec<T>,
    gs: Vec<T>,
    /// The Newton step, laid out as the point.
    step: Vec<T>,
    /// [`Rows::h`]'s row buffer, and the nested quadrature's: `s_m − ŝ`,
    /// `s_m`, a class's inner center, the nodes, and `quadrature`'s step and
    /// trial.
    buf: Vec<T>,
    ds: Vec<T>,
    sm: Vec<T>,
    ctr: Vec<T>,
    x2: Vec<f64>,
    x3: Vec<f64>,
    qs: Vec<T>,
    qt: Vec<T>,
}

impl<T: Scalar> Joint<T> {
    fn new(g: &Groups) -> Self {
        let (classes, schools) = (&g.levels[0], &g.levels[1]);
        let (q2, q3) = (classes.q, schools.q);
        let most = |s: &[usize]| s.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        let nj = most(&schools.start);
        let rows = (0..schools.id.len())
            .map(|k| g.rows_of(1, k).len())
            .max()
            .unwrap_or(0);
        let z = |n: usize| vec![T::ZERO; n];
        Joint {
            q2,
            q3,
            base: z(rows),
            eta: z(rows),
            u2: z(rows * q2),
            u3: z(rows * q3),
            h: z(nj * q2 * q2),
            c: z(nj * q2 * q3),
            g: z(nj * q2),
            hs: z(q3 * q3),
            gs: z(q3),
            step: z(nj * q2 + q3),
            buf: z(2 * rows),
            ds: z(q3),
            sm: z(q3),
            ctr: z(q2),
            x2: vec![0.0; q2],
            x3: vec![0.0; q3],
            qs: z(q2),
            qt: z(q2),
        }
    }

    /// Loads school `k`'s rows at `lam` and `beta`.
    fn load(&mut self, g: &Groups, k: usize, lam: &[T], beta: &[T]) {
        let (p, q2, q3) = (g.p, self.q2, self.q3);
        let rows = g.rows_of(1, k);
        for (at, i) in rows.enumerate() {
            let xb = (0..p).fold(T::ZERO, |s, l| s + beta[l].scale(g.x[i * p + l]));
            self.base[at] = T::from_f64(g.o[i]) + xb;
            g.u_row(0, i, lam, &mut self.u2[at * q2..]);
            g.u_row(1, i, lam, &mut self.u3[at * q3..]);
        }
    }

    /// `eta = base + U3·s` over school `k`'s rows.
    fn shift(&mut self, g: &Groups, k: usize, s: &[T]) {
        let q3 = self.q3;
        for at in 0..g.rows_of(1, k).len() {
            let u = &self.u3[at * q3..(at + 1) * q3];
            self.eta[at] = u.iter().zip(s).fold(self.base[at], |e, (&a, &b)| e + a * b);
        }
    }

    /// `h(s, t)` of school `k` at `v`, without the data-only constants.
    fn h(&mut self, g: &Groups, k: usize, family: Family, v: &[T]) -> T {
        let q2 = self.q2;
        let classes = class_range(g, k);
        let (t, s) = v.split_at(classes.len() * q2);
        self.shift(g, k, s);
        let r0 = g.rows_of(1, k).start;
        let mut sum = T::ZERO;
        for (jj, j) in classes.enumerate() {
            let r = class_rows(g, family, j, r0, q2, &self.eta, &self.u2);
            sum += r
                .h(&t[jj * q2..(jj + 1) * q2], &mut self.buf)
                .scale(b_of(g, j));
        }
        sum - s.iter().fold(T::ZERO, |a, &x| a + x * x).scale(0.5)
    }

    /// The Newton system of school `k` at `v`: the step into `step`, the
    /// factors `R_j`, `W_j` and `R_s` kept. Returns the squared Newton
    /// decrement `gᵀH⁻¹g = Σ_j b_j‖R_j⁻¹ĝ_j‖² + ‖R_s⁻¹(g_s − Σ_j b_jW_jᵀR_j⁻¹ĝ_j)‖²`,
    /// `½ ln|H_s|` and `½ Σ_j b_j ln|H_j|`; `None` when a factor fails.
    fn newton(&mut self, g: &Groups, k: usize, family: Family, v: &[T]) -> Option<(T, T, T)> {
        let (q2, q3) = (self.q2, self.q3);
        let classes = class_range(g, k);
        let nt = classes.len() * q2;
        let (t, s) = v.split_at(nt);
        self.shift(g, k, s);
        let r0 = g.rows_of(1, k).start;
        self.hs.fill(T::ZERO);
        for (gs, &sv) in self.gs.iter_mut().zip(s) {
            *gs = -sv;
        }
        let nj = classes.len();
        let (mut dec, mut half_b) = (T::ZERO, T::ZERO);
        for (jj, j) in classes.enumerate() {
            let b = b_of(g, j);
            let tj = &t[jj * q2..(jj + 1) * q2];
            let hj = &mut self.h[jj * q2 * q2..(jj + 1) * q2 * q2];
            let cj = &mut self.c[jj * q2 * q3..(jj + 1) * q2 * q3];
            let gj = &mut self.g[jj * q2..(jj + 1) * q2];
            let r = class_rows(g, family, j, r0, q2, &self.eta, &self.u2);
            let off = g.levels[0].start[j] - r0;
            for (gk, &tk) in gj.iter_mut().zip(tj) {
                *gk = -tk;
            }
            hj.fill(T::ZERO);
            cj.fill(T::ZERO);
            for kk in 0..r.y.len() {
                let mu = link_inv(family, r.eta(kk, tj));
                let wv = variance(family, f64::NAN, mu).scale(r.a[kk]);
                let wr = (T::from_f64(r.y[kk]) - mu).scale(r.a[kk]);
                let u2 = &r.u[kk * q2..(kk + 1) * q2];
                let u3 = &self.u3[(off + kk) * q3..(off + kk + 1) * q3];
                for a in 0..q2 {
                    gj[a] += wr * u2[a];
                    for c in 0..=a {
                        hj[a * q2 + c] += wv * u2[a] * u2[c];
                    }
                    for c in 0..q3 {
                        cj[a * q3 + c] += wv * u2[a] * u3[c];
                    }
                }
                for a in 0..q3 {
                    self.gs[a] += (wr * u3[a]).scale(b);
                    for c in 0..=a {
                        self.hs[a * q3 + c] += (wv * u3[a] * u3[c]).scale(b);
                    }
                }
            }
            half_b += block_chol_unit_shift(hj, q2)?.scale(b);
            for c in 0..q3 {
                forward(hj, q2, &mut cj[c..], q3);
            }
            forward(hj, q2, gj, 1);
            dec += gj.iter().fold(T::ZERO, |a, &x| a + x * x).scale(b);
            for a in 0..q3 {
                let wy = (0..q2).fold(T::ZERO, |acc, m| acc + cj[m * q3 + a] * gj[m]);
                self.gs[a] -= wy.scale(b);
                for c in 0..=a {
                    let ww = (0..q2).fold(T::ZERO, |acc, m| acc + cj[m * q3 + a] * cj[m * q3 + c]);
                    self.hs[a * q3 + c] -= ww.scale(b);
                }
            }
        }
        let half_s = block_chol_unit_shift(&mut self.hs, q3)?;
        forward(&self.hs, q3, &mut self.gs, 1);
        dec += self.gs.iter().fold(T::ZERO, |a, &x| a + x * x);
        backward(&self.hs, q3, &mut self.gs);
        self.step[nt..nt + q3].copy_from_slice(&self.gs);
        for jj in 0..nj {
            let st = &mut self.step[jj * q2..(jj + 1) * q2];
            let cj = &self.c[jj * q2 * q3..(jj + 1) * q2 * q3];
            for (a, sa) in st.iter_mut().enumerate() {
                *sa = (0..q3).fold(self.g[jj * q2 + a], |acc, c| {
                    acc - cj[a * q3 + c] * self.gs[c]
                });
            }
            backward(&self.h[jj * q2 * q2..(jj + 1) * q2 * q2], q2, st);
        }
        Some((dec, half_s, half_b))
    }

    /// The log of school `k`'s nested sum at its mode `v`, after
    /// [`Joint::newton`] there: `hv = h(ŝ, t̂)` at one node, else
    /// `lse_m(ln p_m + ½‖x_m‖² − ½‖s_m‖² + Σ_j b_j lse_n(…))`.
    #[allow(clippy::too_many_arguments)]
    fn nested(
        &mut self,
        g: &Groups,
        k: usize,
        family: Family,
        rules: &[GhRule<'_>],
        nagq: u8,
        v: &[T],
        hv: T,
    ) -> T {
        if nagq <= 1 {
            return hv;
        }
        let (q2, q3) = (self.q2, self.q3);
        let classes = class_range(g, k);
        let (t, s) = v.split_at(classes.len() * q2);
        let r0 = g.rows_of(1, k).start;
        let mut outer = Lse::new();
        self.x3.fill(0.0);
        for node in 0..rules[1].size(q3) {
            let (ln_p, half_sq) = rules[1].point(node, &mut self.x3);
            for (d, &x) in self.ds.iter_mut().zip(&self.x3) {
                *d = T::from_f64(x);
            }
            backward(&self.hs, q3, &mut self.ds);
            for ((m, &sv), &d) in self.sm.iter_mut().zip(s).zip(&self.ds) {
                *m = sv + d;
            }
            let sm = std::mem::take(&mut self.sm);
            self.shift(g, k, &sm);
            let mut acc = T::ZERO;
            for (jj, j) in classes.clone().enumerate() {
                let cj = &self.c[jj * q2 * q3..(jj + 1) * q2 * q3];
                for (a, ca) in self.ctr.iter_mut().enumerate() {
                    *ca = (0..q3).fold(T::ZERO, |acc, c| acc + cj[a * q3 + c] * self.ds[c]);
                }
                let rj = &self.h[jj * q2 * q2..(jj + 1) * q2 * q2];
                backward(rj, q2, &mut self.ctr);
                for (ca, &tv) in self.ctr.iter_mut().zip(&t[jj * q2..(jj + 1) * q2]) {
                    *ca = tv - *ca;
                }
                let r = class_rows(g, family, j, r0, q2, &self.eta, &self.u2);
                let inner = quadrature(
                    &r,
                    &rules[0],
                    &self.ctr,
                    &mut self.buf,
                    rj,
                    &mut self.x2,
                    &mut self.qs,
                    &mut self.qt,
                );
                acc += inner.scale(b_of(g, j));
            }
            let ss = sm.iter().fold(T::ZERO, |a, &x| a + x * x).scale(0.5);
            self.sm = sm;
            outer.add(T::from_f64(ln_p) + acc - ss + T::from_f64(half_sq));
        }
        outer.value()
    }
}

/// The classes (level-2 units) of school `k`.
fn class_range(g: &Groups, k: usize) -> std::ops::Range<usize> {
    let st = &g.levels[1].start;
    st[k]..st[k + 1]
}

/// `b_j`, class `j`'s weight conditional on its school.
fn b_of(g: &Groups, j: usize) -> f64 {
    g.levels[0].weight[j]
}

/// Class `j`'s rows over `eta` and `u2`, which start at the school's first
/// row `r0`.
fn class_rows<'a, T>(
    g: &'a Groups,
    family: Family,
    j: usize,
    r0: usize,
    q2: usize,
    eta: &'a [T],
    u2: &'a [T],
) -> Rows<'a, T> {
    let rows = g.levels[0].start[j]..g.levels[0].start[j + 1];
    let (lo, hi) = (rows.start - r0, rows.end - r0);
    Rows {
        family,
        q: q2,
        y: &g.y[rows.clone()],
        a: &g.a[rows],
        eta0: &eta[lo..hi],
        u: &u2[lo * q2..hi * q2],
    }
}

/// The school's modes in `modes` (level-major) gathered into `v`, or
/// scattered back from it with `back`.
fn school_point(g: &Groups, k: usize, modes: &mut [f64], v: &mut [f64], back: bool) {
    let (q2, q3) = (g.levels[0].q, g.levels[1].q);
    let classes = class_range(g, k);
    let nt = classes.len() * q2;
    let t = classes.start * q2..classes.end * q2;
    let s = g.levels[0].id.len() * q2 + k * q3;
    let s = s..s + q3;
    if back {
        modes[t].copy_from_slice(&v[..nt]);
        modes[s].copy_from_slice(&v[nt..nt + q3]);
    } else {
        v[..nt].copy_from_slice(&modes[t]);
        v[nt..nt + q3].copy_from_slice(&modes[s]);
    }
}

/// `Σ_{j∈k} b_j` times the class constants (Poisson `−Σ_i a_i ln y_i!`).
fn school_constant(g: &Groups, constant: &[f64], k: usize) -> f64 {
    class_range(g, k).map(|j| b_of(g, j) * constant[j]).sum()
}

/// [`count_terms`] at three levels: per school the joint mode by Newton with
/// step halving, stopped as [`mode`] stops, then the nested rule.
fn school_terms(
    g: &Groups,
    work: &mut CountWork,
    lam: &[f64],
    beta: &[f64],
    modes: &mut [f64],
    out: &mut [f64],
) -> bool {
    let CountWork {
        family,
        nagq,
        rules,
        constant,
        joint,
        ..
    } = work;
    let (family, nagq) = (*family, *nagq);
    let (jt, v, trial) = joint.as_mut().expect("three-level buffers");
    let q3 = g.levels[1].q;
    let mut ok = true;
    for k in 0..g.n_groups() {
        let len = class_range(g, k).len() * g.levels[0].q + q3;
        let (v, trial) = (&mut v[..len], &mut trial[..len]);
        school_point(g, k, modes, v, false);
        if !v.iter().all(|t| t.is_finite()) {
            v.fill(0.0);
        }
        jt.load(g, k, lam, beta);
        let t = school_mode(jt, g, k, family, v, trial).map(|(hv, half_s, half_b)| {
            let ln_sum = jt.nested(g, k, family, rules, nagq, v, hv);
            g.levels[1].weight[k] * (school_constant(g, constant, k) - half_s - half_b + ln_sum)
        });
        match t {
            Some(t) if t.is_finite() => {
                out[k] = t;
                school_point(g, k, modes, v, true);
            }
            _ => {
                out[k] = f64::NAN;
                v.fill(0.0);
                school_point(g, k, modes, v, true);
                ok = false;
            }
        }
    }
    ok
}

/// Newton with step halving on school `k`'s `h` from `v`, to the joint mode,
/// left in `v`, stopped as [`mode`] stops (the decrement at or below
/// [`NEWTON_TOL`]·`(1 + |h|)`, then one closing full step). Returns `h` at
/// the mode, `½ ln|H_s|` and `½ Σ_j b_j ln|H_j|`, with the factors in `jt`;
/// `None` when the search fails.
fn school_mode(
    jt: &mut Joint<f64>,
    g: &Groups,
    k: usize,
    family: Family,
    v: &mut [f64],
    trial: &mut [f64],
) -> Option<(f64, f64, f64)> {
    let mut hv = jt.h(g, k, family, v);
    for _ in 0..MAX_NEWTON {
        if !hv.is_finite() {
            return None;
        }
        let (dec, _, _) = jt.newton(g, k, family, v)?;
        if !dec.is_finite() {
            return None;
        }
        if dec <= NEWTON_TOL * (1.0 + hv.abs()) {
            for (vk, sk) in v.iter_mut().zip(&jt.step) {
                *vk += sk;
            }
            let (_, half_s, half_b) = jt.newton(g, k, family, v)?;
            let hv = jt.h(g, k, family, v);
            return hv.is_finite().then_some((hv, half_s, half_b));
        }
        let mut t = 1.0;
        let mut halvings = 0;
        loop {
            for ((tr, vk), sk) in trial.iter_mut().zip(v.iter()).zip(&jt.step) {
                *tr = vk + t * sk;
            }
            let ht = jt.h(g, k, family, trial);
            if ht >= hv {
                hv = ht;
                v.copy_from_slice(trial);
                break;
            }
            halvings += 1;
            if halvings > MAX_HALVINGS {
                return None;
            }
            t *= 0.5;
        }
    }
    None
}

/// [`count_terms_dual`] at three levels, after the `f64` pass left the joint
/// modes in `modes`: per school `steps` Newton steps of the joint system in
/// `T`, then the nested rule in `T`.
fn school_terms_dual<T: Scalar>(
    g: &Groups,
    work: &CountWork,
    lam: &[T],
    beta: &[T],
    modes: &mut [f64],
    out: &mut [T],
    steps: usize,
) -> bool {
    let mut jt = Joint::<T>::new(g);
    let (q2, q3) = (g.levels[0].q, g.levels[1].q);
    let mut vf = vec![0.0; jt.step.len()];
    for k in 0..g.n_groups() {
        let len = class_range(g, k).len() * q2 + q3;
        school_point(g, k, modes, &mut vf[..len], false);
        let mut v: Vec<T> = vf[..len].iter().map(|&t| T::from_f64(t)).collect();
        jt.load(g, k, lam, beta);
        for _ in 0..steps {
            if jt.newton(g, k, work.family, &v).is_none() {
                return false;
            }
            for (vk, &sk) in v.iter_mut().zip(&jt.step) {
                *vk += sk;
            }
        }
        let Some((_, half_s, half_b)) = jt.newton(g, k, work.family, &v) else {
            return false;
        };
        let hv = if work.nagq <= 1 {
            jt.h(g, k, work.family, &v)
        } else {
            T::ZERO
        };
        let ln_sum = jt.nested(g, k, work.family, &work.rules, work.nagq, &v, hv);
        let c = T::from_f64(school_constant(g, &work.constant, k));
        out[k] = (c - half_s - half_b + ln_sum).scale(g.levels[1].weight[k]);
        if !out[k].value().is_finite() {
            return false;
        }
    }
    true
}
