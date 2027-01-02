//! The sandwich covariance of a survey fit (WeMix's `SE` on binomial and
//! Poisson fits; WeMix's Gaussian SEs drop the β–variance blocks): over the
//! parameters `ψ = (β, vech Σ_g of each grouping g, σ²)`, with `T_j(ψ)` the
//! term of top-level unit `j` in the pseudo-log-likelihood and `n` the number
//! of top-level units,
//!
//! `s_j = ∂T_j/∂ψ`, `I = −∂²(Σ_j T_j)/∂ψ²`, `J = n/(n − 1)·Σ_j s_j s_jᵀ`,
//! `V = I⁻¹JI⁻¹`.
//!
//! Up to [`MAX_DUAL_N`] free coordinates both derivatives come from one
//! hyper-dual pass over the term vector ([`exact`]), exact up to rounding:
//! every lane of `T_j` carries `∂T_j/∂ψ` and `∂²T_j/∂ψ²`. Above that they are
//! central finite differences, one function for every family and every
//! quadrature, at one step per coordinate, each a fixed fraction of that
//! coordinate's own scale ([`steps`]); the scores and the diagonal of `I`
//! share their evaluations ([`information`]). The route depends on the count
//! of free coordinates alone. A held coordinate (a variance at 0 and its
//! covariances, see `survey::Psi::new`) stays at `ψ̂` on both routes and its
//! rows of `V` are NaN.
//!
//! Rabe-Hesketh, S. & Skrondal, A. (2006). Multilevel modelling of complex
//! survey data. Journal of the Royal Statistical Society A 169(4), 805–827.

use faer::Mat;

use crate::dual::HyperDual;
use crate::glmm::{fd_mixed_diff, NLanes, MAX_DUAL_N};
use crate::linalg::{block_chol, SeqLlt};
use crate::scalar::Scalar;

/// The per-group terms of the pseudo-log-likelihood as a function of `ψ`,
/// over any scalar, so one implementation serves the finite differences
/// (`f64`) and the hyper-dual pass.
pub(crate) trait Terms {
    /// Every `T_j` at `psi` into `out` (`n_groups` long); false when an
    /// evaluation fails.
    fn eval<T: Scalar>(&mut self, psi: &[T], out: &mut [T]) -> bool;
}

/// What one coordinate of `ψ` is. `Var(g, r)` and `Cov(g, r, c)` are entries
/// of grouping `g`'s covariance (declaration order), indexing the
/// random-effect columns `Fit::varcorr(g)` reports, `Cov(g, r, c)` with
/// `r > c`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ParamKind {
    Beta,
    Var(usize, usize),
    Cov(usize, usize, usize),
    Sigma2,
}

/// `V` over every coordinate of `ψ`, row-major and `kinds.len()` square, NaN
/// on the held rows and columns, and everywhere when `I` is not positive
/// definite or not finite (a failed evaluation): `information_pd` false.
pub(crate) struct Sandwich {
    pub(crate) v: Vec<f64>,
    pub(crate) kinds: Vec<ParamKind>,
    pub(crate) information_pd: bool,
}

/// The names of `kinds`: `beta[k]` (`k` counting the β coordinates),
/// `cov[g][r,c]` (entry `(r, c)` of grouping `g`'s covariance, `r == c` a
/// variance) and `sigma2`.
pub(crate) fn names(kinds: &[ParamKind]) -> Vec<String> {
    let mut k = 0;
    kinds
        .iter()
        .map(|kind| match *kind {
            ParamKind::Beta => {
                k += 1;
                format!("beta[{}]", k - 1)
            }
            ParamKind::Var(g, r) => format!("cov[{g}][{r},{r}]"),
            ParamKind::Cov(g, r, c) => format!("cov[{g}][{r},{c}]"),
            ParamKind::Sigma2 => "sigma2".to_owned(),
        })
        .collect()
}

/// The sandwich at `psi_hat`: [`exact`] up to [`MAX_DUAL_N`] free
/// coordinates, [`steps`] and [`information`] above. `beta_unit` is
/// [`steps`]'s. `held` is final: `survey::Psi::new` already holds all of `Σ`
/// when its free part at `psi_hat` is not positive definite.
pub(crate) fn sandwich(
    terms: &mut impl Terms,
    psi_hat: &[f64],
    held: &[bool],
    kinds: &[ParamKind],
    beta_unit: &[f64],
    n_groups: usize,
) -> Sandwich {
    let m = held.iter().filter(|&&h| !h).count();
    let (info, scores) = if m <= MAX_DUAL_N {
        exact(terms, psi_hat, held, n_groups)
    } else {
        let h = steps(psi_hat, held, kinds, beta_unit);
        information(terms, psi_hat, held, &h, n_groups)
    };
    cov_from(&info, &scores, held, kinds, n_groups)
}

/// `V = I⁻¹JI⁻¹` from `I` and the scores (as [`information`] returns them)
/// over the coordinates not `held`; all NaN when `I` there is not finite or
/// not positive definite.
pub(crate) fn cov_from(
    info: &[f64],
    scores: &[f64],
    held: &[bool],
    kinds: &[ParamKind],
    n_groups: usize,
) -> Sandwich {
    let k = held.len();
    let meat = meat(scores, k, n_groups);
    let free: Vec<usize> = (0..k).filter(|&a| !held[a]).collect();
    let m = free.len();
    let mut v = vec![f64::NAN; k * k];
    let im = Mat::from_fn(m, m, |a, b| info[free[a] * k + free[b]]);
    let pd = (0..m).all(|a| (0..m).all(|b| im[(a, b)].is_finite()));
    let Some(llt) = pd.then(|| SeqLlt::new(im.as_ref())).flatten() else {
        return Sandwich {
            v,
            kinds: kinds.to_vec(),
            information_pd: false,
        };
    };
    // I⁻¹J, then I⁻¹(I⁻¹J)ᵀ = I⁻¹JI⁻¹ (I and J symmetric).
    let mut x = Mat::from_fn(m, m, |a, b| meat[free[a] * k + free[b]]);
    llt.solve_in_place(x.as_mut());
    let mut x = x.transpose().to_owned();
    llt.solve_in_place(x.as_mut());
    for a in 0..m {
        for b in 0..m {
            v[free[a] * k + free[b]] = 0.5 * (x[(a, b)] + x[(b, a)]);
        }
    }
    Sandwich {
        v,
        kinds: kinds.to_vec(),
        information_pd: true,
    }
}

/// `I` and the scores at `psi_hat` from one hyper-dual pass, laid out as
/// [`information`] returns them. Each free coordinate is seeded on its own
/// lane, on the smallest rung `NLanes::pick` gives; the held ones are
/// constants. `s_ja` is lane `a` of `T_j` and `I_ab = −Σ_j ∂²T_j/∂ψ_a∂ψ_b`.
/// NaN on the held coordinates, and everywhere when the evaluation fails.
/// At most [`MAX_DUAL_N`] free coordinates.
pub(crate) fn exact(
    terms: &mut impl Terms,
    psi_hat: &[f64],
    held: &[bool],
    n_groups: usize,
) -> (Vec<f64>, Vec<f64>) {
    let m = held.iter().filter(|&&h| !h).count();
    match NLanes::pick(m, true) {
        Some(NLanes::H4) => exact_n::<4, 10>(terms, psi_hat, held, n_groups),
        Some(NLanes::H5) => exact_n::<5, 15>(terms, psi_hat, held, n_groups),
        Some(NLanes::H6) => exact_n::<6, 21>(terms, psi_hat, held, n_groups),
        Some(NLanes::H8) => exact_n::<8, 36>(terms, psi_hat, held, n_groups),
        Some(NLanes::H12) => exact_n::<12, 78>(terms, psi_hat, held, n_groups),
        rung => unreachable!("a second-order pick at m = {m} gave {rung:?}"),
    }
}

/// [`exact`] on `HyperDual<N, H>`.
fn exact_n<const N: usize, const H: usize>(
    terms: &mut impl Terms,
    psi_hat: &[f64],
    held: &[bool],
    n_groups: usize,
) -> (Vec<f64>, Vec<f64>) {
    let k = psi_hat.len();
    let free: Vec<usize> = (0..k).filter(|&a| !held[a]).collect();
    let mut psi: Vec<HyperDual<N, H>> = psi_hat.iter().map(|&v| HyperDual::from_f64(v)).collect();
    for (lane, &a) in free.iter().enumerate() {
        psi[a].d[lane] = 1.0;
    }
    let mut out = vec![HyperDual::<N, H>::ZERO; n_groups];
    let mut info = vec![f64::NAN; k * k];
    let mut s = vec![f64::NAN; n_groups * k];
    if !terms.eval(&psi, &mut out) {
        return (info, s);
    }
    for (la, &a) in free.iter().enumerate() {
        for j in 0..n_groups {
            s[j * k + a] = out[j].d[la];
        }
        for (lb, &b) in free.iter().enumerate().take(la + 1) {
            let v = -out.iter().map(|t| t.h[la * (la + 1) / 2 + lb]).sum::<f64>();
            info[a * k + b] = v;
            info[b * k + a] = v;
        }
    }
    (info, s)
}

/// The fraction of its own scale each step of [`steps`] takes, on the
/// finite-difference route (above [`MAX_DUAL_N`] free coordinates). The second
/// differences of `I` set it: their truncation error is about `STEP_REL²`
/// relative and their rounding error about `ε/STEP_REL²`, with `ε` the
/// relative accuracy of `Σ_j T_j` (round-off on Gaussian, which is closed
/// form, and about the same on binomial and Poisson, whose modes are solved
/// to a Newton decrement of 1e-12 and then one more full step). At 1e-3 both
/// sit near 1e-6 relative, far below the 1e-3 relative accuracy an SE needs.
const STEP_REL: f64 = 1e-3;

/// The step of each free coordinate, `STEP_REL` times its scale, so that
/// the steps do not depend on the units of `y` or of a column of `X`: a
/// variance or `σ²` its own size, a covariance `√(Σ_rr·Σ_cc)`, and a β
/// `max(|β̂_k|, beta_unit[k])`, `beta_unit` holding one entry per β
/// coordinate in order. Each step is then halved until every point the
/// scores and `I` evaluate (`ψ̂ ± h_k e_k`, and the four corners
/// `ψ̂ ± h_k e_k ± h_l e_l`) has a positive-definite free part of `Σ` and a
/// positive `σ²`. The valid set is convex, so a pair's halving keeps every
/// check passed before it. 0 on a held coordinate.
pub(crate) fn steps(
    psi_hat: &[f64],
    held: &[bool],
    kinds: &[ParamKind],
    beta_unit: &[f64],
) -> Vec<f64> {
    let k = psi_hat.len();
    let free: Vec<usize> = (0..k).filter(|&a| !held[a]).collect();
    let var = |g: usize, r: usize| {
        kinds
            .iter()
            .position(|&kind| kind == ParamKind::Var(g, r))
            .map_or(f64::NAN, |i| psi_hat[i])
    };
    let mut unit = beta_unit.iter();
    let mut h: Vec<f64> = (0..k)
        .map(|a| {
            let scale = match kinds[a] {
                ParamKind::Beta => psi_hat[a].abs().max(*unit.next().expect("a beta_unit")),
                ParamKind::Var(..) | ParamKind::Sigma2 => psi_hat[a].abs(),
                ParamKind::Cov(g, r, c) => (var(g, r) * var(g, c)).sqrt(),
            };
            if held[a] {
                0.0
            } else {
                STEP_REL * scale
            }
        })
        .collect();
    let mut at = psi_hat.to_vec();
    let mut ok_at = |moves: &[(usize, f64)]| {
        for &(a, d) in moves {
            at[a] = psi_hat[a] + d;
        }
        let ok = valid(&at, held, kinds);
        for &(a, _) in moves {
            at[a] = psi_hat[a];
        }
        ok
    };
    for &a in &free {
        while !(ok_at(&[(a, h[a])]) && ok_at(&[(a, -h[a])])) {
            h[a] *= 0.5;
        }
    }
    for (i, &a) in free.iter().enumerate() {
        for &b in &free[i + 1..] {
            while ![(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
                .iter()
                .all(|&(sa, sb)| ok_at(&[(a, sa * h[a]), (b, sb * h[b])]))
            {
                h[a] *= 0.5;
                h[b] *= 0.5;
            }
        }
    }
    h
}

/// Whether `psi` has a positive-definite `Σ_g` of every grouping `g` on the
/// variances not held, and a positive `σ²`.
pub(crate) fn valid(psi: &[f64], held: &[bool], kinds: &[ParamKind]) -> bool {
    let sigma2_ok = kinds
        .iter()
        .zip(psi)
        .all(|(kind, &v)| *kind != ParamKind::Sigma2 || v > 0.0);
    let n_blocks = kinds
        .iter()
        .filter_map(|kind| match *kind {
            ParamKind::Var(g, _) | ParamKind::Cov(g, ..) => Some(g + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    sigma2_ok && (0..n_blocks).all(|g| block_valid(g, psi, held, kinds))
}

/// Whether grouping `g`'s `Σ_g` in `psi` is positive definite on its
/// variances not held.
pub(crate) fn block_valid(g: usize, psi: &[f64], held: &[bool], kinds: &[ParamKind]) -> bool {
    let free: Vec<usize> = kinds
        .iter()
        .zip(held)
        .filter_map(|(kind, &h)| match *kind {
            ParamKind::Var(b, r) if b == g && !h => Some(r),
            _ => None,
        })
        .collect();
    let m = free.len();
    let mut sig = vec![0.0; m * m];
    for (kind, &v) in kinds.iter().zip(psi) {
        let (r, c) = match *kind {
            ParamKind::Var(b, r) if b == g => (r, r),
            ParamKind::Cov(b, r, c) if b == g => (r, c),
            _ => continue,
        };
        if let (Some(a), Some(b)) = (
            free.iter().position(|&f| f == r),
            free.iter().position(|&f| f == c),
        ) {
            sig[a * m + b] = v;
        }
    }
    block_chol(&mut sig, m)
}

/// `I` at the steps `h`, row-major `psi_hat.len()` square, and the scores
/// `s_j`, `n_groups × psi_hat.len()` row-major. Both are NaN on the held
/// coordinates and where an evaluation fails.
///
/// With `f = −Σ_j T_j` and `f(±a)` its value at `ψ̂ ± h_a e_a`, the diagonal
/// is the central second difference `(f(+a) − 2f(ψ̂) + f(−a))/h_a²`, and the
/// same two evaluations give the scores `s_ja = (T_j(+a) − T_j(−a))/(2h_a)`.
/// A pair is `fd_mixed_diff`'s four corners `ψ̂ ± h_a e_a ± h_b e_b`:
/// `1 + 2k + 2k(k − 1)` evaluations in all for `k` free coordinates.
///
/// The two-corner formula `[f(+a,+b) + f(−a,−b) − f(±a) − f(±b) + 2f(ψ̂)]/(2h_a h_b)`,
/// which reuses the diagonal points, would halve the pair evaluations, but
/// its truncation error adds `h_a h_b f_aabb / 4` to the four-corner error.
/// A Gaussian `f` is quadratic in β, so the four-corner error vanishes along
/// β whatever the β step; the added term does not, and with `|β̂|` large
/// against a small variance it moves the SE by about 1e-3 relative
/// (`sandwich_small_variance_large_beta`).
pub(crate) fn information(
    terms: &mut impl Terms,
    psi_hat: &[f64],
    held: &[bool],
    h: &[f64],
    n_groups: usize,
) -> (Vec<f64>, Vec<f64>) {
    let k = psi_hat.len();
    let mut at = psi_hat.to_vec();
    let (mut up, mut down) = (vec![0.0; n_groups], vec![0.0; n_groups]);
    // `f` at `at`, the terms left in `out`; NaN when the evaluation fails.
    let mut eval = |at: &[f64], out: &mut [f64]| {
        if terms.eval(at, out) {
            -out.iter().sum::<f64>()
        } else {
            f64::NAN
        }
    };
    let f0 = eval(&at, &mut up);
    let free: Vec<usize> = (0..k).filter(|&a| !held[a]).collect();
    let mut info = vec![f64::NAN; k * k];
    let mut s = vec![f64::NAN; n_groups * k];
    for &a in &free {
        at[a] = psi_hat[a] + h[a];
        let fp = eval(&at, &mut up);
        at[a] = psi_hat[a] - h[a];
        let fm = eval(&at, &mut down);
        at[a] = psi_hat[a];
        info[a * k + a] = (fp - 2.0 * f0 + fm) / (h[a] * h[a]);
        if !fp.is_nan() && !fm.is_nan() {
            for j in 0..n_groups {
                s[j * k + a] = (up[j] - down[j]) / (2.0 * h[a]);
            }
        }
    }
    let mut corner = |coords: &[usize], deltas: &[f64]| {
        at.copy_from_slice(psi_hat);
        for (&c, &d) in coords.iter().zip(deltas) {
            at[c] += d;
        }
        eval(&at, &mut up)
    };
    for (i, &a) in free.iter().enumerate() {
        for &b in &free[i + 1..] {
            let v = fd_mixed_diff(&mut corner, a, b, h[a], h[b]);
            info[a * k + b] = v;
            info[b * k + a] = v;
        }
    }
    (info, s)
}

/// `J` from the scores [`information`] returns (`n_groups × k` row-major),
/// row-major `k` square. NaN on the held rows and columns.
pub(crate) fn meat(s: &[f64], k: usize, n_groups: usize) -> Vec<f64> {
    let n = n_groups as f64;
    let mut meat = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..k {
            meat[a * k + b] = n / (n - 1.0)
                * (0..n_groups)
                    .map(|j| s[j * k + a] * s[j * k + b])
                    .sum::<f64>();
        }
    }
    meat
}
