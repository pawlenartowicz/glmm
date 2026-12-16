//! The Gaussian survey terms in closed form, reduced level by level. Rows
//! `i` lie in units of level 2, those in units of level 3, and so on to the
//! top level `L`. A unit `u` of level `ℓ` has random effects
//! `r_u ~ N(0, σ²Λ_ℓΛ_ℓᵀ)`, independent across units and levels, and the
//! conditional weight `c_u = w_u / w_parent(u)` (`w_u` at the top); a row's
//! is `a_i = w_i / w_unit(i)`. The term of top unit `u` is `c_u` times the log
//! of the nested integral of Rabe-Hesketh & Skrondal (2006),
//! `∫ φ(r_u) Π_children [∫ φ(r_c) Π … Π_i φ(y_i; η_i, σ²)^{a_i} … dr_c]^{c_c} dr_u`.
//!
//! Each row carries `v_i = [Λ_2ᵀz_{2,i} | … | Λ_Lᵀz_{L,i} | t_i]`, with the
//! tail `t_i = [x_i | y_i − o_i]` in the profile and `e_i = y_i − o_i − x_iβ`
//! in the terms. A unit of level `ℓ` sums the Grams of its children over
//! the columns from its own on, `K_u = Σ_c c_c G_c` (a row's
//! `G_i = v_iv_iᵀ`), splits off its own `q_ℓ` columns (block 1) and passes up
//!
//! `M_u = I + K_11 = L_uL_uᵀ`, `G_u = K_22 − K_21 M_u⁻¹ K_12`,
//! `D_u = Σ_c c_c D_c + ln|M_u|`.
//!
//! At the top, `S = Σ_u c_u G_u` is the Gram of the tail with every random
//! effect integrated out. The profile solves `S_XX β̂ = S_Xy`, then
//! `σ̂² = (S_yy − β̂ᵀS_Xy) / N_w` and `−2ℓ = N_w(1 + ln 2πσ̂²) + Σ_u c_u D_u`;
//! at fixed parameters the term of top unit `u` is
//!
//! `T_u = −½ c_u [A_u ln 2πσ² + D_u + r_u/σ²]`, `A_u = Σ_{i∈u} w_i / w_u`,
//!
//! `r_u` the `e` entry of `G_u`. At two levels a unit's `G` over `e` is
//! `eᵀAe − ‖L_j⁻¹ΛᵀZ_jᵀAe‖²`, the familiar form.
//!
//! Rabe-Hesketh, S. & Skrondal, A. (2006). Multilevel modelling of complex
//! survey data. Journal of the Royal Statistical Society A 169(4), 805–827.

use super::{Groups, Layout};
use crate::linalg::{block_chol, block_chol_unit_shift};
use crate::scalar::Scalar;

/// β̂, σ̂² and `−2ℓ` at one θ (NaN when a factor fails).
pub(crate) struct GaussProfile {
    pub(crate) beta: Vec<f64>,
    pub(crate) sigma2: f64,
    pub(crate) neg2ll: f64,
}

/// β̂, σ̂² and `−2ℓ` at `theta`, β and σ² profiled out; [`gaussian_terms_at`]
/// at the profile gives the per-unit terms.
pub(crate) fn gaussian_terms(g: &Groups, lay: &Layout, theta: &[f64]) -> GaussProfile {
    let p = g.p;
    let w = p + 1;
    let lam = lay.lambda(theta);
    let top = g.levels.len() - 1;
    let mut bufs = buffers::<f64>(g, top, w);
    let mut total = vec![0.0; w * w];
    let mut sum_logdet = 0.0;
    for u in 0..g.n_groups() {
        let leaf = &mut |c: usize, b: &mut Buf<f64>| leaf_profile(g, &lam, top, c, b);
        let Some((ld, _)) = reduce(g, top, u, &mut bufs, leaf) else {
            return failed(p);
        };
        let c = g.levels[top].weight[u];
        sum_logdet += c * ld;
        for (t, &gv) in total.iter_mut().zip(&bufs[top].g) {
            *t += c * gv;
        }
    }
    let mut xx: Vec<f64> = (0..p * p).map(|k| total[(k / p) * w + k % p]).collect();
    let mut beta: Vec<f64> = (0..p).map(|l| total[p * w + l]).collect();
    if !block_chol(&mut xx, p) {
        return failed(p);
    }
    forward(&xx, p, &mut beta, 1);
    backward(&xx, p, &mut beta);
    let rss = total[p * w + p] - (0..p).map(|l| beta[l] * total[p * w + l]).sum::<f64>();
    let sigma2 = rss / g.n_w;
    let ln2pis = (2.0 * std::f64::consts::PI * sigma2).ln();
    GaussProfile {
        beta,
        sigma2,
        neg2ll: g.n_w * (1.0 + ln2pis) + sum_logdet,
    }
}

/// `out[u] = T_u` for each top-level unit at `lam` ([`Layout::lambda`]),
/// `beta` and `sigma2`, nothing profiled (NaN for a unit whose reduction
/// has a factor that fails).
pub(crate) fn gaussian_terms_at<T: Scalar>(
    g: &Groups,
    lam: &[T],
    beta: &[T],
    sigma2: T,
    out: &mut [T],
) {
    let top = g.levels.len() - 1;
    let e = residuals(g, beta);
    let mut bufs = buffers::<T>(g, top, 1);
    let ln2pis = (T::from_f64(std::f64::consts::TAU) * sigma2).ln();
    for (u, o) in out.iter_mut().enumerate().take(g.n_groups()) {
        let leaf = &mut |c: usize, b: &mut Buf<T>| leaf_terms(g, lam, top, &e, c, b);
        *o = match reduce(g, top, u, &mut bufs, leaf) {
            Some((logdet, a_sum)) => {
                let r = bufs[top].g[0];
                (ln2pis.scale(a_sum) + logdet + r / sigma2).scale(-0.5 * g.levels[top].weight[u])
            }
            None => T::from_f64(f64::NAN),
        };
    }
}

/// Every unit's conditional mean of its random effects at `theta` and
/// `beta`, level-major: level 2's units × `q_2`, then level 3's, each unit's
/// in the order of [`super::Level::id`] (NaN under a factor that fails). σ²
/// cancels from it. Top down: a unit `u` of level `ℓ`, with its ancestors'
/// means taken out of `e` on its rows, reduces its subtree over
/// `[Λ_2ᵀz_2 | … | Λ_ℓᵀz_ℓ | e]`, and `b̂_u = Λ_ℓ M_u⁻¹ K_u[own, e]`; then
/// `z_ℓᵀb̂_u` leaves `e` on its rows. At two levels this is
/// `b̂_j = ΛM_j⁻¹ΛᵀZ_jᵀAe`.
pub(crate) fn gaussian_ranef(g: &Groups, lay: &Layout, theta: &[f64], beta: &[f64]) -> Vec<f64> {
    let lam = lay.lambda(theta);
    let mut e = residuals(g, beta);
    let mut at = Vec::with_capacity(g.levels.len());
    let mut total = 0;
    for level in &g.levels {
        at.push(total);
        total += level.id.len() * level.q;
    }
    let mut modes = vec![f64::NAN; total];
    for k in (0..g.levels.len()).rev() {
        let level = &g.levels[k];
        let (q, lam_k) = (level.q, &lam[level.lam_off..]);
        let mut bufs = buffers::<f64>(g, k, 1);
        for u in 0..level.id.len() {
            let leaf = &mut |c: usize, b: &mut Buf<f64>| leaf_terms(g, &lam, k, &e, c, b);
            let ok = reduce(g, k, u, &mut bufs, leaf).is_some();
            let rows = g.rows_of(k, u);
            if !ok {
                e[rows].fill(f64::NAN);
                continue;
            }
            let b = &mut bufs[k];
            backward(&b.m, q, &mut b.zv);
            let mode = &mut modes[at[k] + u * q..at[k] + (u + 1) * q];
            for (r, m) in mode.iter_mut().enumerate() {
                *m = (0..=r).map(|c| lam_k[r * q + c] * b.zv[c]).sum();
            }
            if k > 0 {
                for i in rows {
                    let z = &g.z[i * g.qt + level.z_off..][..q];
                    e[i] -= (0..q).map(|r| z[r] * mode[r]).sum::<f64>();
                }
            }
        }
    }
    modes
}

/// One level's buffers in a reduction whose units span columns from the
/// level's own on: `q` own and `r` more.
pub(crate) struct Buf<T> {
    q: usize,
    r: usize,
    /// `M_u − I`, then its lower Cholesky factor `L_u` (row-major `q × q`).
    m: Vec<T>,
    /// `K_12`, then `L_u⁻¹K_12` (row-major `q × r`).
    zv: Vec<T>,
    /// `K_22`, then `G_u` (lower triangle of row-major `r × r`).
    g: Vec<T>,
    /// `K_u` (lower triangle of row-major `(q + r)²`); empty at level 2,
    /// whose rows are reduced into `m`, `zv` and `g` as they come.
    k: Vec<T>,
    /// A row's own `U` and the rest of its `v` (level 2 only).
    u: Vec<T>,
    v: Vec<T>,
}

/// The buffers of a reduction up to level index `top`, with `tail` columns
/// after the random effects.
fn buffers<T: Scalar>(g: &Groups, top: usize, tail: usize) -> Vec<Buf<T>> {
    (0..=top)
        .map(|k| {
            let q = g.levels[k].q;
            let r = g.levels[k + 1..=top].iter().map(|l| l.q).sum::<usize>() + tail;
            let (k_len, row) = if k == 0 {
                (0, 1)
            } else {
                ((q + r) * (q + r), 0)
            };
            Buf {
                q,
                r,
                m: vec![T::ZERO; q * q],
                zv: vec![T::ZERO; q * r],
                g: vec![T::ZERO; r * r],
                k: vec![T::ZERO; k_len],
                u: vec![T::ZERO; q * row],
                v: vec![T::ZERO; r * row],
            }
        })
        .collect()
}

/// Reduces unit `u` of level index `k` into `bufs[k]` (its `G_u`, `L_u` and
/// `L_u⁻¹K_12`), `leaf` reducing each level-2 unit's rows. Returns
/// `(D_u, A_u)`; `None` when a factor fails.
fn reduce<T: Scalar, F>(
    g: &Groups,
    k: usize,
    u: usize,
    bufs: &mut [Buf<T>],
    leaf: &mut F,
) -> Option<(T, f64)>
where
    F: FnMut(usize, &mut Buf<T>) -> Option<(T, f64)>,
{
    if k == 0 {
        return leaf(u, &mut bufs[0]);
    }
    let (below, here) = bufs.split_at_mut(k);
    let here = &mut here[0];
    here.k.fill(T::ZERO);
    let (mut d, mut a) = (T::ZERO, 0.0);
    let level = &g.levels[k];
    for c in level.start[u]..level.start[u + 1] {
        let (dc, ac) = reduce(g, k - 1, c, below, leaf)?;
        let wc = g.levels[k - 1].weight[c];
        d += dc.scale(wc);
        a += wc * ac;
        for (kk, &gc) in here.k.iter_mut().zip(&below[k - 1].g) {
            *kk += gc.scale(wc);
        }
    }
    let (q, r) = (here.q, here.r);
    let w = q + r;
    for i in 0..q {
        for j in 0..=i {
            here.m[i * q + j] = here.k[i * w + j];
        }
    }
    let ld = block_chol_unit_shift(&mut here.m, q)?.scale(2.0);
    for kk in 0..q {
        for l in 0..r {
            here.zv[kk * r + l] = here.k[(q + l) * w + kk];
        }
    }
    schur(here, |b, l, l2| b.k[(q + l) * w + q + l2]);
    Some((d + ld, a))
}

/// `zv ← L⁻¹zv` column by column, then `G = K_22 − zvᵀzv` with `K_22`'s
/// entry `(l, l2)` read by `k22`.
fn schur<T: Scalar>(b: &mut Buf<T>, k22: impl Fn(&Buf<T>, usize, usize) -> T) {
    let (q, r) = (b.q, b.r);
    for l in 0..r {
        forward(&b.m, q, &mut b.zv[l..], r);
    }
    for l in 0..r {
        for l2 in 0..=l {
            let s = (0..q).fold(T::ZERO, |s, kk| s + b.zv[kk * r + l] * b.zv[kk * r + l2]);
            b.g[l * r + l2] = k22(b, l, l2) - s;
        }
    }
}

/// The rest of row `i`'s `v` before its tail, `[U_3 | … | U_top]`, into
/// `v`, level index `top` the last.
fn others<T: Scalar>(g: &Groups, lam: &[T], top: usize, i: usize, v: &mut [T]) {
    let mut off = 0;
    for k in 1..=top {
        g.u_row(k, i, lam, &mut v[off..]);
        off += g.levels[k].q;
    }
}

/// The profile's reduction of level-2 unit `u`'s rows, tail `[x | y − o]`.
/// Its products keep the association `(a·u_k)·v_l` and `(a·v_l)·v_l2`, and
/// its Schur sum `f64`'s `sum`: two-level fits keep their bits.
fn leaf_profile(
    g: &Groups,
    lam: &[f64],
    top: usize,
    u: usize,
    b: &mut Buf<f64>,
) -> Option<(f64, f64)> {
    let (p, q, w) = (g.p, b.q, b.r);
    b.m.fill(0.0);
    b.zv.fill(0.0);
    b.g.fill(0.0);
    let mut a_sum = 0.0;
    for i in g.rows_of(0, u) {
        others(g, lam, top, i, &mut b.v);
        let t = &mut b.v[w - p - 1..];
        t[..p].copy_from_slice(&g.x[i * p..(i + 1) * p]);
        t[p] = g.y[i] - g.o[i];
        g.u_row(0, i, lam, &mut b.u);
        let a = g.a[i];
        for r in 0..q {
            for c in 0..=r {
                b.m[r * q + c] += b.u[r].scale(a) * b.u[c];
            }
        }
        for k in 0..q {
            for l in 0..w {
                b.zv[k * w + l] += a * b.u[k] * b.v[l];
            }
        }
        for l in 0..w {
            for l2 in 0..=l {
                b.g[l * w + l2] += a * b.v[l] * b.v[l2];
            }
        }
        a_sum += a;
    }
    let ld = block_chol_unit_shift(&mut b.m, q)?.scale(2.0);
    for l in 0..w {
        forward(&b.m, q, &mut b.zv[l..], w);
    }
    for l in 0..w {
        for l2 in 0..=l {
            b.g[l * w + l2] -= (0..q)
                .map(|k| b.zv[k * w + l] * b.zv[k * w + l2])
                .sum::<f64>();
        }
    }
    Some((ld, a_sum))
}

/// The terms' reduction of level-2 unit `u`'s rows, tail `e` (one entry per
/// sorted row). Its products keep the association `(v_l·a)·u_k` and
/// `(v_l·a)·v_l2`: two-level fits keep their bits.
fn leaf_terms<T: Scalar>(
    g: &Groups,
    lam: &[T],
    top: usize,
    e: &[T],
    u: usize,
    b: &mut Buf<T>,
) -> Option<(T, f64)> {
    let (q, w) = (b.q, b.r);
    b.m.fill(T::ZERO);
    b.zv.fill(T::ZERO);
    b.g.fill(T::ZERO);
    let mut a_sum = 0.0;
    for i in g.rows_of(0, u) {
        others(g, lam, top, i, &mut b.v);
        b.v[w - 1] = e[i];
        g.u_row(0, i, lam, &mut b.u);
        let a = g.a[i];
        for r in 0..q {
            for c in 0..=r {
                b.m[r * q + c] += b.u[r].scale(a) * b.u[c];
            }
        }
        for k in 0..q {
            for l in 0..w {
                b.zv[k * w + l] += b.v[l].scale(a) * b.u[k];
            }
        }
        for l in 0..w {
            for l2 in 0..=l {
                b.g[l * w + l2] += b.v[l].scale(a) * b.v[l2];
            }
        }
        a_sum += a;
    }
    let ld = block_chol_unit_shift(&mut b.m, q)?.scale(2.0);
    schur(b, |b, l, l2| b.g[l * w + l2]);
    Some((ld, a_sum))
}

/// `e_i = y_i − o_i − x_iβ` for each sorted row.
fn residuals<T: Scalar>(g: &Groups, beta: &[T]) -> Vec<T> {
    let p = g.p;
    (0..g.y.len())
        .map(|i| {
            let xb = (0..p).fold(T::ZERO, |s, l| s + beta[l].scale(g.x[i * p + l]));
            T::from_f64(g.y[i] - g.o[i]) - xb
        })
        .collect()
}

/// `v ← L⁻¹v` for the row-major lower `q × q` `l`, `v`'s entries `stride`
/// apart.
pub(crate) fn forward<T: Scalar>(l: &[T], q: usize, v: &mut [T], stride: usize) {
    for r in 0..q {
        let s = (0..r).fold(T::ZERO, |s, c| s + l[r * q + c] * v[c * stride]);
        v[r * stride] = (v[r * stride] - s) / l[r * q + r];
    }
}

/// `v ← L⁻ᵀv` for the row-major lower `q × q` `l`.
pub(crate) fn backward<T: Scalar>(l: &[T], q: usize, v: &mut [T]) {
    for r in (0..q).rev() {
        let s = (r + 1..q).fold(T::ZERO, |s, c| s + l[c * q + r] * v[c]);
        v[r] = (v[r] - s) / l[r * q + r];
    }
}

/// The profile of a θ whose factor failed: every value NaN.
fn failed(p: usize) -> GaussProfile {
    GaussProfile {
        beta: vec![f64::NAN; p],
        sigma2: f64::NAN,
        neg2ll: f64::NAN,
    }
}
