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
//! tail `t_i = [x_i | y_i − o_i − x_iβ₀]` in the profile, `β₀` the unweighted
//! least-squares β, and `e_i = y_i − o_i − x_iβ` in the terms. A unit of level
//! `ℓ` sums the Grams of its children over the columns from its own on,
//! `K_u = Σ_c c_c G_c` (a row's `G_i = v_iv_iᵀ`), splits off its own `q_ℓ`
//! columns (block 1) and passes up
//!
//! `M_u = I + K_11 = L_uL_uᵀ`, `G_u = K_22 − K_21 M_u⁻¹ K_12`,
//! `D_u = Σ_c c_c D_c + ln|M_u|`.
//!
//! `v_i` is linear in the row's data
//! `d_i = [z_{2,i} | … | z_{L,i} | x_i | y_i − o_i − x_iβ₀]`, `v_i = Bᵀd_i` with
//! one `B` for all rows, and the weights are fixed for the fit. So the rows
//! are orthogonalized once per fit, level by level ([`Factors`], the QR step
//! of Pinheiro & Bates (2000, §2.2) taken at every level): rotations of a
//! unit's weighted rows `√a_i·d_i` leave `q_ℓ` rows `R_u` that hold all of its
//! own columns, and rows without them, which pass up times `√c_u`. What passes
//! the top level is `[0 | E]`, free of θ, and
//!
//! `K_u = BᵀR_uᵀR_uB + Σ_c c_c G_c`, `S = EᵀE + Σ_u c_u G_u`,
//!
//! `G` now without its part of `EᵀE`. A level-2 unit has no `G_c`: with
//! `R_uB = [V_1 | V_2]` its `G_u = V_2ᵀ(I + V_1V_1ᵀ)⁻¹V_2`, a sum of squares
//! where `K_22 − K_21M_u⁻¹K_12` cancels at a large θ, and
//! `|M_u| = |I + V_1V_1ᵀ|`. `β₀` keeps the digits of `EᵀE` when `y` is large
//! against its residuals.
//!
//! At the top, `S` is the Gram of the tail with every random effect integrated
//! out. The profile solves `S_XX δ = S_Xy`, then `β̂ = β₀ + δ`,
//! `σ̂² = (S_yy − δᵀS_Xy) / N_w` and `−2ℓ = N_w(1 + ln 2πσ̂²) + Σ_u c_u D_u`;
//! at fixed parameters the term of top unit `u` is
//!
//! `T_u = −½ c_u [A_u ln 2πσ² + D_u + r_u/σ²]`, `A_u = Σ_{i∈u} w_i / w_u`,
//!
//! `r_u` the `e` entry of `G_u`, its part of `EᵀE` included. At two levels it
//! is `eᵀAe − ‖L_j⁻¹ΛᵀZ_jᵀAe‖²`, the familiar form.
//!
//! Rabe-Hesketh, S. & Skrondal, A. (2006). Multilevel modelling of complex
//! survey data. Journal of the Royal Statistical Society A 169(4), 805–827.
//!
//! Pinheiro, J. C. & Bates, D. M. (2000). Mixed-Effects Models in S and
//! S-PLUS. Springer.

use super::{Groups, Layout};
use crate::linalg::{axpy, block_chol, block_chol_unit_shift};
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
    let top = g.levels.len() - 1;
    let cols = columns(g, &lay.lambda(theta));
    let mut bufs = buffers::<f64>(g, w);
    let mut total = g.factors.ete.clone();
    let mut sum_logdet = 0.0;
    for (u, &c) in g.levels[top].weight.iter().enumerate() {
        let Some(ld) = reduce(g, top, u, &cols, None, &mut bufs, c, &mut total) else {
            return failed(p);
        };
        sum_logdet += c * ld;
    }
    let mut xx: Vec<f64> = (0..p * p).map(|k| total[(k / p) * w + k % p]).collect();
    let mut beta: Vec<f64> = (0..p).map(|l| total[p * w + l]).collect();
    if !block_chol(&mut xx, p) {
        return failed(p);
    }
    forward(&xx, p, &mut beta, 1);
    backward(&xx, p, &mut beta);
    let rss = total[p * w + p] - (0..p).map(|l| beta[l] * total[p * w + l]).sum::<f64>();
    for (b, b0) in beta.iter_mut().zip(&g.factors.beta0) {
        *b += b0;
    }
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
    let cols = columns(g, lam);
    let e = g.factors.residual(beta);
    let mut bufs = buffers::<T>(g, 1);
    let ln2pis = (T::from_f64(std::f64::consts::TAU) * sigma2).ln();
    for (u, o) in out.iter_mut().enumerate().take(g.n_groups()) {
        let mut r = [T::ZERO];
        for (at, row) in g.factors.rest_of(g, u) {
            let ei = dot(&e[at..], row);
            r[0] += ei * ei;
        }
        *o = match reduce(g, top, u, &cols, Some(&e), &mut bufs, 1.0, &mut r) {
            Some(logdet) => (ln2pis.scale(g.factors.a[u]) + logdet + r[0] / sigma2)
                .scale(-0.5 * g.levels[top].weight[u]),
            None => T::from_f64(f64::NAN),
        };
    }
}

/// Every unit's conditional mean of its random effects at `theta` and
/// `beta`, level-major: level 2's units × `q_2`, then level 3's, each unit's
/// in the order of [`super::Level::id`] (NaN under a factor that fails). σ²
/// cancels from it. Top down: with `L_u⁻¹K_12 = [W_a | w_e]` over the columns of
/// `u`'s ancestors and `e`, and `s_a` the ancestors' standardized means, unit
/// `u` of level `ℓ` has `s_u = L_u⁻ᵀ(w_e − W_as_a)` and `b̂_u = Λ_ℓs_u`. At two
/// levels this is `b̂_j = ΛM_j⁻¹ΛᵀZ_jᵀAe`.
pub(crate) fn gaussian_ranef(g: &Groups, lay: &Layout, theta: &[f64], beta: &[f64]) -> Vec<f64> {
    let lam = lay.lambda(theta);
    let mut at = Vec::with_capacity(g.levels.len());
    let mut total = 0;
    for level in &g.levels {
        at.push(total);
        total += level.id.len() * level.q;
    }
    let mut modes = vec![f64::NAN; total];
    let mut std = modes.clone();
    let cols = columns(g, &lam);
    let e = g.factors.residual(beta);
    let mut bufs = buffers::<f64>(g, 1);
    for (k, level) in g.levels.iter().enumerate().rev() {
        let (q, lam_k) = (level.q, &lam[level.lam_off..]);
        let r = bufs[k].r;
        let mut unread = vec![0.0; r * r];
        for u in 0..level.id.len() {
            if reduce(g, k, u, &cols, Some(&e), &mut bufs, 1.0, &mut unread).is_none() {
                continue;
            }
            // `[s_a | −1]`.
            let mut s_a = Vec::with_capacity(r);
            let mut c = u;
            for (above, &at) in g.levels.iter().zip(&at).skip(k + 1) {
                c = unit_of(above, c);
                s_a.extend_from_slice(&std[at + c * above.q..][..above.q]);
            }
            s_a.push(-1.0);
            let b = &bufs[k];
            let mut s: Vec<f64> = b.zv.chunks_exact(r).map(|zv| -dot(&s_a, zv)).collect();
            backward(&b.m, q, &mut s);
            if k == 0 {
                // `L_uL_uᵀ = I + V_1V_1ᵀ` there, and `M_u⁻¹V_1ᵀ = V_1ᵀ(I + V_1V_1ᵀ)⁻¹`.
                s = (0..q)
                    .map(|c| (0..q).map(|i| b.v[i * (q + r) + c] * s[i]).sum())
                    .collect();
            }
            let own = at[k] + u * q..at[k] + (u + 1) * q;
            for (r, m) in modes[own.clone()].iter_mut().enumerate() {
                *m = dot(&s[..=r], &lam_k[r * q..]);
            }
            std[own].copy_from_slice(&s);
        }
    }
    modes
}

/// One level's buffers in a reduction whose units span columns from the
/// level's own on: `q` own and `r` more.
struct Buf<T> {
    q: usize,
    r: usize,
    /// `R_uB = [V_1 | V_2]` (row-major `q × (q + r)`).
    v: Vec<T>,
    /// The lower Cholesky factor `L_u` (row-major `q × q`) of `M_u`, at level
    /// 2 of `I + V_1V_1ᵀ`.
    m: Vec<T>,
    /// `L_u⁻¹K_12`, at level 2 `L_u⁻¹V_2` (row-major `q × r`).
    zv: Vec<T>,
    /// `K_u` (lower triangle of row-major `(q + r)²`); empty at level 2.
    k: Vec<T>,
}

/// The buffers of a reduction, with `tail` columns after the random effects.
fn buffers<T: Scalar>(g: &Groups, tail: usize) -> Vec<Buf<T>> {
    let buf = |(k, level): (usize, &super::Level)| {
        let q = level.q;
        let w = g.qt - level.z_off + tail;
        Buf {
            q,
            r: w - q,
            v: vec![T::ZERO; q * w],
            m: vec![T::ZERO; q * q],
            zv: vec![T::ZERO; q * (w - q)],
            k: vec![T::ZERO; if k == 0 { 0 } else { w * w }],
        }
    };
    g.levels.iter().enumerate().map(buf).collect()
}

/// Reduces unit `u` of level index `k` over the columns of Λ `cols`
/// ([`columns`]) and the tail: `[x | y − o − xβ₀]`, or its product with `e`
/// ([`Factors::residual`]) when given. Adds `c·G_u` to `into` (lower triangle
/// of row-major `r × r`), leaves `L_u` and `L_u⁻¹K_12` in `bufs[k]` and returns
/// `D_u`; `None` when a factor fails.
#[allow(clippy::too_many_arguments)]
fn reduce<T: Scalar>(
    g: &Groups,
    k: usize,
    u: usize,
    cols: &[Column<T>],
    e: Option<&[T]>,
    bufs: &mut [Buf<T>],
    c: f64,
    into: &mut [T],
) -> Option<T> {
    let (below, here) = bufs.split_at_mut(k);
    let b = &mut here[0];
    let (q, r) = (b.q, b.r);
    let w = q + r;
    own_times(g, k, u, cols, e, &mut b.v);
    let mut d = T::ZERO;
    if k == 0 {
        for i in 0..q {
            let vi = &b.v[i * w..][..w];
            for j in 0..=i {
                let vj = &b.v[j * w..][..q];
                b.m[i * q + j] = vi.iter().zip(vj).fold(T::ZERO, |s, (&a, &b)| s + a * b);
            }
            b.zv[i * r..][..r].copy_from_slice(&vi[q..]);
        }
    } else {
        b.k.fill(T::ZERO);
        add_gram(1.0, &b.v, w, &mut b.k, w);
        let start = &g.levels[k].start;
        for j in start[u]..start[u + 1] {
            let cj = g.levels[k - 1].weight[j];
            d += reduce(g, k - 1, j, cols, e, below, cj, &mut b.k)?.scale(cj);
        }
        for i in 0..q {
            b.m[i * q..][..=i].copy_from_slice(&b.k[i * w..][..=i]);
            for l in 0..r {
                b.zv[i * r + l] = b.k[(q + l) * w + i];
            }
        }
    }
    d += block_chol_unit_shift(&mut b.m, q)?.scale(2.0);
    for l in 0..r {
        forward(&b.m, q, &mut b.zv[l..], r);
    }
    if k == 0 {
        add_gram(c, &b.zv, r, into, r);
    } else {
        // Subtracted within the unit: taken out of `into`, a sum over units,
        // the difference would lose the digits the sum has more of.
        let k22 = &mut b.k[q * w + q..];
        add_gram(-1.0, &b.zv, r, k22, w);
        for l in 0..r {
            for (o, g) in into[l * r..][..=l].iter_mut().zip(&k22[l * w..]) {
                *o += g.scale(c);
            }
        }
    }
    Some(d)
}

/// Adds `c·VᵀV` to the lower triangle of `out`, whose rows are `stride`
/// apart, `V` the rows of `w` entries in `v`.
fn add_gram<T: Scalar>(c: f64, v: &[T], w: usize, out: &mut [T], stride: usize) {
    for l in 0..w {
        let out = &mut out[l * stride..][..=l];
        for v in v.chunks_exact(w) {
            let cv = v[l].scale(c);
            for (o, &v) in out.iter_mut().zip(v) {
                *o += cv * v;
            }
        }
    }
}

/// The rows orthogonalized level by level, free of θ. A row of a triangle is
/// stored from its diagonal on.
#[derive(Default)]
pub(crate) struct Factors {
    /// The unweighted least-squares β, 0 when `XᵀX` has no Cholesky factor.
    beta0: Vec<f64>,
    /// Per level, each unit's `R_u`: `q_ℓ` triangle rows over the level's own
    /// columns of `z`, those of the levels above and `[x | y − o − xβ₀]`.
    own: Vec<Vec<f64>>,
    /// The rows of `E`, `p + 1` entries each, of every top-level unit before
    /// its weight: as they come out of the rotations or, when that holds
    /// fewer numbers, as their triangle ([`Factors::triangle`]).
    rest: Vec<f64>,
    /// Top-level unit `u` holds `rest[start[u]..start[u + 1]]`.
    start: Vec<usize>,
    /// `EᵀE` (lower triangle of row-major `(p + 1)²`).
    ete: Vec<f64>,
    /// `A_u` of each top-level unit.
    a: Vec<f64>,
}

impl Factors {
    /// The factors of `g`'s rows, whose weights are final.
    pub(crate) fn new(g: &Groups) -> Factors {
        let (qt, p) = (g.qt, g.p);
        let (mut xx, mut beta0) = (vec![0.0; p * p], vec![0.0; p]);
        for i in 0..g.y.len() {
            let x = &g.x[i * p..][..p];
            for r in 0..p {
                beta0[r] += x[r] * (g.y[i] - g.o[i]);
                for c in 0..=r {
                    xx[r * p + c] += x[r] * x[c];
                }
            }
        }
        if block_chol(&mut xx, p) {
            forward(&xx, p, &mut beta0, 1);
            backward(&xx, p, &mut beta0);
        } else {
            beta0.fill(0.0);
        }
        let w = p + 1;
        let top = g.levels.len() - 1;
        let mut own: Vec<Vec<f64>> = (0..=top)
            .map(|k| vec![0.0; g.levels[k].id.len() * own_len(g, k)])
            .collect();
        let rest_len = |u: usize| match Factors::triangle(g, u) {
            true => w * (w + 1) / 2,
            false => g.rows_of(top, u).len() * w,
        };
        let mut rest = Vec::with_capacity((0..g.n_groups()).map(rest_len).sum());
        let mut start = vec![0];
        let (mut ete, mut a) = (vec![0.0; w * w], vec![0.0; g.n_groups()]);
        let mut d = vec![0.0; qt + w];
        for u in 0..g.n_groups() {
            let from = rest.len();
            let triangle = Factors::triangle(g, u);
            if triangle {
                rest.resize(from + rest_len(u), 0.0);
            }
            for i in g.rows_of(top, u) {
                d[..qt].copy_from_slice(&g.z[i * qt..][..qt]);
                d[qt..qt + p].copy_from_slice(&g.x[i * p..][..p]);
                d[qt + p] = g.y[i] - g.o[i] - dot(&beta0, &d[qt..]);
                a[u] += g.w[i] / g.levels[top].weight[u];
                let (mut row, mut c, mut unit) = (&mut d[..], g.a[i], i);
                for (k, level) in g.levels.iter().enumerate() {
                    row.iter_mut().for_each(|v| *v *= c.sqrt());
                    unit = unit_of(level, unit);
                    let len = own_len(g, k);
                    row = rotate(&mut own[k][unit * len..][..len], row);
                    c = level.weight[unit];
                }
                if triangle {
                    rotate(&mut rest[from..], row);
                } else if row.iter().any(|&v| v != 0.0) {
                    rest.extend_from_slice(row);
                }
            }
            start.push(rest.len());
        }
        let mut f = Factors {
            beta0,
            own,
            rest,
            start,
            ete: Vec::new(),
            a,
        };
        for (u, c) in g.levels[top].weight.iter().enumerate() {
            for (at, row) in f.rest_of(g, u) {
                for (i, v) in row.iter().enumerate() {
                    axpy(c * v, &row[..=i], &mut ete[(at + i) * w + at..]);
                }
            }
        }
        f.ete = ete;
        f
    }

    /// Whether top-level unit `u` keeps the triangle of its rows of `E`: it
    /// holds fewer numbers than the rows.
    fn triangle(g: &Groups, u: usize) -> bool {
        2 * g.rows_of(g.levels.len() - 1, u).len() > g.p + 2
    }

    /// The rows of `E` of top-level unit `u`, each with the column of
    /// `[x | y − o − xβ₀]` its first entry is in.
    fn rest_of(&self, g: &Groups, u: usize) -> impl Iterator<Item = (usize, &[f64])> {
        let mut rows = &self.rest[self.start[u]..self.start[u + 1]];
        let (w, step) = (g.p + 1, usize::from(Factors::triangle(g, u)));
        (0..).map_while(move |i| {
            let at = i * step;
            let (row, next) = rows
                .split_at_checked(w - at)
                .filter(|(r, _)| !r.is_empty())?;
            rows = next;
            Some((at, row))
        })
    }

    /// `e` with `y − o − xβ = [x | y − o − xβ₀]·e`.
    fn residual<T: Scalar>(&self, beta: &[T]) -> Vec<T> {
        let beta0 = self.beta0.iter().map(|&b0| T::from_f64(b0));
        let mut e: Vec<T> = beta0.zip(beta).map(|(b0, &b)| b0 - b).collect();
        e.push(T::ONE);
        e
    }
}

/// The unit of `level` that holds `child`, a row at level 2 and a unit of the
/// level below above it.
fn unit_of(level: &super::Level, child: usize) -> usize {
    level.start.partition_point(|&s| s <= child) - 1
}

/// The numbers in one unit's `R_u` at level index `k`.
fn own_len(g: &Groups, k: usize) -> usize {
    let (q, w) = (g.levels[k].q, g.qt - g.levels[k].z_off + g.p + 1);
    q * w - q * (q - 1) / 2
}

/// Rotates the row `d` into the rows of the triangle `r` (Givens), so that
/// `RᵀR` gains `ddᵀ` less that of the row returned: what is left of `d`, past
/// the columns `r` has a diagonal in.
fn rotate<'a>(mut r: &mut [f64], mut d: &'a mut [f64]) -> &'a mut [f64] {
    while !r.is_empty() {
        let (row, below) = r.split_at_mut(d.len());
        let h = (row[0] * row[0] + d[0] * d[0]).sqrt();
        if h > 0.0 {
            let (c, s) = (row[0] / h, d[0] / h);
            for (r, d) in row.iter_mut().zip(d.iter_mut()) {
                (*r, *d) = (c * *r + s * *d, c * *d - s * *r);
            }
        }
        (r, d) = (below, &mut d[1..]);
    }
    d
}

/// `R_uB` of unit `u` of level index `k` into the rows of `v`, the tail as
/// [`reduce`] takes it.
fn own_times<T: Scalar>(
    g: &Groups,
    k: usize,
    u: usize,
    cols: &[Column<T>],
    e: Option<&[T]>,
    v: &mut [T],
) {
    let (level, len) = (&g.levels[k], own_len(g, k));
    let nz = g.qt - level.z_off;
    let mut rows = &g.factors.own[k][u * len..][..len];
    for (i, v) in v.chunks_exact_mut(v.len() / level.q).enumerate() {
        let (row, next) = rows.split_at(nz - i + g.p + 1);
        rows = next;
        let (v, tail) = v.split_at_mut(nz);
        for (v, col) in v.iter_mut().zip(&cols[level.z_off..]) {
            *v = col.times(row, level.z_off + i);
        }
        let row = &row[nz - i..];
        match e {
            Some(e) => tail[0] = dot(e, row),
            None => tail
                .iter_mut()
                .zip(row)
                .for_each(|(t, &x)| *t = T::from_f64(x)),
        }
    }
}

/// `Σ_k c_k h_k` over `c`'s length, `h` at least as long.
fn dot<T: Scalar>(c: &[T], h: &[f64]) -> T {
    c.iter().zip(h).fold(T::ZERO, |s, (c, &h)| s + c.scale(h))
}

/// One column of a level's Λ: its entries from its diagonal on, `at` the
/// column of `z` the first one multiplies.
struct Column<T> {
    at: usize,
    coef: Vec<T>,
}

impl<T: Scalar> Column<T> {
    /// `Σ_k coef_k h_k` over the columns of `z` from `first` on, the one
    /// `h` starts at.
    fn times(&self, h: &[f64], first: usize) -> T {
        let from = self.at.max(first);
        let skip = (from - self.at).min(self.coef.len());
        dot(&self.coef[skip..], &h[from - first..])
    }
}

/// The columns of every level's Λ, lowest level first.
fn columns<T: Scalar>(g: &Groups, lam: &[T]) -> Vec<Column<T>> {
    let mut cols = Vec::new();
    for level in &g.levels {
        let (q, lam) = (level.q, &lam[level.lam_off..]);
        cols.extend((0..q).map(|c| Column {
            at: level.z_off + c,
            coef: (c..q).map(|r| lam[r * q + c]).collect(),
        }));
    }
    cols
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
