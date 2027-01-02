//! Where a vector-RE cluster's product Gauss–Hermite nodes lie.
//!
//! Any `S` with `S·Sᵀ = A⁻¹` gives a valid adaptive grid `u = ũ + √2·S·z`
//! (Liu & Pierce 1994, *Biometrika* 81(3)), but a product grid is not
//! rotation-invariant, so the value depends on the root. With `A = L·Lᵀ` and
//! `P = Λ·L⁻ᵀ`, the posterior covariance of `b = Λu` is `C = P·Pᵀ`, and with
//! the polar form `P = C^{1/2}·Q` (`Q` orthogonal) the root used here is
//! ```text
//!   S = L⁻ᵀ·Qᵀ,     Λ·S = C^{1/2}
//! ```
//! The nodes in `b` are then a function of `Σ = ΛΛᵀ` alone. The plain root
//! `S = L⁻ᵀ` is not enough: where `Σ` is singular, many `Λ` share it, each puts
//! the nodes at other `b`, and the deviance has local minima along directions
//! in which the model does not change. A component of `b` with variance 0 drops
//! out of `C^{1/2}`, so the value is that of the model without it, and a
//! likelihood ratio of the two carries no quadrature difference.

use crate::scalar::Scalar;

/// The node frame `F = √2·S` of the module doc into `out[..q·q]`, row-major,
/// for one cluster: `lam` the lower-triangular `Λ` and `lblk` the Cholesky
/// factor `L`, both `q × q` row-major, `q ∈ 2..=3`.
pub(super) fn node_frame<T: Scalar>(lam: &[T], lblk: &[T], q: usize, out: &mut [T]) {
    // X = L⁻ᵀ, upper triangular: X[r][c] = (L⁻¹)[c][r].
    let mut x = [T::ZERO; 9];
    for c in 0..q {
        x[c * q + c] = T::ONE / lblk[c * q + c];
        for r in (0..c).rev() {
            let mut v = T::ZERO;
            for t in r..c {
                v -= lblk[c * q + t] * x[r * q + t];
            }
            x[r * q + c] = v / lblk[c * q + c];
        }
    }
    for c in 0..q {
        // The search box lets a diagonal of Λ go negative. Negating that column
        // of Λ with its coordinate of u keeps Σ; X takes the sign, so P is the
        // one of the factor with non-negative diagonals and Q is a rotation.
        if lam[c * q + c].value() < 0.0 {
            for r in 0..=c {
                x[r * q + c] = -x[r * q + c];
            }
        }
    }
    let mut p = [T::ZERO; 9];
    for r in 0..q {
        for c in 0..q {
            for t in 0..=r.min(c) {
                p[r * q + c] += lam[r * q + t] * x[t * q + c];
            }
        }
    }
    let rot = if q == 2 { rotation2(&p) } else { rotation3(&p) };
    for r in 0..q {
        for c in 0..q {
            let mut v = T::ZERO;
            for t in r..q {
                v += x[r * q + t] * rot[c * q + t];
            }
            out[r * q + c] = v.scale(std::f64::consts::SQRT_2);
        }
    }
}

/// The rotation `Q` of `P = C^{1/2}·Q` at `q = 2`, row-major: the angle with
/// `cos ∝ p₀₀ + p₁₁`, `sin ∝ p₁₀ − p₀₁`. The identity at `P = 0`.
fn rotation2<T: Scalar>(p: &[T; 9]) -> [T; 9] {
    let (c, s) = (p[0] + p[3], p[2] - p[1]);
    let n2 = c * c + s * s;
    let mut r = [T::ZERO; 9];
    if n2.value() == 0.0 {
        (r[0], r[3]) = (T::ONE, T::ONE);
        return r;
    }
    let n = n2.sqrt();
    let (c, s) = (c / n, s / n);
    (r[0], r[1], r[2], r[3]) = (c, -s, s, c);
    r
}

/// The rotation `Q` of `P = C^{1/2}·Q` at `q = 3`, row-major. Its value is the
/// rotation that maximizes `tr(QᵀP)`, whose quaternion is the top eigenvector
/// of Horn's 4×4 matrix (Horn 1987, *JOSA A* 4(4)): orthogonal to round-off at
/// any rank of `P`. The derivative lanes come from two Newton steps on the
/// condition that `K = P·Qᵀ` is symmetric,
/// `(tr K·I − K)·ω = axial(K − Kᵀ)`, `Q ← cayley(ω)·Q`: one step per order.
fn rotation3<T: Scalar>(p: &[T; 9]) -> [T; 9] {
    let v = p.map(Scalar::value);
    let mut r = horn_rotation(&v).map(T::from_f64);
    if T::IS_F64 {
        return r;
    }
    for _ in 0..2 {
        let mut k = [T::ZERO; 9];
        for a in 0..3 {
            for b in 0..3 {
                for t in 0..3 {
                    k[a * 3 + b] += p[a * 3 + t] * r[b * 3 + t];
                }
            }
        }
        let tr = k[0] + k[4] + k[8];
        if tr.value() <= 0.0 {
            return r;
        }
        let ax = [k[7] - k[5], k[2] - k[6], k[3] - k[1]];
        // `(tr K)² − |K|² = 2·Σ_{i<j} σᵢσⱼ` of the singular values: 0 with two
        // zero variances, where `K = tr K·ppᵀ`. The matrix is then singular
        // along `p`, a turn that moves no node in `b`, and is `tr K·I` across
        // it, where the right-hand side lies.
        let frob2: f64 = k.iter().map(|v| v.value() * v.value()).sum();
        let trv = tr.value();
        let w = if trv * trv - frob2 <= 1e-14 * trv * trv {
            ax.map(|a| a / tr)
        } else {
            let off = |a: usize, b: usize| -(k[a * 3 + b] + k[b * 3 + a]).scale(0.5);
            let (g00, g11, g22) = (tr - k[0], tr - k[4], tr - k[8]);
            let (g10, g20, g21) = (off(1, 0), off(2, 0), off(2, 1));
            // LDLᵀ of the 3×3 system.
            let l10 = g10 / g00;
            let l20 = g20 / g00;
            let d1 = g11 - l10 * g10;
            let e21 = g21 - l20 * g10;
            let l21 = e21 / d1;
            let d2 = g22 - l20 * g20 - l21 * e21;
            let y1 = ax[1] - l10 * ax[0];
            let y2 = ax[2] - l20 * ax[0] - l21 * y1;
            let w2 = y2 / d2;
            let w1 = y1 / d1 - l21 * w2;
            [ax[0] / g00 - l10 * w1 - l20 * w2, w1, w2]
        };
        // cayley(ω) = I + 2/(1 + |v|²)·([v]ₓ + [v]ₓ²), v = ω/2.
        let h = w.map(|w| w.scale(0.5));
        let n2 = h[0] * h[0] + h[1] * h[1] + h[2] * h[2];
        let f = T::from_f64(2.0) / (T::ONE + n2);
        let skew = [
            T::ZERO,
            -h[2],
            h[1],
            h[2],
            T::ZERO,
            -h[0],
            -h[1],
            h[0],
            T::ZERO,
        ];
        let mut q = [T::ZERO; 9];
        for a in 0..3 {
            for b in 0..3 {
                let mut v = skew[a * 3 + b] + h[a] * h[b];
                if a == b {
                    v -= n2;
                }
                v = f * v;
                if a == b {
                    v += T::ONE;
                }
                for c in 0..3 {
                    q[a * 3 + c] += v * r[b * 3 + c];
                }
            }
        }
        r = q;
    }
    r
}

/// [`rotation3`]'s value: cyclic Jacobi on Horn's symmetric 4×4 matrix.
fn horn_rotation(p: &[f64; 9]) -> [f64; 9] {
    let mut a = [
        [p[0] + p[4] + p[8], p[7] - p[5], p[2] - p[6], p[3] - p[1]],
        [p[7] - p[5], p[0] - p[4] - p[8], p[1] + p[3], p[2] + p[6]],
        [p[2] - p[6], p[1] + p[3], -p[0] + p[4] - p[8], p[5] + p[7]],
        [p[3] - p[1], p[2] + p[6], p[5] + p[7], -p[0] - p[4] + p[8]],
    ];
    let mut e = [[0.0f64; 4]; 4];
    for (i, row) in e.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let norm2: f64 = a.iter().flatten().map(|v| v * v).sum();
    // Jacobi on a 4×4 converges quadratically, in 5 sweeps or fewer here.
    for _ in 0..30 {
        let off: f64 = (a.iter().enumerate())
            .flat_map(|(i, row)| &row[..i])
            .map(|v| v * v)
            .sum();
        if off <= 1e-34 * norm2 {
            break;
        }
        for i in 0..3 {
            for j in (i + 1)..4 {
                if a[i][j] == 0.0 {
                    continue;
                }
                let th = (a[j][j] - a[i][i]) / (2.0 * a[i][j]);
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in &mut a {
                    let (u, v) = (row[i], row[j]);
                    row[i] = c * u - s * v;
                    row[j] = s * u + c * v;
                }
                for m in 0..4 {
                    let (u, v) = (a[i][m], a[j][m]);
                    a[i][m] = c * u - s * v;
                    a[j][m] = s * u + c * v;
                }
                for row in &mut e {
                    let (u, v) = (row[i], row[j]);
                    row[i] = c * u - s * v;
                    row[j] = s * u + c * v;
                }
            }
        }
    }
    let mut b = 0;
    for i in 1..4 {
        if a[i][i] > a[b][b] {
            b = i;
        }
    }
    let (w, x, y, z) = (e[0][b], e[1][b], e[2][b], e[3][b]);
    let n = w * w + x * x + y * y + z * z;
    let s = 2.0 / n;
    [
        1.0 - s * (y * y + z * z),
        s * (x * y - w * z),
        s * (x * z + w * y),
        s * (x * y + w * z),
        1.0 - s * (x * x + z * z),
        s * (y * z - w * x),
        s * (x * z - w * y),
        s * (y * z + w * x),
        1.0 - s * (x * x + y * y),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual::HyperDual;
    use crate::fit::common_tests::assert_exact_on_scale;

    type H = HyperDual<4, 10>;

    /// The two conditions that define the frame, `F·Fᵀ·A = 2·I` and `Λ·F`
    /// symmetric, hold in the value and in every first and second derivative
    /// lane, for `Λ` and `A` moving along arbitrary second-order paths. `live`
    /// columns of `Λ` are non-zero and carry the path: all of them, all but
    /// one, and at `q = 3` one alone, where the rotation is not unique. The
    /// second and third live diagonals are negative.
    #[test]
    fn node_frame_conditions_hold_to_second_order() {
        let mut state = 11u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        for (q, live) in [
            (2usize, &[0usize, 1][..]),
            (2, &[0]),
            (2, &[1]),
            (3, &[0, 1, 2]),
            (3, &[0, 2]),
            (3, &[1, 2]),
            (3, &[0]),
            (3, &[2]),
        ] {
            let mut path = |v: f64| H {
                v,
                d: std::array::from_fn(|_| draw()),
                h: std::array::from_fn(|_| draw()),
            };
            let (mut lam, mut l) = ([H::ZERO; 9], [H::ZERO; 9]);
            for r in 0..q {
                for c in 0..=r {
                    let (i, off) = (r * q + c, 0.3 + 0.2 * (r + c) as f64);
                    if live.contains(&c) {
                        let sign = if c == 0 { 1.0 } else { -1.0 };
                        lam[i] = path(if r == c { sign * (0.7 + off) } else { off });
                    }
                    l[i] = path(if r == c { 1.5 + off } else { -off });
                }
            }
            let mut f = [H::ZERO; 9];
            node_frame(&lam[..q * q], &l[..q * q], q, &mut f);
            let mul = |a: &[H; 9], b: &[H; 9], bt: bool| {
                let mut o = [H::ZERO; 9];
                for r in 0..q {
                    for c in 0..q {
                        for t in 0..q {
                            o[r * q + c] +=
                                a[r * q + t] * b[if bt { c * q + t } else { t * q + c }];
                        }
                    }
                }
                o
            };
            let ffta = mul(&mul(&f, &f, true), &mul(&l, &l, true), false);
            let lf = mul(&lam, &f, false);
            let lanes = |x: H| [&[x.v][..], &x.d, &x.h].concat();
            let (mut got, mut want) = (Vec::new(), Vec::new());
            for r in 0..q {
                for c in 0..q {
                    got.extend(lanes(ffta[r * q + c]));
                    want.extend(lanes(H::from_f64(if r == c { 2.0 } else { 0.0 })));
                    got.extend(lanes(lf[r * q + c]));
                    want.extend(lanes(lf[c * q + r]));
                }
                assert!(lf[r * q + r].v >= -1e-14, "Λ·F must be the PSD root");
            }
            let what = format!("q = {q}, live columns {live:?}");
            assert_exact_on_scale(&got, &want, &vec![1.0; want.len()], &what);
        }
    }
}
