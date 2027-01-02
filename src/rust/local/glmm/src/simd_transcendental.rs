//! Restricted-domain SIMD transcendentals for the GLM/GLMM fit path — a single
//! compiled-in, full-precision `exp`/`log1p` that vectorizes across the PIRLS
//! row loop (the scalar libm `exp`/`ln_1p` are extern calls the compiler cannot
//! vectorize; profiling put them at ~51% of the no-extras GLMM fit).
//!
//! Two primitives, on exactly the domains the fit path needs — the stable
//! sigmoid (`glm::sigmoid_pair`) and `log1pexp` — namely `exp` (of a
//! non-positive argument there, of a signed one in the probit and AGQ tiles) and
//! `log1p` of `z ∈ (0,1]`:
//!   - `exp` on `[−700, 700]` (clamped): Cody-Waite reduce `x = k·ln2 + r`,
//!     degree-11 minimax `exp(r)` on `[-ln2/2, ln2/2]`, scale by `2^k`. The
//!     reduction is sign-agnostic, so the same kernel serves the non-positive
//!     arguments and the full-domain entries (`exp_clamped`/`exp_fill`, the
//!     probit `φ(η)` tiles and the AGQ `expm1` tiles).
//!   - `log1p` on `(0,1]`: fdlibm form `f - (hfsq - s·(hfsq + R))`, `s = f/(2+f)`,
//!     `R = w·h(w)`, `w = s²`, degree-9 minimax `h`. Keeps the dominant `f - ½f²`
//!     exact → tail-safe (never forms `1+z`) and ≤1 ULP.
//!
//! Coefficients were derived offline by Remez minimax against an MPFR-class
//! oracle; the `≤1 ULP` accuracy is re-asserted in-repo by the ULP guard test
//! below (vs system libm, the same bar the scalar path meets). The composed
//! sigmoid `p = 1/(1+z)` inherits one extra division → 2 ULP, identical to the
//! scalar `sigmoid_pair`.
//!
//! **Not** bit-identical to libm (different polynomial and a lane-wise deviance
//! reduction): results differ from a libm build by at most a few ULP. Determinism is within-platform per engine version; SIMD lane width
//! is runtime-dispatched (AVX2→4, AVX-512→8, wasm128→2), so a horizontal
//! reduction sums a µarch-dependent number of partials — cross-µarch results
//! agree only to the last bits, by design (not gated on byte-identity).
//!
//! `2^k` is built with an FP magic-add + `u64` transmute/mask/mul rather than the
//! textbook `(k+1023)<<52`: pulp 0.22's `Simd` trait exposes no 64-bit
//! integer shift and no int→float convert. Valid for `k ≥ -1023` (i.e.
//! `x ⪆ -709`), always true: every call site clamps its argument into
//! `[−700, 700]` first (`EXP_ARG_FLOOR` / `EXP_ARG_CEIL` here,
//! `family::ETA_MAX` on η in the family kernel).
//!
//! **fma policy.** wasm simd128 has no FMA instruction, so a guaranteed-fused
//! `mul_add` lowers to the soft-float compiler-builtins libcall there (measured
//! 9–41× on the GLM/GLMM wasm rows). Every fused site therefore goes through
//! `fmadd`/`fmadd_scalar`, keyed by a `const FUSED: bool` generic: native
//! instantiates `FUSED = true` (hardware fma), wasm32 instantiates
//! `FUSED = false` (plain mul/add, vectorizable simd128). Native and wasm
//! results are not byte-equal; the wasm bench gate compares |Δk| instead. **All future fused ops in owned kernels go
//! through `fmadd`/`fmadd_scalar` — never raw `mul_add`.**
//! The unfused path is safe by construction: Cody-Waite's whole point is that
//! `kf·LN2HI` is exactly representable (≤11-bit integer × 33-bit mantissa), so
//! losing the fuse there costs nothing; the magic-add round-to-nearest tolerates
//! the separately-rounded `x·LOG2E + RND_MAGIC` (a ±1 shift in `k` at ties keeps
//! `r` inside the poly domain); only the Horner steps double-round, ~1–2 extra
//! ULP composed (pinned by `unfused_kernel_within_3ulp_of_libm`).

use crate::spec::{BinomialLink, Family, GammaLink, InverseGaussianLink};
use pulp::Simd;

// exp(r) Horner coefficients (ascending), exp on (-∞,0], degree 11.
const EXP_C: [f64; 12] = [
    f64::from_bits(0x3ff0000000000000),
    f64::from_bits(0x3ff0000000000000),
    f64::from_bits(0x3fe0000000000010),
    f64::from_bits(0x3fc55555555554a2),
    f64::from_bits(0x3fa555555554f370),
    f64::from_bits(0x3f81111111130dd6),
    f64::from_bits(0x3f56c16c1878111c),
    f64::from_bits(0x3f2a01a0110572b2),
    f64::from_bits(0x3efa01992d0fe736),
    f64::from_bits(0x3ec71df4520aaeeb),
    f64::from_bits(0x3e928b311c7eb84f),
    f64::from_bits(0x3e5ad661c903688b),
];
// log1p h(w) Horner coefficients (ascending), fdlibm form, degree 9. h(0)=2/3.
const LOG1P_H: [f64; 10] = [
    f64::from_bits(0x3fe5555555555555),
    f64::from_bits(0x3fd999999999a455),
    f64::from_bits(0x3fd24924923cd3a0),
    f64::from_bits(0x3fcc71c727660721),
    f64::from_bits(0x3fc745cefc3caf8b),
    f64::from_bits(0x3fc3b18cab0fef6e),
    f64::from_bits(0x3fc10ab0536ce75b),
    f64::from_bits(0x3fbebaa07b021d58),
    f64::from_bits(0x3fb67ff2751e342c),
    f64::from_bits(0x3fc4b8585fced69a),
];
const EXP_DEG: usize = EXP_C.len() - 1; // 11
const LOG1P_DEG: usize = LOG1P_H.len() - 1; // 9

const LN2HI: f64 = f64::from_bits(0x3fe62e42fee00000); // ln2, low mantissa zeroed (Cody-Waite)
const LN2LO: f64 = f64::from_bits(0x3dea39ef35793c76); // ln2 - LN2HI
const LOG2E: f64 = f64::from_bits(0x3ff71547652b82fe); // 1/ln2
                                                       // round-to-nearest-int: (y + RND_MAGIC) - RND_MAGIC for |y| < 2^51.
const RND_MAGIC: f64 = 1.5 * (1u64 << 52) as f64;
// low 52 bits of (kf + BIAS_MAGIC) equal (k + 1023).
const BIAS_MAGIC: f64 = (1u64 << 52) as f64 + 1023.0;
const MANT_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
const SHIFT52: u64 = 1u64 << 52;
// exp(-|η|) underflows below ~e⁻⁷⁴⁵; clamp the argument so the FP-magic 2^k build
// stays in-domain (k ≥ -1022). For |η| > 700, z ≈ 0 and the saturated p/w/lp match
// libm to rounding; this only guards the (off-fit-path) extreme tail, where libm
// saturates sigmoid to {0,1} anyway.
const EXP_ARG_FLOOR: f64 = -700.0;
// Upper clamp twin for the full-domain entries (`exp_clamped`/`exp_fill`): the
// Cody-Waite reduction and the EXP_C polynomial are sign-agnostic (r ∈
// [−ln2/2, ln2/2] either way) and the FP-magic 2^k build holds for k+1023 ≤ 2046
// (x ≤ ~709) — 700 keeps symmetric headroom. exp(700) ≈ 1e304, finite; where
// it saturates, libm would be approaching f64::MAX/inf anyway.
const EXP_ARG_CEIL: f64 = 700.0;
// The family kernel clamps η at `family::ETA_MAX`, not at these, before the
// owned `exp`, so that bound must lie inside them.
const _: () =
    assert!(crate::family::ETA_MAX <= EXP_ARG_CEIL && -crate::family::ETA_MAX >= EXP_ARG_FLOOR);

// fma policy: see the module header ("fma policy"). `FUSED` is a const generic
// rather than a bare `cfg!` check so the native test suite can instantiate and
// ULP-guard the wasm (unfused) arithmetic on native hardware; production
// entries pick `FUSED_DEFAULT` for the compile target.
pub(crate) const FUSED_DEFAULT: bool = cfg!(not(target_arch = "wasm32"));

#[inline(always)]
pub(crate) fn fmadd<S: Simd, const FUSED: bool>(
    simd: S,
    a: S::f64s,
    b: S::f64s,
    c: S::f64s,
) -> S::f64s {
    if FUSED {
        simd.mul_add_f64s(a, b, c)
    } else {
        simd.add_f64s(simd.mul_f64s(a, b), c)
    }
}

#[inline(always)]
pub(crate) fn fmadd_scalar<const FUSED: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FUSED {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn simd_exp_reduced<S: Simd, const FUSED: bool>(simd: S, x: S::f64s) -> S::f64s {
    let t = fmadd::<S, FUSED>(simd, x, simd.splat_f64s(LOG2E), simd.splat_f64s(RND_MAGIC));
    let kf = simd.sub_f64s(t, simd.splat_f64s(RND_MAGIC));
    let neg_kf = simd.neg_f64s(kf);
    let hi = fmadd::<S, FUSED>(simd, neg_kf, simd.splat_f64s(LN2HI), x); // x - kf·ln2hi
    let r = fmadd::<S, FUSED>(simd, neg_kf, simd.splat_f64s(LN2LO), hi); // - kf·ln2lo
    let mut acc = simd.splat_f64s(EXP_C[EXP_DEG]);
    let mut j = EXP_DEG;
    while j > 0 {
        j -= 1;
        acc = fmadd::<S, FUSED>(simd, acc, r, simd.splat_f64s(EXP_C[j]));
    }
    let e = simd.add_f64s(kf, simd.splat_f64s(BIAS_MAGIC));
    let m = simd.and_u64s(simd.transmute_u64s_f64s(e), simd.splat_u64s(MANT_MASK));
    let pow2 = simd.transmute_f64s_u64s(simd.mul_u64s(m, simd.splat_u64s(SHIFT52)));
    simd.mul_f64s(acc, pow2)
}

#[inline(always)]
fn simd_log1p_unit<S: Simd, const FUSED: bool>(simd: S, z: S::f64s) -> S::f64s {
    let f = z;
    let hfsq = simd.mul_f64s(simd.splat_f64s(0.5), simd.mul_f64s(f, f));
    let s = simd.div_f64s(f, simd.add_f64s(simd.splat_f64s(2.0), f));
    let w = simd.mul_f64s(s, s);
    let mut acc = simd.splat_f64s(LOG1P_H[LOG1P_DEG]);
    let mut j = LOG1P_DEG;
    while j > 0 {
        j -= 1;
        acc = fmadd::<S, FUSED>(simd, acc, w, simd.splat_f64s(LOG1P_H[j]));
    }
    let rr = simd.mul_f64s(w, acc);
    let inner = simd.mul_f64s(s, simd.add_f64s(hfsq, rr));
    simd.sub_f64s(f, simd.sub_f64s(hfsq, inner))
}

// All fit-path helpers share `z = exp(-|η|)` (clamped) and the `η ≥ 0` sign mask.
#[inline(always)]
fn simd_z_mask<S: Simd, const FUSED: bool>(simd: S, eta: S::f64s) -> (S::f64s, S::m64s) {
    let neg_abs = simd.max_f64s(
        simd.neg_f64s(simd.abs_f64s(eta)),
        simd.splat_f64s(EXP_ARG_FLOOR),
    );
    let z = simd_exp_reduced::<S, FUSED>(simd, neg_abs);
    let mask = simd.greater_than_or_equal_f64s(eta, simd.splat_f64s(0.0));
    (z, mask)
}

/// Fused `(p, w, log1pexp(η))` for the GLM IRLS / GLMM PIRLS row-pass — one
/// `exp` and one `log1p` of the same argument shared across all three.
/// `p = sigmoid(η)` (branchless `glm::sigmoid_pair`),
/// `w = max(p(1-p), WEIGHT_CLAMP)`, `lp = log(1 + exp(η))`, all stable in both
/// tails: `1-p` is its own quotient, because the subtraction loses its digits
/// as `p` nears 1.
///
/// The branch mask is `η < 0`, not `η ≥ 0`, so a NaN η (false under both)
/// takes the `η + log1p(z)` side and `lp` comes out NaN on every backend,
/// whatever its `max` does with NaN in the clamp. `p` and `w` can still come
/// out finite there; the NaN sum is what flags the row. Every non-NaN η, ±∞
/// included, gives the same bits under either mask.
#[inline(always)]
fn simd_fused<S: Simd, const FUSED: bool>(simd: S, eta: S::f64s) -> (S::f64s, S::f64s, S::f64s) {
    let one = simd.splat_f64s(1.0);
    let (z, _) = simd_z_mask::<S, FUSED>(simd, eta);
    let neg = simd.less_than_f64s(eta, simd.splat_f64s(0.0));
    let l = simd_log1p_unit::<S, FUSED>(simd, z);
    let opz = simd.add_f64s(one, z);
    // `p` and `1 − p`, whichever way round.
    let (small, large) = (simd.div_f64s(z, opz), simd.div_f64s(one, opz));
    let p = simd.select_f64s(neg, small, large);
    let lp = simd.select_f64s(neg, l, simd.add_f64s(eta, l));
    let w = simd.max_f64s(
        simd.mul_f64s(small, large),
        simd.splat_f64s(crate::glm::WEIGHT_CLAMP),
    );
    (p, w, lp)
}

// Scalar mirror of `simd_fused`, bit-identical op-for-op (same coeffs, FMA via
// `f64::mul_add`), used for the sub-lane tail so the whole row range runs one
// kernel regardless of where the SIMD chunk boundary falls.
#[inline]
fn scalar_exp_reduced<const FUSED: bool>(x: f64) -> f64 {
    let kf = fmadd_scalar::<FUSED>(x, LOG2E, RND_MAGIC) - RND_MAGIC;
    let hi = fmadd_scalar::<FUSED>(-kf, LN2HI, x);
    let r = fmadd_scalar::<FUSED>(-kf, LN2LO, hi);
    let mut acc = EXP_C[EXP_DEG];
    let mut j = EXP_DEG;
    while j > 0 {
        j -= 1;
        acc = fmadd_scalar::<FUSED>(acc, r, EXP_C[j]);
    }
    let m = (kf + BIAS_MAGIC).to_bits() & MANT_MASK;
    acc * f64::from_bits(m.wrapping_mul(SHIFT52))
}
#[inline]
fn scalar_log1p_unit<const FUSED: bool>(z: f64) -> f64 {
    let f = z;
    let hfsq = 0.5 * (f * f);
    let s = f / (2.0 + f);
    let w = s * s;
    let mut acc = LOG1P_H[LOG1P_DEG];
    let mut j = LOG1P_DEG;
    while j > 0 {
        j -= 1;
        acc = fmadd_scalar::<FUSED>(acc, w, LOG1P_H[j]);
    }
    let rr = w * acc;
    f - (hfsq - s * (hfsq + rr))
}
#[inline]
fn scalar_z<const FUSED: bool>(eta: f64) -> f64 {
    scalar_exp_reduced::<FUSED>((-eta.abs()).max(EXP_ARG_FLOOR))
}
#[inline]
fn scalar_fused<const FUSED: bool>(eta: f64) -> (f64, f64, f64) {
    let z = scalar_z::<FUSED>(eta);
    let lp = scalar_log1pexp_from_z::<FUSED>(z, eta);
    // `η < 0` as in `simd_fused`: a NaN η takes the `η ≥ 0` side.
    let (small, large) = (z / (1.0 + z), 1.0 / (1.0 + z));
    let p = if eta < 0.0 { small } else { large };
    let w = (small * large).max(crate::glm::WEIGHT_CLAMP);
    (p, w, lp)
}

// `log(1 + eᵉᵗᵃ)` core, taking the caller's `z = e^{−|η|}` so `scalar_fused`
// reuses the `z` it already computed for μ/W; the eta-only wrapper below
// serves `scalar_log1pexp` (the `Scalar::log1pexp` binding).
#[inline]
fn scalar_log1pexp_from_z<const FUSED: bool>(z: f64, eta: f64) -> f64 {
    let l = scalar_log1p_unit::<FUSED>(z);
    // `η < 0` as in `simd_fused`, so a NaN η comes out NaN.
    if eta < 0.0 {
        l
    } else {
        eta + l
    }
}

#[inline]
fn scalar_log1pexp_generic<const FUSED: bool>(eta: f64) -> f64 {
    scalar_log1pexp_from_z::<FUSED>(scalar_z::<FUSED>(eta), eta)
}

/// `log(1 + eᵉᵗᵃ)`, overflow-safe on both tails: the `z = e^{−|η|}` reduction
/// plus `log1p(z)`, with the `η ≥ 0` branch adding `η` back. Same two kernels
/// `scalar_fused` uses — extracted so `Scalar::log1pexp` binds to them without
/// computing the μ/W companions.
#[inline]
pub(crate) fn scalar_log1pexp(eta: f64) -> f64 {
    scalar_log1pexp_generic::<{ FUSED_DEFAULT }>(eta)
}

struct PwLog1pexpOp<'a, const FUSED: bool> {
    eta: &'a [f64],
    p: &'a mut [f64],
    w: &'a mut [f64],
}
impl<const FUSED: bool> pulp::WithSimd for PwLog1pexpOp<'_, FUSED> {
    type Output = f64;
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> f64 {
        let (eh, et) = S::as_simd_f64s(self.eta);
        let (ph, pt) = S::as_mut_simd_f64s(self.p);
        let (wh, wt) = S::as_mut_simd_f64s(self.w);
        let mut dsum = simd.splat_f64s(0.0);
        for i in 0..eh.len() {
            let (p, w, lp) = simd_fused::<S, FUSED>(simd, eh[i]);
            ph[i] = p;
            wh[i] = w;
            dsum = simd.add_f64s(dsum, lp);
        }
        let mut acc = simd.reduce_sum_f64s(dsum);
        for i in 0..et.len() {
            let (p, w, lp) = scalar_fused::<FUSED>(et[i]);
            pt[i] = p;
            wt[i] = w;
            acc += lp;
        }
        acc
    }
}

/// Fill `p[i] = sigmoid(η[i])` and `w[i] = max(p(1-p), WEIGHT_CLAMP)` for the
/// whole slice via the SIMD kernel; return `Σ log1pexp(η[i])` (lane-wise SIMD
/// reduction + scalar tail). The PIRLS deviance is `2·(Σ log1pexp − Σ y·η)`,
/// with the `Σ y·η` half accumulated by the caller's scalar η-pass.
///
/// Folding that half in here — one lane-wise `Σ (log1pexp(ηᵢ) − yᵢηᵢ)` instead of
/// two sums — was built and measured, and does NOT pay. Measured 2026-08-23,
/// locked clock, one pinned P-core, min of 5 warm fits, on a 52515-row single-
/// intercept Bernoulli logit GLMM: 4.1% slower per BOBYQA evaluation and 4.8%
/// slower on the whole fit. The scalar add it removes from the caller's η-pass
/// is worth less than the fourth input stream it adds to this loop, which is the
/// tightest row kernel in the crate. It also perturbed the deviance enough to
/// cost three extra outer evaluations. Do not re-fold without a fresh
/// measurement.
pub(crate) fn pw_and_log1pexp_sum(eta: &[f64], p: &mut [f64], w: &mut [f64]) -> f64 {
    debug_assert_eq!(eta.len(), p.len());
    debug_assert_eq!(eta.len(), w.len());
    pulp::Arch::new().dispatch(PwLog1pexpOp::<{ FUSED_DEFAULT }> { eta, p, w })
}

/// Owned scalar `exp` on the full certified domain `[−700, 700]` (two-sided
/// clamp); ≤1 ULP of libm. Scalar tail twin of `exp_fill`.
pub(crate) fn exp_clamped(x: f64) -> f64 {
    scalar_exp_reduced::<{ FUSED_DEFAULT }>(x.clamp(EXP_ARG_FLOOR, EXP_ARG_CEIL))
}

struct ExpInplaceOp<'a, const FUSED: bool> {
    buf: &'a mut [f64],
}
impl<const FUSED: bool> pulp::WithSimd for ExpInplaceOp<'_, FUSED> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let lo = simd.splat_f64s(EXP_ARG_FLOOR);
        let hi = simd.splat_f64s(EXP_ARG_CEIL);
        let (head, tail) = S::as_mut_simd_f64s(self.buf);
        for x in head.iter_mut() {
            *x = simd_exp_reduced::<S, FUSED>(simd, simd.min_f64s(simd.max_f64s(*x, lo), hi));
        }
        for x in tail.iter_mut() {
            *x = exp_clamped(*x);
        }
    }
}

/// In-place `buf[i] = exp(buf[i])`, argument clamped to `[−700, 700]`: the
/// probit `φ(η)` tiles (`family`) and the AGQ `expm1` tiles (`glmm::agq_fast`).
/// SIMD head + bit-identical scalar tail (`exp_clamped`).
#[inline]
pub(crate) fn exp_fill(buf: &mut [f64]) {
    pulp::Arch::new().dispatch(ExpInplaceOp::<{ FUSED_DEFAULT }> { buf });
}

struct Log1pexpInplaceOp<'a, const FUSED: bool> {
    buf: &'a mut [f64],
}
impl<const FUSED: bool> pulp::WithSimd for Log1pexpInplaceOp<'_, FUSED> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let (head, tail) = S::as_mut_simd_f64s(self.buf);
        for x in head.iter_mut() {
            // The `lp` lane of `simd_fused`, with its `η < 0` mask.
            let (z, _) = simd_z_mask::<S, FUSED>(simd, *x);
            let neg = simd.less_than_f64s(*x, simd.splat_f64s(0.0));
            let l = simd_log1p_unit::<S, FUSED>(simd, z);
            *x = simd.select_f64s(neg, l, simd.add_f64s(*x, l));
        }
        for x in tail.iter_mut() {
            *x = scalar_log1pexp_generic::<FUSED>(*x);
        }
    }
}

/// In-place `buf[i] = log(1 + e^{buf[i]})`, the `lp` of `pw_and_log1pexp_sum`
/// without `p` and `w`: the survey row terms (`survey::counts`). SIMD head +
/// bit-identical scalar tail (`scalar_log1pexp`); a NaN stays NaN.
#[inline]
pub(crate) fn log1pexp_fill(buf: &mut [f64]) {
    pulp::Arch::new().dispatch(Log1pexpInplaceOp::<{ FUSED_DEFAULT }> { buf });
}

// ln(x) on the whole positive normal range, for the NB deviance fold
// (`family_pass`) and the AGQ `log1p` tiles: ln(x) = k·ln2 + log1p(m − 1)
// with the fdlibm √2-normalization m ∈ [√2/2, √2). A plain m ∈ [1, 2) reduction cancels
// catastrophically as x → 1⁻ (k = −1 against log1p(2x − 1) → ln2); the
// √2-normalization gives k = 0 there and feeds log1p the small argument
// directly. `LOG1P_H` stays valid: |s| ≤ 0.172 keeps w = s² ≤ 0.0295, inside
// the w ∈ [0, 1/9] that `log1p` on z ∈ (0, 1] spans. m comes from forcing the
// exponent field to 1023 (AND the mantissa, OR `ONE_BITS`), then a halving
// select for the m ≥ √2 half. k is read off the exponent field, moved down by
// a 32-bit lane shift of the high word (`wrapping_dyn_shr_u32s`; pulp 0.22
// has no 64-bit shift or int→float convert) and converted with the
// 2⁵²-magic: bits `0x4330_0000 | E` in the high word read as `2⁵² + E·2³²`.
// Arguments below `f64::MIN_POSITIVE` (zero, subnormals) are raised to it:
// the fold never depends on such a value. It guards `y = 0` itself, and a
// subnormal y is floored harmlessly because its term is multiplied by y.
// μ = e^η with |η| ≤ 700 stays normal. The NB ratio (y+θ)/(μ+θ) need not:
// at θ = 1e-6 and μ = e^700 it is about 1e-310 and is floored, but the NB
// fold of `family_pass` keeps `ln u` only where that ratio is at least ½ and
// takes the difference of two libm logs below it, so the floored log is never
// kept (`family_pass_nb_tiny_shape_at_eta_max_is_exact`). The AGQ `log1p`
// tiles keep their argument above ½.
const LN_POS_FLOOR: f64 = f64::MIN_POSITIVE;
const EXP_FIELD_MASK: u64 = 0x7FF0_0000_0000_0000;
const ONE_BITS: u64 = 0x3FF0_0000_0000_0000;

#[inline]
fn scalar_ln_pos<const FUSED: bool>(x: f64) -> f64 {
    let x = x.max(LN_POS_FLOOR);
    let b = x.to_bits();
    let e = ((b & EXP_FIELD_MASK) >> 52) as f64 - 1023.0;
    let m = f64::from_bits((b & MANT_MASK) | ONE_BITS);
    let (m, kf) = if m < std::f64::consts::SQRT_2 {
        (m, e)
    } else {
        (0.5 * m, e + 1.0)
    };
    let l = scalar_log1p_unit::<FUSED>(m - 1.0);
    fmadd_scalar::<FUSED>(kf, LN2HI, fmadd_scalar::<FUSED>(kf, LN2LO, l))
}

/// [`scalar_ln_pos`] on every lane of `x`, bit for bit: the SIMD body of
/// [`ln_pos_fill`] and of the cloglog arm of `family_pass`.
#[inline(always)]
fn simd_ln_pos<S: Simd, const FUSED: bool>(simd: S, x: S::f64s) -> S::f64s {
    // The exponent shift reinterprets a 64-bit lane as two 32-bit ones; a
    // backend whose `u32s` is not the same width as its `u64s` (pulp's
    // scalar fallback) runs the scalar twin on each lane.
    if core::mem::size_of::<S::u32s>() != core::mem::size_of::<S::u64s>() {
        let mut v = x;
        for l in pulp::bytemuck::cast_slice_mut::<S::f64s, f64>(core::slice::from_mut(&mut v)) {
            *l = scalar_ln_pos::<FUSED>(*l);
        }
        return v;
    }
    let one = simd.splat_f64s(1.0);
    let x = simd.max_f64s(x, simd.splat_f64s(LN_POS_FLOOR));
    let b = simd.transmute_u64s_f64s(x);
    let hi: S::u32s = pulp::bytemuck::cast(b);
    let hi = simd.wrapping_dyn_shr_u32s(hi, simd.splat_u32s(20));
    let hi: S::u64s = pulp::bytemuck::cast(hi);
    let ebits = simd.or_u64s(
        simd.and_u64s(hi, simd.splat_u64s(0x0000_07FF_0000_0000)),
        simd.splat_u64s(0x4330_0000_0000_0000),
    );
    // 2⁵² + E·2³² → E − 1023, exact.
    let e = simd.sub_f64s(
        simd.mul_f64s(
            simd.sub_f64s(
                simd.transmute_f64s_u64s(ebits),
                simd.splat_f64s(4_503_599_627_370_496.0),
            ),
            simd.splat_f64s(1.0 / 4_294_967_296.0),
        ),
        simd.splat_f64s(1023.0),
    );
    let m = simd.transmute_f64s_u64s(simd.or_u64s(
        simd.and_u64s(b, simd.splat_u64s(MANT_MASK)),
        simd.splat_u64s(ONE_BITS),
    ));
    let lt = simd.less_than_f64s(m, simd.splat_f64s(std::f64::consts::SQRT_2));
    let m = simd.select_f64s(lt, m, simd.mul_f64s(simd.splat_f64s(0.5), m));
    let kf = simd.select_f64s(lt, e, simd.add_f64s(e, one));
    let l = simd_log1p_unit::<S, FUSED>(simd, simd.sub_f64s(m, one));
    let inner = fmadd::<S, FUSED>(simd, kf, simd.splat_f64s(LN2LO), l);
    fmadd::<S, FUSED>(simd, kf, simd.splat_f64s(LN2HI), inner)
}

struct LnPosInplaceOp<'a, const FUSED: bool> {
    buf: &'a mut [f64],
}
impl<const FUSED: bool> pulp::WithSimd for LnPosInplaceOp<'_, FUSED> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let (head, tail) = S::as_mut_simd_f64s(self.buf);
        for v in head.iter_mut() {
            *v = simd_ln_pos::<S, FUSED>(simd, *v);
        }
        for v in tail.iter_mut() {
            *v = scalar_ln_pos::<FUSED>(*v);
        }
    }
}

/// In-place `buf[i] = ln(buf[i])` for finite positive arguments (anything
/// below `f64::MIN_POSITIVE`, zero included, is read as it): SIMD head +
/// bit-identical scalar tail, within 2 ULP of libm. Outside the domain
/// the output is finite but not a logarithm: `+∞` reads as `2¹⁰²⁴` (exponent
/// field 2047), and a NaN is floored to `MIN_POSITIVE` on the scalar tail and
/// on backends whose `max` returns the non-NaN operand (x86), while on those
/// whose `max` propagates it (aarch64 NEON, wasm `f64x2.max`) its bit pattern
/// goes through the exponent read. A caller that can see a NaN checks for it
/// itself, as the NB deviance fold does.
#[inline]
pub(crate) fn ln_pos_fill(buf: &mut [f64]) {
    pulp::Arch::new().dispatch(LnPosInplaceOp::<{ FUSED_DEFAULT }> { buf });
}

/// High-precision Φ(z) = ½·erfc(−z/√2), accurate to ~1e-15 (full double).
/// Used **only** by the probit link in `family.rs`. Full precision, not a
/// short form such as A&S 7.1.26 (~7.5e-8): the probit Hessian SE
/// differentiates Φ twice and amplifies its error, so the fit needs a Φ good
/// to machine precision. `erfc` is W. J. Cody's rational
/// Chebyshev approximation (CALERF, Netlib SPECFUN); coefficients verbatim
/// from the reference.
#[inline]
pub(crate) fn phi_hp(z: f64) -> f64 {
    0.5 * erfc_cody(-z * std::f64::consts::FRAC_1_SQRT_2)
}

// W. J. Cody CALERF constants — shared by the branching scalar reference
// `erfc_cody` below and the branch-free SIMD blend `simd_erfc`/`scalar_erfc_blend`
// in the family-kernel section; change together.
#[allow(clippy::excessive_precision)]
const ERFC_A: [f64; 5] = [
    3.16112374387056560e00,
    1.13864154151050156e02,
    3.77485237685302021e02,
    3.20937758913846947e03,
    1.85777706184603153e-1,
];
#[allow(clippy::excessive_precision)]
const ERFC_B: [f64; 4] = [
    2.36012909523441209e01,
    2.44024637934444173e02,
    1.28261652607737228e03,
    2.84423683343917062e03,
];
#[allow(clippy::excessive_precision)]
const ERFC_C: [f64; 9] = [
    5.64188496988670089e-1,
    8.88314979438837594e00,
    6.61191906371416295e01,
    2.98635138197400131e02,
    8.81952221241769090e02,
    1.71204761263407058e03,
    2.05107837782607147e03,
    1.23033935479799725e03,
    2.15311535474403846e-8,
];
#[allow(clippy::excessive_precision)]
const ERFC_D: [f64; 8] = [
    1.57449261107098347e01,
    1.17693950891312499e02,
    5.37181101862009858e02,
    1.62138957456669019e03,
    3.29079923573345963e03,
    4.36261909014324716e03,
    3.43936767414372164e03,
    1.23033935480374942e03,
];
#[allow(clippy::excessive_precision)]
const ERFC_P: [f64; 6] = [
    3.05326634961232344e-1,
    3.60344899949804439e-1,
    1.25781726111229246e-1,
    1.60837851487422766e-2,
    6.58749161529837803e-4,
    1.63153871373020978e-2,
];
#[allow(clippy::excessive_precision)]
const ERFC_Q: [f64; 5] = [
    2.56852019228982242e00,
    1.87295284992346047e00,
    5.27905102951428412e-1,
    6.05183413124413191e-2,
    2.33520497626869185e-3,
];
#[allow(clippy::excessive_precision)]
const ERFC_SQRPI: f64 = 5.6418958354775628695e-1;
const ERFC_THRESH: f64 = 0.46875;
const ERFC_SIXTEN: f64 = 16.0;
const ERFC_XSMALL: f64 = 1.11e-16;
const ERFC_XBIG: f64 = 26.543;

/// `erfc(x)` to ~1e-15 — W. J. Cody, *Rational Chebyshev approximation for the
/// error function* (Math. Comp. 1969), CALERF jint=1. Three regions in |x|:
/// rational `erf` for |x|≤0.46875, two `erfc` rationals for the tails, with the
/// `exp(−⌊16y⌋²/16)·exp(−δ)` split that preserves precision in the exponential.
fn erfc_cody(x: f64) -> f64 {
    const A: [f64; 5] = ERFC_A;
    const B: [f64; 4] = ERFC_B;
    const C: [f64; 9] = ERFC_C;
    const D: [f64; 8] = ERFC_D;
    const P: [f64; 6] = ERFC_P;
    const Q: [f64; 5] = ERFC_Q;
    const SQRPI: f64 = ERFC_SQRPI;
    const THRESH: f64 = ERFC_THRESH;
    const SIXTEN: f64 = ERFC_SIXTEN;
    const XSMALL: f64 = ERFC_XSMALL;
    const XBIG: f64 = ERFC_XBIG;

    let y = x.abs();
    if y <= THRESH {
        // erf region; erfc = 1 − erf, and erf carries x's sign (odd).
        let ysq = if y > XSMALL { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        return 1.0 - x * (xnum + A[3]) / (xden + B[3]);
    }
    let mut result = if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        (xnum + C[7]) / (xden + D[7])
    } else if y >= XBIG {
        0.0
    } else {
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        (SQRPI - ysq * (xnum + P[4]) / (xden + Q[4])) / y
    };
    if y < XBIG {
        // Reintroduce the exp(−y²) factor with the ⌊16y⌋/16 split for precision.
        let ysq = (y * SIXTEN).trunc() / SIXTEN;
        let del = (y - ysq) * (y + ysq);
        result *= (-ysq * ysq).exp() * (-del).exp();
    }
    // erfc(−|x|) = 2 − erfc(|x|).
    if x < 0.0 {
        2.0 - result
    } else {
        result
    }
}

/// [`erfc_cody`]'s third region (`y > 4`) as a rational in `s = 1/y²`:
/// `erfc(y) = e^{−y²}·(SQRPI − s·R(s))/y`, `R = Pn/Qd`. Returns
/// `(R, dR/ds, d²R/ds²)`, generic over the kernel scalar, so the probit tail
/// (`family::in_tail`) can take `ln Φ` and the Mills ratio and its
/// derivatives past where `erfc` itself underflows (`y ≈ 26.5`), as exact
/// derivatives of this one approximant. `Pn` and `Qd` are Cody's
/// `xnum + P₄` and `xden + Q₄`.
pub(crate) fn erfc_region3_r<T: crate::scalar::Scalar>(s: T) -> (T, T, T) {
    // Ascending coefficients, read off Cody's Horner loop.
    const PN: [f64; 6] = [
        ERFC_P[4], ERFC_P[3], ERFC_P[2], ERFC_P[1], ERFC_P[0], ERFC_P[5],
    ];
    const QD: [f64; 6] = [ERFC_Q[4], ERFC_Q[3], ERFC_Q[2], ERFC_Q[1], ERFC_Q[0], 1.0];
    // (value, first, second derivative) by Horner.
    let horner = |c: &[f64; 6]| {
        let (mut v, mut d1, mut d2) = (T::from_f64(c[5]), T::ZERO, T::ZERO);
        for &ck in c[..5].iter().rev() {
            d2 = d2 * s + T::from_f64(2.0) * d1;
            d1 = d1 * s + v;
            v = v * s + T::from_f64(ck);
        }
        (v, d1, d2)
    };
    let (p, p1, p2) = horner(&PN);
    let (q, q1, q2) = horner(&QD);
    let r = p / q;
    let r1 = (p1 - r * q1) / q;
    let r2 = (p2 - T::from_f64(2.0) * r1 * q1 - r * q2) / q;
    (r, r1, r2)
}

/// `√π`.
pub(crate) const SQRT_PI: f64 = 1.772_453_850_905_516;

/// `ln Γ(x)` for `x > 0`. Lanczos approximation, `g = 7`, 9-coefficient
/// series (Lanczos 1964; coefficients the widely-used Godfrey/Boost set) —
/// relative error < 2e-16 in exact arithmetic. In f64 the shift `x − 1` keeps
/// x only to about 1.1e-16 absolute, so below 1 the series would lose about
/// `1.1e-16 / x` absolute (2e-12 relative at 1e-6); every x below 1 therefore
/// goes through `lnΓ(1 + x) − ln x`, whose two terms are each accurate to
/// about 1e-16.
/// Used by the Gamma log-density term (`family::gamma_dispersion_term`, in the
/// mixed ML objective and the GLM log-likelihood): the dispersion enters
/// through `lnΓ(1/φ)`, and `ln φ` is a coordinate of the mixed outer search,
/// so `lnΓ` is needed to machine precision. Its derivatives, for the
/// joint Hessian's `ln φ` row, are `commonstats`' `digamma` and `dual::trigamma`.
#[allow(clippy::excessive_precision)]
pub(crate) fn ln_gamma(x: f64) -> f64 {
    // Lanczos g=7 coefficients (c[0] is the series constant a₀).
    const C: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    const G: f64 = 7.0;
    const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_74; // ½·ln(2π)

    // Below 1 the shift `x − 1` loses x's low digits, and below about 1.1e-16
    // it rounds to −1 and the series divides by zero; `lnΓ(x) = lnΓ(1 + x) −
    // ln x` evaluates the series on [1, 2), where neither happens.
    if x < 1.0 {
        return ln_gamma(1.0 + x) - x.ln();
    }
    // Reflection is unnecessary here (callers pass x>0), so use the direct series.
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, &c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    LN_SQRT_2PI + (x + 0.5) * t.ln() - t + a.ln()
}

// ---------------------------------------------------------------------------
// Shared family kernel — one batched η → (μ, W, z) pass per (family, link)
// ---------------------------------------------------------------------------
//
// `family_pass` below is the vectorized η → (μ, W, z) pass for every
// non-canonical family at the four IRLS/PIRLS assembly sites
// (`glm::glm_irls_fit` and the three `glmm::pirls::pirls_solve_*` variants),
// used in place of a per-row scalar loop. One dispatch on `family`
// picks a vectorized arm instead of one `match` + two libm calls per row; the
// log-link arms additionally compute `exp(η)` ONCE and reuse it for both μ and
// dμ/dη, where the scalar `family::link_inv` + `family::mu_eta` pair computed it
// twice.
//
// The arms are held to `family.rs`'s formulas — `family::irls_weight_and_resid`
// stays the scalar statement of the IRLS triple (μ, W_raw, working residual),
// including its canonical-link shortcut `W_raw = V(μ)` for logit and Poisson-log.
// Where an arm's μ moves against that scalar reference it is from replacing a
// libm `exp` with this module's owned kernel: ≤2 ULP on the log-link arms, and
// up to the 5 ULP `erfc_blend_accuracy_and_head_tail_identity` pins on the probit
// arm, whose blend composes two owned `exp`s through a product.

/// Branch-free SIMD `erfc(x)` — Cody CALERF (see [`erfc_cody`]) with all three
/// `|x|` regions evaluated and blended by mask, because one lane vector
/// straddles region boundaries. Roughly 3× the scalar arithmetic, all of it
/// cheap polynomial work, against a libm call the compiler cannot vectorize at
/// all.
///
/// Certified for `|x| ≤ √700 ≈ 26.45`: past that the reintroduced
/// `exp(−⌊16y⌋²/16)` factor hits [`EXP_ARG_FLOOR`] and saturates. `erfc` is
/// below 1e-305 there, 293 decades past where the probit μ has already clamped
/// to `family::PROB_EPS` (1e-12), so the fit path never reads that region.
///
/// Scalar twin: [`scalar_erfc_blend`], op-for-op — change together.
#[inline(always)]
fn simd_erfc<S: Simd, const FUSED: bool>(simd: S, x: S::f64s) -> S::f64s {
    let one = simd.splat_f64s(1.0);
    let y = simd.abs_f64s(x);

    // Region 1, |x| ≤ 0.46875: the `erf` rational, erfc = 1 − erf (erf odd in x).
    let ysq = simd.select_f64s(
        simd.less_than_f64s(simd.splat_f64s(ERFC_XSMALL), y),
        simd.mul_f64s(y, y),
        simd.splat_f64s(0.0),
    );
    let mut xnum = simd.mul_f64s(simd.splat_f64s(ERFC_A[4]), ysq);
    let mut xden = ysq;
    for i in 0..3 {
        xnum = simd.mul_f64s(simd.add_f64s(xnum, simd.splat_f64s(ERFC_A[i])), ysq);
        xden = simd.mul_f64s(simd.add_f64s(xden, simd.splat_f64s(ERFC_B[i])), ysq);
    }
    let r1 = simd.sub_f64s(
        one,
        simd.div_f64s(
            simd.mul_f64s(x, simd.add_f64s(xnum, simd.splat_f64s(ERFC_A[3]))),
            simd.add_f64s(xden, simd.splat_f64s(ERFC_B[3])),
        ),
    );

    // Region 2, 0.46875 < |x| ≤ 4.
    let mut xnum = simd.mul_f64s(simd.splat_f64s(ERFC_C[8]), y);
    let mut xden = y;
    for i in 0..7 {
        xnum = simd.mul_f64s(simd.add_f64s(xnum, simd.splat_f64s(ERFC_C[i])), y);
        xden = simd.mul_f64s(simd.add_f64s(xden, simd.splat_f64s(ERFC_D[i])), y);
    }
    let r2 = simd.div_f64s(
        simd.add_f64s(xnum, simd.splat_f64s(ERFC_C[7])),
        simd.add_f64s(xden, simd.splat_f64s(ERFC_D[7])),
    );

    // Region 3, |x| > 4. Evaluated on `max(y, 4)` so the 1/y² the discarded
    // small-|x| lanes would form stays finite (y = 0 is a live input here).
    let yb = simd.max_f64s(y, simd.splat_f64s(4.0));
    let iy2 = simd.div_f64s(one, simd.mul_f64s(yb, yb));
    let mut xnum = simd.mul_f64s(simd.splat_f64s(ERFC_P[5]), iy2);
    let mut xden = iy2;
    for i in 0..4 {
        xnum = simd.mul_f64s(simd.add_f64s(xnum, simd.splat_f64s(ERFC_P[i])), iy2);
        xden = simd.mul_f64s(simd.add_f64s(xden, simd.splat_f64s(ERFC_Q[i])), iy2);
    }
    let r3 = simd.div_f64s(
        simd.sub_f64s(
            simd.splat_f64s(ERFC_SQRPI),
            simd.div_f64s(
                simd.mul_f64s(iy2, simd.add_f64s(xnum, simd.splat_f64s(ERFC_P[4]))),
                simd.add_f64s(xden, simd.splat_f64s(ERFC_Q[4])),
            ),
        ),
        yb,
    );

    // Both tail rationals carry the exp(−y²) factor, split as
    // exp(−⌊16y⌋²/16²)·exp(−δ) to keep the exponential's precision.
    // `⌊16y⌋` via round-to-nearest + a downward correction: pulp 0.22 exposes no
    // `trunc`, and 16y ≤ 425 here is far inside the magic-add's |v| < 2^51 range.
    let t16 = simd.mul_f64s(y, simd.splat_f64s(ERFC_SIXTEN));
    let rnd = simd.sub_f64s(
        simd.add_f64s(t16, simd.splat_f64s(RND_MAGIC)),
        simd.splat_f64s(RND_MAGIC),
    );
    let trunc = simd.select_f64s(simd.less_than_f64s(t16, rnd), simd.sub_f64s(rnd, one), rnd);
    let yq = simd.div_f64s(trunc, simd.splat_f64s(ERFC_SIXTEN));
    let del = simd.mul_f64s(simd.sub_f64s(y, yq), simd.add_f64s(y, yq));
    let e1 = simd_exp_reduced::<S, FUSED>(
        simd,
        simd.max_f64s(
            simd.neg_f64s(simd.mul_f64s(yq, yq)),
            simd.splat_f64s(EXP_ARG_FLOOR),
        ),
    );
    let e2 = simd_exp_reduced::<S, FUSED>(
        simd,
        simd.max_f64s(simd.neg_f64s(del), simd.splat_f64s(EXP_ARG_FLOOR)),
    );
    let tail = simd.mul_f64s(
        simd.select_f64s(simd.less_than_f64s(simd.splat_f64s(4.0), y), r3, r2),
        simd.mul_f64s(e1, e2),
    );
    let tail = simd.select_f64s(
        simd.greater_than_or_equal_f64s(y, simd.splat_f64s(ERFC_XBIG)),
        simd.splat_f64s(0.0),
        tail,
    );
    // erfc(−|x|) = 2 − erfc(|x|) — the two tail rationals are in |x| only. The
    // region-1 branch is exempt: it already carries x's sign through `erf`'s
    // oddness, which is why Cody returns from that region before the reflection.
    let tail = simd.select_f64s(
        simd.less_than_f64s(x, simd.splat_f64s(0.0)),
        simd.sub_f64s(simd.splat_f64s(2.0), tail),
        tail,
    );

    simd.select_f64s(
        simd.less_than_f64s(simd.splat_f64s(ERFC_THRESH), y),
        tail,
        r1,
    )
}

/// Scalar twin of [`simd_erfc`], bit-identical op-for-op (same blend, same owned
/// `exp`) — the sub-lane tail of every probit row range. Deliberately NOT
/// [`erfc_cody`]: that one branches per region and calls libm `exp`, so it
/// differs from the blend in the last bits (the 5 ULP band
/// `erfc_blend_accuracy_and_head_tail_identity` pins, on a measured 4).
#[inline]
fn scalar_erfc_blend<const FUSED: bool>(x: f64) -> f64 {
    let y = x.abs();

    let ysq = if ERFC_XSMALL < y { y * y } else { 0.0 };
    let mut xnum = ERFC_A[4] * ysq;
    let mut xden = ysq;
    for i in 0..3 {
        xnum = (xnum + ERFC_A[i]) * ysq;
        xden = (xden + ERFC_B[i]) * ysq;
    }
    let r1 = 1.0 - x * (xnum + ERFC_A[3]) / (xden + ERFC_B[3]);

    let mut xnum = ERFC_C[8] * y;
    let mut xden = y;
    for i in 0..7 {
        xnum = (xnum + ERFC_C[i]) * y;
        xden = (xden + ERFC_D[i]) * y;
    }
    let r2 = (xnum + ERFC_C[7]) / (xden + ERFC_D[7]);

    let yb = y.max(4.0);
    let iy2 = 1.0 / (yb * yb);
    let mut xnum = ERFC_P[5] * iy2;
    let mut xden = iy2;
    for i in 0..4 {
        xnum = (xnum + ERFC_P[i]) * iy2;
        xden = (xden + ERFC_Q[i]) * iy2;
    }
    let r3 = (ERFC_SQRPI - iy2 * (xnum + ERFC_P[4]) / (xden + ERFC_Q[4])) / yb;

    let t16 = y * ERFC_SIXTEN;
    let rnd = (t16 + RND_MAGIC) - RND_MAGIC;
    let trunc = if t16 < rnd { rnd - 1.0 } else { rnd };
    let yq = trunc / ERFC_SIXTEN;
    let del = (y - yq) * (y + yq);
    let e1 = scalar_exp_reduced::<FUSED>((-(yq * yq)).max(EXP_ARG_FLOOR));
    let e2 = scalar_exp_reduced::<FUSED>((-del).max(EXP_ARG_FLOOR));
    let tail = if 4.0 < y { r3 } else { r2 } * (e1 * e2);
    let tail = if y >= ERFC_XBIG { 0.0 } else { tail };
    let tail = if x < 0.0 { 2.0 - tail } else { tail };

    if ERFC_THRESH < y {
        tail
    } else {
        r1
    }
}

// Probit μ = Φ(η) = ½·erfc(−η/√2) and dμ/dη = φ(η) = exp(−η²/2)/√(2π), sharing
// this module's owned `exp` for both. `family::link_inv`'s scalar `phi_hp` is the
// same identity on the branching `erfc_cody`; the two agree to within the 5 ULP
// `erfc_blend_accuracy_and_head_tail_identity` pins, on a measured 4.
#[inline(always)]
fn simd_probit<S: Simd, const FUSED: bool>(simd: S, eta: S::f64s) -> (S::f64s, S::f64s) {
    let mu = simd.mul_f64s(
        simd.splat_f64s(0.5),
        simd_erfc::<S, FUSED>(
            simd,
            simd.mul_f64s(
                simd.neg_f64s(eta),
                simd.splat_f64s(std::f64::consts::FRAC_1_SQRT_2),
            ),
        ),
    );
    let dmu = simd.mul_f64s(
        simd.splat_f64s(crate::family::FRAC_1_SQRT_2PI),
        simd_exp_reduced::<S, FUSED>(
            simd,
            simd.max_f64s(
                simd.mul_f64s(simd.splat_f64s(-0.5), simd.mul_f64s(eta, eta)),
                simd.splat_f64s(EXP_ARG_FLOOR),
            ),
        ),
    );
    (mu, dmu)
}

#[inline]
fn scalar_probit<const FUSED: bool>(eta: f64) -> (f64, f64) {
    let mu = 0.5 * scalar_erfc_blend::<FUSED>(-eta * std::f64::consts::FRAC_1_SQRT_2);
    let dmu = crate::family::FRAC_1_SQRT_2PI
        * scalar_exp_reduced::<FUSED>((-0.5 * (eta * eta)).max(EXP_ARG_FLOOR));
    (mu, dmu)
}

/// Largest `|x|` [`ln_phi_fill`] serves: `|x|/√2` stays inside [`simd_erfc`]'s
/// certified `√700 ≈ 26.45` with margin (at 37, `Φ(−37) ≈ 6e-300`, still a
/// normal double). Callers send rows that can reach past it to the scalar
/// `family` path.
pub(crate) const LN_PHI_X_MAX: f64 = 37.0;

/// Relative error bound of [`ln_phi_fill`] against `family::probit_side`
/// over `|x| ≤ LN_PHI_X_MAX`, pinned by `ln_phi_fill_matches_probit_side`:
/// measured 6.5e-16 (about 3 ULP, at x ≈ 8.5) on 2026-10-07, pinned at 1.5e-15.
#[cfg(test)]
const LN_PHI_REL_BOUND: f64 = 1.5e-15;

/// First half of [`ln_phi_fill`]: `q = Φ(−|x|) = ½·erfc(|x|/√2)` from one
/// branch-free [`simd_erfc`], then `buf ← q` where `x ≤ 0` and `buf ← 1 − q`
/// where `x > 0` (the argument of the `ln`), and `nq ← −q` where `x > 0`, `0`
/// elsewhere (the `log1p` correction's input). The tail runs the
/// [`scalar_erfc_blend`] twin op-for-op, so head and tail agree to the bit.
struct LnPhiArgOp<'a, const FUSED: bool> {
    buf: &'a mut [f64],
    nq: &'a mut [f64],
}
impl<const FUSED: bool> pulp::WithSimd for LnPhiArgOp<'_, FUSED> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let n = self.buf.len();
        let (head, tail) = S::as_mut_simd_f64s(self.buf);
        let (nq_head, nq_tail) = S::as_mut_simd_f64s(&mut self.nq[..n]);
        let zero = simd.splat_f64s(0.0);
        for (v, nqv) in head.iter_mut().zip(nq_head.iter_mut()) {
            let x = *v;
            let a = simd.mul_f64s(
                simd.abs_f64s(x),
                simd.splat_f64s(std::f64::consts::FRAC_1_SQRT_2),
            );
            let q = simd.mul_f64s(simd.splat_f64s(0.5), simd_erfc::<S, FUSED>(simd, a));
            let pos = simd.less_than_f64s(zero, x);
            *v = simd.select_f64s(pos, simd.sub_f64s(simd.splat_f64s(1.0), q), q);
            *nqv = simd.select_f64s(pos, simd.neg_f64s(q), zero);
        }
        for (v, nqv) in tail.iter_mut().zip(nq_tail.iter_mut()) {
            let x = *v;
            let q = 0.5 * scalar_erfc_blend::<FUSED>(x.abs() * std::f64::consts::FRAC_1_SQRT_2);
            if 0.0 < x {
                *v = 1.0 - q;
                *nqv = -q;
            } else {
                *v = q;
                *nqv = 0.0;
            }
        }
    }
}

/// In-place `buf[i] = ln Φ(buf[i])` for `|buf[i]| ≤` [`LN_PHI_X_MAX`], with
/// `nq` (at least `buf.len()` long) as scratch. Relative-accurate on both
/// sides, as `family::probit_side`'s `ln Φ` is:
///
/// - `x ≤ 0`: `ln q` with `q = Φ(x) = ½·erfc(|x|/√2)` from [`simd_erfc`]
///   (within 5 ULP of Cody, `erfc_blend_accuracy_and_head_tail_identity`)
///   and [`ln_pos_fill`] (within 2 ULP of libm);
/// - `x > 0`: `log1p(−q)` with `q = Φ(−x)`, as `ln(u)·(−q)/(u − 1)` on the
///   rounded `u = 1 − q` (Goldberg 1991, "What every computer scientist should
///   know about floating-point arithmetic", Theorem 4; `agq_fast`'s
///   `log1p_tile` takes `log1p` the same way), and `−q` itself where `u`
///   rounds to 1. So `ln Φ(x) ≈ −q` keeps its relative precision where `Φ`
///   is near 1, rather than the absolute precision `ln(1 − q)` alone has.
///
/// Measured against `probit_side` over the whole range
/// (`ln_phi_fill_matches_probit_side`): see that test for the pinned bound.
/// Elementwise, SIMD head and scalar tail bit-identical, so a value does not
/// depend on its position in the buffer. Past `LN_PHI_X_MAX` the result is
/// finite but not certified.
pub(crate) fn ln_phi_fill(buf: &mut [f64], nq: &mut [f64]) {
    let n = buf.len();
    pulp::Arch::new().dispatch(LnPhiArgOp::<{ FUSED_DEFAULT }> {
        buf: &mut *buf,
        nq: &mut nq[..n],
    });
    ln_pos_fill(buf);
    for (v, &m) in buf.iter_mut().zip(&nq[..n]) {
        if m < 0.0 {
            let u = 1.0 + m;
            *v = if u != 1.0 { *v * m / (u - 1.0) } else { m };
        }
    }
}

/// Sigmoid on the owned `exp`, without the fused `(w, log1pexp)` companions —
/// the weighted-logit arm needs μ alone (its deviance goes through
/// `family::dev_resid`, not the `Σ log1pexp − Σ y·η` identity the unweighted
/// fast path uses).
#[inline(always)]
fn simd_sigmoid<S: Simd, const FUSED: bool>(simd: S, eta: S::f64s) -> S::f64s {
    let one = simd.splat_f64s(1.0);
    let (z, mask) = simd_z_mask::<S, FUSED>(simd, eta);
    let opz = simd.add_f64s(one, z);
    simd.select_f64s(mask, simd.div_f64s(one, opz), simd.div_f64s(z, opz))
}

#[inline]
fn scalar_sigmoid_owned<const FUSED: bool>(eta: f64) -> f64 {
    let z = scalar_z::<FUSED>(eta);
    if eta >= 0.0 {
        1.0 / (1.0 + z)
    } else {
        z / (1.0 + z)
    }
}

/// The batched per-family η-pass. Reads the RAW `eta` in place and leaves it
/// holding `family::clamp_eta`'s projection; fills `prob` with μ and `w` with the
/// floored IRLS working weight `(wᵢ·W_raw).max(WEIGHT_CLAMP)`; fills `z` with the
/// working response `η + r` when non-empty (the GLM IRLS site needs it, the three
/// PIRLS sites do not). Returns `(Σ wᵢ·dᵢ, any raw η the link does not evaluate)`
/// (`family::eta_infeasible`, or a NaN η on a link that clamps η).
///
/// - `prior_w` empty ⇒ unit prior weights.
/// - `weighted` (weights given, or a binomial response with a value other
///   than 0 and 1) selects between the two logit forms: unweighted 0/1
///   Bernoulli logit keeps the fused `2·(Σ log1pexp(η) − Σ y·η)` deviance (hence
///   `yeta`, which the caller's η-pass accumulates on this arm only — change
///   the arm's test together with `glm::evaluate_with_halving`'s), the rest
///   goes through `family::dev_resid` because that identity does not hold for
///   proportions.
#[allow(clippy::too_many_arguments)] // marshals (family, nb_theta, eta, y, prior_w, weighted, yeta, prob, w, z)
pub(crate) fn family_pass(
    family: Family,
    nb_theta: f64,
    eta: &mut [f64],
    y: &[f64],
    prior_w: &[f64],
    weighted: bool,
    yeta: f64,
    prob: &mut [f64],
    w: &mut [f64],
    z: &mut [f64],
) -> (f64, bool) {
    let n = eta.len();
    debug_assert_eq!(prob.len(), n);
    debug_assert_eq!(w.len(), n);
    debug_assert_eq!(y.len(), n);
    // `z` and `prior_w` are empty when not needed; any other length would put
    // their SIMD head/tail split at a different row than η's and mis-index.
    debug_assert!(z.is_empty() || z.len() == n);
    debug_assert!(prior_w.is_empty() || prior_w.len() == n);

    // Unweighted Bernoulli logit takes the fused kernel.
    if matches!(
        family,
        Family::Binomial {
            link: BinomialLink::Logit
        }
    ) && !weighted
    {
        let lp_sum = pw_and_log1pexp_sum(eta, prob, w);
        if !z.is_empty() {
            // A row with y = 1 and p near 1 takes (1 − p)/(p(1 − p)) as 1/p:
            // the subtraction loses the digits of 1 − p, which `w` keeps.
            for i in 0..n {
                let (num, den) = if y[i] == 1.0 && prob[i] > 0.5 {
                    (1.0, prob[i])
                } else {
                    (y[i] - prob[i], w[i])
                };
                z[i] = eta[i] + num / den;
            }
        }
        return (
            crate::scalar::logit_fused_deviance(lp_sum, yeta, eta, y),
            false,
        );
    }

    // Gaussian never routes here (the OLS/LMM paths own it); keep the scalar
    // statement rather than a SIMD arm that no fit can reach.
    if matches!(family, Family::Gaussian) {
        let mut dev = 0.0;
        for i in 0..n {
            let (mu, w_raw, r) =
                crate::family::irls_weight_and_resid(family, nb_theta, y[i], eta[i]);
            let pw = if prior_w.is_empty() { 1.0 } else { prior_w[i] };
            prob[i] = mu;
            w[i] = (pw * w_raw).max(crate::glm::WEIGHT_CLAMP);
            if !z.is_empty() {
                z[i] = eta[i] + r;
            }
            dev += pw * crate::family::dev_resid(family, nb_theta, y[i], mu);
        }
        return (dev, false);
    }

    // Raw η past the link's clamp bounds (`family::eta_infeasible`), read
    // before the arms overwrite η with its projection: on the two inverse
    // links that is `η < 1e-75 || η > 1e75`, which takes in every `η ≤ 0`
    // row their mean has no value at. A NaN η counts here as well: the arms'
    // SIMD clamp is a `max`/`min` pair, which on x86 and on pulp's scalar
    // backend drops the NaN and projects the row onto the lower bound, so its
    // μ, weight and deviance come out finite, as if the row had sat at that
    // bound.
    let out_of_range = !matches!(
        family,
        Family::Binomial {
            link: BinomialLink::Logit | BinomialLink::Probit
        }
    ) && eta
        .iter()
        .zip(y)
        .any(|(&e, &yi)| e.is_nan() || crate::family::eta_infeasible(family, yi, e));
    pulp::Arch::new().dispatch(FamilyMuWOp::<{ FUSED_DEFAULT }> {
        family,
        nb_theta,
        eta,
        y,
        prior_w,
        prob,
        w,
        z,
    });
    // Tail rows (`family::in_tail`): the arms' μ-form weight and working
    // residual lose these, so they are refilled from the η forms, scalar —
    // tail rows are rare, and the arms stay untouched off them.
    if matches!(
        family,
        Family::Binomial { .. }
            | Family::NegativeBinomial { .. }
            | Family::Gamma {
                link: GammaLink::Log
            }
            | Family::InverseGaussian {
                link: InverseGaussianLink::Log
            }
    ) {
        for i in 0..n {
            if crate::family::in_tail(family, eta[i], prob[i]) {
                let (w_raw, r) =
                    crate::family::tail_weight_and_resid(family, nb_theta, y[i], eta[i], prob[i]);
                let pw = if prior_w.is_empty() { 1.0 } else { prior_w[i] };
                w[i] = (pw * w_raw).max(crate::glm::WEIGHT_CLAMP);
                if !z.is_empty() {
                    z[i] = eta[i] + r;
                }
            }
        }
    }
    // Deviance fold off the filled μ (and η on a tail row). For every family
    // but NB and the binomial (below), kept scalar and in
    // `family::dev_resid_at`'s exact form: its `ln`s are outside this module's
    // restricted-domain `ln` (arguments run over `y/μ` on the whole positive
    // line), and holding the deviance arithmetic fixed keeps this kernel's
    // movement confined to μ.
    let mut dev = 0.0;
    if let Family::NegativeBinomial { .. } = family {
        // NB: `family::dev_resid`'s expression
        // `2·[y·ln(a/b) − θ·ln((y+θ)/(μ+θ))]`, a = y/(y+θ), b = μ/(μ+θ),
        // `y·ln(a/b) → 0` at y = 0, with both logs taken as `family::ln_ratio`
        // takes them (mirrors it — change together): `ln_1p(r)` with
        // r = θ(y − μ)/(μ(y+θ)) or (y − μ)/(μ + θ), unless the ratio is under
        // ½, where it is the difference of two logs. The
        // `ln_1p`s are batched through the SIMD `ln_pos_fill` a chunk of rows
        // at a time (stack buffers, no heap) as `ln(u)·r/(u − 1)`, u = 1 + r
        // rounded, which is `ln_1p(r)` to the precision of `ln(u)` (Goldberg
        // 1991, "What every computer scientist should know about
        // floating-point arithmetic", Theorem 4), then folded in row order.
        // An NB row has no tail form of its own (`family::tail_dev` returns
        // `dev_resid`), so every row takes this path. The `ln`s differ from
        // libm's in the last bits only. `ln_pos_fill` maps a NaN to a finite
        // value, so a NaN μ (a NaN η on the scalar tail of the arm above) is
        // caught here and gives the NaN deviance `dev_resid` gives.
        const CH: usize = 64;
        let mut r1 = [0.0f64; CH];
        let mut r2 = [0.0f64; CH];
        let mut l1 = [0.0f64; CH];
        let mut l2 = [0.0f64; CH];
        let mut nan_mu = false;
        let mut start = 0;
        while start < n {
            let end = (start + CH).min(n);
            let len = end - start;
            for j in 0..len {
                let i = start + j;
                nan_mu |= prob[i].is_nan();
                let d = y[i] - prob[i];
                let mu_th = prob[i] + nb_theta;
                r1[j] = (nb_theta * d / (mu_th * (y[i] + nb_theta))) / (prob[i] / mu_th);
                r2[j] = d / mu_th;
                l1[j] = 1.0 + r1[j];
                l2[j] = 1.0 + r2[j];
            }
            ln_pos_fill(&mut l1[..len]);
            ln_pos_fill(&mut l2[..len]);
            let ln_1p = |r: f64, ln_u: f64| {
                let u = 1.0 + r;
                if u == 1.0 {
                    r
                } else {
                    ln_u * r / (u - 1.0)
                }
            };
            for j in 0..len {
                let i = start + j;
                let pw = if prior_w.is_empty() { 1.0 } else { prior_w[i] };
                let (yi, mu) = (y[i], prob[i]);
                let (a, b) = (yi / (yi + nb_theta), mu / (mu + nb_theta));
                let t = if yi <= 0.0 {
                    0.0
                } else if a >= 0.5 * b {
                    yi * ln_1p(r1[j], l1[j])
                } else {
                    yi * (a.ln() - b.ln())
                };
                let s = if yi + nb_theta >= 0.5 * (mu + nb_theta) {
                    ln_1p(r2[j], l2[j])
                } else {
                    (yi + nb_theta).ln() - (mu + nb_theta).ln()
                };
                dev += pw * (2.0 * (t - nb_theta * s));
            }
            start = end;
        }
        let dev = if nan_mu { f64::NAN } else { dev };
        return (dev, out_of_range);
    }
    if let Family::Binomial { .. } = family {
        return (
            binomial_dev_fold(family, eta, y, prior_w, prob),
            out_of_range,
        );
    }
    for i in 0..n {
        let pw = if prior_w.is_empty() { 1.0 } else { prior_w[i] };
        dev += pw * crate::family::dev_resid_at(family, nb_theta, y[i], eta[i], prob[i]);
    }
    (dev, out_of_range)
}

/// The binomial deviance fold of [`family_pass`] (probit, cloglog, and
/// weighted logit; unweighted logit takes the fused kernel): `family::dev_resid`'s
/// `2[y·ln(y/μ) + (1−y)·ln((1−y)/(1−μ))]` with both logs taken as
/// `family::ln_ratio` takes them (mirrors it, change together), `ln_1p` of
/// `(y − μ)/μ` and of `−(y − μ)/(1 − μ)` unless the ratio is under ½, where it
/// is the difference of two logs. The `ln_1p`s are batched through
/// [`ln_pos_fill`] a chunk of rows at a time, as `ln(u)·r/(u − 1)` on the
/// rounded `u = 1 + r`, which is `ln_1p(r)` to the precision of `ln(u)`
/// (Goldberg 1991, Theorem 4), the NB fold's form above. A tail row
/// (`family::in_tail`) takes `family::dev_resid_at`'s η form, scalar, and every
/// row is folded in row order, so only the `ln`s' last bits move. A NaN μ is
/// caught here, as in the NB fold, since `ln_pos_fill` maps it to a finite
/// value.
fn binomial_dev_fold(family: Family, eta: &[f64], y: &[f64], prior_w: &[f64], prob: &[f64]) -> f64 {
    const CH: usize = 64;
    let n = y.len();
    let mut r1 = [0.0f64; CH];
    let mut r2 = [0.0f64; CH];
    let mut l1 = [0.0f64; CH];
    let mut l2 = [0.0f64; CH];
    let mut dev = 0.0;
    let mut nan_mu = false;
    let ln_1p = |r: f64, ln_u: f64| {
        let u = 1.0 + r;
        if u == 1.0 {
            r
        } else {
            ln_u * r / (u - 1.0)
        }
    };
    let mut start = 0;
    while start < n {
        let end = (start + CH).min(n);
        let len = end - start;
        for j in 0..len {
            let i = start + j;
            let mu = prob[i];
            nan_mu |= mu.is_nan();
            let d = y[i] - mu;
            r1[j] = d / mu;
            r2[j] = -d / (1.0 - mu);
            l1[j] = 1.0 + r1[j];
            l2[j] = 1.0 + r2[j];
        }
        ln_pos_fill(&mut l1[..len]);
        ln_pos_fill(&mut l2[..len]);
        for j in 0..len {
            let i = start + j;
            let pw = if prior_w.is_empty() { 1.0 } else { prior_w[i] };
            let (yi, mu) = (y[i], prob[i]);
            let di = if crate::family::in_tail(family, eta[i], mu) {
                crate::family::dev_resid_at(family, f64::NAN, yi, eta[i], mu)
            } else {
                let a = if yi > 0.0 {
                    yi * if yi >= 0.5 * mu {
                        ln_1p(r1[j], l1[j])
                    } else {
                        yi.ln() - mu.ln()
                    }
                } else {
                    0.0
                };
                let b = if yi < 1.0 {
                    let (yc, mc) = (1.0 - yi, 1.0 - mu);
                    yc * if yc >= 0.5 * mc {
                        ln_1p(r2[j], l2[j])
                    } else {
                        yc.ln() - mc.ln()
                    }
                } else {
                    0.0
                };
                2.0 * (a + b)
            };
            dev += pw * di;
        }
        start = end;
    }
    if nan_mu {
        f64::NAN
    } else {
        dev
    }
}

/// In-place `buf[i] = erfc(buf[i])` through the blend kernel — SIMD head +
/// [`scalar_erfc_blend`] tail. Test-only: the fit path reaches the blend through
/// the probit arm of [`family_pass`], where μ is already clamped to
/// `family::PROB_EPS` and so cannot expose the tail the ULP guard measures.
#[cfg(test)]
fn erfc_fill(buf: &mut [f64]) {
    struct Op<'a, const FUSED: bool> {
        buf: &'a mut [f64],
    }
    impl<const FUSED: bool> pulp::WithSimd for Op<'_, FUSED> {
        type Output = ();
        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) {
            let (head, tail) = S::as_mut_simd_f64s(self.buf);
            for v in head.iter_mut() {
                *v = simd_erfc::<S, FUSED>(simd, *v);
            }
            for v in tail.iter_mut() {
                *v = scalar_erfc_blend::<FUSED>(*v);
            }
        }
    }
    pulp::Arch::new().dispatch(Op::<{ FUSED_DEFAULT }> { buf });
}

struct FamilyMuWOp<'a, const FUSED: bool> {
    family: Family,
    nb_theta: f64,
    eta: &'a mut [f64],
    y: &'a [f64],
    prior_w: &'a [f64],
    prob: &'a mut [f64],
    w: &'a mut [f64],
    z: &'a mut [f64],
}

impl<const FUSED: bool> pulp::WithSimd for FamilyMuWOp<'_, FUSED> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let (eh, et) = S::as_mut_simd_f64s(self.eta);
        let (ph, pt) = S::as_mut_simd_f64s(self.prob);
        let (wh, wt) = S::as_mut_simd_f64s(self.w);
        let (zh, zt) = S::as_mut_simd_f64s(self.z);
        let (yh, yt) = S::as_simd_f64s(self.y);
        let (gh, gt) = S::as_simd_f64s(self.prior_w);
        let nb_theta = self.nb_theta;

        let one = simd.splat_f64s(1.0);
        let clampv = simd.splat_f64s(crate::glm::WEIGHT_CLAMP);

        // Each arm supplies a lane function `η_raw → (η_clamped, μ, W_raw, r)`;
        // the assembly below is common — the prior-weight multiply, the
        // `WEIGHT_CLAMP` floor, and the working response `z = η + r` (skipped
        // when `z` is empty, i.e. at the three PIRLS sites). The SIMD head and
        // the sub-lane scalar tail run the same expressions op-for-op.
        // The lane bodies are expanded TEXTUALLY, not passed as closures. A closure
        // here is not a style choice: the AVX intrinsics pulp calls are
        // `#[target_feature]` functions, which inline only into a caller that
        // carries the same feature. A closure boundary blocks that, and every
        // `_mm256_mul_pd`/`_mm256_fmadd_pd` degrades into a real call (measured
        // on a probit fit at 23.9 s against 2.05 s for the scalar path, with the
        // intrinsics showing up as their own symbols in `perf report`). Keep the
        // bodies inline.
        macro_rules! run_arm {
            (|$e:ident, $yi:ident| $simd_body:block, |$es:ident, $ys:ident| $scalar_body:block) => {{
                for i in 0..eh.len() {
                    let $e = eh[i];
                    let $yi = yh[i];
                    let (ec, mu, w_raw, r) = $simd_body;
                    eh[i] = ec;
                    ph[i] = mu;
                    let pw = if gh.is_empty() { one } else { gh[i] };
                    wh[i] = simd.max_f64s(simd.mul_f64s(pw, w_raw), clampv);
                    if let Some(slot) = zh.get_mut(i) {
                        *slot = simd.add_f64s(ec, r);
                    }
                }
                for i in 0..et.len() {
                    let $es = et[i];
                    let $ys = yt[i];
                    let (ec, mu, w_raw, r) = $scalar_body;
                    et[i] = ec;
                    pt[i] = mu;
                    let pw = if gt.is_empty() { 1.0 } else { gt[i] };
                    wt[i] = (pw * w_raw).max(crate::glm::WEIGHT_CLAMP);
                    if let Some(slot) = zt.get_mut(i) {
                        *slot = ec + r;
                    }
                }
            }};
        }

        match self.family {
            // μ = Φ(η), dμ/dη = φ(η); general Fisher weight (dμ/dη)²/V(μ). A
            // row whose μ lands on the lower `PROB_EPS` bound or within
            // `UPPER_TAIL_Q` of 1 is a tail row, refilled after the arm.
            Family::Binomial {
                link: BinomialLink::Probit,
            } => {
                let lo = simd.splat_f64s(crate::family::PROB_EPS);
                let hi = simd.splat_f64s(1.0 - crate::family::PROB_EPS);
                run_arm!(
                    |e, yi| {
                        // clamp_eta is the identity for both binomial links.
                        let (mu_raw, dmu) = simd_probit::<S, FUSED>(simd, e);
                        let mu = simd.min_f64s(simd.max_f64s(mu_raw, lo), hi);
                        let v = simd.mul_f64s(mu, simd.sub_f64s(one, mu));
                        let w_raw = simd.div_f64s(simd.mul_f64s(dmu, dmu), v);
                        let r = simd.div_f64s(simd.sub_f64s(yi, mu), dmu);
                        (e, mu, w_raw, r)
                    },
                    |e, yi| {
                        let (mu_raw, dmu) = scalar_probit::<FUSED>(e);
                        let mu =
                            mu_raw.clamp(crate::family::PROB_EPS, 1.0 - crate::family::PROB_EPS);
                        let v = mu * (1.0 - mu);
                        (e, mu, dmu * dmu / v, (yi - mu) / dmu)
                    }
                );
            }
            // μ = 1 − exp(−exp η), dμ/dη = exp(η)·exp(−exp η); general Fisher
            // weight (dμ/dη)²/V(μ). Two `exp`s, both reused: `t = exp η` is the
            // derivative's first factor and `s = exp(−t)` is 1−μ. η is clamped
            // at ±ETA_MAX so `t` stays finite, and `−t` is floored at
            // `EXP_ARG_FLOOR`, the owned `exp`'s domain edge: past it `s` is
            // below 1e-304, μ is on its `PROB_EPS` bound, and the row is a tail
            // row whose weight and residual are refilled after the arm, as is
            // every row with `s ≤ UPPER_TAIL_Q`, where `1 − μ` has lost digits.
            // μ = −expm1(−t), as in `family::link_inv`, by Kahan's identity on
            // the values in hand: `expm1(x) = (u − 1)·x / ln u` with `u` the
            // rounded `eˣ`, so μ = (1 − s)·t/(−ln s), and μ = t where `s`
            // rounds to 1 (Goldberg 1991, Theorem 4, as `ln_1p` below). `1 − s`
            // alone cancels at small μ (relative error about ε/μ). Below
            // s = ½ (μ above ½) `1 − s` is exact enough and is kept: there `−t`
            // can be floored, so `ln s` need not be `−t`.
            Family::Binomial {
                link: BinomialLink::Cloglog,
            } => {
                let elo = simd.splat_f64s(-crate::family::ETA_MAX);
                let ehi = simd.splat_f64s(crate::family::ETA_MAX);
                let lo = simd.splat_f64s(crate::family::PROB_EPS);
                let hi = simd.splat_f64s(1.0 - crate::family::PROB_EPS);
                let afl = simd.splat_f64s(EXP_ARG_FLOOR);
                let half = simd.splat_f64s(0.5);
                run_arm!(
                    |e, yi| {
                        let ec = simd.min_f64s(simd.max_f64s(e, elo), ehi);
                        let t = simd_exp_reduced::<S, FUSED>(simd, ec);
                        let s = simd_exp_reduced::<S, FUSED>(
                            simd,
                            simd.max_f64s(simd.neg_f64s(t), afl),
                        );
                        let one_s = simd.sub_f64s(one, s);
                        let kahan = simd.div_f64s(
                            simd.mul_f64s(one_s, t),
                            simd.neg_f64s(simd_ln_pos::<S, FUSED>(simd, s)),
                        );
                        let kahan = simd.select_f64s(simd.equal_f64s(s, one), t, kahan);
                        let raw = simd.select_f64s(simd.less_than_f64s(s, half), one_s, kahan);
                        let mu = simd.min_f64s(simd.max_f64s(raw, lo), hi);
                        let dmu = simd.mul_f64s(t, s);
                        let v = simd.mul_f64s(mu, simd.sub_f64s(one, mu));
                        let w_raw = simd.div_f64s(simd.mul_f64s(dmu, dmu), v);
                        (ec, mu, w_raw, simd.div_f64s(simd.sub_f64s(yi, mu), dmu))
                    },
                    |e, yi| {
                        let ec = e.clamp(-crate::family::ETA_MAX, crate::family::ETA_MAX);
                        let t = scalar_exp_reduced::<FUSED>(ec);
                        let s = scalar_exp_reduced::<FUSED>((-t).max(EXP_ARG_FLOOR));
                        let raw = if s < 0.5 {
                            1.0 - s
                        } else if s == 1.0 {
                            t
                        } else {
                            (1.0 - s) * t / -scalar_ln_pos::<FUSED>(s)
                        };
                        let mu = raw.clamp(crate::family::PROB_EPS, 1.0 - crate::family::PROB_EPS);
                        let dmu = t * s;
                        let v = mu * (1.0 - mu);
                        (ec, mu, dmu * dmu / v, (yi - mu) / dmu)
                    }
                );
            }
            // Weighted binomial logit — the canonical shortcut W_raw = V(μ),
            // matching `family::irls_weight_and_resid`. μ is unbounded, as on the
            // unweighted route; a row past `PROB_EPS` from 0 or within
            // `UPPER_TAIL_Q` of 1 is a tail row whose weight and residual
            // (`V` may round to 0 there) are refilled after the arm.
            // Unweighted Bernoulli logit never reaches here (`family_pass`
            // routes it to the fused `pw_and_log1pexp_sum` kernel).
            Family::Binomial {
                link: BinomialLink::Logit,
            } => {
                run_arm!(
                    |e, yi| {
                        let mu = simd_sigmoid::<S, FUSED>(simd, e);
                        let v = simd.mul_f64s(mu, simd.sub_f64s(one, mu));
                        (e, mu, v, simd.div_f64s(simd.sub_f64s(yi, mu), v))
                    },
                    |e, yi| {
                        let mu = scalar_sigmoid_owned::<FUSED>(e);
                        let v = mu * (1.0 - mu);
                        (e, mu, v, (yi - mu) / v)
                    }
                );
            }
            // Canonical Poisson-log: one `exp`, and W_raw = V(μ) = μ. No tail:
            // every term stays finite on |η| ≤ ETA_MAX.
            Family::Poisson { .. } => {
                let elo = simd.splat_f64s(-crate::family::ETA_MAX);
                let ehi = simd.splat_f64s(crate::family::ETA_MAX);
                run_arm!(
                    |e, yi| {
                        let ec = simd.min_f64s(simd.max_f64s(e, elo), ehi);
                        let mu = simd_exp_reduced::<S, FUSED>(simd, ec);
                        (ec, mu, mu, simd.div_f64s(simd.sub_f64s(yi, mu), mu))
                    },
                    |e, yi| {
                        let ec = e.clamp(-crate::family::ETA_MAX, crate::family::ETA_MAX);
                        let mu = scalar_exp_reduced::<FUSED>(ec);
                        (ec, mu, mu, (yi - mu) / mu)
                    }
                );
            }
            // Non-canonical log links: `exp(η)` computed once and reused for both
            // μ and dμ/dη — the duplicate `link_inv`/`mu_eta` call this kernel
            // exists to remove. V(μ) is μ² (Gamma) or μ + μ²/θ (NB); past
            // |η| = LOG_TAIL_ETA it nears overflow, and those tail rows are
            // refilled after the arm.
            Family::Gamma {
                link: GammaLink::Log,
            }
            | Family::NegativeBinomial { .. } => {
                let is_nb = matches!(self.family, Family::NegativeBinomial { .. });
                let elo = simd.splat_f64s(-crate::family::ETA_MAX);
                let ehi = simd.splat_f64s(crate::family::ETA_MAX);
                let th = simd.splat_f64s(nb_theta);
                run_arm!(
                    |e, yi| {
                        let ec = simd.min_f64s(simd.max_f64s(e, elo), ehi);
                        let ex = simd_exp_reduced::<S, FUSED>(simd, ec);
                        let mu = ex;
                        let msq = simd.mul_f64s(mu, mu);
                        let v = if is_nb {
                            simd.add_f64s(mu, simd.div_f64s(msq, th))
                        } else {
                            msq
                        };
                        let w_raw = simd.div_f64s(simd.mul_f64s(ex, ex), v);
                        (ec, mu, w_raw, simd.div_f64s(simd.sub_f64s(yi, mu), ex))
                    },
                    |e, yi| {
                        let ec = e.clamp(-crate::family::ETA_MAX, crate::family::ETA_MAX);
                        let ex = scalar_exp_reduced::<FUSED>(ec);
                        let mu = ex;
                        let v = if is_nb {
                            mu + mu * mu / nb_theta
                        } else {
                            mu * mu
                        };
                        (ec, mu, ex * ex / v, (yi - mu) / ex)
                    }
                );
            }
            // Gamma inverse link: no transcendental. Its `η ≤ 0` rows, where
            // μ = 1/η has no value, are flagged by `family_pass`'s
            // `out_of_range` scan.
            Family::Gamma {
                link: GammaLink::Inverse,
            } => {
                let elo = simd.splat_f64s(crate::family::INV_ETA_MIN);
                let ehi = simd.splat_f64s(crate::family::INV_ETA_MAX);
                run_arm!(
                    |e, yi| {
                        let ec = simd.min_f64s(simd.max_f64s(e, elo), ehi);
                        let mu = simd.div_f64s(one, ec);
                        let dmu = simd.neg_f64s(simd.mul_f64s(mu, mu));
                        let v = simd.mul_f64s(mu, mu);
                        let w_raw = simd.div_f64s(simd.mul_f64s(dmu, dmu), v);
                        (ec, mu, w_raw, simd.div_f64s(simd.sub_f64s(yi, mu), dmu))
                    },
                    |e, yi| {
                        let ec = e.clamp(crate::family::INV_ETA_MIN, crate::family::INV_ETA_MAX);
                        let mu = 1.0 / ec;
                        let dmu = -(mu * mu);
                        let v = mu * mu;
                        (ec, mu, dmu * dmu / v, (yi - mu) / dmu)
                    }
                );
            }
            // IG log link: `exp(η)` once, reused for μ and dμ/dη. V(μ) = μ³, so
            // the general Fisher weight is exp(η)²/μ³; tail rows (|η| past
            // LOG_TAIL_ETA) are refilled after the arm.
            Family::InverseGaussian {
                link: InverseGaussianLink::Log,
            } => {
                let elo = simd.splat_f64s(-crate::family::ETA_MAX);
                let ehi = simd.splat_f64s(crate::family::ETA_MAX);
                run_arm!(
                    |e, yi| {
                        let ec = simd.min_f64s(simd.max_f64s(e, elo), ehi);
                        let ex = simd_exp_reduced::<S, FUSED>(simd, ec);
                        let mu = ex;
                        let v = simd.mul_f64s(simd.mul_f64s(mu, mu), mu);
                        let w_raw = simd.div_f64s(simd.mul_f64s(ex, ex), v);
                        (ec, mu, w_raw, simd.div_f64s(simd.sub_f64s(yi, mu), ex))
                    },
                    |e, yi| {
                        let ec = e.clamp(-crate::family::ETA_MAX, crate::family::ETA_MAX);
                        let ex = scalar_exp_reduced::<FUSED>(ec);
                        let mu = ex;
                        let v = mu * mu * mu;
                        (ec, mu, ex * ex / v, (yi - mu) / ex)
                    }
                );
            }
            // IG 1/μ² link: μ = η^(−1/2), dμ/dη = −μ³/2, V = μ³ ⇒ W_raw = μ³/4.
            // Its `η ≤ 0` rows are flagged by `out_of_range`, as on the
            // Gamma-inverse arm above. `sqrt` is IEEE-exact on both paths, so
            // head and tail agree to the bit.
            Family::InverseGaussian {
                link: InverseGaussianLink::InverseSquared,
            } => {
                let elo = simd.splat_f64s(crate::family::INV_ETA_MIN);
                let ehi = simd.splat_f64s(crate::family::INV_ETA_MAX);
                let half = simd.splat_f64s(0.5);
                run_arm!(
                    |e, yi| {
                        let ec = simd.min_f64s(simd.max_f64s(e, elo), ehi);
                        let mu = simd.div_f64s(one, simd.sqrt_f64s(ec));
                        let mu3 = simd.mul_f64s(simd.mul_f64s(mu, mu), mu);
                        let dmu = simd.neg_f64s(simd.mul_f64s(half, mu3));
                        let w_raw = simd.div_f64s(simd.mul_f64s(dmu, dmu), mu3);
                        (ec, mu, w_raw, simd.div_f64s(simd.sub_f64s(yi, mu), dmu))
                    },
                    |e, yi| {
                        let ec = e.clamp(crate::family::INV_ETA_MIN, crate::family::INV_ETA_MAX);
                        let mu = 1.0 / ec.sqrt();
                        let mu3 = mu * mu * mu;
                        let dmu = -0.5 * mu3;
                        let w_raw = dmu * dmu / mu3;
                        (ec, mu, w_raw, (yi - mu) / dmu)
                    }
                );
            }
            Family::Gaussian => unreachable!("Gaussian is handled before dispatch"),
        }
    }
}

#[cfg(test)]
#[path = "simd_transcendental_tests.rs"]
mod tests;
