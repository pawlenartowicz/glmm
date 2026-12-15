//! Tier 2 support: golden schema, `validation/grid/tol.R` mirror, and the generic driver
//! that refits a golden from its own recorded `r_formula`.
//!
//! Tier 2 is the cross-engine tier — it checks the crate against the frozen
//! lme4 / MASS / GLMMadaptive results in `validation/goldens/`. Each check takes
//! the band of its class ([`class`]): β in units of glmm's SE, quantities with
//! no SE relative, deviances one-sided; derived quantities carry their inputs'
//! bands ([`tol`]). A difference beyond its band is a flag to investigate.
//!
//! This is a REFERENCE CHECK, not a pass/fail gate: a difference past its band
//! passes when `validation/grid/divergences.json` documents it, and fails otherwise —
//! see the [`divergence`] module for the registry and the rules that keep it from
//! decaying into a blanket exemption.
//!
//! Jin, S. & Andersson, B. (2020). A note on the accuracy of adaptive
//! Gauss–Hermite quadrature. *Biometrika* 107(3), 737–744.

use glmm::formula::{lower, Column, Lowered, Table};
use glmm::{
    BinomialLink, Family, Fit, FitOptions, GammaLink, InverseGaussianLink, NegBinomialLink,
    PoissonLink, WaldSe, WeightPower,
};
use serde::Deserialize;
use serde_json::Value;

// The inference reference reader (`src/inference/test_refs.rs`, included). Each
// test crate that declares this module uses only part of it.
#[allow(dead_code)]
pub mod inference;

// The class bands and helpers, std only so other test crates include them by
// `#[path]`.
#[allow(dead_code)]
pub mod class;

// ── Tolerances — mirrors `validation/grid/tol.R`, change together ────────────────
//
// `grid/tol.R` owns the values; the class constants live in [`class`]. Each band
// below is its class band or a composition of class bands carried through the
// quantity's formula, with the derivation beside it.
pub mod tol {
    use super::class::{LR_ABS, NO_SE_REL, SE_FRAC};

    /// RE std-devs, SEs and σ̂: SEARCH with no SE (`stddev_rel`, `se_rel`,
    /// `se_hessian_rel`).
    pub const STDDEV_REL: f64 = NO_SE_REL;
    pub const SE_REL: f64 = NO_SE_REL;
    /// `use.hessian=TRUE` GLMM SEs. `tolPwrss = 1e-13`, applied per golden by
    /// `validation/tools/goldens_agq.R` (see `tests/fixtures/gen_glmm_hessian_vcov.R`),
    /// keeps the frozen oracle free of lme4's lagged-`ldL2` `tolPwrss` artifact.
    pub const SE_HESSIAN_REL: f64 = NO_SE_REL;
    // No band for lme4's SE-of-RE-stddev: no golden at the top of `validation/goldens/`
    // carries a `stddev_se` field, and the only frozen copies of that quantity sit in
    // the weights-tier references under `validation/goldens/weights/`, which no
    // assertion here compares. Naming an unused constant would imply a claim Tier 2
    // does not make.

    // Vector-RE AGQ rungs vs GLMMadaptive at the same k: another quadrature
    // of the same model, so each band is the class band plus the two
    // k-truncation errors ([`agq_bands`]). GLMMadaptive's is the reference's
    // own error: max |q_k − q_25| over the goldens at that k, relative
    // (absolute on correlations), from
    // `validation/tools/prep/glmmadaptive_k_truncation.R`. The k = 7 values
    // are mirrored in `validation/grid/tol.R` (`agq_*`); change together.
    pub const GA_K7_BETA_REL: f64 = 0.0010023047249049135;
    pub const GA_K7_SE_HESSIAN_REL: f64 = 0.01170192247800572;
    pub const GA_K7_STDDEV_REL: f64 = 0.0005868160064159473;
    pub const GA_K7_CORR_ABS: f64 = 0.001266195925029981;
    pub const GA_K11_BETA_REL: f64 = 5.662125865131088e-05;
    pub const GA_K11_SE_HESSIAN_REL: f64 = 0.0006317847736768867;
    pub const GA_K11_STDDEV_REL: f64 = 3.57137158413909e-05;
    pub const GA_K11_CORR_ABS: f64 = 7.347963016181985e-05;

    /// The bands of a vector-RE AGQ golden at `k` nodes per dimension, as (β,
    /// `se_hessian`, std-dev, correlation): the class band (`NO_SE_REL`, the
    /// correlation's absolute) plus the two engines' k-truncation errors. glmm
    /// runs the same adaptive Gauss–Hermite rule at the same k on the same
    /// clusters, so its truncation is taken to be GLMMadaptive's measured one:
    /// `NO_SE_REL + 2·GA_k`. A fixed band: it does not grow when glmm's own k
    /// drops.
    pub fn agq_bands(k: u8) -> [f64; 4] {
        let ga = match k {
            7 => [
                GA_K7_BETA_REL,
                GA_K7_SE_HESSIAN_REL,
                GA_K7_STDDEV_REL,
                GA_K7_CORR_ABS,
            ],
            11 => [
                GA_K11_BETA_REL,
                GA_K11_SE_HESSIAN_REL,
                GA_K11_STDDEV_REL,
                GA_K11_CORR_ABS,
            ],
            _ => panic!("no GLMMadaptive truncation measured at k = {k}"),
        };
        ga.map(|g| NO_SE_REL + 2.0 * g)
    }

    // Inference: mirrors `TOL_INFERENCE` in `grid/tol.R`. A band read by an
    // integration gate gets its constant here; one read by an in-crate test sits
    // beside that test. Change together.
    /// Gate 1 end to end: the per-coefficient Satterthwaite df at glmm's own
    /// theta-hat against lmerTest's, SEARCH with no SE (`df_e2e_rel`).
    #[allow(dead_code)] // read by tests/inference_oracle.rs and tests/formula_anova.rs only
    pub const DF_E2E_REL: f64 = NO_SE_REL;
    /// A bound of a t interval `β̂ ± q·SE` against another engine's, in units of
    /// its width `2q·SE`: `Δβ̂/(2q·SE) + ΔSE/(2SE) + Δq/(2q)` is at most
    /// `SE_FRAC/(2·1.96) + NO_SE_REL/2 + NO_SE_REL/2` (q ≥ 1.96, and
    /// `|d ln q / d ln df| ≤ 1` at the df gated), 3.6e-3, rounded up
    /// (`confint_rel`).
    #[allow(dead_code)] // read by tests/inference_oracle.rs and tests/formula_anova.rs only
    pub const CONFINT_REL: f64 = 5e-3;
    /// A two-fit comparison's likelihood-ratio statistic, absolute: the sum of
    /// the two deviances' bands (`lrt_abs`; `assert_lr_close` in
    /// `src/fit/common_tests.rs`).
    #[allow(dead_code)] // read by tests/inference_oracle.rs only
    pub const LRT_ABS: f64 = LR_ABS;
    /// A likelihood-ratio p-value, relative: `LRT_ABS` carried through the
    /// reference's tail, `|d ln p| = h·dT` with `h = −d ln p / dT` at most 0.848
    /// over the gated rows (`tol.R` `lr_p_rel` reads it off the frozen
    /// statistics): 1.7e-4, rounded up (`lr_p_rel`).
    #[allow(dead_code)] // read by tests/inference_oracle.rs only
    pub const LR_P_REL: f64 = 2e-4;
    /// A per-term likelihood-ratio row's p-value against the frozen
    /// `lrt_terms` tables, relative: `LRT_ABS` through the steep tail of their
    /// near-zero 1-df statistics, `h` at most 7.046: 1.41e-3, rounded up
    /// (`lt_lr_p_rel`).
    #[allow(dead_code)] // read by tests/inference_oracle.rs only
    pub const LT_LR_P_REL: f64 = 2e-3;
    /// car's frozen GLMM Wald χ² rows (`anova_car_glmm_sim_factorial_bern`)
    /// come from lme4's default optimizer, which stops short of its tight
    /// optimum: the reference's own error, relative on χ², the largest row of
    /// `validation/tools/prep/car_glmm_wald_reference_error.R` (Type II g:h).
    #[allow(dead_code)] // read by tests/inference_oracle.rs only
    pub const CAR_GLMM_WALD_REL: f64 = 0.000920705920208098;
    /// `term_tests` rounds a Type III hypothesis matrix as lmerTest does,
    /// with R's `zapsmall`: each entry to `getOption("digits")` = 7
    /// significant digits of the largest one (R `?zapsmall`), at most 5e-7 of
    /// it. car's contr.sum Type III matrix is not rounded, so against car a
    /// statistic quadratic in that matrix carries `2·ZAPSMALL_REL` beside
    /// the EXACT band.
    #[allow(dead_code)] // read by tests/inference_oracle.rs and tests/formula_anova.rs only
    pub const ZAPSMALL_REL: f64 = 5e-7;
    /// R's `qtukey` "will be accurate to the 4th decimal place" (R `?qtukey`):
    /// the reference's own error on the studentized-range quantile, absolute.
    #[allow(dead_code)] // read by tests/inference_oracle.rs and tests/formula_anova.rs only
    pub const QTUKEY_ABS: f64 = 5e-5;
    /// R's `ptukey` error, 1e-5 relative where it agrees with commonstats'
    /// `StudentizedRange` (df infinite or 30 ≤ df ≤ 25000, both tails at least
    /// 1e-3; that type's doc comment measured it): the reference's own error.
    #[allow(dead_code)] // read by tests/inference_oracle.rs only
    pub const PTUKEY_REL: f64 = 1e-5;

    /// The reference distribution of a test statistic.
    #[allow(dead_code)]
    #[derive(Clone, Copy)]
    pub enum Tail {
        /// F on `q` numerator df and the row's denominator df (infinite: χ²_q / q).
        F { q: f64 },
        /// χ² on `q` df.
        ChiSq { q: f64 },
        /// Two-sided t on the row's df (infinite: the normal).
        T,
    }

    /// The upper-tail p-value of `stat` under `tail` on denominator df `nu`.
    #[allow(dead_code)]
    pub fn tail_p(tail: Tail, stat: f64, nu: f64) -> f64 {
        use commonstats::dist::{ChiSquared, ContinuousCdf, FisherF, Normal, StudentT};
        let sf = match tail {
            Tail::F { q } if nu.is_infinite() => ChiSquared::new(q).map(|d| d.sf(q * stat)),
            Tail::F { q } => FisherF::new(q, nu).map(|d| d.sf(stat)),
            Tail::ChiSq { q } => ChiSquared::new(q).map(|d| d.sf(stat)),
            Tail::T if nu.is_infinite() => Normal::new(0.0, 1.0).map(|d| 2.0 * d.sf(stat.abs())),
            Tail::T => StudentT::new(nu).map(|d| 2.0 * d.sf(stat.abs())),
        };
        sf.expect("a valid reference distribution").min(1.0)
    }

    /// A Wald statistic built from β̂ and its covariance, compared with
    /// another engine's, on the scale `r = √(q·F)` (`√χ²` for a χ²
    /// on `q` df): each of its `q` whitened contrasts moves by at most
    /// `SE_FRAC` (β̂ within `SE_FRAC` of its SE), so `Δr ≤ SE_FRAC·√q`, and an
    /// SE scale error `se_band` moves `r` by `se_band·r`. Returns the
    /// statistic's interval around the reference `stat`.
    #[allow(dead_code)]
    pub fn wald_interval(tail: Tail, stat: f64, se_band: f64) -> (f64, f64) {
        let (q, to_r) = match tail {
            Tail::F { q } => (q, q),
            Tail::ChiSq { q } => (q, 1.0),
            Tail::T => (1.0, 1.0),
        };
        let r = (to_r * stat).sqrt();
        let dr = SE_FRAC * q.sqrt() + se_band * r;
        ((r - dr).max(0.0).powi(2) / to_r, (r + dr).powi(2) / to_r)
    }

    /// The interval of `rel` relative around the reference `stat`.
    #[allow(dead_code)]
    pub fn rel_interval(stat: f64, rel: f64) -> (f64, f64) {
        (stat - rel * stat.abs(), stat + rel * stat.abs())
    }

    /// The p-value band of a row against another engine's: the tail over the statistic's
    /// interval and the denominator df's, at its four corners, so the carry
    /// through the tail is exact, not linearized.
    #[allow(dead_code)]
    pub fn p_interval(tail: Tail, stat: (f64, f64), nu: (f64, f64)) -> (f64, f64) {
        let p = [
            tail_p(tail, stat.0, nu.0),
            tail_p(tail, stat.0, nu.1),
            tail_p(tail, stat.1, nu.0),
            tail_p(tail, stat.1, nu.1),
        ];
        (
            p.iter().copied().fold(f64::INFINITY, f64::min),
            p.iter().copied().fold(0.0, f64::max),
        )
    }

    /// The band of a Tukey-adjusted p-value of a pairwise row among `k`
    /// levels: the studentized range's tail at `q = √2·|t|` over the row's
    /// `|t|` and df intervals, at the four corners, widened by
    /// [`PTUKEY_REL`], the reference's own error.
    #[allow(dead_code)] // read by tests/inference_oracle.rs only
    pub fn tukey_p_interval(k: f64, abs_t: (f64, f64), nu: (f64, f64)) -> (f64, f64) {
        use commonstats::dist::{ContinuousCdf, StudentizedRange};
        let p = |t: f64, nu: f64| {
            StudentizedRange::new(k, nu)
                .map(|d| d.sf(std::f64::consts::SQRT_2 * t))
                .expect("a valid studentized range")
        };
        let c = [
            p(abs_t.0, nu.0),
            p(abs_t.0, nu.1),
            p(abs_t.1, nu.0),
            p(abs_t.1, nu.1),
        ];
        let lo = c.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = c.iter().copied().fold(0.0, f64::max);
        (lo * (1.0 - PTUKEY_REL), hi * (1.0 + PTUKEY_REL))
    }

    /// A denominator df's interval at `DF_E2E_REL` (infinite stays infinite).
    #[allow(dead_code)]
    pub fn df_interval(nu: f64) -> (f64, f64) {
        (nu * (1.0 - DF_E2E_REL), nu * (1.0 + DF_E2E_REL))
    }

    /// The half-width of `band` on `got`'s side of `want`: a check of `got`
    /// against `want` reads `|got − want|` in these units within 1.
    #[allow(dead_code)]
    pub fn side(got: f64, want: f64, band: (f64, f64)) -> f64 {
        if got == want {
            // Equal values pass whatever the width, a capped p of 1 included.
            1.0
        } else if got > want {
            band.1 - want
        } else {
            want - band.0
        }
    }

    /// Marginal and conditional R² and the adjusted and unadjusted ICC against
    /// another engine's, relative. Each is a ratio `N/D` of sums of three
    /// variances `v_k`, and `d ln(N/D) = Σ_k c_k d ln v_k` with every
    /// `|c_k| ≤ 1`, so its error is at most the sum of the three: the random
    /// and residual variances, each twice `STDDEV_REL`, and the fixed
    /// variance `var(Xβ̂)`, which moves by at most `2·Σⱼ |Δβ̂ⱼ|·sd(xⱼ)/sd(Xβ̂)`
    /// with `|Δβ̂ⱼ| ≤ SE_FRAC·SEⱼ`; rounded up. `x` is the row-major `n × p`
    /// design of glmm's fit, `beta` and `se` its estimates. The band leaves out
    /// one term: on a log or logit link `r2_nakagawa`'s distribution-specific
    /// variance is a function of β̂₀, so it moves with β̂₀ as well.
    #[allow(dead_code)] // read by tests/inference_oracle.rs and tests/formula_anova.rs only
    pub fn r2_icc_band(x: &[f64], n: usize, beta: &[f64], se: &[f64]) -> f64 {
        let p = beta.len();
        let sd = |v: &dyn Fn(usize) -> f64| {
            let mean = (0..n).map(v).sum::<f64>() / n as f64;
            ((0..n).map(|i| (v(i) - mean).powi(2)).sum::<f64>() / n as f64).sqrt()
        };
        let fixed = sd(&|i| (0..p).map(|j| x[i * p + j] * beta[j]).sum());
        let moved: f64 = (0..p).map(|j| se[j] * sd(&|i| x[i * p + j])).sum();
        super::class::round_up_125(2.0 * SE_FRAC * moved / fixed + 4.0 * STDDEV_REL)
    }

    /// A bound of a profile-likelihood interval against lme4's
    /// `confint(method = "profile")`, in units of lme4's interval width: the
    /// std-dev band, since a bound is a point of the deviance surface located
    /// as the estimate is (`profile_ci_rel`).
    #[allow(dead_code)] // read by tests/inference_oracle.rs and tests/formula_anova.rs only
    pub const PROFILE_CI_REL: f64 = STDDEV_REL;
    /// A pairwise contrast's `t = est/SE` against emmeans', in units of
    /// `max(1, |t|)`: `Δt ≤ SE_FRAC + |t|·ΔSE/SE`, with the SE band `se_band`
    /// of the row.
    #[allow(dead_code)] // read by tests/inference_oracle.rs and tests/formula_anova.rs only
    pub const fn t_rel(se_band: f64) -> f64 {
        SE_FRAC + se_band
    }
}

// ── Golden schema ────────────────────────────────────────────────────────────
//
// One struct covering all eight shapes in the corpus; absent fields land as
// `None`. `deny_unknown_fields` is deliberately NOT used — every golden carries
// top-level metadata no assertion reads, and rejecting unknown fields is a
// different claim from "the reader covers what the golden carries". That claim
// is made by `golden_fields_are_all_asserted` instead.

#[derive(Deserialize)]
pub struct Golden {
    pub name: String,
    pub engine: String,
    pub kind: String,
    pub data: String,
    /// Absolute path of the JSON this was read from, so the field-coverage test
    /// can re-open it. Set by the loader, never deserialized.
    #[serde(skip)]
    pub source: String,
    /// Absolute path of the dataset CSV. `None` means the `sim_`-prefix directory
    /// convention `csv_for` implements; the weights tier's names don't carry that
    /// prefix, so its loader sets this explicitly rather than teaching `csv_for` a
    /// second convention.
    #[serde(skip)]
    pub csv: Option<String>,
    /// Column holding per-row prior weights. Comes from the manifest entry's
    /// `weights_col`, not from the frozen result — the reference records what it
    /// estimated, not how the harness fed it.
    #[serde(skip)]
    pub weights_col: Option<String>,
    /// Columns holding the survey weights, one per level, lowest first, from
    /// the manifest entry's `survey_weights` (the survey tier), fed to
    /// [`glmm::Data::survey_weights`].
    #[serde(skip)]
    pub survey_cols: Option<Vec<String>>,
    /// From the weights tier (rungs 29-43), whose references
    /// (`tools/goldens_weights.R`) write a different field set for fixed-only
    /// non-Gaussian fits than `goldens_agq.R` does. Read by `shape_of` and
    /// `objective_differs`.
    #[serde(skip)]
    pub weights_suite: bool,
    /// The manifest entry's `reml`: `Some(false)` for an ML fit of a Gaussian
    /// mixed model, `None` for the default. Not in the frozen result, like
    /// `weights_col`.
    #[serde(skip)]
    pub reml: Option<bool>,
    /// The manifest entry's `glmm_formula`: the model of `r_formula` in a
    /// spelling glmm's formula door accepts, where the R spelling is one it
    /// refuses. `None` on almost every entry: glmm refits `r_formula`.
    #[serde(skip)]
    pub glmm_formula: Option<String>,
    pub family: String,
    /// `jsonlite` writes R's `NULL` link (the Gaussian LMM rungs, where `lmer`
    /// takes no family object) as `{}`, not as a string — so this stays a raw
    /// `Value` and `family_of` narrows it.
    #[serde(default)]
    pub link: Value,
    #[serde(default = "one")]
    pub nagq: u8,
    pub r_formula: String,
    pub converged: bool,
    pub singular: bool,
    pub coef_names: Vec<String>,
    pub estimates: Est,
}

fn one() -> u8 {
    1
}

#[derive(Deserialize)]
pub struct Est {
    /// `None` at a coefficient the reference DROPPED as aliased — R writes `NA`,
    /// which `jsonlite` emits as `null`. glmm instead reports NaN and flags
    /// `aliased[j]`, a deliberate divergence, so these slots are asserted as
    /// divergences rather than parsed away.
    pub beta: Vec<Option<f64>>,
    /// LMM / plain-GLM standard errors.
    #[serde(default)]
    pub se: Option<Vec<Option<f64>>>,
    /// GLMM SE keeping the θ–β coupling (glmer `use.hessian=TRUE`) — the method
    /// glmm's default `WaldSe::Hessian` matches.
    #[serde(default)]
    pub se_hessian: Option<Vec<Option<f64>>>,
    /// GLMM SE conditional on θ̂ (Schur complement, glmer `use.hessian=FALSE`).
    #[serde(default)]
    pub se_rx: Option<Vec<Option<f64>>>,
    #[serde(default)]
    pub sigma: Option<f64>,
    #[serde(default)]
    pub loglik: Option<f64>,
    #[serde(default)]
    pub dispersion: Option<f64>,
    #[serde(default)]
    pub theta: Option<f64>,
    #[serde(default)]
    pub varcomp: Option<Vec<Vc>>,
}

#[derive(Deserialize)]
pub struct Vc {
    pub group: String,
    pub terms: Vec<String>,
    pub stddev: Vec<f64>,
    #[serde(default)]
    pub corr: Option<Vec<Vec<f64>>>,
}

impl Est {
    /// The golden's variance block for grouping `name`.
    ///
    /// Never index `varcomp` positionally across more than one block: glmm emits
    /// declaration order, lme4's `VarCorr` descending level count, and
    /// `pastes_lmm` is the fixture where the two disagree.
    pub fn block(&self, name: &str) -> &Vc {
        self.varcomp
            .as_ref()
            .expect("golden has no varcomp")
            .iter()
            .find(|b| b.group == name)
            .unwrap_or_else(|| panic!("golden has no varcomp block named {name}"))
    }
}

/// Read and parse a single golden by name, setting `source` the same way
/// `m3_corpus`/`weights_corpus` do. For tests that need one named golden rather
/// than the whole corpus (the twin check in
/// `objective_differs_matches_the_pinned_goldens`) — the multi-golden
/// readers stay in `validation_oracle.rs` since they also carry manifest/factor
/// logic this single-file read has no use for.
pub fn load_golden(name: &str) -> Golden {
    let path = format!(
        "{}/../validation/goldens/{name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut golden: Golden = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{name}: {e}"));
    golden.source = path;
    golden
}

// ── Comparison helpers ───────────────────────────────────────────────────────

/// Coordinates both engines put at zero, below which a relative difference has
/// no answer to give: glmm pins to a hard 0.0 while an oracle stops on its own
/// residue, and `|x-y| / max(|x|,|y|)` reads exactly 1.0 however small that
/// residue gets. Mirrors `TOL$near_zero_abs` in `validation/grid/tol.R`, which
/// carries the measurement it was sized from — change together.
const NEAR_ZERO_ABS: f64 = 1e-3;

/// Relative difference against the larger magnitude, matching `grid/tol.R::rel_max`
/// (`|x-y| / max(|x|,|y|,1e-12)`, exempting coordinates under `NEAR_ZERO_ABS`)
/// so a Rust failure and an R failure mean the same thing on the same pair.
/// A NaN on either side gives NaN, which no band passes (`f64::max` would drop
/// it and let the near-zero exemption return 0).
fn rel(got: f64, want: f64) -> f64 {
    if got.is_nan() || want.is_nan() {
        return f64::NAN;
    }
    let scale = got.abs().max(want.abs()).max(1e-12);
    if scale <= NEAR_ZERO_ABS {
        return 0.0;
    }
    (got - want).abs() / scale
}

/// The one place an over-band cross-engine comparison is adjudicated.
///
/// Implements the reference-check rule stated in the module header — not
/// restated here, so the two cannot drift. What is specific to this function:
/// a documented match is recorded so the corpus driver can print it and prove
/// the registry is not stale, and everything else keeps its teeth — no entry, or
/// a difference past the entry's own recorded `max_rel`, still panics here.
///
/// `ctx` is `"<dataset>: <quantity>"` (with an optional `[i]` index suffix),
/// which is the key `grid/divergences.json` is written against.
#[track_caller]
fn adjudicate(observed: f64, band: f64, class: &str, ctx: &str, detail: &dyn Fn() -> String) {
    if observed <= band {
        class::watch(class, observed / band);
        return;
    }
    // A documented divergence prints no watch line: its registry entry bounds it.
    match divergence::registry().covers(ctx, observed) {
        divergence::Coverage::Documented => {}
        divergence::Coverage::Exceeded { id, max_rel } => panic!(
            "{}\n  documented divergence `{id}` covers only {max_rel:.1e} — this one grew",
            detail()
        ),
        divergence::Coverage::NotDocumented => panic!("{}", detail()),
    }
}

/// `got` against an external engine's `want`, relative, within `band`: a
/// quantity with no SE of its own, or one carrying such bands.
#[track_caller]
pub fn assert_rel(got: f64, want: f64, band: f64, ctx: &str) {
    let r = rel(got, want);
    adjudicate(r, band, "SEARCH_NO_SE", ctx, &|| {
        format!("{ctx}: glmm={got} oracle={want} (rel {r:.3e} > {band:.0e})")
    });
}

/// `|got − want|` in units of `scale` (positive), within `band`, printed in
/// the watch report under `class`.
#[track_caller]
pub fn assert_rel_to(got: f64, want: f64, scale: f64, band: f64, class: &str, ctx: &str) {
    let d = (got - want).abs() / scale;
    adjudicate(d, band, class, ctx, &|| {
        format!("{ctx}: glmm={got} oracle={want} (|diff| / {scale} = {d:.3e} > {band:.0e})")
    });
}

/// `got` against an external engine's `want` within an absolute `band`, for
/// a quantity on a fixed scale that can sit near 0 (a correlation).
#[track_caller]
pub fn assert_abs(got: f64, want: f64, band: f64, ctx: &str) {
    let d = (got - want).abs();
    adjudicate(d, band, "SEARCH_NO_SE", ctx, &|| {
        format!("{ctx}: glmm={got} oracle={want} (abs {d:.3e} > {band:.0e})")
    });
}

// ── documented-divergence registry ───────────────────────────────────────────

/// Reader for `validation/grid/divergences.json`, the registry this tier and
/// `validation/grid/compare.R` share. The reference-check rule it serves is stated
/// in the module header.
///
/// The registry is deliberately hostile to rot — [`Registry::fired`]
/// records every match so the corpus driver can assert that each entry scoped to
/// this tier actually fired, which is what stops a fixed divergence from leaving
/// a standing exemption behind.
pub mod divergence {
    use serde::Deserialize;
    use std::collections::BTreeSet;
    use std::sync::{Mutex, OnceLock};

    #[derive(Deserialize)]
    pub struct Entry {
        pub id: String,
        /// The fixture an entry is about: an accuracy-grid cell id, or a golden's
        /// `name` for an entry scoped to this tier. One field, two naming schemes,
        /// so an entry covering both consumers only works where the two coincide.
        pub cell: String,
        pub comparison: Vec<String>,
        pub quantities: Vec<String>,
        /// The largest difference covered, per quantity, in the unit its
        /// consumer compares that quantity in.
        pub max_rel: std::collections::BTreeMap<String, f64>,
        pub direction: String,
        pub summary: String,
    }

    #[derive(Deserialize)]
    struct File {
        entries: Vec<Entry>,
    }

    pub enum Coverage {
        /// An entry covers this comparison at this magnitude.
        Documented,
        /// An entry covers the comparison, but the difference outgrew it.
        Exceeded { id: String, max_rel: f64 },
        /// Nothing covers it — the caller must fail.
        NotDocumented,
    }

    pub struct Registry {
        entries: Vec<Entry>,
        /// `(entry id, quantity)` pairs matched so far.
        fired: Mutex<BTreeSet<(String, String)>>,
    }

    /// This tier's name in an entry's `comparison` list.
    const SCOPE: &str = "oracle-tier";

    impl Registry {
        /// A registry over `entries`, with nothing fired yet.
        pub fn new(entries: Vec<Entry>) -> Registry {
            Registry {
                entries,
                fired: Mutex::new(BTreeSet::new()),
            }
        }

        /// Adjudicate one over-band comparison. `ctx` is `"<fixture>: <quantity>"`,
        /// optionally with an `[i]` coefficient-index suffix, as every assertion in
        /// this module formats it.
        pub fn covers(&self, ctx: &str, observed: f64) -> Coverage {
            // A NaN difference means the comparison itself broke: no entry
            // documents it and none fires (as `grid/compare.R::div_mark`).
            if observed.is_nan() {
                return Coverage::NotDocumented;
            }
            let Some((fixture, rest)) = ctx.split_once(": ") else {
                return Coverage::NotDocumented;
            };
            // `"beta[0]"` and `"beta"` are the same quantity to the registry: an
            // entry names the quantity, never which coordinate of it moved.
            let quantity = rest.split('[').next().unwrap_or(rest).trim();
            let Some(e) = self.entries.iter().find(|e| {
                e.cell == fixture
                    && e.quantities.iter().any(|q| q == quantity)
                    && e.comparison.iter().any(|c| c == SCOPE)
            }) else {
                return Coverage::NotDocumented;
            };
            let max_rel = *e
                .max_rel
                .get(quantity)
                .unwrap_or_else(|| panic!("divergence entry {}: no max_rel for {quantity}", e.id));
            if observed > max_rel {
                return Coverage::Exceeded {
                    id: e.id.clone(),
                    max_rel,
                };
            }
            self.fired
                .lock()
                .expect("divergence registry mutex")
                .insert((e.id.clone(), quantity.to_string()));
            Coverage::Documented
        }

        /// Ids of the entries whose every quantity matched so far. An entry
        /// with one quantity still firing and another back inside its band is
        /// left out, so the stale checks catch the dead quantity (as
        /// `grid/compare.R` tracks firing per id and quantity).
        pub fn fired(&self) -> BTreeSet<String> {
            let pairs = self.fired.lock().expect("divergence registry mutex");
            self.entries
                .iter()
                .filter(|e| {
                    e.quantities
                        .iter()
                        .all(|q| pairs.contains(&(e.id.clone(), q.clone())))
                })
                .map(|e| e.id.clone())
                .collect()
        }

        /// Entries scoped to this tier, in file order.
        pub fn scoped(&self) -> impl Iterator<Item = &Entry> {
            self.entries
                .iter()
                .filter(|e| e.comparison.iter().any(|c| c == SCOPE))
        }
    }

    pub fn registry() -> &'static Registry {
        static REG: OnceLock<Registry> = OnceLock::new();
        REG.get_or_init(|| {
            let path = format!(
                "{}/../validation/grid/divergences.json",
                env!("CARGO_MANIFEST_DIR")
            );
            let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let f: File = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{path}: {e}"));
            Registry::new(f.entries)
        })
    }
}

// ── deviance-convention alignment ───────────────────────────────────────────

pub mod dev_align {
    //! Per-family × per-method deviance convention alignment, pinned here for the
    //! lme4 1.1.38 golden corpus this tier reads. `validation/grid/dev_align.R` is
    //! the R side's own per-engine × per-family alignment table, covering four
    //! current oracles; the two are not otherwise coupled, so nothing here
    //! changes together with it — only the lme4 nAGQ>1 saturated-term correction
    //! below is shared in substance. Shared convention: `dev = -2 * loglik` as
    //! each engine reports it, corrected only for the one documented case below.

    use super::{col_index, csv_for, parse_formula, split_line, Golden};

    /// `ln Γ(x)` for `x > 0`. Same Lanczos g=7 series and coefficients as
    /// `src/simd_transcendental.rs::ln_gamma`, duplicated here because that one
    /// is `pub(crate)` and out of reach from this external test crate — this
    /// harness needs one scalar call, not the SIMD kernel it backs.
    #[allow(clippy::excessive_precision)]
    fn ln_gamma(x: f64) -> f64 {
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
        let x = x - 1.0;
        let mut a = C[0];
        let t = x + G + 0.5;
        for (i, &c) in C.iter().enumerate().skip(1) {
            a += c / (x + i as f64);
        }
        LN_SQRT_2PI + (x + 0.5) * t.ln() - t + a.ln()
    }

    /// `ln C(n, k)` via `lnΓ`, continuous in `n` the same way `grid/dev_align.R`'s
    /// `lchoose` is (R's `lchoose` is also `lnΓ`-based, not a factorial table).
    fn lchoose(n: f64, k: f64) -> f64 {
        ln_gamma(n + 1.0) - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0)
    }

    /// Golden `engine` strings are qualified R calls (`"lme4::glmer"`,
    /// `"lme4::glmer.nb"`, `"lme4::lmer"`), not the bare `"lme4"` the interface
    /// doc names — matched by prefix, so the nAGQ>1 correction actually fires
    /// rather than never matching in silence.
    fn is_lme4(engine: &str) -> bool {
        engine.starts_with("lme4")
    }

    /// Closed form of the saturated-model loglik (binomial/poisson), ported
    /// (sign and form) via `grid/dev_align.R::saturated_loglik` — the
    /// verified closed-form saturated-model logLik correction for lme4
    /// nAGQ>1, verified 2026-08-24. This is the value `aligned_dev` adds
    /// directly to lme4's reported nAGQ>1 loglik. Sign verified against the
    /// frozen `cbpp_agq_k1`/`cbpp_agq_k7` goldens (closes an 84-unit raw
    /// deviance gap to <1 unit).
    fn saturated_loglik_deficit(g: &Golden) -> f64 {
        let spec = parse_formula(&g.r_formula);
        let raw =
            std::fs::read_to_string(csv_for(g)).unwrap_or_else(|e| panic!("{}: {e}", csv_for(g)));
        let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
        let header = split_line(lines.next().expect("CSV has a header"));
        let rows: Vec<Vec<String>> = lines.map(split_line).collect();

        match g.family.as_str() {
            "binomial" => {
                // lme4's binomial aic() divides a prior weight by the trial count
                // only on an aggregated response, so there is no one closed form
                // for a prior-weight binomial golden.
                assert!(
                    g.weights_col.is_none(),
                    "{}: no verified saturated correction for a prior-weight binomial golden",
                    g.name
                );
                // Aggregated `cbind(s, n-s) ~ ...` carries n per row; the bare
                // `y ~ ...` Bernoulli form is n=1 everywhere, which zeroes every
                // term of the sum below (a Bernoulli fit is always saturated) —
                // not a special case, just this formula evaluated at n=1.
                let (yi, ni) = match &spec.aggregated {
                    Some((succ, total)) => {
                        (col_index(&header, succ), Some(col_index(&header, total)))
                    }
                    None => (col_index(&header, &spec.response), None),
                };
                let mut s = 0.0;
                for r in &rows {
                    let y: f64 = r[yi].parse().expect("successes parse");
                    let n: f64 = match ni {
                        Some(ti) => r[ti].parse().expect("total parse"),
                        None => 1.0,
                    };
                    let p = y / n;
                    s += lchoose(n, y);
                    if y > 0.0 {
                        s += y * p.ln();
                    }
                    if y < n {
                        s += (n - y) * (1.0 - p).ln();
                    }
                }
                s
            }
            "poisson" => {
                let ri = col_index(&header, &spec.response);
                // Prior weights multiply each row's term: lme4's deficit is
                // aic() - sum(devResid()), and both weight every row.
                let wi = g.weights_col.as_deref().map(|c| col_index(&header, c));
                let mut s = 0.0;
                for r in &rows {
                    let y: f64 = r[ri].parse().expect("response parse");
                    let w: f64 = wi.map_or(1.0, |i| r[i].parse().expect("weight parse"));
                    let t = if y > 0.0 { y * y.ln() } else { 0.0 };
                    s += w * (t - y - ln_gamma(y + 1.0));
                }
                s
            }
            f => panic!("no verified saturated correction for family {f}"),
        }
    }

    /// Deviance on the shared `-2*loglik` convention, aligned across engines.
    /// Matches the same three behaviours `grid/dev_align.R::aligned_dev` also
    /// produces for lme4: default `-2*loglik`; lme4 `nagq > 1` adds the
    /// saturated-model logLik deficit; no reference loglik at all -> `None`,
    /// which the caller must exclude loudly, never pass hollow.
    pub fn aligned_dev(g: &Golden) -> Option<f64> {
        let ll = g.estimates.loglik?;
        let ll = if is_lme4(&g.engine) && g.nagq > 1 {
            ll + saturated_loglik_deficit(g)
        } else {
            ll
        };
        Some(-2.0 * ll)
    }
}

/// Compare a per-coefficient vector against the reference, asserting the
/// rank-deficiency divergence wherever the reference dropped a column.
///
/// lme4 and `stats::glm` silently drop an aliased column and report `NA`; glmm
/// keeps the slot, reports NaN and sets `aliased[j]` — a deliberate divergence.
/// Asserting both directions means the divergence has to still be there — if a reference ever
/// starts reporting the coefficient, or glmm stops flagging it, this fails
/// instead of silently passing.
///
/// With `se`, glmm's SEs, each coefficient is compared in units of its SE
/// within `band`; without, relative.
#[track_caller]
pub fn assert_coefs(
    got: &[f64],
    se: Option<&[f64]>,
    aliased: &[bool],
    align: &[usize],
    want: &[Option<f64>],
    band: f64,
    ctx: &str,
) {
    assert_eq!(align.len(), want.len(), "{ctx}: coefficient count");
    for (o, (&j, w)) in align.iter().zip(want).enumerate() {
        match w {
            Some(w) => {
                assert!(
                    !aliased[j],
                    "{ctx}[{o}]: glmm flags this column aliased, the reference reports {w}"
                );
                let ctx = format!("{ctx}[{o}]");
                match se {
                    Some(se) => {
                        assert!(se[j].is_finite() && se[j] > 0.0, "{ctx}: SE {}", se[j]);
                        assert_rel_to(got[j], *w, se[j], band, "SEARCH_SE", &ctx);
                    }
                    None => assert_rel(got[j], *w, band, &ctx),
                }
            }
            None => assert!(
                aliased[j],
                "{ctx}[{o}]: the reference dropped this column as aliased, glmm reports {}",
                got[j]
            ),
        }
    }
}

/// Map each oracle coefficient onto its glmm design column by NAME, and assert
/// that every column the oracle has no entry for is one glmm flagged aliased.
///
/// The two engines express rank deficiency in two different shapes, and both
/// appear in the corpus: `stats::glm` keeps the coefficient name and writes `NA`
/// (`sim_collinear_glm`), while `lme4::lmer` drops the name from `fixef`
/// altogether (`sim_collinear_lmm` — 3 names against glmm's 4). glmm keeps every
/// column and flags it instead. Aligning by name covers both without either
/// engine's convention leaking into the comparison.
pub fn align_coefs(
    glmm_names: &[String],
    oracle_names: &[String],
    aliased: &[bool],
    ctx: &str,
) -> Vec<usize> {
    let align: Vec<usize> = oracle_names
        .iter()
        .map(|n| {
            glmm_names
                .iter()
                .position(|m| m == n)
                .unwrap_or_else(|| panic!("{ctx}: oracle names column `{n}`, glmm does not"))
        })
        .collect();
    for (j, name) in glmm_names.iter().enumerate() {
        assert!(
            align.contains(&j) || aliased[j],
            "{ctx}: the oracle omits column `{name}` but glmm does not flag it aliased"
        );
    }
    align
}

// ── The generic driver ───────────────────────────────────────────────────────

/// Which directory a dataset lives in — the `sim_` prefix convention the R side
/// uses (`goldens_agq.R::data_dir_of_name`). A golden carrying an explicit
/// `csv` overrides it.
fn csv_for(g: &Golden) -> String {
    if let Some(path) = &g.csv {
        return path.clone();
    }
    let dir = if g.data.starts_with("sim_") {
        "simulated"
    } else {
        "empirical"
    };
    format!(
        "{}/../validation/data/{dir}/{}.csv",
        env!("CARGO_MANIFEST_DIR"),
        g.data
    )
}

/// An inference reference's formula lowered on its data: the CSV under
/// `validation/` (the entry's `data`), the entry's `factors` as factor columns
/// and every other column that parses as numbers numeric (the goldens'
/// `refit_with` rule), the entry's `weights` column, when it names one, as
/// the prior weights; and the fit options with `FitOptions::reml` from the
/// entry's `reml` (`None` on an entry without one). A Gaussian model;
/// [`lower_on_entry`] takes any.
#[allow(dead_code)] // used by tests/inference_oracle.rs only
pub fn inference_lowered(e: &inference::Entry) -> (Lowered, FitOptions) {
    let formula = e.r_formula.as_ref().expect("the entry has a formula");
    let lo = lower_on_entry(e, formula, Family::Gaussian, e.raw["weights"].as_str())
        .unwrap_or_else(|err| panic!("{}: {err}", e.name));
    let mut fit_opts = FitOptions::default();
    fit_opts.reml = e.raw["reml"].as_bool();
    // R's references use the weights as given.
    fit_opts.weight_power = Some(WeightPower::Fixed(1.0));
    (lo, fit_opts)
}

/// `formula` of `family` lowered on an inference reference's data, as
/// [`inference_lowered`] reads it (the entry's `factors` as factor columns),
/// with the `weights` column, when one is named, as the prior weights. R's
/// aggregated-binomial response `cbind(s, n - s)` is fitted as [`refit_with`]
/// fits it: the proportion `s / n` as the response of [`glmm_formula`], the
/// trial counts as the prior weights.
///
/// # Errors
/// The lowering's refusal of `formula` on this data.
#[allow(dead_code)] // used by tests/inference_oracle.rs only
pub fn lower_on_entry(
    e: &inference::Entry,
    formula: &str,
    family: Family,
    weights: Option<&str>,
) -> Result<Lowered, glmm::formula::Error> {
    let (header, rows, mut columns) = entry_data(e);
    let mut weights: Option<Vec<f64>> = weights.map(|w| {
        let wi = col_index(&header, w);
        rows.iter()
            .map(|r| r[wi].parse().expect("weight parse"))
            .collect()
    });
    let spec = parse_formula(formula);
    if let Some((succ, total)) = &spec.aggregated {
        assert!(weights.is_none(), "{}: weights beside cbind()", e.name);
        let (si, ti) = (col_index(&header, succ), col_index(&header, total));
        let cell = |r: &Vec<String>, j: usize| r[j].parse::<f64>().expect("a count");
        let n: Vec<f64> = rows.iter().map(|r| cell(r, ti)).collect();
        let y = rows.iter().zip(&n).map(|(r, n)| cell(r, si) / n).collect();
        columns.push((spec.response.clone(), Column::Numeric(y)));
        weights = Some(n);
    }
    let table = Table {
        columns,
        n: rows.len(),
    };
    let mut lo = lower(&glmm_formula(formula), &table, family)?;
    lo.weights = weights;
    Ok(lo)
}

/// [`entry_data`]'s result: the CSV header, its rows as text, and its
/// columns by name.
#[allow(dead_code)] // used by tests/inference_oracle.rs only
pub type EntryData = (Vec<String>, Vec<Vec<String>>, Vec<(String, Column)>);

/// An inference entry's data: the CSV header, its rows as text, and its
/// columns by name in file order. As the in-crate reader
/// (`test_support::table_from_rows`): a column the entry lists as a factor,
/// or one with a cell that is not a number, is a factor on its sorted labels;
/// every other column is numeric.
#[allow(dead_code)] // used by tests/inference_oracle.rs only
pub fn entry_data(e: &inference::Entry) -> EntryData {
    let data = e.data.as_ref().expect("the entry has data");
    let path = format!("{}/../validation/{data}", env!("CARGO_MANIFEST_DIR"));
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("{path}: {err}"));
    let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
    let header = split_line(lines.next().expect("CSV has a header"));
    let rows: Vec<Vec<String>> = lines.map(split_line).collect();
    let mut columns = Vec::new();
    for (j, name) in header.iter().enumerate() {
        let cells: Vec<String> = rows.iter().map(|r| r[j].clone()).collect();
        let numeric: Result<Vec<f64>, _> = cells.iter().map(|c| c.parse::<f64>()).collect();
        let col = match numeric {
            Ok(v) if !e.factors.contains(name) => Column::Numeric(v),
            _ => Column::factor_from_labels(&cells),
        };
        columns.push((name.clone(), col));
    }
    (header, rows, columns)
}

/// R's aggregated-binomial response `cbind(s, n - s) ~ rhs` as the successes
/// column, the total column and `rhs`; `None` for any other response.
#[allow(dead_code)] // used by tests/inference_oracle.rs only
pub fn aggregated_response(r_formula: &str) -> Option<(String, String, String)> {
    let spec = parse_formula(r_formula);
    spec.aggregated.map(|(succ, total)| (succ, total, spec.rhs))
}

/// `r_formula` as glmm fits it: R's `cbind(s, n - s) ~ rhs` as `y ~ rhs` (the
/// proportion, [`refit_with`]'s rule), any other formula unchanged.
#[allow(dead_code)] // used by tests/inference_oracle.rs only
pub fn glmm_formula(r_formula: &str) -> String {
    let spec = parse_formula(r_formula);
    match spec.aggregated {
        Some(_) => format!("{} ~ {}", spec.response, spec.rhs),
        None => r_formula.to_string(),
    }
}

/// Split a CSV line on commas, trimming whitespace and surrounding quotes.
/// Mirrors the hand-parse the in-crate kernel tests use — no CSV crate, and no
/// quoted-comma fields anywhere in the validation corpus.
fn split_line(line: &str) -> Vec<String> {
    line.split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .collect()
}

/// Every identifier-like token in `s`, so a column can be tested for whether the
/// formula actually references it.
fn mentions(s: &str, name: &str) -> bool {
    let bytes = s.as_bytes();
    let mut from = 0;
    while let Some(hit) = s[from..].find(name) {
        let a = from + hit;
        let b = a + name.len();
        let left_ok = a == 0 || !is_ident(bytes[a - 1]);
        let right_ok = b == bytes.len() || !is_ident(bytes[b]);
        if left_ok && right_ok {
            return true;
        }
        from = a + 1;
    }
    false
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'.' || b == b'_'
}

/// A golden's `r_formula` in the form the crate's formula frontend accepts,
/// plus the aggregated-binomial response columns when the oracle used lme4's
/// `cbind(successes, failures)` idiom.
struct Spec {
    /// `(successes_column, total_column)` for `cbind(s, n - s) ~ …`.
    aggregated: Option<(String, String)>,
    /// Response column name — synthesised as `y` for the aggregated form.
    response: String,
    /// Right-hand side, verbatim from the oracle.
    rhs: String,
}

/// `cbind(incidence, size - incidence) ~ rhs` → successes `incidence`, total
/// `size`. lme4 writes the second argument as failures; the total is the first
/// identifier in it.
fn parse_formula(r_formula: &str) -> Spec {
    let (lhs, rhs) = r_formula
        .split_once('~')
        .expect("golden r_formula has no `~`");
    let lhs = lhs.trim();
    let rhs = rhs.trim().to_string();

    let Some(args) = lhs.strip_prefix("cbind(").and_then(|s| s.strip_suffix(')')) else {
        return Spec {
            aggregated: None,
            response: lhs.to_string(),
            rhs,
        };
    };
    let (succ, fail) = args.split_once(',').expect("cbind needs two arguments");
    let total = fail
        .trim()
        .split(|c: char| !c.is_ascii() || !is_ident(c as u8))
        .find(|t| !t.is_empty())
        .expect("cbind failure term names no column");
    Spec {
        aggregated: Some((succ.trim().to_string(), total.to_string())),
        response: "y".to_string(),
        rhs,
    }
}

/// Refit a golden from its own recorded `r_formula` and dataset, or from the
/// manifest's `glmm_formula` where one is set ([`Golden::glmm_formula`]).
///
/// The oracle records the model it fitted, so Tier 2 drives the crate from that
/// string rather than a hand-built design — a hand-built design can silently
/// answer a different question than the golden froze, which is exactly the class
/// of defect this tier exists to catch.
pub fn refit(g: &Golden, factors: &[&str]) -> (Fit, Vec<String>, Vec<String>) {
    refit_with(g, factors, WaldSe::Hessian)
}

/// As [`refit`], under a chosen Wald-SE method. The GLMM goldens freeze both of
/// lme4's methods (`se_hessian` = `use.hessian=TRUE`, `se_rx` = the Schur
/// complement conditional on θ̂), and each must be compared against the matching
/// glmm setting — crossing them compares two different estimators and would
/// have to be excused with a loose band.
pub fn refit_with(
    g: &Golden,
    factors: &[&str],
    wald_se: WaldSe,
) -> (Fit, Vec<String>, Vec<String>) {
    let spec = parse_formula(g.glmm_formula.as_deref().unwrap_or(&g.r_formula));
    let raw = std::fs::read_to_string(csv_for(g)).unwrap_or_else(|e| panic!("{}: {e}", csv_for(g)));
    let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
    let header = split_line(lines.next().expect("CSV has a header"));
    let rows: Vec<Vec<String>> = lines.map(split_line).collect();

    // Aggregated binomial: fit the proportion with the trial count as a prior
    // weight, which is the objective `glm`/`glmer` actually minimise for
    // `cbind(s, n - s)`. Expanding to Bernoulli rows would find the same MLE but
    // a different logLik — the aggregated form keeps the `ln C(nᵢ, sᵢ)` terms —
    // so the golden's `loglik` is only comparable against this form.
    let (y_agg, weights) = match &spec.aggregated {
        None => (None, None),
        Some((succ, total)) => {
            let si = col_index(&header, succ);
            let ti = col_index(&header, total);
            let mut y = Vec::with_capacity(rows.len());
            let mut w = Vec::with_capacity(rows.len());
            for r in &rows {
                let s: f64 = r[si].parse().expect("successes parse");
                let n: f64 = r[ti].parse().expect("total parse");
                y.push(s / n);
                w.push(n);
            }
            (Some(y), Some(w))
        }
    };
    // Plain per-row prior weights (the weights tier, rungs 29-43). The manifest
    // makes this mutually exclusive with the aggregated-binomial trial count,
    // which occupies the same `Data::weights` slot.
    let weights = match &g.weights_col {
        None => weights,
        Some(col) => {
            assert!(
                weights.is_none(),
                "{}: weights_col and an aggregated response both claim the weight slot",
                g.name
            );
            let wi = col_index(&header, col);
            Some(
                rows.iter()
                    .map(|r| r[wi].parse().expect("weight parse"))
                    .collect(),
            )
        }
    };

    let mut columns: Vec<(String, Column)> = Vec::new();
    if let Some(y) = y_agg {
        columns.push((spec.response.clone(), Column::Numeric(y)));
    }
    for (j, name) in header.iter().enumerate() {
        // Only columns the formula names: the validation CSVs carry extra columns
        // (ids, labels) that are not numeric and are not part of any model.
        if !mentions(&spec.rhs, name) && *name != spec.response {
            continue;
        }
        if columns.iter().any(|(n, _)| n == name) {
            continue;
        }
        let cells: Vec<String> = rows.iter().map(|r| r[j].clone()).collect();
        let col = if factors.contains(&name.as_str()) {
            Column::factor_from_labels(&cells)
        } else {
            Column::Numeric(
                cells
                    .iter()
                    .map(|c| c.parse().expect("numeric parse"))
                    .collect(),
            )
        };
        columns.push((name.clone(), col));
    }

    let table = Table {
        n: rows.len(),
        columns,
    };
    let formula = format!("{} ~ {}", spec.response, spec.rhs);
    // The design is NOT asserted equal to `coef_names` here: where the fit is
    // rank deficient the oracle's list is the shorter one (see `align_coefs`).
    // The caller aligns by name, which subsumes the equality check — an
    // unexpected extra or missing column fails there.
    let mut lo =
        lower(&formula, &table, family_of(g)).unwrap_or_else(|e| panic!("{formula}: {e:?}"));
    lo.weights = weights;
    let column = |name: &str| -> Vec<f64> {
        let j = col_index(&header, name);
        rows.iter()
            .map(|r| r[j].parse().expect("weight parse"))
            .collect()
    };
    lo.survey = g
        .survey_cols
        .as_ref()
        .map(|names| names.iter().map(|w| column(w)).collect());

    let mut opts = FitOptions::default();
    opts.nagq = g.nagq;
    opts.wald_se = wald_se;
    opts.reml = g.reml;
    // R's references use the prior weights as given; a survey fit takes no
    // weight power.
    if lo.survey.is_none() {
        opts.weight_power = Some(WeightPower::Fixed(1.0));
    }
    let fit = glmm::fit(&lo.data(), lo.spec(), &opts)
        .unwrap_or_else(|e| panic!("{}: fit failed: {e:?}", g.name));
    let group_names = lo.re_groups.iter().map(|r| r.name.clone()).collect();
    (fit, lo.col_names, group_names)
}

fn col_index(header: &[String], name: &str) -> usize {
    header
        .iter()
        .position(|h| h == name)
        .unwrap_or_else(|| panic!("CSV has no column {name}"))
}

fn family_of(g: &Golden) -> Family {
    // A golden with no explicit `link` used the harness default, which is the
    // canonical link per family EXCEPT for Gamma: the oracle scripts pass
    // `Gamma(link = "log")`, not R's own `Gamma()` default of inverse. Getting
    // this wrong would fit a different model than the one frozen, so it is
    // spelled out rather than left to
    // `unwrap_or("identity")`.
    let link = g.link.as_str().unwrap_or_else(|| match g.family.as_str() {
        "gaussian" => "identity",
        "binomial" => "logit",
        "poisson" | "gamma" | "negbin" => "log",
        f => panic!("golden {}: no default link known for family {f}", g.name),
    });
    match (g.family.as_str(), link) {
        ("gaussian", _) => Family::Gaussian,
        ("binomial", "logit") => Family::Binomial {
            link: BinomialLink::Logit,
        },
        ("binomial", "probit") => Family::Binomial {
            link: BinomialLink::Probit,
        },
        ("binomial", "cloglog") => Family::Binomial {
            link: BinomialLink::Cloglog,
        },
        ("poisson", "log") => Family::Poisson {
            link: PoissonLink::Log,
        },
        ("gamma", "log") => Family::Gamma {
            link: GammaLink::Log,
        },
        ("gamma", "inverse") => Family::Gamma {
            link: GammaLink::Inverse,
        },
        ("inversegaussian", "log") => Family::InverseGaussian {
            link: InverseGaussianLink::Log,
        },
        ("inversegaussian", "inverse_squared") => Family::InverseGaussian {
            link: InverseGaussianLink::InverseSquared,
        },
        ("negbin", "log") => Family::NegativeBinomial {
            link: NegBinomialLink::Log,
        },
        (f, l) => panic!("golden {}: unsupported family/link {f}/{l}", g.name),
    }
}
