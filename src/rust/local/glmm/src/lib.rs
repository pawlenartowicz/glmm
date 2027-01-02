//! `glmm` — standalone f64 GLMM fit kernels (OLS → GLM → LMM → GLMM).
//!
//! The full dispatch — every route from [`fit`]/[`fit_with_start`] down to its
//! solver — is traced in `documentation/algorithms.md`.
//!
//! The public surface, by tier:
//! - The matrix door, covered by semver: [`fit`]/[`fit_with_start`] on a
//!   [`Data`] (with its [`SurveyScaling`]) and [`predict()`] on a [`Design`], with its types
//!   ([`PredictOptions`], [`Prediction`], [`Scale`]), [`ModelSpec`] and the
//!   spec types, [`GroupIds`], [`FitOptions`] and its enums ([`SeFor`], [`WaldSe`],
//!   [`Dispersion`], [`WeightPower`], [`SeType`]), [`StartValues`],
//!   [`Fit`] and its methods (the accessors, among them [`Fit::survey`]
//!   with its [`SurveyInfo`], and the inference methods
//!   `contrast_t`, `contrast_f`, `r2`, `icc`, `profile_intervals`),
//!   [`Diagnostics`], [`Note`], [`Boundary`], [`OuterStop`], [`FitError`],
//!   [`ErrorMessage`] and [`limits`]. A `limits` constant may grow in a minor
//!   release; a name does not disappear.
//! - The formula door ([`formula`], cargo feature on by default), covered by
//!   semver: `formula::{lower, fit, fit_lowered, predict, Table, Column,
//!   Lowered, Model}`, `formula::anova::{compare, term_tests, nesting}`,
//!   `formula::pairwise`, their types and the error types.
//!   `formula::fit("y ~ x + (1|g)", &table, family, &opts)` fits a formula
//!   string against a data table, and `formula::lower` builds the kernel's
//!   inputs from them instead of by hand.
//! - The [`inference`] types the two doors return, and [`Simulator`], covered
//!   by semver.
//! - `loop_advanced` (cargo feature, off by default): the unstable
//!   scratch-explicit hot path (loop tier) for warm-start callers, exposing
//!   the kernels and their workspaces. NO semver guarantees;
//!   its items are named for a capability, never for a caller.
//! - `orchestrate` (cargo feature, off by default): the fit orchestration the
//!   FFI ports (`glmm-python`, `glmm-r`) share, on typed values (a `Family`
//!   and `FitOptions` in; a `FitResult` with its notes, `DfMethod` and
//!   `StopReason` out), and the formula internals they use (`formula::parse`,
//!   `formula::materialize`, `formula::label_ranef`,
//!   `formula::anova::compare_stored` and the like). NO semver guarantees.
//! - `parallel` (cargo feature, off by default, **experimental**, outside
//!   semver): runs a fit with `nagq > 1` and more than 256 rows on several
//!   cores through rayon, by blocks of clusters; [`FitOptions::max_cores`]
//!   sets how many. A no-op on wasm32. Its results are bit-identical to serial.
//! - `counters` (cargo feature, off by default, dev-only, outside semver):
//!   adds `glmm::EvalCounters` on `Fit`: the stage-1/stage-2 evaluation
//!   split, evaluations after the last incumbent improvement, a
//!   PIRLS-iterations-per-evaluation histogram, AGQ evaluations x nodes, and
//!   the searches run after a pin (the trough polish).
//! - `alloc-tests` (cargo feature, off by default, dev-only, outside semver):
//!   installs dhat as the test binary's global allocator for the
//!   bounded-allocation tests.
//! - `oracle-tests` (cargo feature, off by default, dev-only, outside semver):
//!   the cross-engine tier that checks the crate against the frozen lme4 /
//!   MixedModels / GLMMadaptive goldens.
//! - `montecarlo-tests` (cargo feature, off by default, dev-only, outside
//!   semver): the Monte Carlo tier, level studies checked against seeded
//!   bands.
//!
//! Everything else is private.

// Every fit route (OLS, GLM, LMM, GLMM) is wired into the stable `fit` module
// regardless of this feature — see `documentation/algorithms.md` for the full
// dispatch. What goes dead with the feature OFF is mainly the narrower
// `loop_advanced` surface: the `FitView` hot-loop accessors,
// plus a few other loop-only helpers scattered through `src/lmm/mod.rs`,
// `src/glmm/assembled.rs`, and `src/ols.rs`. So suppress dead_code only in
// that build. The `loop_advanced` build uses all of it, so genuinely dead
// code is still caught there (it's the superset).
#![cfg_attr(not(feature = "loop_advanced"), allow(dead_code))]
// Every public statistical item must state its convention and cite its oracle.
#![warn(missing_docs)]
#![forbid(unsafe_code)]
#![deny(non_ascii_idents)]

mod consts;
mod dual;
pub mod inference;
mod linalg;
mod scalar;

/// The kernels' capacity constants and the input ranges. A limit may grow in
/// a minor release; a name does not disappear.
///
/// - `MAX_PRIMARY_Q` and `MAX_EXTRA_GROUPINGS` bound the dense (no-Z) solver:
///   the primary grouping's random-effect width and the number of extra
///   groupings. A design past either is not refused: it routes to the sparse
///   solver and still fits. `MAX_EXTRA_Q`, the width of an extra grouping,
///   bounds no solver: a slope on an extra grouping always routes to the
///   sparse solver, and the constant only enters `MAX_THETA`. `MAX_THETA` is
///   the θ length the three imply.
/// - `MAX_CROSSED_LEVELS` bounds the total level count over crossed extra
///   groupings on the dense solver of a Gaussian model fitted with
///   `FitOptions::condvar` on; past it the model routes to the sparse solver,
///   which forms no conditional variances.
/// - `MAX_NAGQ` is a hard limit: the largest adaptive Gauss–Hermite order a
///   fit accepts. A larger `FitOptions::nagq` is refused with
///   [`FitError::Envelope`].
/// - Input ranges. `MAX_DATA_ABS` bounds |y|, every |x| and random-effect-only
///   column entry, and |offset| on a link other than log; weights and an
///   inverse-Gaussian held dispersion lie in `[1/MAX_DATA_ABS, MAX_DATA_ABS]`.
///   `MAX_LOG_OFFSET_ABS` bounds |offset| on a log link, and `MAX_TRIALS`
///   (2⁵³) a binomial weight. `GAMMA_PHI_LO`, `GAMMA_PHI_HI` are the box of the
///   Gamma dispersion search and `NB_THETA_LO`, `NB_THETA_HI` that of the
///   negative-binomial shape; a negative-binomial shape seed outside its box
///   is refused, and so is a Gamma held dispersion outside the Gamma box or
///   an inverse-Gaussian one outside `[1/MAX_DATA_ABS, MAX_DATA_ABS]`. [`fit`], [`fit_with_start`] and [`predict()`] refuse an input
///   outside its range before fitting, with the value and the constant's name
///   in the message.
/// - `WEIGHT_POWER_SIMULATED` is the range of the weight power that the
///   simulations behind its estimate covered. An input outside it is not
///   refused; an estimate outside it can raise
///   [`Note::WeightPowerImplausible`].
pub mod limits {
    pub use crate::consts::{
        GAMMA_PHI_HI, GAMMA_PHI_LO, MAX_CROSSED_LEVELS, MAX_DATA_ABS, MAX_EXTRA_GROUPINGS,
        MAX_EXTRA_Q, MAX_LOG_OFFSET_ABS, MAX_NAGQ, MAX_PRIMARY_Q, MAX_THETA, MAX_TRIALS,
        NB_THETA_HI, NB_THETA_LO,
    };
    pub use crate::fit::WEIGHT_POWER_SIMULATED;
}

// R-style formula frontend (`formula` feature, on by default). Off for the
// formula-free hot path, which then links no `regex`. Module docs live in
// src/formula/mod.rs — keep them there: a `///` fragment here would resolve the
// module's intra-doc links in the crate root's scope, breaking them.
#[cfg(feature = "formula")]
pub mod formula;

mod counters;
mod data;
mod family;
mod fit;
mod glm;
mod glmm;
mod ids;
mod lmm;
mod ols;
mod optim;
mod predict;
mod simd_transcendental;
mod simulate;
mod sparse;
mod spec;
mod standardize;
mod start;
mod survey;
#[cfg(feature = "counters")]
pub use counters::{EvalCounters, Stage};
pub use data::{Data, Design};
pub use fit::{
    fit, fit_with_start, Boundary, Diagnostics, Dispersion, ErrorMessage, Fit, FitError,
    FitOptions, Note, OuterStop, SeFor, SeType, WeightPower,
};
pub use ids::GroupIds;
pub use inference::{Icc, R2};
pub use predict::{predict, PredictOptions, Prediction, Scale};
pub use simulate::Simulator;
pub use spec::{
    BinomialLink, ColumnId, Family, GammaLink, Grouping, GroupingRelation, InverseGaussianLink,
    ModelSpec, NegBinomialLink, PoissonLink, Re, ReStructure, ReTerm, WaldSe,
};
pub use survey::{SurveyInfo, SurveyScaling};

#[cfg(feature = "loop_advanced")]
pub mod loop_advanced;

// Fit orchestration shared by the FFI ports (`orchestrate` feature, off by
// default). Like `loop_advanced`: real surface, no semver promise — its shape
// follows the ports' needs.
#[cfg(feature = "orchestrate")]
pub mod orchestrate;

pub use start::StartValues;

#[cfg(test)]
mod test_support;

// dhat alloc-profiling for the `#[ignore]` warm-path bounded-alloc tests.
// Gated behind the `alloc-tests` feature (not plain cfg(test)): dhat's
// allocator takes a global lock on every allocation, which serializes the
// otherwise-parallel test suite. The library never ships a custom allocator.
#[cfg(all(test, feature = "alloc-tests"))]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

// Callers fit on several threads. A field that is not `Send + Sync` would take
// that away without an error here, so it is pinned.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Fit>();
    send_sync::<FitOptions>();
    send_sync::<FitError>();
    send_sync::<Data<'static>>();
    send_sync::<GroupIds>();
    send_sync::<ModelSpec>();
    send_sync::<StartValues>();
    send_sync::<Simulator>();
    #[cfg(feature = "formula")]
    {
        send_sync::<formula::Table>();
        send_sync::<formula::Model>();
    }
};
