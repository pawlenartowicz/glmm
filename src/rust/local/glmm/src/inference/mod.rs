//! Hypothesis tests and effect sizes on fitted models: the arithmetic behind
//! t, F and χ² tests of fixed effects and variance components, the R² and
//! intraclass correlation of a mixed model ([`R2`], [`Icc`]), and the
//! numerical helpers they share.
//!
//! Its public items are the types the matrix door's and the formula door's
//! methods return, and they are covered by the crate's semver promise.

pub(crate) mod contest;
pub(crate) mod contrast;
pub(crate) mod cr2;
pub(crate) mod effect_size;
pub(crate) mod evd;
pub(crate) mod lr;
pub(crate) mod profile;
mod reference;
pub(crate) mod rlrt;
pub(crate) mod tails;
pub(crate) mod wald;

pub use contrast::{ContrastError, ContrastF, ContrastNote, ContrastT, NoDfReason};
pub(crate) use effect_size::mean_row_variance;
pub use effect_size::{Icc, R2};
pub use lr::{LrNote, LrTest};
pub use profile::{ProfileError, ProfileInterval, ProfileIntervals, ProfileNote, ProfileParam};
pub use reference::{DenDf, Objective, Reference};
pub use wald::{LinearKind, LinearNote, LinearTest};

// The reader of the frozen inference references, for in-crate tests on
// `pub(crate)` items. `dead_code` is allowed because each test file uses only
// part of it.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod test_refs;
#[cfg(test)]
mod test_refs_tests;
// The exact-RLRT references, typed, over `test_refs`. `dead_code` is allowed
// because the default tier reads only `bands` and `csv`: `entries`, `load`
// and `design` have readers only in the oracle and Monte Carlo tiers.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod rlrt_refs;
// The exact RLRT's tests: the default matrix, and the gates against RLRsim's
// frozen references.
#[cfg(all(test, feature = "oracle-tests", feature = "formula"))]
mod rlrt_oracle_tests;
// Gate 7, the level study (Monte Carlo tier). It reads its designs
// through the formula lowering, which `montecarlo-tests` implies.
#[cfg(all(test, feature = "montecarlo-tests"))]
mod rlrt_montecarlo_tests;
// The Monte Carlo calibration tier's design: the grid of cells, the
// generating truth, the seeds and the generator of its datasets, and its
// default-matrix tests (the grid, the layout, the pinned first datasets).
#[cfg(all(test, feature = "formula"))]
mod mc_data;
#[cfg(all(test, feature = "formula"))]
mod mc_data_tests;
// The Monte Carlo calibration tier's driver: per cell and dataset every
// quantity of the tier, counted, printed and written per cell.
#[cfg(all(test, feature = "montecarlo-tests"))]
mod mc_calibration_tests;
// Type I checks of the weighted default fit and of `compare()` on weighted cells (Monte Carlo tier),
// fitted through the ports' calls, which `montecarlo-tests` implies.
#[cfg(all(test, feature = "montecarlo-tests"))]
mod dcr_montecarlo_tests;
#[cfg(test)]
mod profile_tests;
#[cfg(test)]
mod rlrt_tests;
