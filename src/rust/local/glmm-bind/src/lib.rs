//! glmm-bind: the language-neutral half of every glmm port.
//!
//! A port converts its native values into a [`Record`] of [`Value`]s, calls
//! [`call`] with a registered function name, and converts the result (or
//! [`BindError`]) back. Argument checks, result records and error codes live
//! here once; the fit defaults live in each port's own signature, and the
//! engine work is `glmm::orchestrate`'s.

#![forbid(unsafe_code)]
// Counts cross as i64 and f64; the casts are range-checked where it matters
// (coerce.rs).
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

mod anova_text;
mod coerce;
mod error;
pub mod fields;
mod fns;
mod inputs;
mod notes;
mod options;
mod port;
mod records;
mod registry;
mod summary;
mod value;

pub use error::BindError;
pub use port::Port;
pub use registry::{call, call_stoppable, panic_error, registry, DefaultValue, FnSpec, Param};
pub use value::{Record, Value};
