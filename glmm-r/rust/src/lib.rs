//! extendr binding: the one native entry point of the `fastglmm` R package.
//! `glmm_call` converts a named list of arguments into a `glmm_bind::Record`,
//! runs the registered function, and converts the result back; argument
//! checks, results and error codes live in `glmm-bind`. Re-exported into the
//! R package's staticlib by `glmm-r/src/rust`
//! (`extendr_module! { mod fastglmm; use glmm_r; }`).

use std::panic::{catch_unwind, AssertUnwindSafe};

use extendr_api::prelude::*;
use glmm_bind::fields::{COLUMN_MAPS, R_INDEX_FIELDS, R_INT_FIELDS};
use glmm_bind::{panic_error, BindError, Port, Record, Value};

fn bad(what: &str, why: &str) -> BindError {
    BindError::invalid_argument(format!("{what} {why}"))
}

/// An R value as a [`Value`]; `what` is its argument or field name. A named
/// list is a record, any other list a list; a factor keeps its levels in R's
/// order (codes from 0, `NA` as -1); a lone logical, integer or string `NA`
/// is [`Value::Na`]; every other vector stays a vector, as `glmm-bind` reads
/// a one-element vector as a scalar.
fn to_value(x: &Robj, what: &str) -> std::result::Result<Value, BindError> {
    if x.is_null() {
        return Ok(Value::Null);
    }
    if x.inherits("factor") {
        let levels = x
            .get_attrib("levels")
            .and_then(|l| l.as_string_vector())
            .ok_or_else(|| bad(what, "is a factor without levels"))?;
        let codes = x.as_integer_slice().unwrap_or_default();
        return Ok(Value::Factor {
            levels,
            codes: codes
                .iter()
                .map(|&c| if c == i32::MIN { -1 } else { c - 1 })
                .collect(),
        });
    }
    match x.rtype() {
        Rtype::List => {
            let list = List::try_from(x).map_err(|e| bad(what, &e.to_string()))?;
            match x.names() {
                Some(names) => {
                    let columns = COLUMN_MAPS.contains(&what);
                    let mut rec = Record::new();
                    for (key, item) in names.zip(list.values()) {
                        if key.is_empty() {
                            return Err(bad(what, "must name every element of the list"));
                        }
                        let inner = if columns {
                            format!("column {key:?}")
                        } else {
                            key.to_owned()
                        };
                        rec.push(key, to_value(&item, &inner)?);
                    }
                    Ok(Value::Record(rec))
                }
                None => list
                    .values()
                    .map(|item| to_value(&item, what))
                    .collect::<std::result::Result<_, _>>()
                    .map(Value::List),
            }
        }
        Rtype::Doubles => {
            let v = x.as_real_slice().unwrap_or_default();
            if R_INDEX_FIELDS.contains(&what) {
                return index(v.iter().copied(), what);
            }
            Ok(Value::Vec(v.to_vec()))
        }
        Rtype::Integers => {
            let v = x.as_integer_slice().unwrap_or_default();
            if v == [i32::MIN] {
                return Ok(Value::Na);
            }
            if v.contains(&i32::MIN) {
                return Err(bad(what, "has a missing value"));
            }
            if R_INDEX_FIELDS.contains(&what) {
                return index(v.iter().map(|&k| f64::from(k)), what);
            }
            Ok(Value::IntVec(v.iter().map(|&k| i64::from(k)).collect()))
        }
        Rtype::Logicals => {
            let v = x.as_logical_slice().unwrap_or_default();
            if let [b] = v {
                if b.is_na() {
                    // `NA` given for an option: its reader names it in its refusal.
                    return Ok(Value::Na);
                }
            }
            if v.iter().any(|b| b.is_na()) {
                return Err(bad(what, "has a missing value"));
            }
            Ok(Value::BoolVec(v.iter().map(|b| b.is_true()).collect()))
        }
        Rtype::Strings => {
            let v: Vec<&str> = x.as_str_iter().map(Iterator::collect).unwrap_or_default();
            if let [s] = v[..] {
                if s.is_na() {
                    return Ok(Value::Na);
                }
            }
            if v.iter().any(|s| s.is_na()) {
                return Err(bad(what, "has a missing value"));
            }
            Ok(Value::StrVec(v.into_iter().map(str::to_owned).collect()))
        }
        other => Err(bad(
            what,
            &format!("cannot pass an R value of type {other:?} to glmm's native code"),
        )),
    }
}

/// 1-based positions as a 0-based [`Value::Index`].
fn index(v: impl Iterator<Item = f64>, what: &str) -> std::result::Result<Value, BindError> {
    v.map(|k| {
        if k >= 1.0 && k.fract() == 0.0 && k <= f64::from(i32::MAX) {
            Ok(k as usize - 1)
        } else {
            Err(bad(what, &format!("must be positions from 1, got {k}")))
        }
    })
    .collect::<std::result::Result<_, _>>()
    .map(Value::Index)
}

/// A [`Value`] as an R value; `what` is its field name. Counts (`I64`,
/// `U64`, `IntVec`) become doubles except the [`R_INT_FIELDS`]; an `Index`
/// becomes 1-based integers (only the [`R_INDEX_FIELDS`] are read back −1).
fn to_r(v: Value, what: &str) -> Robj {
    match v {
        Value::Null => r!(NULL),
        Value::Bool(b) => r!(b),
        Value::I64(n) if R_INT_FIELDS.contains(&what) => {
            i32::try_from(n).map_or_else(|_| r!(n as f64), |k| r!(k))
        }
        Value::I64(n) => r!(n as f64),
        Value::U64(n) => r!(n as f64),
        Value::F64(x) => r!(x),
        Value::Str(s) => r!(s),
        Value::Vec(x) => r!(x),
        Value::IntVec(x) => r!(x.into_iter().map(|n| n as f64).collect::<Vec<f64>>()),
        Value::Index(x) => r!(x.into_iter().map(|k| k as i32 + 1).collect::<Vec<i32>>()),
        Value::StrVec(x) => r!(x),
        Value::BoolVec(x) => r!(x),
        Value::Factor { .. } => unreachable!("glmm-bind returns no factor"),
        Value::Na => unreachable!("glmm-bind returns no NA"),
        Value::Mat { nrow, ncol, data } => {
            let mut out = r!(data);
            let _ = out.set_attrib("dim", [nrow as i32, ncol as i32]);
            out
        }
        Value::Record(rec) => {
            let (names, values): (Vec<String>, Vec<Robj>) = rec
                .into_fields()
                .into_iter()
                .map(|(k, v)| {
                    let r = to_r(v, &k);
                    (k, r)
                })
                .unzip();
            List::from_names_and_values(names, values)
                .expect("as many names as values")
                .into()
        }
        Value::List(items) => List::from_values(items.into_iter().map(|v| to_r(v, what))).into(),
    }
}

/// A finished engine call, or the R condition that stopped it.
enum Outcome {
    Done(std::result::Result<Value, BindError>),
    Stopped(Robj),
}

/// How long R's thread waits between two checks for an interrupt.
#[cfg(not(target_arch = "wasm32"))]
const POLL: std::time::Duration = std::time::Duration::from_millis(50);

/// The engine call, on its own thread while R's thread checks for an
/// interrupt or a time limit, which stops the engine.
#[cfg(not(target_arch = "wasm32"))]
fn run(name: &str, rec: Record) -> Outcome {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{channel, RecvTimeoutError};
    use std::sync::Arc;

    let stop = Arc::new(AtomicBool::new(false));
    let mut condition = None;
    let out = std::thread::scope(|s| {
        let (tx, rx) = channel::<()>();
        let flag = Arc::clone(&stop);
        let engine = s.spawn(move || {
            // Dropped when the call ends, also by a panic, which wakes `rx`.
            let _done = tx;
            glmm_bind::call_stoppable(Port::R, name, rec, Some(flag))
        });
        while let Err(RecvTimeoutError::Timeout) = rx.recv_timeout(POLL) {
            if condition.is_none() {
                condition = interrupt::pending();
                stop.store(condition.is_some(), Ordering::Relaxed);
            }
        }
        engine
            .join()
            .unwrap_or_else(|p| std::panic::resume_unwind(p))
    });
    // Also when the engine finished first: R has already given the condition
    // up, so returning the result would lose it.
    condition.map_or(Outcome::Done(out), Outcome::Stopped)
}

/// The engine call. These builds cannot start a thread, so nothing checks for
/// an interrupt.
#[cfg(target_arch = "wasm32")]
fn run(name: &str, rec: Record) -> Outcome {
    Outcome::Done(glmm_bind::call(Port::R, name, rec))
}

#[cfg(not(target_arch = "wasm32"))]
mod interrupt {
    use extendr_api::prelude::*;
    use std::os::raw::c_void;

    /// An R value as R's C API passes it.
    type Sexp = *mut c_void;

    // extendr-api does not export these functions of R's C API.
    #[expect(unsafe_code, reason = "declares four libR functions")]
    unsafe extern "C" {
        /// Jumps out (longjmp) on a pending interrupt, and on an error of
        /// R's event handling such as a time limit.
        fn R_CheckUserInterrupt();
        /// Runs `fun(data)`; 0 when `fun` jumped out instead of returning.
        fn R_ToplevelExec(fun: Option<unsafe extern "C" fn(*mut c_void)>, data: *mut c_void)
            -> i32;
        /// `tryCatch()`: `body(bdata)`, or `handler(condition, hdata)` on a
        /// condition of a class in `classes`.
        fn R_tryCatch(
            body: Option<unsafe extern "C" fn(*mut c_void) -> Sexp>,
            bdata: *mut c_void,
            classes: Sexp,
            handler: Option<unsafe extern "C" fn(Sexp, *mut c_void) -> Sexp>,
            hdata: *mut c_void,
            finally: Option<unsafe extern "C" fn(*mut c_void)>,
            fdata: *mut c_void,
        ) -> Sexp;
        fn SET_VECTOR_ELT(list: Sexp, i: isize, value: Sexp) -> Sexp;
    }

    /// The condition classes to catch, and the slot for the one caught.
    struct Caught {
        classes: Sexp,
        slot: Sexp,
    }

    #[expect(unsafe_code, reason = "runs only under R_tryCatch")]
    unsafe extern "C" fn check(classes: *mut c_void) -> Sexp {
        unsafe { R_CheckUserInterrupt() };
        classes
    }

    /// Puts the condition in the list `slot`, which keeps it alive.
    #[expect(unsafe_code, reason = "called by R_tryCatch with a condition")]
    unsafe extern "C" fn keep(condition: Sexp, slot: *mut c_void) -> Sexp {
        unsafe { SET_VECTOR_ELT(slot, 0, condition) }
    }

    #[expect(unsafe_code, reason = "runs only under R_ToplevelExec")]
    unsafe extern "C" fn catching(caught: *mut c_void) {
        unsafe {
            let c = &*caught.cast::<Caught>();
            R_tryCatch(
                Some(check),
                c.classes,
                c.classes,
                Some(keep),
                c.slot,
                None,
                std::ptr::null_mut(),
            );
        }
    }

    /// The interrupt or error R raised since the last check. R's thread only.
    #[expect(
        unsafe_code,
        reason = "R_ToplevelExec keeps every R jump out of Rust frames"
    )]
    pub(super) fn pending() -> Option<Robj> {
        let classes = Robj::from(["interrupt", "error"]);
        let slot = List::from_values([r!(NULL)]);
        let mut caught = unsafe {
            Caught {
                classes: classes.get().cast(),
                slot: slot.get().cast(),
            }
        };
        let returned =
            unsafe { R_ToplevelExec(Some(catching), std::ptr::from_mut(&mut caught).cast()) } != 0;
        let condition = slot.elt(0).unwrap_or_else(|_| r!(NULL));
        if !condition.is_null() {
            return Some(condition);
        }
        // A jump past R_tryCatch is another handler's restart: end the call.
        (!returned).then(|| {
            let e = List::from_names_and_values(["message"], ["the call was stopped"]);
            let mut e = Robj::from(e.expect("one name for one value"));
            let _ = e.set_class(["interrupt", "condition"]);
            e
        })
    }
}

/// Run `glmm-bind`'s function `name` on the named list `inputs`. Returns
/// `list(value)`, or `list(error, code)` or `list(condition)` for the R
/// helper `.glmm_call()` to raise, so no R error unwinds through Rust frames.
///
/// @usage NULL
/// @keywords internal
#[extendr]
fn glmm_call(name: &str, inputs: Robj) -> Robj {
    let out = catch_unwind(AssertUnwindSafe(|| {
        let rec = match to_value(&inputs, "inputs")? {
            Value::Record(rec) => rec,
            Value::List(items) if items.is_empty() => Record::new(),
            _ => return Err(bad("inputs", "must be a named list")),
        };
        Ok(match run(name, rec) {
            Outcome::Done(out) => list!(value = to_r(out?, "")).into(),
            Outcome::Stopped(condition) => list!(condition = condition).into(),
        })
    }))
    .unwrap_or_else(|payload| Err(panic_error(name, payload)));
    out.unwrap_or_else(|e| list!(error = e.message, code = e.code).into())
}

extendr_module! {
    mod glmm_r;
    fn glmm_call;
}
