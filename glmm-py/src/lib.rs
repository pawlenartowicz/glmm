//! PyO3 binding: builds the `glmm._native` extension module. `call` converts
//! a dict of arguments into a `glmm_bind::Record`, runs the registered
//! function, and converts the result back; argument checks, results and error
//! codes live in `glmm-bind`. An error from `glmm-bind` is raised with the
//! attribute `code`: `invalid_argument`, `fit_error` or `compare_error` on a
//! `ValueError`, `internal` on a `RuntimeError`.
//!
//! The function runs on its own thread while the calling one checks for
//! signals, so Ctrl+C stops a running fit: the exception of the signal's
//! handler (`KeyboardInterrupt` by default) comes out of `call`.

#[cfg(not(target_arch = "wasm32"))]
use std::panic::resume_unwind;
use std::panic::{catch_unwind, AssertUnwindSafe};

use glmm_bind::fields::{COLUMN_MAPS, PY_BYTES, PY_INT64_ARG, PY_NESTED_BYTES};
use glmm_bind::{panic_error, BindError, Port, Record, Value};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

/// A per-row vector sent from Python as the raw bytes of a native-endian numpy
/// array (`ndarray.tobytes()`), the counterpart of `values_bytes` below. Bytes
/// rather than a list: building and extracting one Python float per row is a
/// large share of a large Gaussian model's fit time. Refuses a length that is
/// not a whole number of `N`-byte values, which only a caller other than
/// `glmm/__init__.py` can send.
fn from_bytes<T, const N: usize>(
    b: &[u8],
    what: &str,
    decode: fn([u8; N]) -> T,
) -> PyResult<Vec<T>> {
    let chunks = b.chunks_exact(N);
    if !chunks.remainder().is_empty() {
        return Err(PyValueError::new_err(format!(
            "{what}: {} bytes is not a whole number of {N}-byte values",
            b.len()
        )));
    }
    Ok(chunks
        .map(|c| decode(c.try_into().expect("chunks_exact yields N bytes")))
        .collect())
}

/// Per-row output as the raw bytes of a native-endian array, read back by
/// `np.frombuffer` in `glmm/__init__.py`, for the same reason inputs arrive as
/// bytes (`from_bytes`).
fn values_bytes<'py, T: Copy, const N: usize>(
    py: Python<'py>,
    v: &[T],
    encode: fn(T) -> [u8; N],
) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, v.len() * N, |buf| {
        for (c, &x) in buf.chunks_exact_mut(N).zip(v) {
            c.copy_from_slice(&encode(x));
        }
        Ok(())
    })
}

/// A Python value as a [`Value`]; `what` names it in a bytes error. Bytes are
/// float64 values, except [`PY_INT64_ARG`]'s int64 ones; a `(levels, codes)` tuple
/// whose codes are uint32 bytes is a factor; a list of one scalar type is that
/// type's vector. A numpy array or scalar crosses through its `tolist()`.
fn to_value(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        return Ok(Value::F64(f.value()));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Value::Str(s.to_str()?.to_owned()));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(match obj.extract::<i64>() {
            Ok(n) => Value::I64(n),
            // Past i64 a seed up to 2^64 stays exact; a larger int is the
            // double `float()` gives (OverflowError past the double range).
            Err(_) => match obj.extract::<u64>() {
                Ok(n) => Value::U64(n),
                Err(_) => Value::F64(obj.extract()?),
            },
        });
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(if what == PY_INT64_ARG {
            Value::IntVec(from_bytes(b.as_bytes(), what, i64::from_ne_bytes)?)
        } else {
            Value::Vec(from_bytes(b.as_bytes(), what, f64::from_ne_bytes)?)
        });
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let columns = COLUMN_MAPS.contains(&what);
        let mut rec = Record::new();
        for (k, v) in d.iter() {
            let key: String = k.extract()?;
            let inner = if columns {
                format!("column {key:?}")
            } else {
                key.clone()
            };
            rec.push(&key, to_value(&v, &inner)?);
        }
        return Ok(Value::Record(rec));
    }
    if let Ok(t) = obj.cast::<PyTuple>() {
        if t.len() == 2 {
            if let Ok(codes) = t.get_item(1)?.cast::<PyBytes>() {
                let codes = from_bytes(codes.as_bytes(), what, u32::from_ne_bytes)?;
                return Ok(Value::Factor {
                    levels: t.get_item(0)?.extract()?,
                    codes: codes
                        .into_iter()
                        .map(|c| {
                            i32::try_from(c).map_err(|_| {
                                PyValueError::new_err(format!("{what}: code {c} is too large"))
                            })
                        })
                        .collect::<PyResult<_>>()?,
                });
            }
        }
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let items = obj
            .try_iter()?
            .map(|v| to_value(&v?, what))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(typed_list(items));
    }
    if let Ok(plain) = obj.call_method0("tolist") {
        return to_value(&plain, what);
    }
    Err(PyTypeError::new_err(format!(
        "{what}: cannot pass a {} to glmm's native code",
        obj.get_type().name()?
    )))
}

/// A non-empty list of one scalar type as that type's vector (ints and
/// floats mixed as floats); anything else stays a list.
fn typed_list(items: Vec<Value>) -> Value {
    fn all<T>(items: &[Value], f: impl Fn(&Value) -> Option<T>) -> Option<Vec<T>> {
        if items.is_empty() {
            return None;
        }
        items.iter().map(f).collect()
    }
    if let Some(b) = all(&items, |v| match v {
        Value::Bool(b) => Some(*b),
        _ => None,
    }) {
        return Value::BoolVec(b);
    }
    if let Some(n) = all(&items, |v| match v {
        Value::I64(n) => Some(*n),
        _ => None,
    }) {
        return Value::IntVec(n);
    }
    if let Some(x) = all(&items, |v| match v {
        Value::F64(x) => Some(*x),
        Value::I64(n) => Some(*n as f64),
        Value::U64(n) => Some(*n as f64),
        _ => None,
    }) {
        return Value::Vec(x);
    }
    if !items.is_empty() && items.iter().all(|v| matches!(v, Value::Str(_))) {
        let strs = items.into_iter().map(|v| match v {
            Value::Str(s) => s,
            _ => unreachable!("every item is a string"),
        });
        return Value::StrVec(strs.collect());
    }
    Value::List(items)
}

/// The fields of function `name`'s result that cross back as bytes.
fn bytes_fields(name: &str) -> &'static [&'static str] {
    PY_BYTES
        .iter()
        .find(|(call, _)| *call == name)
        .map_or(&[], |&(_, fields)| fields)
}

/// A [`Value`] as a Python value: a record as a dict, a vector as a list, or
/// as bytes (float64, int64 for an integer vector) with `as_bytes`. `bytes`
/// names the fields of a record that cross as bytes; a record nested in it
/// takes its own from [`PY_NESTED_BYTES`].
fn to_py<'py>(
    py: Python<'py>,
    v: Value,
    bytes: &[&str],
    as_bytes: bool,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, b).to_owned().into_any(),
        Value::I64(n) => n.into_pyobject(py)?.into_any(),
        Value::U64(n) => n.into_pyobject(py)?.into_any(),
        Value::F64(x) => x.into_pyobject(py)?.into_any(),
        Value::Str(s) => s.into_pyobject(py)?.into_any(),
        Value::Vec(x) if as_bytes => values_bytes(py, &x, f64::to_ne_bytes)?.into_any(),
        Value::IntVec(x) if as_bytes => values_bytes(py, &x, i64::to_ne_bytes)?.into_any(),
        Value::Vec(x) => x.into_pyobject(py)?.into_any(),
        Value::IntVec(x) => x.into_pyobject(py)?.into_any(),
        Value::Index(x) => x.into_pyobject(py)?.into_any(),
        Value::StrVec(x) => x.into_pyobject(py)?.into_any(),
        Value::BoolVec(x) => x.into_pyobject(py)?.into_any(),
        Value::Factor { .. } => unreachable!("glmm-bind returns no factor"),
        Value::Na => unreachable!("glmm-bind returns no NA"),
        Value::Mat { nrow, data, .. } => {
            let rows: Vec<Vec<f64>> = (0..nrow)
                .map(|i| data.iter().skip(i).step_by(nrow).copied().collect())
                .collect();
            rows.into_pyobject(py)?.into_any()
        }
        Value::Record(r) => {
            let d = PyDict::new(py);
            for (k, v) in r.into_fields() {
                let inner = PY_NESTED_BYTES
                    .iter()
                    .find(|(field, _)| *field == k)
                    .map_or(&[][..], |&(_, fields)| fields);
                let as_bytes = bytes.contains(&k.as_str());
                d.set_item(k, to_py(py, v, inner, as_bytes)?)?;
            }
            d.into_any()
        }
        Value::List(items) => {
            let l = PyList::empty(py);
            for v in items {
                l.append(to_py(py, v, &[], false)?)?;
            }
            l.into_any()
        }
    })
}

/// A `glmm-bind` error as a `ValueError`, or a `RuntimeError` for an
/// `internal` one (a caught panic: a crate bug, not a bad argument), with the
/// attribute `code` set to the error's code; its message already names the
/// caller's row.
fn bind_error(py: Python<'_>, e: BindError) -> PyErr {
    let err = if e.code == "internal" {
        PyRuntimeError::new_err(e.message)
    } else {
        PyValueError::new_err(e.message)
    };
    if let Err(set) = err.value(py).setattr("code", e.code) {
        return set;
    }
    err
}

/// `glmm_bind::call(Port::Python, name, inputs)`: `inputs` a dict of the function's
/// arguments, the result as `to_py` gives it. The GIL is released while the
/// function runs, so other Python threads run beside it.
#[pyfunction]
fn call<'py>(
    py: Python<'py>,
    name: &str,
    inputs: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    catch_unwind(AssertUnwindSafe(|| convert_and_run(py, name, inputs)))
        .unwrap_or_else(|payload| Err(bind_error(py, panic_error(name, payload))))
}

fn convert_and_run<'py>(
    py: Python<'py>,
    name: &str,
    inputs: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let Value::Record(rec) = to_value(inputs.as_any(), "")? else {
        unreachable!("a dict converts to a record")
    };
    let out = run(py, name, rec)?.map_err(|e| bind_error(py, e))?;
    to_py(py, out, bytes_fields(name), name == "simulate")
}

/// How long the calling thread waits between two checks for a signal.
#[cfg(not(target_arch = "wasm32"))]
const POLL: std::time::Duration = std::time::Duration::from_millis(50);

/// The engine call, on its own thread while this one checks for signals. A
/// handler that raises stops the engine, and its exception is the `Err`.
#[cfg(not(target_arch = "wasm32"))]
fn run(py: Python<'_>, name: &str, rec: Record) -> PyResult<Result<Value, BindError>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{channel, RecvTimeoutError};
    use std::sync::Arc;

    let stop = Arc::new(AtomicBool::new(false));
    let mut interrupt = None;
    let slot = &mut interrupt;
    let out = py.detach(|| {
        std::thread::scope(|s| {
            let (tx, rx) = channel::<()>();
            let flag = Arc::clone(&stop);
            let engine = s.spawn(move || {
                // Dropped when the call ends, also by a panic, which wakes `rx`.
                let _done = tx;
                glmm_bind::call_stoppable(Port::Python, name, rec, Some(flag))
            });
            while let Err(RecvTimeoutError::Timeout) = rx.recv_timeout(POLL) {
                if slot.is_none() {
                    if let Err(e) = Python::attach(|py| py.check_signals()) {
                        *slot = Some(e);
                        stop.store(true, Ordering::Relaxed);
                    }
                }
            }
            engine.join().unwrap_or_else(|p| resume_unwind(p))
        })
    });
    interrupt.map_or(Ok(out), Err)
}

/// The engine call. These builds cannot start a thread, so nothing checks for
/// a signal.
#[cfg(target_arch = "wasm32")]
fn run(py: Python<'_>, name: &str, rec: Record) -> PyResult<Result<Value, BindError>> {
    Ok(py.detach(|| glmm_bind::call(Port::Python, name, rec)))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(call, m)?)?;
    Ok(())
}
