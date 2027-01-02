//! Data and record helpers shared by the integration tests.

#![allow(dead_code)]

use glmm_bind::{Record, Value};

/// sleepstudy as `(reaction, days, subject)`, Subject's levels in first-seen order.
pub fn sleepstudy() -> (Vec<f64>, Vec<f64>, Vec<String>) {
    let csv = include_str!("../../../validation/data/empirical/sleepstudy.csv");
    let (mut reaction, mut days, mut subject) = (Vec::new(), Vec::new(), Vec::new());
    for line in csv.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        reaction.push(f[0].parse().unwrap());
        days.push(f[1].parse().unwrap());
        subject.push(f[2].trim_matches('"').to_string());
    }
    (reaction, days, subject)
}

/// `(levels, codes)` of `labels`, levels in first-seen order.
pub fn factor(labels: &[String]) -> (Vec<String>, Vec<u32>) {
    let mut levels: Vec<String> = Vec::new();
    let codes = labels
        .iter()
        .map(|l| match levels.iter().position(|v| v == l) {
            Some(i) => i as u32,
            None => {
                levels.push(l.clone());
                (levels.len() - 1) as u32
            }
        })
        .collect();
    (levels, codes)
}

pub fn rec(fields: Vec<(&str, Value)>) -> Record {
    let mut r = Record::new();
    for (k, v) in fields {
        r.push(k, v);
    }
    r
}

pub fn text(s: &str) -> Value {
    Value::Str(s.to_string())
}

/// The arguments every `fit` call in these tests shares, the data aside.
pub fn fit_args(formula: &str, numeric: Record, factors: Record, row_base: i64) -> Record {
    rec(vec![
        ("formula", text(formula)),
        ("numeric", Value::Record(numeric)),
        ("factors", Value::Record(factors)),
        ("family", text("gaussian")),
        ("link", text("identity")),
        ("wald_se", text("hessian")),
        ("nagq", Value::I64(1)),
        ("satterthwaite", Value::Bool(true)),
        ("condvar", Value::Bool(true)),
        ("anova_test", text("auto")),
        ("row_base", Value::I64(row_base)),
    ])
}

pub fn field<'a>(v: &'a Value, name: &str) -> &'a Value {
    match v {
        Value::Record(r) => r.get(name).unwrap_or_else(|| panic!("no field {name:?}")),
        other => panic!("not a record: {other:?}"),
    }
}

pub fn f64s(v: &Value) -> &[f64] {
    match v {
        Value::Vec(x) => x,
        other => panic!("not a Vec: {other:?}"),
    }
}

/// 4,200 rows in 700 clusters of `g`, crossed with the 20 levels of `h`: a
/// normal `y`, a binary `yb`, an overdispersed count `yc` and two covariates,
/// as `(numeric, factors)`. An adaptive-quadrature fit on `g` has several
/// blocks of clusters, so it can use more than one core.
pub fn clustered() -> (Record, Record) {
    let (clusters, size, levels) = (700, 6, 20);
    let n = clusters * size;
    let mut state = 11u64;
    // splitmix64 as a uniform draw in (0, 1).
    let mut unif = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    // The logistic quantile, scaled to variance 1.
    let mut noise = || {
        let u = unif();
        (u / (1.0 - u)).ln() / 1.814
    };
    let u: Vec<f64> = (0..clusters).map(|_| 0.6 * noise()).collect();
    let v: Vec<f64> = (0..levels).map(|_| 0.4 * noise()).collect();
    let mut cols: [Vec<f64>; 5] = Default::default();
    for i in 0..n {
        let (x, z) = (noise(), noise());
        let eta = 0.3 + 0.4 * x + 0.1 * z + u[i / size] + v[i % levels] + 0.5 * noise();
        let row = [
            eta + noise(),
            f64::from(eta + noise() > 0.0),
            eta.exp().round(),
            x,
            z,
        ];
        for (col, value) in cols.iter_mut().zip(row) {
            col.push(value);
        }
    }
    let names = ["y", "yb", "yc", "x", "z"];
    let numeric = rec(names.into_iter().zip(cols.map(Value::Vec)).collect());
    let grouping = |prefix: &str, k: usize, code: &dyn Fn(usize) -> usize| Value::Factor {
        levels: (0..k).map(|l| format!("{prefix}{l}")).collect(),
        codes: (0..n).map(|i| code(i) as i32).collect(),
    };
    let factors = rec(vec![
        ("g", grouping("g", clusters, &|i| i / size)),
        ("h", grouping("h", levels, &|i| i % levels)),
    ]);
    (numeric, factors)
}

/// How many cores this process may use.
pub fn available() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}
