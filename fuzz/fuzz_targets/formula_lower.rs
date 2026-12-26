#![no_main]
// Run from glmm-rs/ (new inputs go to the first directory). Any panic is a bug.
//   mkdir -p ../fuzz/corpus/formula_lower
//   cargo +nightly fuzz run --fuzz-dir ../fuzz formula_lower ../fuzz/corpus/formula_lower ../fuzz/seeds
use glmm::formula::{lower, Column, Table};
use libfuzzer_sys::fuzz_target;

const N: usize = 12;

fn numeric(f: impl Fn(usize) -> f64) -> Column {
    Column::Numeric((0..N).map(f).collect())
}

fn factor(levels: usize) -> Column {
    let labels: Vec<String> = (0..N).map(|i| format!("l{}", i % levels)).collect();
    Column::factor_from_labels(&labels)
}

fuzz_target!(|s: &str| {
    let table = Table {
        columns: vec![
            ("y".into(), numeric(|i| i as f64)),
            ("x".into(), numeric(|i| (i % 5) as f64)),
            ("z".into(), numeric(|i| (i * 7 % 11) as f64 / 3.0)),
            ("g".into(), factor(4)),
            ("h".into(), factor(3)),
        ],
        n: N,
    };
    let _ = lower(s, &table, glmm::Family::Gaussian);
});
