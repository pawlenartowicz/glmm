#![no_main]
// Run from glmm-rs/ (new inputs go to the first directory). Any panic is a bug.
//   mkdir -p ../fuzz/corpus/formula_parse
//   cargo +nightly fuzz run --fuzz-dir ../fuzz formula_parse ../fuzz/corpus/formula_parse ../fuzz/seeds
use libfuzzer_sys::fuzz_target;

fuzz_target!(|s: &str| {
    let _ = glmm::formula::parse(s);
});
