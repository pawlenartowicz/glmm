//! The Monte Carlo tier's design: the grid of cells and their seeds, the
//! generator's determinism and layout (and, at `σ = 0`, its linear predictor
//! and offsets exactly), the first dataset of six cells pinned, and every
//! gated cell a cell of the grid; the weighted designs read with
//! their ids' shapes, and the first dataset of four of them pinned.

use super::mc_data::{
    bands, cell_seed, generate, generate_with, Cell, DcrDesign, Truth, CELLS, DCR_LRT_CELLS,
    DCR_TYPE1_CELLS,
};
use crate::fit::common_tests::{assert_exact, EXACT_REL};
use crate::formula::{Column, Table};
use std::collections::BTreeSet;

fn cell(name: &str) -> Cell {
    *CELLS
        .iter()
        .find(|c| c.name() == name)
        .unwrap_or_else(|| panic!("no cell {name}"))
}

fn numeric<'a>(t: &'a Table, name: &str) -> &'a [f64] {
    match t.columns.iter().find(|(n, _)| n == name) {
        Some((_, Column::Numeric(v))) => v,
        _ => panic!("no numeric column {name}"),
    }
}

fn factor<'a>(t: &'a Table, name: &str) -> (&'a [String], &'a [u32]) {
    match t.columns.iter().find(|(n, _)| n == name) {
        Some((_, Column::Factor { levels, codes })) => (levels, codes),
        _ => panic!("no factor column {name}"),
    }
}

/// A table as comparable data: per column its name, its values' bits (or
/// its codes) and its levels.
fn contents(t: &Table) -> Vec<(String, Vec<u64>, Vec<String>)> {
    t.columns
        .iter()
        .map(|(name, col)| match col {
            Column::Numeric(v) => (
                name.clone(),
                v.iter().map(|x| x.to_bits()).collect(),
                vec![],
            ),
            Column::Factor { levels, codes } => (
                name.clone(),
                codes.iter().map(|&c| u64::from(c)).collect(),
                levels.clone(),
            ),
        })
        .collect()
}

const RESPONSES: [&str; 5] = ["y_full", "y_0", "y_00", "y_b0", "y_0f"];

#[test]
fn cells_are_the_grid() {
    let names: BTreeSet<String> = CELLS.iter().map(Cell::name).collect();
    assert_eq!(names.len(), 216);
    let ks: BTreeSet<usize> = CELLS.iter().map(|c| c.k).collect();
    assert_eq!(ks, BTreeSet::from([10, 20, 30, 50, 100, 200]));
    let ms: BTreeSet<usize> = CELLS.iter().map(|c| c.m).collect();
    assert_eq!(ms, BTreeSet::from([3, 9, 17]));
    let responses: BTreeSet<&str> = CELLS.iter().map(|c| c.response.tag()).collect();
    assert_eq!(
        responses,
        BTreeSet::from(["bern54", "bern22", "bern10", "pois165", "pois034", "gauss"])
    );
    let slopes: BTreeSet<bool> = CELLS.iter().map(|c| c.slope).collect();
    assert_eq!(slopes, BTreeSet::from([false, true]));
    // The canonical order: rdi before rdis, then K, M, the response as listed.
    assert_eq!(CELLS[0].name(), "k10_m3_bern54_rdi");
    assert_eq!(CELLS[5].name(), "k10_m3_gauss_rdi");
    assert_eq!(CELLS[6].name(), "k10_m9_bern54_rdi");
    assert_eq!(CELLS[18].name(), "k20_m3_bern54_rdi");
    assert_eq!(CELLS[107].name(), "k200_m17_gauss_rdi");
    assert_eq!(CELLS[108].name(), "k10_m3_bern54_rdis");
    assert_eq!(CELLS[215].name(), "k200_m17_gauss_rdis");
    // The seed is 20261100 plus FNV-1a 64 of the name, wrapping; FNV-1a's
    // published values for "" and "a".
    assert_eq!(
        cell_seed(""),
        20_261_100u64.wrapping_add(0xcbf2_9ce4_8422_2325)
    );
    assert_eq!(
        cell_seed("a"),
        20_261_100u64.wrapping_add(0xaf63_dc4c_8601_ec8c)
    );
}

#[test]
fn generator_follows_the_design() {
    for name in [
        "k50_m3_bern22_rdi",
        "k50_m9_pois165_rdis",
        "k50_m17_gauss_rdi",
        "k50_m17_bern10_rdis",
    ] {
        let c = cell(name);
        let t = generate(&c, 0);
        for (col, values) in &t.columns {
            let len = match values {
                Column::Numeric(v) => v.len(),
                Column::Factor { codes, .. } => codes.len(),
            };
            assert_eq!(len, t.n, "{name}: {col}");
        }
        let (ids, id) = factor(&t, "id");
        let (f3_levels, f3) = factor(&t, "f3");
        let (time, group) = (numeric(&t, "time"), numeric(&t, "group"));
        assert_eq!(ids.len(), c.k, "{name}");
        assert_eq!(f3_levels.len(), 3, "{name}");
        let mut f3_seen = BTreeSet::new();
        for s in 0..c.k as u32 {
            let rows: Vec<usize> = (0..t.n).filter(|&i| id[i] == s).collect();
            assert!((1..=c.m).contains(&rows.len()), "{name}: subject {s}");
            // Rows of a subject are contiguous, in subject order.
            assert!(
                rows.windows(2).all(|w| w[1] == w[0] + 1),
                "{name}: subject {s}"
            );
            for w in rows.windows(2) {
                assert!(time[w[0]] < time[w[1]], "{name}: subject {s}");
            }
            for &i in &rows {
                let slot = (time[i] * (c.m - 1) as f64).round();
                assert!((0.0..c.m as f64).contains(&slot), "{name}: row {i}");
                assert_eq!(time[i], slot / (c.m - 1) as f64, "{name}: row {i}");
                assert!(group[i] == 0.0 || group[i] == 1.0, "{name}: row {i}");
                assert_eq!(group[i], group[rows[0]], "{name}: row {i}");
                assert_eq!(f3[i], f3[rows[0]], "{name}: row {i}");
                f3_seen.insert(f3[i]);
            }
        }
        assert_eq!(f3_seen, BTreeSet::from([0, 1, 2]), "{name}");
    }

    // At σ = 0 a Gaussian response is its linear predictor, exactly.
    for name in ["k20_m9_gauss_rdis", "k20_m9_gauss_rdi"] {
        let c = cell(name);
        let truth = Truth {
            sigma: 0.0,
            ..Truth::of(&c)
        };
        let (t, b) = generate_with(&c, 0, &truth);
        assert_eq!(b.len(), c.k, "{name}");
        // Slopes are drawn on rdis only.
        assert_eq!(b.iter().any(|u| u[1] != 0.0), c.slope, "{name}");
        let (_, id) = factor(&t, "id");
        let (time, group) = (numeric(&t, "time"), numeric(&t, "group"));
        let y: Vec<&[f64]> = RESPONSES.iter().map(|r| numeric(&t, r)).collect();
        let off: Vec<&[f64]> = (0..4).map(|j| numeric(&t, &format!("off{j}"))).collect();
        let [b0, b1, b2, b3] = truth.beta;
        for i in 0..t.n {
            let (tm, g) = (time[i], group[i]);
            let [u0, u1] = b[id[i] as usize];
            let xb = |c2: f64, c3: f64| b0 + b1 * tm + c2 * g + c3 * tm * g;
            assert_eq!(y[0][i], xb(b2, b3) + u0 + u1 * tm, "{name}: y_full row {i}");
            assert_eq!(y[1][i], xb(b2, 0.0) + u0 + u1 * tm, "{name}: y_0 row {i}");
            assert_eq!(y[2][i], xb(0.0, 0.0) + u0 + u1 * tm, "{name}: y_00 row {i}");
            assert_eq!(y[3][i], xb(b2, b3), "{name}: y_b0 row {i}");
            assert_eq!(y[4][i], xb(b2, 0.0), "{name}: y_0f row {i}");
            // Each offset is its own term of the truth, so a swapped column
            // fails exactly.
            let terms = [b0, b1 * tm, b2 * g, b3 * tm * g];
            for (j, term) in terms.into_iter().enumerate() {
                assert_eq!(off[j][i], term, "{name}: off{j} row {i}");
            }
        }
    }
}

/// Dataset 0 of six cells, one per response level, both random parts: the
/// rows, `Σgroup` over rows, and the sums of `y_full`, `y_0`, `y_00`, `y_b0`
/// and `y_0f`. Measured on 2026-10-13 with `commonstats` 0.2.2 and
/// `rand_philox` 0.2.1. A release of either that moves them is re-pinned here
/// with a provenance line naming both versions, never absorbed by a band.
const PINS: [(&str, usize, f64, [f64; 5]); 6] = [
    ("k10_m3_bern54_rdi", 18, 7.0, [10.0, 10.0, 10.0, 10.0, 13.0]),
    (
        "k20_m9_bern22_rdis",
        91,
        41.0,
        [16.0, 20.0, 30.0, 17.0, 18.0],
    ),
    (
        "k30_m17_bern10_rdi",
        273,
        105.0,
        [27.0, 22.0, 28.0, 19.0, 19.0],
    ),
    (
        "k50_m3_pois165_rdis",
        97,
        26.0,
        [158.0, 130.0, 154.0, 126.0, 131.0],
    ),
    (
        "k100_m9_pois034_rdi",
        561,
        230.0,
        [198.0, 192.0, 188.0, 129.0, 138.0],
    ),
    (
        "k10_m17_gauss_rdis",
        83,
        50.0,
        [
            53.749969221468334,
            52.78317497440115,
            36.72645877318504,
            4.812470037947638,
            16.575905255127687,
        ],
    ),
];

#[test]
fn first_datasets_are_pinned() {
    let mut moved = Vec::new();
    let (mut all_got, mut all_want) = (Vec::new(), Vec::new());
    for (name, n, sum_group, sums) in PINS {
        let t = generate(&cell(name), 0);
        // The dataset index enters the stream: dataset 1 is not dataset 0.
        assert!(
            contents(&generate(&cell(name), 1)) != contents(&t),
            "{name}: dataset 1 equals dataset 0"
        );
        let got_group: f64 = numeric(&t, "group").iter().sum();
        let got: Vec<f64> = RESPONSES
            .iter()
            .map(|r| numeric(&t, r).iter().sum())
            .collect();
        // Discrete sums are integers, exact; Gaussian sums EXACT. Every moved
        // pin is listed, for the re-pin.
        let same = |a: f64, b: f64| {
            if name.contains("gauss") {
                (a - b).abs() <= EXACT_REL * b.abs()
            } else {
                a == b
            }
        };
        let ok =
            t.n == n && got_group == sum_group && got.iter().zip(&sums).all(|(&a, &b)| same(a, b));
        if !ok {
            moved.push(format!("(\"{name}\", {}, {got_group:?}, {got:?}),", t.n));
        }
        all_got.extend([t.n as f64, got_group].into_iter().chain(got));
        all_want.extend([n as f64, sum_group].into_iter().chain(sums));
    }
    let what = format!("dataset 0 moved; measured:\n{}", moved.join("\n"));
    assert_exact(&all_got, &all_want, 1.0, &what);
}

/// Every cell of the gated set is a cell of the grid, so a misspelt name
/// cannot leave its gates unasserted.
#[test]
fn gated_cells_are_cells_of_the_grid() {
    let grid: BTreeSet<String> = CELLS.iter().map(Cell::name).collect();
    for gate in &bands::GATED {
        for c in gate.cells {
            assert!(
                grid.contains(*c),
                "{}: {c} is not a cell of the grid",
                gate.family
            );
        }
    }
}

/// The weighted cells of the Type I checks: each frozen design has the groups (or rows,
/// on a WLS cell) its id names, and dataset 0 of four cells is pinned: a WLS
/// cell, the junk rows, a slope the fit leaves out, a fitted slope.
#[test]
fn dcr_designs_read_and_first_datasets_are_pinned() {
    for id in DCR_TYPE1_CELLS.iter().chain(&DCR_LRT_CELLS) {
        let d = DcrDesign::load(id);
        let n = d.x.len();
        for len in [
            d.w.len(),
            d.noise_sd.len(),
            d.slope_sd.len(),
            d.null_y(0).len(),
        ] {
            assert_eq!(len, n, "{id}");
        }
        let size: usize = id
            .split('/')
            .nth(1)
            .unwrap()
            .trim_start_matches('n')
            .split('x')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        if id.starts_with("WLS/") {
            assert_eq!((d.groups, d.g.len(), n), (0, 0, size), "{id}");
        } else {
            assert_eq!((d.groups, d.g.len()), (size, n), "{id}");
        }
    }
    const PINS: [(&str, f64); 4] = [
        ("WLS/n20/wide/honest", -2.300111961096846),
        ("A/10x10/d1/junk/junk", 121.64578025833667),
        ("E/10x10/d1/missing_slope/honest", -20.17858471757822),
        ("S/50x10/d1/slope0.25/honest", 14.240091206780047),
    ];
    let got: Vec<f64> = PINS
        .iter()
        .map(|&(id, _)| DcrDesign::load(id).null_y(0).iter().sum())
        .collect();
    let moved: Vec<String> = PINS
        .iter()
        .zip(&got)
        .filter(|&(&(_, sum), &g)| (g - sum).abs() > EXACT_REL * sum.abs())
        .map(|(&(id, _), g)| format!("(\"{id}\", {g:?}),"))
        .collect();
    let want: Vec<f64> = PINS.iter().map(|&(_, sum)| sum).collect();
    let what = format!("dataset 0 moved; measured:\n{}", moved.join("\n"));
    assert_exact(&got, &want, 1.0, &what);
}
