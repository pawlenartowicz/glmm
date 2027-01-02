#![cfg(feature = "formula")]
//! `FitOptions::stop` on every solver route: a set flag gives
//! `FitError::Cancelled`, an unset one changes no bit, and a flag set at any
//! moment of the fit gives either the full fit or the error, never a panic or
//! a half-finished result.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use glmm::formula::{lower, Column, Lowered, Table};
use glmm::{
    BinomialLink, Family, Fit, FitError, FitOptions, GammaLink, NegBinomialLink, Note, PoissonLink,
};

const N: usize = 240;
const LOGIT: Family = Family::Binomial {
    link: BinomialLink::Logit,
};
const POISSON: Family = Family::Poisson {
    link: PoissonLink::Log,
};
const NEG_BINOMIAL: Family = Family::NegativeBinomial {
    link: NegBinomialLink::Log,
};

/// `N` rows in 30 groups of `g` crossed with the 8 levels of `h`: covariate
/// `x`, a normal `y`, a binary `yb`, a count `yc` and a positive `yg`, each
/// with random intercepts and slopes in `g`.
fn table() -> Table {
    let mut state = 7u64;
    // splitmix64 as a uniform draw in (0, 1).
    let mut unif = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut noise = || (0..12).map(|_| unif()).sum::<f64>() - 6.0;
    let b: Vec<[f64; 2]> = (0..30).map(|_| [0.7 * noise(), 0.4 * noise()]).collect();
    let c: Vec<f64> = (0..8).map(|_| 0.4 * noise()).collect();
    let (g, h) = (|i: usize| i % 30, |i: usize| i / 30);
    let x: Vec<f64> = (0..N).map(|_| noise()).collect();
    let eta: Vec<f64> = (0..N)
        .map(|i| 0.5 + 0.3 * x[i] + b[g(i)][0] + b[g(i)][1] * x[i] + c[h(i)])
        .collect();
    let e: Vec<f64> = (0..N).map(|_| noise()).collect();
    let col = |f: &dyn Fn(usize) -> f64| Column::Numeric((0..N).map(f).collect());
    let labels = |f: &dyn Fn(usize) -> String| {
        Column::factor_from_labels(&(0..N).map(f).collect::<Vec<String>>())
    };
    Table::new(
        vec![
            ("y".into(), col(&|i| eta[i] + e[i])),
            ("yb".into(), col(&|i| f64::from(eta[i] + 1.6 * e[i] > 0.0))),
            ("yc".into(), col(&|i| (eta[i] + 0.6 * e[i]).exp().round())),
            ("yg".into(), col(&|i| (eta[i] + 0.4 * e[i]).exp())),
            ("x".into(), col(&|i| x[i])),
            ("g".into(), labels(&|i| format!("g{}", g(i)))),
            ("h".into(), labels(&|i| format!("h{}", h(i)))),
        ],
        N,
    )
}

struct Route {
    name: &'static str,
    model: Lowered,
    opts: FitOptions,
}

fn routes() -> Vec<Route> {
    let table = table();
    let route = |name, formula: &str, family| {
        let mut opts = FitOptions::default();
        opts.nagq = 1;
        Route {
            name,
            model: lower(formula, &table, family).unwrap(),
            opts,
        }
    };
    let mut out = vec![
        route("OLS", "y ~ x", Family::Gaussian),
        route("GLM", "yb ~ x", LOGIT),
        route("negative-binomial GLM", "yc ~ x", NEG_BINOMIAL),
        route("dense LMM", "y ~ x + (1 + x | g)", Family::Gaussian),
        // A random slope on a second grouping takes the sparse kernels.
        route(
            "sparse LMM",
            "y ~ x + (1 | g) + (1 + x | h)",
            Family::Gaussian,
        ),
        route("GLMM by BFGS", "yc ~ x + (1 + x | g)", POISSON),
        route("GLMM by BOBYQA", "yc ~ x + (1 | g)", POISSON),
        route("packed GLMM", "yc ~ x + (1 | g) + (1 + x | h)", POISSON),
        route("negative-binomial GLMM", "yc ~ x + (1 | g)", NEG_BINOMIAL),
        route(
            "Gamma GLMM",
            "yg ~ x + (1 + x | g)",
            Family::Gamma {
                link: GammaLink::Log,
            },
        ),
    ];

    let mut agq = route("adaptive quadrature", "yb ~ x + (1 | g)", LOGIT);
    agq.opts.nagq = 5;
    out.push(agq);

    for (name, formula, family) in [
        ("Gaussian survey", "y ~ x + (1 | g)", Family::Gaussian),
        ("binomial survey", "yb ~ x + (1 | g)", LOGIT),
    ] {
        let mut survey = route(name, formula, family);
        survey.opts.nagq = 3;
        let w1 = (0..N).map(|i| 1.0 + (i % 5) as f64 / 4.0).collect();
        let w2 = (0..N).map(|i| 1.0 + (i % 30 % 4) as f64 / 3.0).collect();
        survey.model.survey = Some(vec![w1, w2]);
        out.push(survey);
    }

    // One row off the common weight: its power runs to the bracket's end.
    let mut power = route("weight power", "y ~ x", Family::Gaussian);
    let r = {
        let fit = fit(&power, None).unwrap();
        let resid = |i: usize| match &table.columns[0].1 {
            Column::Numeric(y) => (y[i] - fit.fitted()[i]).abs(),
            _ => unreachable!("y is numeric"),
        };
        (0..N)
            .min_by(|&a, &b| resid(a).total_cmp(&resid(b)))
            .unwrap()
    };
    power.model.weights = Some((0..N).map(|i| if i == r { 3.0 } else { 1.0 }).collect());
    let at_bound = |n: &Note| matches!(n, Note::WeightPowerAtBound { .. });
    let full = fit(&power, None).unwrap();
    assert!(full.diagnostics().notes.iter().any(at_bound));
    out.push(power);
    out
}

fn fit(r: &Route, stop: Option<Arc<AtomicBool>>) -> Result<Fit, FitError> {
    let mut opts = r.opts.clone();
    opts.stop = stop;
    glmm::fit(&r.model.data(), r.model.spec(), &opts)
}

fn bits(f: &Fit) -> (Vec<u64>, String) {
    let numbers = [f.beta(), f.se(), f.fitted(), &[f.loglik()]].concat();
    (
        numbers.into_iter().map(f64::to_bits).collect(),
        format!("{:?}", f.diagnostics().notes),
    )
}

fn flag(set: bool) -> Option<Arc<AtomicBool>> {
    Some(Arc::new(AtomicBool::new(set)))
}

#[test]
fn every_route_stops_cleanly_at_any_moment() {
    let routes = routes();
    let mut stopped = 0;
    for r in &routes {
        let full = bits(&fit(r, None).unwrap());
        let start = Instant::now();
        let unset = fit(r, flag(false)).unwrap();
        let took = start.elapsed();
        assert_eq!(bits(&unset), full, "{}: an unset flag", r.name);
        let e = fit(r, flag(true)).err().expect("a stopped fit");
        assert!(matches!(e, FitError::Cancelled(_)), "{}: {e:?}", r.name);
        assert_eq!(e.to_string(), "the fit was stopped");

        for i in 0..20u32 {
            let stop = flag(false);
            let set = stop.clone().unwrap();
            let got = std::thread::scope(|s| {
                s.spawn(move || {
                    std::thread::sleep(took * i / 20);
                    set.store(true, Ordering::Relaxed);
                });
                fit(r, stop)
            });
            match got {
                Err(FitError::Cancelled(_)) => stopped += 1,
                Ok(f) => assert_eq!(bits(&f), full, "{}: stopped at {i}/20", r.name),
                Err(e) => panic!("{}: stopped at {i}/20: {e}", r.name),
            }
        }
    }
    assert_eq!(routes.len(), 14);
    assert!(stopped > 0, "no fit was stopped");
}

/// A workspace whose fit was stopped fits again, without a flag, to the bits
/// of a fresh workspace.
#[cfg(feature = "loop_advanced")]
#[test]
fn a_stopped_workspace_fits_again() {
    use glmm::loop_advanced::{build_workspace, fit_on, FitWorkspace};
    use glmm::Data;

    let mut checked = 0;
    for r in routes()
        .iter()
        .filter(|r| ["dense LMM", "sparse LMM", "GLMM by BFGS", "packed GLMM"].contains(&r.name))
    {
        let m = &r.model;
        let ids = &m.ids;
        let data = Data::new(&m.x, &m.y, m.n, m.p).re_columns(&m.re_columns, m.re_p);
        let spec = m.spec();
        let build = || build_workspace(spec, ids, N, m.p, &r.opts);
        let run = |ws: &mut FitWorkspace, stop| {
            let mut opts = r.opts.clone();
            opts.stop = stop;
            fit_on(ws, &data, None, &opts).map(|v| bits(&v.into_fit(&data, spec, &opts)))
        };
        let fresh = run(&mut build(), None).unwrap();
        let mut ws = build();
        let e = run(&mut ws, flag(true)).unwrap_err();
        assert!(matches!(e, FitError::Cancelled(_)), "{}: {e:?}", r.name);
        assert_eq!(run(&mut ws, None).unwrap(), fresh, "{}", r.name);
        checked += 1;
    }
    assert_eq!(checked, 4);
}

/// The quadrature route with an unset flag: the same bits on one core and four.
#[cfg(feature = "parallel")]
#[test]
fn an_unset_flag_changes_no_bit_at_any_core_count() {
    let mut routes = routes();
    let r = routes
        .iter_mut()
        .find(|r| r.name == "adaptive quadrature")
        .unwrap();
    let full = bits(&fit(r, None).unwrap());
    for cores in [1, 4] {
        r.opts.max_cores = std::num::NonZeroUsize::new(cores);
        assert_eq!(bits(&fit(r, flag(false)).unwrap()), full, "{cores} cores");
    }
}
