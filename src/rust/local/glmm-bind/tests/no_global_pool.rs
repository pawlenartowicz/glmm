//! No port call builds rayon's global pool: its threads would outlive the
//! call, and a forked child would inherit the pool without them. The test is
//! the only one in its binary, so nothing else can build that pool first.

mod common;

use common::{available, clustered, field, fit_args, rec, text};
use glmm_bind::{call, Port, Value};

#[test]
fn no_port_call_builds_the_global_pool() {
    let (numeric, factors) = clustered();
    let fit = |formula: &str, family: &str, link: &str, nagq: i64, anova_test: &str| {
        let mut args = fit_args(formula, numeric.clone(), factors.clone(), 0);
        args.set("family", text(family));
        args.set("link", text(link));
        args.set("nagq", Value::I64(nagq));
        args.set("anova_test", text(anova_test));
        let out = call(Port::Python, "fit", args).unwrap();
        assert_eq!(field(&out, "converged"), &Value::Bool(true), "{formula}");
        // Blocks ran on several cores, so the fit could have used the global pool.
        let threaded = matches!(field(&out, "cores_used"), Value::I64(k) if *k > 1);
        assert_eq!(threaded, nagq > 1 && available() > 1, "{formula} {family}");
        out
    };
    fit("y ~ x + z", "gaussian", "identity", 1, "auto");
    fit("y ~ x + (1 | g)", "gaussian", "identity", 1, "auto");
    fit(
        "y ~ x + (1 | g) + (1 | h)",
        "gaussian",
        "identity",
        1,
        "auto",
    );
    fit("yb ~ x + z", "binomial", "logit", 1, "auto");
    fit("yb ~ x + (1 | g)", "binomial", "logit", 1, "auto");
    fit("yb ~ x + (1 | g)", "binomial", "logit", 5, "LRT");
    fit("yc ~ x + (1 | g) + (1 | h)", "poisson", "log", 1, "LRT");
    fit("yc ~ x + (1 | g)", "negativebinomial", "log", 5, "auto");

    // A Poisson `effect_sizes` refits the null model with the fit's nodes.
    let formula = "yc ~ x + (1 | g)";
    let stored = fit(formula, "poisson", "log", 5, "auto");
    let data = |formula: (&'static str, Value)| {
        rec(vec![
            formula,
            ("numeric", Value::Record(numeric.clone())),
            ("factors", Value::Record(factors.clone())),
            ("family", text("poisson")),
            ("link", text("log")),
        ])
    };
    let mut args = data(("formula", text(formula)));
    args.push("parts", stored.clone());
    for k in ["aliased", "converged", "objective", "objective_nodes"] {
        args.push(k, field(&stored, k).clone());
    }
    args.push("null_refit", Value::Bool(true));
    let sizes = call(Port::Python, "effect_sizes", args).unwrap();
    let marginal = field(&sizes, "marginal");
    assert!(
        matches!(marginal, Value::F64(v) if v.is_finite()),
        "{marginal:?}"
    );

    let mut args = data(("f0", text(formula)));
    args.push("f1", text("yc ~ x + z + (1 | g)"));
    args.push("nagq", Value::I64(5));
    args.push("row_base", Value::I64(0));
    call(Port::Python, "compare", args).unwrap();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global();
    assert!(pool.is_ok(), "a call built the global pool: {pool:?}");
}
