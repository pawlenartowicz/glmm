# Using `glmm` from Rust

One page: a quick start, then four sections. The first three add complexity in
layers — cold fit, warm fit, advanced hot loop — each building on the last. The
fourth is a shorter, self-contained note on skipping the hand-built inputs via a
formula string.

(This page covers the Rust crate only — for the Python port, see
[`tutorial-python.md`](tutorial-python.md); for the R port,
[`tutorial-r.md`](tutorial-r.md).)

All inputs use **row-major** `f64` for the design matrix: `x[i * p + j]` is
row `i`, column `j`.

## Quick start

```bash
cargo add glmm
```

```rust
use glmm::formula::{fit, Column, Table};
use glmm::{BinomialLink, Family, FitOptions};

let table = Table::new(
    vec![
        ("y".into(), Column::Numeric(y)),
        ("passed".into(), Column::Numeric(passed)),
        ("x1".into(), Column::Numeric(x1)),
        ("x2".into(), Column::Numeric(x2)),
        ("subject".into(), Column::factor_from_labels(&subject)),
        ("school".into(), Column::factor_from_labels(&school)),
    ],
    n,
);

let opts = FitOptions::default();

// OLS: fixed effects only
let ols = fit("y ~ x1 * x2", &table, Family::Gaussian, &opts)?;

// LMM: correlated random intercept and slope (REML)
let lmm = fit("y ~ x1 + (1 + x1 | subject)", &table, Family::Gaussian, &opts)?;

// GLMM: binomial with a probit link, 7-node adaptive quadrature
let probit = Family::Binomial { link: BinomialLink::Probit };
let mut agq = FitOptions::default();
agq.nagq = 7;
let glmm = fit("passed ~ x1 + (1 | school)", &table, probit, &agq)?;

println!("{:?} {:?}", glmm.fit().beta(), glmm.fit().se());       // estimates and standard errors
println!("{} {}", glmm.fit().converged(), glmm.fit().singular()); // result flags
```

The sections below build the same inputs by hand, add warm starts, and show
the advanced hot-loop surface.

## 1. Cold fit — one call, one answer

`glmm::fit` is the entry point for a single, one-shot fit: you hand it a
`Data` (the design, the response, and for a mixed model the `GroupIds`, the
per-row grouping level), a `ModelSpec` (structure only — family, and
random-effect topology if any) and the `FitOptions`. It cold-starts the
optimizer internally and returns a `Fit`, or a `FitError` when an input is one
no fit can take.

```rust
use glmm::{Data, Family, FitOptions, GroupIds, ModelSpec, Re};

// 12 rows, 2 predictors (intercept + x1), 6 groups (2 rows per group).
let n = 12;
let p = 2;
let x: Vec<f64> = (0..n).flat_map(|i| [1.0, i as f64 * 0.1]).collect();
// y = 1 + 0.3·x1, plus a shift per group and a term that varies within a group
// (so the model does not fit y exactly).
let y: Vec<f64> = (0..n)
    .map(|i| 1.0 + 0.3 * (i as f64 * 0.1) + (i % 6) as f64 * 0.05 + ((i * 7) % 5) as f64 * 0.02)
    .collect();

// y ~ x1 + (1 | group) — Gaussian, random intercept: no random slope, one
// grouping factor only.
let model = ModelSpec::mixed(Family::Gaussian, Re::intercept());
let ids = GroupIds::new((0..n as u32).map(|i| i % 6).collect());
let data = Data::new(&x, &y, n, p).ids(&ids);

let opts = FitOptions::default(); // se_for: SeFor::All, an SE for both columns

let fit = glmm::fit(&data, &model, &opts)?;
assert!(fit.converged());
println!("beta = {:?}, se = {:?}", fit.beta(), fit.se());
```

Points worth knowing at this layer:

- `family: Family::Gaussian` + `re: None` fits OLS; `re: Some(..)` fits an LMM,
  by REML unless `FitOptions::reml` is `Some(false)` (ML).
  The same shape (`Family::Binomial{..}` / `Poisson{..}` / `Gamma{..}` /
  `NegativeBinomial{..}`) selects GLM (`re: None`) or GLMM (`re: Some`) —
  see the family table in [`supported_families.md`](supported_families.md).
- `ReStructure::extra_groupings` is a `Vec<Grouping>` — add one entry per
  *additional* grouping factor (crossed or nested) beyond the primary. This is
  how you fit **multiple/crossed/nested grouping factors** (in a formula, see
  [Three-level models](formula.md#three-level-models)): give each grouping
  its own `GroupIds::extra[g]` vector aligned 1:1, declaration order.
- `FitOptions::se_for` controls which columns get a standard error (default
  `SeFor::All`) — SE computation has a cost, so `SeFor::Only` asks for only
  the columns you need.
- `fit.converged() == false` signals a numerical failure (not a panic); check
  it before trusting `beta`/`se`. It reads `fit.diagnostics().converged` —
  everything the fit reports about *itself* (convergence, singularity, the
  aliased-column mask, the θ boundary state, any solver notes, and how the
  gradient search ended: `n_grad`, `outer_stop`, `outer_decrement`) lives on
  `fit.diagnostics()`, with `converged()`/`singular()`/`aliased()` kept as
  forwarding accessors for the three most-read ones.
- **Experimental: several cores in one fit.** In a build with the `parallel`
  cargo feature, an adaptive-quadrature fit (`nagq > 1`) of more than 256 rows
  runs on several cores. `opts.max_cores` sets how many: `None` (the default)
  uses the caller's rayon pool, `Some(1)` one core, `Some(n)` a pool of at most
  `n` threads of its own. The results are the same bits at every value, and
  `fit.diagnostics().cores_used` says how many cores the fit used. Inside your
  own rayon loop over many fits, `None` shares that loop's pool, so no extra
  threads start. Every other fit runs on one core.
- **Stopping a fit.** Give the options a flag and set it from another thread;
  the fit then returns `FitError::Cancelled` after the step it is in:

  ```rust
  let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
  opts.stop = Some(stop.clone());
  // in another thread: stop.store(true, std::sync::atomic::Ordering::Relaxed);
  ```
- **The envelope.** The dense ("NoZ") solver has capacity limits:
  `re.slopes.len() + 1 <= 8` (primary width) and up to 6 extra groupings
  (`glmm::limits::{MAX_PRIMARY_Q, MAX_EXTRA_GROUPINGS}`).
  An extra grouping that carries a random slope is routed internally to a sparse solver in every family (still just works — no API change). Which grouping comes first is the fit's choice, not the order you write them in: the grouping with the most random-effect columns (levels × (1 + slopes)) goes first, and a GLMM, or a Gaussian model fitted with `condvar` on, puts first a grouping that keeps the model on the dense solver when one does. So a lone slope grouping often goes first and fits on the dense solver.
  Outside the envelope, or with too many crossed levels, a mixed model is likewise routed to the sparse solver automatically. Every family fits either way, with no reachable panic.

**Degrees of freedom and contrasts.** A Gaussian mixed fit also carries
lmerTest's Satterthwaite degrees of freedom: one derivative pass after the
fit, with no refit, on by default (`FitOptions::satterthwaite`). They give t
tests where `se` alone gives only z:

```rust
use glmm::inference::{ContrastError, NoDfReason};

// Satterthwaite df of each target coefficient: the `df` column of lmerTest's
// `summary()`.
println!("df = {:?}", fit.coef_df());

// t test of one contrast lᵀβ = 0, `l` over all p columns: here the slope.
let t = fit.contrast_t(&[0.0, 1.0]).expect("a Gaussian LMM fit carries df");
println!("t = {} on {} df, p = {}", t.t, t.df, t.p_value);

// F test of Lβ = 0, `L` row-major (rows × p): here both coefficients.
let f = fit.contrast_f(&[1.0, 0.0, 0.0, 1.0], 2).expect("df");
println!("F({}, {}) = {}, p = {}", f.num_df, f.den_df, f.f, f.p_value);

// With the pass switched off, the contrasts say why there is no df.
let mut off = opts.clone();
off.satterthwaite = false;
let fit_off = glmm::fit(&data, &model, &off)?;
assert!(fit_off.coef_df().iter().all(|d| d.is_nan()));
assert_eq!(
    fit_off.contrast_t(&[0.0, 1.0]),
    Err(ContrastError::NoDf(NoDfReason::Disabled))
);
```

- `coef_df` is NaN on columns outside `se_for`, on aliased columns,
  and on every family without a df (binomial, Poisson, negative binomial,
  every GLMM). OLS and the Gamma and inverse-Gaussian GLMs with φ estimated
  carry the residual df `n − p` instead, whatever `satterthwaite` says, and
  their contrasts are the classical t and F.
- `contrast_t` returns lmerTest's `contest1D` (`estimate`, `se`, `t`, `df`,
  `p_value`), `contrast_f` its `contestMD` (`f`, `num_df`, `den_df`,
  `p_value`). Both read only what the pass left on the `Fit`. A contrast that
  touches an aliased column gives NaN fields and a
  `ContrastNote::AliasedColumn` in `notes`; a fit with no df gives
  `ContrastError::NoDf` with the reason, never a silent z test.
- When the pass cannot take the curvature at face value, the fit carries
  `Note::SatterthwaiteCurvature` in `diagnostics.notes`
  ([`warnings.md`](warnings.md) has the cases). The method is in
  [`algorithms-lmm.md`](algorithms-lmm.md#satterthwaite-degrees-of-freedom).

**R² and the ICC.** `fit.r2` gives the marginal and conditional R² of a mixed
model, and `fit.icc` its adjusted and unadjusted intraclass correlation over
all groupings, as `performance::r2_nakagawa` and `performance::icc` compute
them. `Fit` keeps neither the design nor the family, so both take the `Data`
and the `ModelSpec` the fit was made with:

```rust
let r2 = fit.r2(&data, &model)?;
let icc = fit.icc(&data, &model)?;
println!(
    "marginal R2 {:.3}, conditional R2 {:.3}, adjusted ICC {:.3}",
    r2.marginal, r2.conditional, icc.adjusted
);
```

- On a GLMM the residual variance is the lognormal approximation of the
  family's variance on the link scale. On a Poisson or negative binomial GLMM
  each call refits the null model (the intercept with the same random terms)
  once.
- A model without random effects, a Gamma model with the inverse link and an
  inverse-Gaussian model give `FitError::Unsupported`. A fit that did not
  converge gives NaN fields. A random-effect variance of 0 gives an ICC of 0
  and a conditional R² equal to the marginal one.

**Survey weights.** `Data::survey_weights(&w)` gives each row its sampling weight at every level. `w` holds one `Vec<f64>` per level, lowest first, each with one entry per row: `w[0]` is the row's unconditional weight, `w[1]` its level-2 unit's weight, and so on to the top level. Each level's weight is the same on every row of a unit of that level. There is one vector per grouping factor, plus one for the rows. The grouping factors must be nested, and which one is which level comes from the group ids. The fit then maximizes the pseudo-likelihood of Rabe-Hesketh and Skrondal (2006), the one WeMix uses. It is ML only, and its standard errors come from one sandwich covariance of all parameters.

```rust
// A level-1 weight per row, and a level-2 weight per group (group = i % 6).
let w1: Vec<f64> = (0..n).map(|i| 1.0 + (i % 3) as f64).collect();
let w2: Vec<f64> = (0..n).map(|i| 2.0 + (i % 6) as f64).collect();
let w = [w1, w2]; // bound before the call: a temporary would not outlive `data`
let data = Data::new(&x, &y, n, p).ids(&ids).survey_weights(&w);
let svy = glmm::fit(&data, &model, &opts)?;
let info = svy.survey().expect("a survey fit");
println!("{:?} units per grouping, levels {:?}", info.n_groups(), info.levels());
println!("{:?}", info.names()); // labels the rows and columns of info.vcov(): beta[k], cov[g][r,c], sigma2
println!("{:?} {:?}", info.estimate(), info.variance()); // each parameter's estimate, and whether it is a variance
```

- It takes a Gaussian model at any number of levels, and a binomial logit (0/1 response) or Poisson log model at two or three levels. On binomial and Poisson, the default `nagq = 0` (automatic) runs 25 nodes with at most 3 random effects over all levels, and the Laplace approximation with `Note::SurveyAgqNotUsed` above that; an explicit `nagq > 1` takes at most 3 random effects over all levels. A Gaussian survey fit does not read `nagq`. See [`troubleshooting.md`](troubleshooting.md#a-survey-binomial-or-poisson-fit-with-large-random-effect-sds) for when the number of nodes matters. Grouping factors that are not nested, or that group the rows the same way, are refused. `Data::weights`, `reml = Some(true)`, a `weight_power`, `se_type = Some(SeType::Model)`, `fit_with_start` and `loop_advanced`'s `fit_on` are refused. An aliased column is refused, not dropped.
- `n_groups()` has the number of units of each grouping factor, in declaration order. `levels()` has the grouping of each level above the rows, lowest first: `[1, 0]` when grouping 1 is nested in grouping 0. The sandwich is clustered at the top level.
- `se()` and `vcov()` are the coefficients' block of the sandwich. `contrast_t` is a z test, and `contrast_f` is a Wald χ² over its `r` independent rows, reported as `F = χ²/r` with infinite denominator df. `coef_df` is NaN.
- `r2`, `profile_intervals` and `Simulator::new` are refused. `icc` is refused with random slopes or on Poisson.
- `Data::survey_scaling(SurveyScaling::Size)` (or `SurveyScaling::Effective`) rescales the row weights within each unit of the lowest grouping before the fit, as Stata's `pwscale()` does. The default, `SurveyScaling::None`, uses them as given, as WeMix does.
- With a formula, set `lowered.survey = Some(vec![w1, w2])` (one `Vec<f64>` per level, lowest first) before `formula::fit_lowered`.
- [`coming-from-wemix.md`](coming-from-wemix.md) has the details.

## 2. Warm fit — reusing a previous solution

`glmm::fit_with_start` is `glmm::fit` plus one argument: a `StartValues` warm
start. This is the natural next step once you're fitting the *same model
shape* repeatedly with data that changes a little each time (e.g. bootstrap
resamples, an outer optimization loop, or refitting after adding a few rows) —
threading in the previous fit's β (and a θ the caller tracks itself) shortens the path to
convergence. `fit` is exactly `fit_with_start` with an empty `StartValues`, so nothing here
changes the *answer* — a warm start only changes how fast the optimizer gets
there; the fitted MLE is start-independent.

```rust
use glmm::{Data, StartValues};

// First fit, cold.
let fit1 = glmm::fit(&Data::new(&x, &y, n, p).ids(&ids), &model, &opts)?;

// ...data changes slightly (new resample, new batch, refit)...
let start = StartValues::new(fit1.beta().to_vec(), Vec::new()); // β only: `Fit` reports no θ
let fit2 = glmm::fit_with_start(&Data::new(&x2, &y2, n, p).ids(&ids), &model, &start, &opts)?;
```

Notes at this layer:

- `StartValues.beta` must have length `p`; `StartValues.theta` must match the
  model's RE θ width (primary `vech(Λ)` plus one `vech(Λ_g)` block per extra
  grouping — a mismatch is a `FitError::Start` at the call boundary, not a
  failure deep inside a kernel). Either may be left empty, which cold-starts
  that part as `fit` does: `Fit` reports the variance components
  (`varcorr(g)`), not θ, so a caller without its own θ passes β only. On an
  LMM, which warm-starts θ only, a β-only start is a cold start.
- For a fixed-only model (OLS/GLM) a warm start is a no-op — there's no
  optimizer state to seed — so just call `fit`.
- The LMM kernel only warm-starts `theta` (β is solved exactly given θ, so a
  β guess doesn't help it); GLMM warm-starts both.

## 3. Advanced — the `loop_advanced` hot-loop surface

For the tightest inner loop (thousands of near-identical fits — e.g. a Monte
Carlo power simulation), even `fit_with_start`'s per-call allocation is overhead you
may want to own yourself. The `loop_advanced` cargo feature lets you split the
fit in two: `build_workspace` classifies the design and allocates the solver's
per-shape buffers **once**, then `fit_on` solves each draw on that workspace.
(Not everything is hoisted: the GLMM offset vector is copied per call, and the
fixed-effect negative-binomial route allocates its own buffers per draw.)

```toml
[dependencies]
glmm = { version = "...", features = ["loop_advanced"] }
```

```rust
use glmm::loop_advanced::{build_workspace, fit_on};
use glmm::Data;

// `build_workspace` sizes the spec from the ids, as the stable entry does,
// and keeps them: every `fit_on` call fits those rows, so the `Data` passed
// to it carries no ids.
let mut ws = build_workspace(&model, &ids, n, p, &opts);

for draw in draws {
    let data = Data::new(&draw.x, &draw.y, n, p);
    let view = fit_on(&mut ws, &data, start.as_ref(), &opts)?;
    // Hot-loop reads, straight off the workspace slots — no `Fit` allocated:
    let significant = view.t_sq()[0] > crit && view.converged();
    // Or pay for the full result when you actually need it:
    // let fit = view.into_fit(&data, &model, &opts);
}
```

The loop tier runs no Satterthwaite pass by itself: a `Fit` that
`FitView::into_fit` assembles from an LMM workspace carries no df, and its
contrasts return `NoDfReason::StateMissing`. Ask for the df on the draws that
need them, after `fit_on` (or `fit_on_hinted`) and with the view dropped:

```rust
use glmm::loop_advanced::satterthwaite;

let mut df_out = vec![0.0; p];
let view = fit_on(&mut ws, &Data::new(&draw.x, &draw.y, n, p), start.as_ref(), &opts)?;
let converged = view.converged();
drop(view);
if converged {
    // Gaussian LMM workspaces only; NaN off the target columns.
    satterthwaite(&mut ws, &mut df_out)?;
}
```

It gives the stable path's `coef_df` for the draw, reads θ̂ without writing
it (so it and `curvature_hint` answer the same in either order), and keeps
its buffers on the workspace: a call after the first allocates only the
pseudo-inverse's blocks. Any other workspace returns
`Err(ContrastError::NoDf(NoDfReason::NotGaussianMixed))`, and a failed pass
returns `NoDfReason::Failed` with `df_out` all NaN. On a rank-deficient draw
the df are as untrustworthy as β̂, so read the diagnostics first, as below.

A pairwise contrast `β_p − β_n` has both reads too: its Wald t² from
`FitView::contrast_t_sq`, before `drop(view)`, and its df from
`satterthwaite_with_contrasts`, the same pass with a list of pairs:

```rust
use glmm::loop_advanced::satterthwaite_with_contrasts;

let (mut scratch, mut contrast_df) = (vec![0.0; p], vec![0.0; 1]);
let view = fit_on(&mut ws, &Data::new(&draw.x, &draw.y, n, p), start.as_ref(), &opts)?;
let t_sq = view.contrast_t_sq(1, 0, &mut scratch); // β_1 − β_0
let converged = view.converged();
drop(view);
if converged {
    satterthwaite_with_contrasts(&mut ws, &mut df_out, &[(1, 0)], &mut contrast_df)?;
}
```

The pair need not be a target, except on a negative binomial fit, where a
pair outside the `se_for` columns gives NaN. The df match
`Fit::contrast_t`'s, and `df_out` gets what `satterthwaite` gives. On a GLM
the t² takes φ = 1, as `var_diag` does: on a Gamma or inverse-Gaussian model
divide it by φ̂, which `view.dispersion()` returns.

`fit_on` panics rather than misroutes: the design shape (rows, predictors) and
the options frozen at build (`nagq`, the criterion `reml` resolves to on an
LMM, the number of SE columns, `max_cores`) must match the workspace
every call, and a `Data` with ids panics. On a mixed workspace every draw has
the row count you built with; on a fixed-only one row counts may vary below
it. Weights and offsets may change from call to call. Its one `Err` is
`FitError::Envelope`, on the draw that builds a sparse factor for a
random-effect pattern too large for it.

What it does **not** do is validate your data. `fit_with_start` checks start-value
lengths, weight and offset lengths and finiteness (returning a `FitError`), and it drops rank-deficient
fixed-effect columns and refits. `fit_on` does none of that — it trusts the
caller. A `StartValues.beta` or `StartValues.theta` of the wrong width or with
a non-finite entry, or a `dispersion` that is not finite and positive, is
dropped without an error, and that part cold-starts. A weights vector longer
than `n` is accepted and skews the LMM deviance and log-likelihood; non-finite
weights or offsets turn the fit into NaN, and the GLMM route panics on a length mismatch instead. Check these once
outside your loop.

This is the **unstable** surface — no semver guarantees, and it changes in any
release. It exists to serve one class of caller (warm-start simulation
loops); reach for it only once you've measured that `fit_with_start`'s
per-call cost actually matters for your loop. `fit`/`fit_with_start` route
through this same `build_workspace`/`fit_on` core — they allocate a throwaway
workspace per call and always assemble the full `Fit`. That shared core is the
point: the solver cannot drift between the stable entry and the loop tier. The
answers still can, on one input — a rank-deficient fixed-effect design.
`fit` runs the alias gate first, drops the redundant column and returns a
reduced fit. `fit_on` skips that gate on purpose — that is part of what you are
buying — and hands the full design to the solver, so one of two things comes
back: NaN with `converged: false`, or real numbers with an enormous standard
error and `ill_conditioned` set. Which one is settled by the arithmetic on that
draw, and you cannot predict it from the design or the route: the same route,
given the same kind of duplicated column at two sample sizes, can land on
opposite sides.

That makes checking your job. Call `FitView::diagnostics()` on **every** draw and
read `converged`, `ill_conditioned` and `se_unavailable` before you use the
numbers — a returned number is not evidence of a good fit, and `converged` alone
misses every draw that fit through badly conditioned. `pivot_col` names the
column to look at when the flag fires. `se_unavailable` (GLM and GLMM) marks a
converged draw whose estimates and deviance stand but whose standard errors and
`t_sq` are NaN; on a GLM it comes with `ill_conditioned`, and `pivot_col` names
the column that could not be separated from the others.
`loop_advanced` also re-exports the individual OLS/GLM/GLMM/LME kernels and
their scratch types, a level below this.

## 4. Parsing a formula instead of building inputs by hand

Building `x`/`ModelSpec`/`GroupIds` by hand (as above) is fine for a fixed,
known model shape. If you'd rather describe the model as an R-style formula
string and a data table, the `glmm::formula` module (the `formula` feature, on
by default) does the lowering:

```rust
use glmm::formula::{lower, Column, Table};
use glmm::{Family, FitOptions};

let table = Table::new(
    vec![
        ("y".into(), Column::Numeric(y_values)),
        ("x1".into(), Column::Numeric(x1_values)),
        ("group".into(), Column::factor_from_labels(&group_labels)),
    ],
    n,
);

let lo = lower("y ~ x1 + (1 | group)", &table, Family::Gaussian)?;
let fit = glmm::fit(&lo.data(), lo.spec(), &FitOptions::default())?;
```

`lower` parses the formula (`*` desugars to main effects + interaction, `A/B`
to nesting), discovers factor levels, builds the design matrix with treatment
contrasts (R's default), and returns everything `glmm::fit` needs (`lo.data()`,
`lo.spec()`) — including
`lo.col_names`, the coefficient name for each design column. The two stages
it runs, `parse` (data-free) and `materialize`, are public only with the
`orchestrate` feature, outside the semver promise; with default features,
call `lower` once per data table.

If you only need the kernel — the parse-once/fit-many hot path — take
`glmm = { version = "...", default-features = false }`; the formula module
disappears and the crate links no `regex`.
