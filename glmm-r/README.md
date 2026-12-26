# fastglmm

**`fastglmm`: lme4-style formulas on the GLMM engine.**

**fastglmm** fits ordinary least squares, generalized linear models, linear
mixed models and generalized linear mixed models from an lme4-style formula. It
is the R package of the [GLMM engine](https://github.com/pawlenartowicz/glmm),
which also serves Rust and Python. It is called fastglmm because CRAN already
has a different package named `glmm`.

## The idea

- **Accuracy first.** The GLMM engine reaches the same log-likelihood as lme4,
  glmmTMB, MixedModels.jl and GLMMadaptive, or a better one.
- **Multi-solver.** Each model gets a method that suits it. Least squares uses
  a closed form, and GLMs use IRLS. Mixed models use BFGS where the engine has
  a cheap exact gradient, and BOBYQA, which needs no gradient, elsewhere.
- **Fast.** The engine is faster than these four packages on every model in the
  speed tests, and it uses little memory. Part of the time saved goes to extra
  checks during a fit, which catch hard models where a search would stop too
  early.

How it is validated, how the solvers work and why it is fast: see the [project README](https://github.com/pawlenartowicz/glmm#readme).

## Beta status and plans

GLMM is in beta. Not all features are implemented yet, and not all edge cases are tested. Every release is strictly tested on almost 1,000 test models and compared with other packages.

Planned next:
- lower memory use
- more than one start for fits that can stop at a worse local optimum
- an HTML report of a fit

## Install

From r-universe:

```r
install.packages("fastglmm", repos = c("https://pawlenartowicz.r-universe.dev", getOption("repos")))
```

Building from source, for example from a clone of the repository, needs Rust:
`cargo` and `rustc >= 1.85` on the `PATH`.

```r
# in the glmm-r/ folder of a clone of github.com/pawlenartowicz/glmm
install.packages(".", repos = NULL, type = "source")
```

## Quick start

```r
library(fastglmm)

# OLS: fixed effects only
fit <- fastglmm(y ~ x1 * x2, data)

# LMM: correlated random intercept and slope (REML)
fit <- fastglmm(y ~ x1 + (1 + x1 | subject), data)

# The same LMM by maximum likelihood, as lmer(REML = FALSE)
fit_ml <- fastglmm(y ~ x1 + (1 + x1 | subject), data, REML = FALSE)

# GLMM: binomial with a probit link, 7-node adaptive quadrature
fit <- fastglmm(passed ~ x1 + (1 | school), data,
                family = binomial(link = "probit"), nAGQ = 7)

summary(fit)     # coefficients + variance components; Satterthwaite t on an LMM
fixef(fit)       # fixed effects
vcov(fit)        # full Wald covariance
VarCorr(fit)     # SD/correlation-scale variance components, lme4-shaped
confint(fit)     # Wald intervals on the summary's t or z quantiles
fit$singular     # boundary-fit flag, lme4's condition
anova(fit)       # tests of the fixed terms (Type III)
compare(data, y ~ x1, y ~ x1 + (1 | subject))  # two nested models, fitted and compared
pairwise(fit, "f")   # pairwise comparisons of the levels of factor f (Holm)
predict(fit, newdata = new_data)  # predictions on new rows
```

`nAGQ = k` (odd, up to 25) turns on adaptive quadrature for binomial, Poisson, negative binomial and Gamma models with one grouping factor and up to 3 random effects per group. With two or more grouping factors it is an error, as in lme4: use `nAGQ = 1`. With more than 3 random effects per group, fastglmm **warns and uses Laplace instead**, where lme4 stops with an error, so watch for the warning.

## Cores

A fit by adaptive quadrature (`nAGQ` above 1) can use every core the R process may use, or as many as `getOption("mc.cores")` or `OMP_THREAD_LIMIT` says when that is smaller. `max_cores = n` limits it to `n` cores. Every other fit, and every survey-weighted fit, uses one core. The results are the same on any number of cores. To run many fits at once with `parallel::mclapply` or `parallel::parLapply`, see [Running many fits](https://github.com/pawlenartowicz/glmm/blob/main/documentation/many-fits.md).

## Documentation

- [R tutorial](https://github.com/pawlenartowicz/glmm/blob/main/documentation/tutorial-r.md):
  formula in, fit out, every option, reading the result, and warm starts.
- [Worked examples](https://github.com/pawlenartowicz/glmm/blob/main/documentation/examples-r.md)
  on real datasets.
- [Coming from lme4](https://github.com/pawlenartowicz/glmm/blob/main/documentation/coming-from-lme4.md).
- [Coming from WeMix](https://github.com/pawlenartowicz/glmm/blob/main/documentation/coming-from-wemix.md): survey weights at every level of a nested model (`survey_weights`, `cWeights`), with WeMix's pseudo-likelihood and sandwich standard errors.
- [What the formula accepts](https://github.com/pawlenartowicz/glmm/blob/main/documentation/formula.md).
- [Tests of fixed terms and model comparisons](https://github.com/pawlenartowicz/glmm/blob/main/documentation/hypothesis-tests.md).
- [Fixes for common errors](https://github.com/pawlenartowicz/glmm/blob/main/documentation/troubleshooting.md).
- [All documentation](https://github.com/pawlenartowicz/glmm/blob/main/documentation/index.md).

## Citation

If you use fastglmm in research, please cite:

Lenartowicz, P. (2026). GLMM: Mixed-model fitting in Rust, Python and R [Computer software]. https://github.com/pawlenartowicz/glmm

```bibtex
@software{glmm2026,
  author = {Lenartowicz, Pawe{\l}},
  title  = {{GLMM}: Mixed-Model Fitting in Rust, Python and R},
  year   = {2026},
  url    = {https://github.com/pawlenartowicz/glmm}
}
```

## License

`LGPL-3.0-or-later`.

---
**Paweł Lenartowicz** — [Personal site](https://pawlenartowicz.pl) · [GitHub](https://github.com/pawlenartowicz/) · [ORCID](https://orcid.org/0000-0002-6906-7217)
