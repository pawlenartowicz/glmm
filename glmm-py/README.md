# GLMM

[![License: LGPL-3.0-or-later](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)

**GLMM: mixed models from an R-style formula, with NumPy as the only dependency.**

**GLMM** fits ordinary least squares, generalized linear models, linear mixed
models and generalized linear mixed models from an R-style formula. It is the
Python package of the [GLMM engine](https://github.com/pawlenartowicz/glmm),
which also serves Rust and R.

## The idea

- **Accuracy first.** GLMM reaches the same log-likelihood as lme4, glmmTMB,
  MixedModels.jl and GLMMadaptive, or a better one.
- **Multi-solver.** Each model gets a method that suits it. Least squares uses
  a closed form, and GLMs use IRLS. Mixed models use BFGS where GLMM has a cheap
  exact gradient, and BOBYQA, which needs no gradient, elsewhere.
- **Fast.** GLMM is faster than these four packages on every model in the speed
  tests, and it uses little memory. Part of the time saved goes to extra checks
  during a fit, which catch hard models where a search would stop too early.

How it is validated, how the solvers work and why it is fast: see the [project README](https://github.com/pawlenartowicz/glmm#readme).

## Beta status and plans

GLMM is in beta. Not all features are implemented yet, and not all edge cases are tested. Every release is strictly tested on almost 1,000 test models and compared with other packages.

Planned next:
- lower memory use
- more than one start for fits that can stop at a worse local optimum
- an HTML report of a fit

## Install

```bash
pip install glmm
```

Requires Python 3.10+. The only runtime dependency is NumPy. GLMM also runs in
the browser under Pyodide: a Pyodide wheel is attached to each
[GitHub release](https://github.com/pawlenartowicz/glmm/releases).

## Quick start

`data` is any data table: a dict of columns, or a pandas / polars DataFrame.

```python
import glmm

# OLS: fixed effects only
fit = glmm.fit(data, "y ~ x1 * x2")

# LMM: correlated random intercept and slope (REML)
fit = glmm.fit(data, "y ~ x1 + (1 + x1 | subject)")

# The same LMM by maximum likelihood, as lme4's REML = FALSE
fit_ml = glmm.fit(data, "y ~ x1 + (1 + x1 | subject)", reml=False)

# GLMM: binomial with a probit link, 7-node adaptive quadrature
fit = glmm.fit(data, "passed ~ x1 + (1 | school)", "binomial", link="probit", nagq=7)

fit.summary()                     # coefficient table + variance components
fit.beta, fit.se                  # estimates and standard errors
fit.coef_df, fit.confint()        # t-test df (Satterthwaite on an LMM), intervals
fit.converged, fit.singular       # result flags
glmm.anova(fit)                   # tests of the fixed terms (Type III)
glmm.compare(data, "y ~ x1", "y ~ x1 + (1 | subject)")  # two nested models, fitted and compared
glmm.pairwise(fit, "f")           # pairwise comparisons of the levels of factor f (Holm)
fit.predict(new_data)             # predictions on new rows
```

## Cores

A fit by adaptive quadrature (`nagq` above 1) can use every core the process may use, or as many as `OMP_NUM_THREADS` says when that is smaller. `max_cores=n` limits it to `n` cores. Every other fit, and every survey-weighted fit, uses one core. The results are the same on any number of cores. Fits in several Python threads run at the same time: see [Running many fits](https://github.com/pawlenartowicz/glmm/blob/main/documentation/many-fits.md).

## Documentation

- [Python tutorial](https://github.com/pawlenartowicz/glmm/blob/main/documentation/tutorial-python.md):
  every option, the `Fit` object, and warm starts.
- [Worked examples](https://github.com/pawlenartowicz/glmm/blob/main/documentation/examples-python.md)
  on real datasets.
- [Coming from statsmodels](https://github.com/pawlenartowicz/glmm/blob/main/documentation/coming-from-statsmodels.md)
  and [coming from lme4](https://github.com/pawlenartowicz/glmm/blob/main/documentation/coming-from-lme4.md).
- [Coming from WeMix](https://github.com/pawlenartowicz/glmm/blob/main/documentation/coming-from-wemix.md): survey weights at every level of a nested model (`survey_weights`, `conditional_weights`), with WeMix's pseudo-likelihood and sandwich standard errors.
- [What the formula accepts](https://github.com/pawlenartowicz/glmm/blob/main/documentation/formula.md).
- [Tests of fixed terms and model comparisons](https://github.com/pawlenartowicz/glmm/blob/main/documentation/hypothesis-tests.md).
- [Fixes for common errors](https://github.com/pawlenartowicz/glmm/blob/main/documentation/troubleshooting.md).
- [All documentation](https://github.com/pawlenartowicz/glmm/blob/main/documentation/index.md).

## Citation

If you use GLMM in research, please cite:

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
