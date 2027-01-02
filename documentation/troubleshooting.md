# Troubleshooting

See [`warnings.md`](warnings.md) for every warning and error a fit can raise
and what to do about it.

## The fit is singular

`singular` means a random-effect variance component landed at, or negligibly
close to, the boundary (zero) — the same condition lme4 flags with
`isSingular()`. See
[`conventions.md#flags-on-the-result`](conventions.md#flags-on-the-result)
for exactly how it's computed. It is not an error: the fit is a valid point
estimate, just one where the data can't support the random-effect structure
you asked for. Simplify the RE structure — drop a random slope, drop a
grouping factor — and refit.

## Warning: Nearly collinear columns

Two or more fixed-effect columns are near-collinear but not exactly
redundant — the design is computable and the fit is real. The estimates are
honest and the standard errors are large, because the data genuinely cannot
separate the entangled columns. This is not a failure: `converged` stays
`true`, and no column is dropped (contrast an *aliased* column, which is
exactly redundant and is dropped, with `beta`/`se` reported as `NaN`).

The warning names one column — the one the pivot search happened to reach —
but its entangled partners are **not** named; the search finds the
worst-conditioned column, not the full set it is confounded with. To fix it,
drop or combine the predictors that are actually measuring the same thing.
The check runs on the design glmm fits internally, whose columns are already
centered and scaled, so rescaling or centering a column on its own does not
change it; centering a variable before it enters an interaction or polynomial
term changes those columns and can. See
[`conventions.md#flags-on-the-result`](conventions.md#flags-on-the-result) for
where this sits in the `diagnostics` channel.

## Warning: Simpler standard errors used

`wald_se="hessian"` (Python) / `wald.se = "hessian"` (R) was requested, but
the joint Hessian this GLMM's SE pass builds was not usable. Either it was
not positive definite, or the fit took the finite-difference Hessian (the
fallback of the exact pass) and a perturbed deviance evaluation it needed was
non-finite. The fit falls back to the RX/Schur
standard errors instead: `se`/`vcov` are still filled (from the fallback),
but `stddev_se` (the standard errors of the random-effect standard
deviations) stays `NaN`, since only the joint-Hessian route can fill it. This
never fires under `wald_se="rx"`, which never attempts the joint Hessian in
the first place. If you need `stddev_se`, try simplifying the random-effect
structure or switching to `wald_se="rx"` to avoid the failed attempt
entirely.

## converged is false

`converged` reports whether the optimizer reached its convergence criterion.
What `false` means for the rest of the result depends on how the fit ended:
see [`conventions.md#flags-on-the-result`](conventions.md#flags-on-the-result)
for the exact per-field fallback, and `warnings.md` for the severe warning
that always comes with it (exactly one says why the fit did not converge):

- **A budget stop on an LMM or GLMM** (`search_limit`): the search used its
  evaluation budget before settling. Coefficients, standard errors, the
  covariance matrix, dispersion and `varcorr` are all reported at the
  best point the search found. `stddev_se` is NaN, one entry per vech
  element, and `fitted` and the random-effect modes are NaN; a GLMM's `df` is 0 (an LMM's is its usual value, since the
  budget stop does not change how many parameters it counted). Nothing checks
  how close that point is to the optimum.
- **A failed fit** (`fit_failed`, `glm_diverged`, `design_unsolvable`,
  `constant_response`, `too_few_rows`, `no_coefficients`,
  `dispersion_at_limit`): the fit stopped on
  a degenerate configuration and reports no estimates: every relevant field
  is NaN or empty.

First thing to check: whether the model is too rich for the data, with too
many random-effect parameters for the number of clusters or groups you have.
The units of the predictors do not matter: glmm centers and scales the design
internally before it fits, so rescaling a predictor does not change the
search. Nearly collinear predictors still do. There is no multistart or retry knob to
reach for here. `fit` starts from one point. On some models it reruns the
search by itself, with another search method or (a Gamma GLMM with the
inverse link) on another scale, and it reports honestly if the fit still did
not converge.

A GLM whose design columns are nearly collinear (to about 1 part in 1e15 once
the fit's weights are applied) can stop with `glm_diverged` as if the data
were separated, even though they have a finite maximum; at that point f64
cannot determine β.

## A converged fit ends a few units above its optimum

A Poisson GLMM fitted with adaptive quadrature (`nagq > 1`) whose fitted means
span about 14 powers of ten has a deviance near 1e12. At that size the
deviance is known only to about 0.1 unit. Such a fit can report `converged`
and still end up to about 10 units above its optimum, a relative error of a
few times 1e-12. A difference of deviances between two such fits, as in a
likelihood-ratio test, carries the same error.

## A survey binomial or Poisson fit with large random-effect SDs

A survey-weighted binomial or Poisson fit approximates the integral over each group's random effects by adaptive quadrature: `nagq` nodes per random effect (`nAGQ` in R), placed around the group's mode. The Laplace approximation, `nagq = 1`, is the one-node case. By default (`nagq=None` / `nAGQ = NULL`) a survey fit uses 25 nodes, the largest count glmm has, when the model has at most 3 random effects over all levels, and the Laplace approximation with an `agq_fallback` warning when it has more. When a random-effect SD is large, several units on the link scale, fewer nodes can be off by tens or hundreds of deviance units. The search sees only the approximation, so it can report `converged` at a point that is not the best one, sometimes with a variance at exactly 0. No warning is raised for this.

On one simulated three-level binomial data set with a class SD of about 9 on the logit scale, the 13-node fit (WeMix's default) converged at a point whose exact deviance was 278 units above the best point found. At that point the 13-node deviance was 243 units below the exact one.

On simulated data (198 three-level binomial and Poisson survey fits), even 25 nodes were off by several units at the estimate when an SD was above about 4. On survey fits such SDs usually come from the weights: weights that vary strongly within a cluster and depend on a rare outcome inflate the variance estimates of the pseudo-likelihood itself, whatever the number of nodes. Scaling the weights (`survey_scaling`) reduces this; it does not remove it.

To check a fit, refit it at 13 nodes and compare. On a survey fit, divide the deviance change by the mean row weight. A change above a few tenths, or an estimate that moves by more than its standard error, means the estimate is not reliable. WeMix uses the same approximation and has the same problem.

## Warning: Implausibly large random effects

On 0/1 data with few rows or few events per group, the Laplace approximation can have its lowest deviance at random-effect SDs of 50 to 120 when the true SDs are 1. A group with only zeros costs nothing under Laplace, however large the SD is. The search finds that point and the fit reports `converged`, so a better start does not help. The warning is raised when the random effects together have an SD above 10 on the logit scale (5.5 on probit, 7 on cloglog).

We saw this on simulated crossed data, `y ~ 1 + (1 | subject) + (1 | item)` with both SDs 1 and 2 or more rows per subject. It happened in 57% of the fits with 0.1 to 0.2 rare outcomes per subject, in 3% with 0.4 to 0.5, and in none above 0.75. It also happens with one grouping factor, when the groups have 1 to 3 rows, and there also with about half ones.

With one grouping factor and at most 3 random effects, refit with `nagq=25` (`nAGQ = 25` in R). With crossed or nested groupings glmm has no better method yet: collect more rows or events per group, or drop a grouping. If the SD on your data is really above 10, the warning is raised too.

## When to use 25 quadrature nodes on an ordinary GLMM

An ordinary binomial or Poisson GLMM (without survey weights) uses the Laplace approximation by default. With one grouping factor it takes `nagq > 1`. Use `nagq = 25` when a random-effect SD is large (above about 2 on the link scale), the outcome is rare (prevalence below about 0.1), or the clusters are small. On the simulated data above, no fit with all SDs at or below 1 had a 13-node error worth noting, and every fit with an SD above 4 had one. To check a fit, refit it at 13 nodes and compare, as above.

## A fit with two large crossed groupings is slow

Some data link the levels of two crossed groupings at random, for example people who move between firms, fitted as `y ~ x + (1 | person) + (1 | firm)`. When both groupings have many levels, such a fit slows down sharply as the number of firms grows. Once the people are eliminated, two firms are linked whenever one person worked at both. With movers spread at random over all firms, the sparse Cholesky factor of this firm-by-firm block fills about 18% of a dense triangle, whatever the number of firms. So its memory grows with the square of the number of firms, and its time close to the cube.

We measured this on simulated data with 15 people per firm, factoring the firm-by-firm block with CHOLMOD (R's `Matrix` package). From 2,500 to 20,000 firms the factor filled 17.5% to 18.7% of the dense triangle, and its time grew four to six times with each doubling. At 20,000 firms the factor held 35 million nonzeros and took 13.6 seconds, and a fit repeats this factorization at every step of its search. A different ordering or a different sparse library does not remove this fill-in, and glmm has no setting that avoids it.

## Quasi-likelihood dispersion: not implemented

One combination has an approved design but no kernel support yet, and
raises a clean error (`ValueError`) rather than silently falling back to
something close: quasi-likelihood `dispersion=` on binomial/Poisson.

`family="inversegaussian"` (fixed-effect GLM only — mixed models fault with a
message naming the deferral) and `link="cloglog"` (GLM and GLMM) are both
implemented.

If you hit this gap, there's nothing to configure around
it — wait for the knob to land, or restructure the model to avoid it
(e.g. drop the `dispersion=` request).

## Warning: falling back to Laplace

`nagq`/`nAGQ` only takes effect on one shape: a binomial, Poisson, negative-binomial or Gamma GLMM with a single grouping factor and up to 3 random effects per group, with an odd node count up to 25. With more random effects per group, Python and R warn and fall back to Laplace (`nAGQ = 1`) instead of using the requested node count; Rust refuses the model. With two or more grouping factors, nested or crossed, `nagq` above 1 is an error that says to use `nagq=1` / `nAGQ = 1`. On a Gaussian model or a model without random effects there is nothing to approximate, so `nagq` above 1 raises an `argument_ignored` note instead.

A binomial or Poisson survey fit with the default `nagq` (`None` / `NULL`) gets the same warning when the model has more than 3 random effects over all levels: it is fitted with the Laplace approximation instead of 25 nodes. Pass `nagq=1` / `nAGQ = 1` to choose Laplace without the warning.

lme4 errors when there are too many random effects per group, rather than falling back, so a script that worked in lme4 with such an `nAGQ` won't fail the same way here — it will fit, but on Laplace, and the answer will differ slightly from what an actual adaptive-quadrature run would give. Watch for the warning; if you see it, either narrow the model to the eligible shape or treat the result as a Laplace fit.

## My formula is rejected

The formula parser accepts bare column names, `- 1`/`0 +`, a small whitelist
of transforms (`log(x)`, `sqrt(x)`, `exp(x)`, `I(x^2)`), `offset()`, and
`cbind(s, f)` on the response — but not R's general function-call syntax:
`poly(x, 2)`, nested calls, arithmetic inside a call, `.`, and `contrasts=`
are all clear parse-time errors, never a silent reinterpretation. See
[`formula.md#not-accepted-and-the-workaround`](formula.md#not-accepted-and-the-workaround)
for the full list and the workaround for each.

## coef() errors

These aren't missing by oversight — the ports error, naming the reason, on
anything the kernel can't compute honestly rather than returning a
fixed-effects-only or otherwise silently different answer. `ranef()`,
`fitted()`, `residuals()` and `logLik()`/`AIC()`/`BIC()` are implemented and
not part of this list. See
[`coming-from-lme4.md#what-is-deliberately-missing`](coming-from-lme4.md#what-is-deliberately-missing)
for what's blocked and why.
