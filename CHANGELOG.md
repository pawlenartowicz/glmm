# Changelog

All notable changes to the `glmm` crate are recorded here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The Python package (`glmm` on PyPI) is versioned in lockstep with the crate and shares these entries; Python-specific and R-specific notes are marked. `loop_advanced`, `orchestrate`, `parallel` and `counters` are unstable features with no semver guarantee.

## [0.11.1] — 2027-01-02

### Added

- A warning, `random_effects_implausible`, when a binomial mixed model fitted with the Laplace approximation ends at a random-effect standard deviation above 10 on the logit scale (5.5 on probit, 7 on cloglog). Such a fit used to report `converged` with no warning. No estimate changes.

### Fixed

- A Bernoulli fit with `nagq > 1` and a very large random-effect SD, started from given values, no longer reports a wrong log-likelihood as converged. This also corrects the likelihood-ratio rows of `term_tests` (`anova(test = "LRT")` in Python and R), which had the same error on such data.
- A fit with `nagq > 1` and one random effect could stop far from the optimum and report convergence, on binomial data with about a million or more trials per row and on Gamma data with very uneven prior weights and a small dispersion. Other fits with `nagq > 1` and one random effect move slightly: on the validation grid, coefficients by less than 0.0001 standard errors, and standard errors and random-effect SDs by about one part in a million or less.
- A mixed model other than a Gaussian one, started from a very large random-effect SD (above 10 on the fit's standardized scale), could converge at a worse optimum than the same fit without a start. It now also runs the search without the start and keeps the better result, which about doubles the time of such a fit. Likelihood-ratio tests start their refits this way.
- A fit with `nagq > 1` and two or three random effects could report a false optimum as converged when a random-effect variance is near 0. The quadrature nodes now follow the random-effect covariance, so equal models have equal likelihoods, and a random effect with variance 0 no longer changes the likelihood. Every such fit on binomial, Poisson, negative binomial or Gamma data moves a little. A survey-weighted fit with a random slope starts from such a fit and moves by less than one part in a million.
- Standard errors of a mixed model with a random-effect variance of exactly 0 could fall back to the less accurate `Rx` form (the `HessianSeFallback` note). They now come from the Hessian of the model without that variance.

## [0.11.0] — 2026-12-22

Gaussian survey fits and fits with a nearly collinear column can change, and `simulate()` and the exact restricted likelihood-ratio test make other random draws. Every other result is the same or moves by rounding only.

### Added

- Ctrl+C stops a running fit in Python (`KeyboardInterrupt`) and R (an `interrupt` condition). In Rust, set `FitOptions::stop` from another thread; the fit returns `FitError::Cancelled`.
- `max_cores`: how many cores a fit with `nagq > 1` may use (`FitOptions::max_cores` in builds with `parallel`, `glmm.fit` / `glmm.compare` in Python, `fastglmm()` / `compare()` in R). The default in Python and R is every core the process may use, within `OMP_NUM_THREADS` (Python) or `mc.cores` and `OMP_THREAD_LIMIT` (R). A survey fit always uses one.
- The cores allowed and used are reported: `Diagnostics::cores_used`, and `cores_allowed` and `cores_used` on the Python and R fits.
- `formula::anova::DEFAULT_SEED` and `formula::anova::DEFAULT_NSIM`.
- R: the source package lists the licence and authors of every bundled crate in `inst/AUTHORS`.

### Changed

- Breaking (Python, R): `condvar` defaults to `False` / `FALSE`. Conditional variances of the random effects (`postvar`, `condsd`, `postVar`), and `predict` SEs and future bounds given the random effects, need `condvar=True` / `condvar = TRUE`.
- Breaking: `formula::ParseError`, `formula::Error`, `formula::ReGroupInfo`, `formula::RanefBlock` and `formula::anova::CompareOptions` are `#[non_exhaustive]`.
- Breaking: `formula::Table` is `#[non_exhaustive]`. Build it with `Table::new(columns, n)`.
- Breaking: `WaldSe`, `SeFor`, `SurveyScaling`, `formula::Column`, `formula::anova::SsType` and `formula::pairwise::By` are `#[non_exhaustive]`. A `match` on one needs a wildcard arm.
- `simulate()` gives other draws for the same seed, and the p-value of an exact restricted likelihood-ratio test can move within its Monte Carlo error. `commonstats` moves to 0.5 and draws in a new way. The draws are still the same at every thread count, but between platforms they can now differ in the last digits.
- A fit with `nagq > 1` on more than 256 rows uses several cores by default in Python and R, and in Rust's `fit` built with `parallel`. Results are the same bits on any number of cores. Pass `max_cores = 1` when your own code already runs many fits at once.
- Python: calls into the native code release the GIL, so fits in several threads run at the same time.
- Gaussian survey fits are faster, and stay accurate when the response is large against its residuals.
- `predict` computes the bounds for a new observation faster: about 7 times for Gamma, 5 for Poisson, 3 for binomial and 1.7 for negative binomial.
- A predictor with a very small spread for its size (such as `x + 1e8`) is kept next to an intercept, where lme4 and `lm` drop it.
- The likelihood-ratio note that the larger model did not reach its optimum appears below -2e-4, not -8e-5.

### Removed

- Breaking: `FitOptions::parallel_inner`. Use `max_cores`: `Some(1)` for `false`, `Some(n)` for `true`.
- Breaking: `glmm::WEIGHT_POWER_SIMULATED`. Use `glmm::limits::WEIGHT_POWER_SIMULATED`.
- Breaking: the modules `glmm::inference::contrast` and `glmm::inference::profile`. Their types are at `glmm::inference`.
- Breaking: `formula::ParseError::Syntax::pos`. The message gives the position.
- Breaking (Python): `Fit.tau2`. Use `Fit.varcorr`.
- Breaking (R): fastglmm's own `isSingular()` generic. Read `fit$singular`; with lme4 loaded, `isSingular(fit)` still works.

### Fixed

- A fixed-effect column that is an exact combination of earlier ones could be kept when rounding hid it, and the fit could fail or return huge estimates. It is now dropped.

## [0.10.0] — 2026-12-15

### Added

- **Survey weights at every level of a nested model**, in Rust, Python and R: WeMix's pseudo-likelihood with sandwich (CR1) standard errors, clustered at the top level. Gaussian models take any number of levels; binomial logit and Poisson log models take two or three. Arguments: `survey_weights`, `conditional_weights` (Python) / `cWeights` (R) and `survey_scaling`. See [`coming-from-wemix.md`](documentation/coming-from-wemix.md).
- `contrast_test()` takes `rhs`, the values to test `L beta` against. On a survey fit, `L` can also cover the variance parameters.
- `/` and `:` in random terms work as in lme4, with slopes and at any depth. See [`formula.md`](documentation/formula.md).
- `weights =` in R and Python takes the name of a column of `data`.
- `Note::WeightPowerNotEstimated`: a weighted Gaussian REML fit with more than one grouping factor says that it does not estimate the weight power.
- R's `fastglmm()` refuses WeMix's argument names with a hint.

### Changed

- `nagq` defaults to automatic (`FitOptions::nagq = 0`, Python `None`, R `NULL`): 25 nodes on a binomial or Poisson survey fit with at most 3 random effects, Laplace on every other fit, as before. In Python and R an explicit 0 is an error.
- Python and R refuse `nagq > 1` on a non-Gaussian model with more than one grouping factor, as Rust does. Before, they used Laplace with a warning.
- A formula that uses the response on the right-hand side is refused. Before, it was fitted.
- `FitOptions::se_for` listing a column twice is refused.
- `anova::Model` has a new public field, `survey`, so struct literals of it break.
- A binomial GLM whose response is all 0 or all 1 carries `Note::Separated`.
- A fit made without a formula also raises `Note::FewRowsForRandomEffects`.
- With a restricted `se_for`, pairwise and Wald rows that touch only the selected columns are no longer NaN.
- Some Laplace GLMM fits with very uneven working weights end at a lower deviance.
- `glmm` no longer builds faer's `rayon`, `rand` and `npy` features. `bobyqa` moves to 0.4 and `commonstats` to 0.4.1.

## [0.9.4] — 2026-11-21

### Added

- `inference::ProfileNote`, with `lower_note` and `upper_note` on `ProfileInterval`: why a side of a profile interval is undetermined.
- `family_sizes` on `formula::Pairwise` and `formula::PairwiseIntervals`: the number of comparisons each adjustment used.
- `loop_advanced`: `FitDiagnostics::theta_at_limit`, `nb_shape_at_limit` and `dispersion_at_limit`.

### Changed

- The Satterthwaite df of Gaussian mixed models come from exact derivatives (finite differences above 500 crossed levels). Most df move by less than 1e-4; a fit with a small random-effect variance and large groups could get far too large df before.
- Type II tests on Gaussian mixed models no longer depend on the units of the predictors, so they can differ from lmerTest's.
- Formula parser: `a*b:c` is accepted with R's meaning, a product in parentheses with more than 10,000 terms is refused, and errors for unbalanced parentheses are clearer.
- R and Python read formula columns with the same parser and give the same output where they differed. In R, a failed per-term table raises a classed error.
- A model with a large fixed factor needs less memory.
- `orchestrate` takes the crate's own types instead of strings and returns named structs. `loop_advanced`'s `fit_on` and `fit_on_hinted` return a `Result`.

### Removed

- `loop_advanced`: the re-exports `LmmFit`, `LmmGroupings` and `LmmSuffStats`.
- `counters`: `EvalCounters::nb_nodes` and `EvalCounters::nb_evals_total`.

### Fixed

- Binomial, Poisson and negative binomial GLMMs with prior weights all far below 1 no longer stop at their start and report converged, and can reach a variance of zero.
- GLMMs on very precise data no longer act on deviance changes smaller than rounding error, and no longer fail when a step goes far past the limit of the linear predictor.
- A GLMM pinned at zero variance gets a further search when the check of that point fails.
- A Gaussian mixed fit limited by precision keeps a variance at or near zero there.
- `predict` with `future = true` on a Gamma fit no longer loops forever on a tiny lower bound.
- A robust fit whose standard errors cannot be formed carries `Note::SeUnavailable`. They were NaN with no note.
- `Fit::contrast_t` on an all-zero row carries `ContrastNote::RankDeficientL`.
- Models too large to fit are refused as `FitError::Envelope` instead of a panic: more than 64 variance components, a random-effect pattern too large for the sparse solver, and a pairwise grid above 2^25 entries.
- `formula::fit_lowered` refuses a formula that does not match its lowering.
- Cloglog fits keep full precision at small fitted probabilities.
- Python and R: a panic in the crate is reported as an internal error; `r2()`, `icc()` and `summary()` refuse a stored fit that does not match its data; the p-value of an infinite z is NaN.
- R: `print()` no longer rounds small coefficients to 0.

## [0.9.3] — 2026-11-16

### Added

- Formula column names may contain any non-ASCII character that is not whitespace or a control character.
- R: `as.data.frame(VarCorr(fit))` returns lme4's long table.

### Changed

- Every spelling of one mixed model (order of the groupings, `a/b`, `a:b`, two plain groupings) gives the same fit. A nest written as two plain groupings lowers as crossed, so `ranef` holds one value per observed child.
- The negative-binomial shape search starts at 1e-6 (was 1e-3), so a fit that ended on 1e-3 now reaches its maximum.
- An offset on a log link is refused above 230 in magnitude (was 700).
- Gaussian mixed models whose deviance was lost in rounding, or whose variance ended on a search limit, are refitted in a more precise form. Such a fit can change; one that ended on this form gives no conditional variances.
- Profile intervals no longer depend on where a predictor's zero is, except on the rows of that predictor's own random-effect block. A profile takes about twice as long.
- Large crossed GLMMs stay on the dense solver up to 1 GiB of memory (256 MiB on WebAssembly) and can form conditional variances there.
- With `condvar` off, a crossed Gaussian mixed model picks the dense or sparse solver by how much its groupings overlap.
- Python and R: a crossed fit with conditional variances saved by an earlier release must be refitted.
- R: errors that name a design column count from 1.
- `loop_advanced`: `condvar` is fixed when the workspace is built.

### Fixed

- A Gamma inverse-link GLMM warm-started from an extreme β no longer ends with NaN estimates.
- A warm start with a variance past its search limit is moved onto the limit.
- Likelihood-ratio term tables no longer start rayon's global thread pool.

## [0.9.2] — 2026-11-13

### Added

- Errors have a code: `invalid_argument`, `fit_error`, `compare_error` or `internal` (Python `.code`, R class `fastglmm_error_<code>`).
- New notes: `NbShapeAtLimit`, `OneTrialPerLevel` and `DispersionAtLimit`, and a warning for a warm-start dispersion the family does not use.

### Changed

- Inputs outside documented ranges are refused before fitting, with the value and the `glmm::limits` constant in the message. Several error texts changed.
- Every fit runs on an internal scale of the response, weights and offset. Results move by round-off, and fits with extreme scales now match the rescaled fit.
- `varcorr`, `tau2`, `stddev_se`, `ranef` and `fitted` have their full length on every mixed fit, NaN where there is no estimate. Before, they were empty.
- Python: checks that raised `TypeError` or `NotImplementedError` now raise `ValueError`. `nagq=1.0` is accepted.
- Error and warning texts are the same in Python and R. A formula syntax error with no known position no longer says "at position 0".
- `confint` gives a NaN interval for a coefficient whose df could not be computed, instead of a normal one.
- Residual df are NaN on a fit with no estimates, and R² is NaN on OLS when nothing varies.
- `(1 | item) + (1 + x | subject)` is fitted as if the slope grouping were written first, when it then fits on the dense solver.
- R: `isSingular(fit, tol = )` warns that `tol` is not used.
- A fit with robust standard errors saved by an older build must be refitted before contrasts.

### Fixed

- A dropped collinear column that is also a random slope no longer makes the fit fail.
- `predict` on a rank-deficient fit gives NaN with a `rows_not_estimable` warning for rows the fit cannot estimate.
- Response-scale predictions on the Gamma inverse and inverse-Gaussian `1/mu^2` links are NaN where the linear predictor is not positive.
- Robust df are right on nearly collinear designs.
- A warm-started GLMM on separated data stops as `separated` instead of reporting convergence.
- A standard error that underflows or overflows is NaN, not 0 or infinity.
- A held Gamma dispersion outside its search range is refused, and the Gamma log-likelihood stays finite at very small weights.
- Profile intervals and simulated responses no longer depend on the scale of a random slope's predictor.
- R: a formula column that occurs twice in `data` or `newdata` is refused.
- Clearer messages for empty data, unseen grouping levels, and pairwise intervals of a fit that did not converge.

## [0.9.1] — 2026-11-09

### Added

- New notes `RepeatedGrouping`, `SlopeConstantWithinLevels`, `SeparatedByGrouping` and `SingleLevelGrouping`. See [`warnings.md`](documentation/warnings.md).

### Changed

- Unused factor levels drop out of the coefficients, so `coef`, `col_names` and `model_matrix` can have fewer columns. A factor with only one used level is an error.
- R: `deviance()` follows lme4, `lm` and `glm`. See `?deviance.fastglmm`.
- New refusals: data with no rows, a slope column repeated in one grouping, a formula with no response, a random slope written with `:` or `*`, duplicate column names and factor labels, and non-numeric weights or offsets in Python.
- The Python wheel and the R package no longer build with the yanked `private-gemm-x86` 0.1.20.

### Fixed

- A binomial GLMM with separation no longer panics when its groupings are reordered ([#1](https://github.com/pawlenartowicz/glmm/issues/1)).
- Profile intervals no longer swap the SD intervals of reordered groupings.
- A far β warm start on a GLMM falls back to the cold fit.
- OLS standard errors are right under a large shift of the response.
- Log-link GLMs with a large offset converge, and GLMs with tiny uniform weights match their unit-weight fits.
- Fractional binomial log-likelihoods and their AIC count the saturated constant once.
- A contrast whose rows differ much in scale is no longer reported rank-deficient, and an all-zero contrast gives a NaN statistic with a note.
- `predict` on a fit without estimates gives NaN, not 0. `simulate()` draws NaN where the linear predictor is outside the link's domain.
- `re.form = NA` no longer needs the grouping columns in the new data.
- `Data::new` returns an error, not a panic, when n·p overflows.
- Failed fits print and report consistently in both ports. Python `stddev_se` is filled on an LMM.
- R: results on a tibble keep the original row numbers after a row drop, and the `VarCorr` correlation matrix has dimnames.
- Python: numpy numbers, R's family names and non-string column labels are accepted.

## [0.9.0] — 2026-11-07

### Added

- **`weight_power`: how far a Gaussian fit trusts its weights.** Row `i` has variance `σ²·wᵢ^(−weight_power)`. A number fixes the power (1 takes the weights as given, 0 ignores them); `"estimate"` fits it. In `FitOptions`, `glmm.fit`, `fastglmm()` and `compare()`.
- **`se_type`: robust standard errors** (`"model"` or `"robust"`). Robust is CR2 with Pustejovsky-Tipton df with one grouping factor, and HC2 with Bell-McCaffrey df without one. Joint tests, Type II tests and `predict` SEs stay model-based, with a note.
- `summary()` prints the weight power, the robust SE and its df.
- Notes for both features; see [`warnings.md`](documentation/warnings.md).
- `CompareError::WeightPowerMismatch`: `anova(m0, m1)` refuses fits whose weight powers do not match.

### Changed

- **Default change for weighted Gaussian fits.** A weighted Gaussian REML fit with one grouping factor or none, at least 20 rows and unequal weights now estimates `weight_power`, and reports robust standard errors unless it has a random slope. Pass `weight_power = 1` to get the 0.8.0 fit. `compare()` with weights fits the power by ML in both models, and refuses a pair that differs only in its random part.
- Profile intervals refuse a fit whose weight power was estimated or is not 1.
- Python and R: the likelihood-ratio tables of `anova_test = "auto"` are made at the first `anova()` call, not with the fit.
- `anova()` on a Poisson mixed model with very large counts carries a note that the statistic can be overstated.
- Python: a panic in the crate raises `RuntimeError`, not `PanicException`.
- `orchestrate::FitResult`, `orchestrate::StoredParts` and `formula::anova::Model` gain fields, so struct literals of them break.

### Fixed

- Formulas accept column names with dots, such as `age.years`.
- Many Poisson and binomial GLMMs on very precise counts no longer end above the optimum, or without convergence. A search that fails is now restarted or tried by the other optimizer, and its best point is reported with `converged = false` instead of NaN.
- A GLMM started far from its optimum no longer reports convergence where it started.
- A predictor with values of about 1e154 or more fits as the same column at scale 1.
- A GLM whose first step fails reports NaN coefficients, not its start.
- A Gaussian mixed model whose residuals are tiny against the response raises `precision_limited`.
- R: `summary()` of a fit whose residuals are all NaN no longer stops with an error.

## [0.8.0] — 2026-11-01

### Added

- **Profile-likelihood confidence intervals of a Gaussian mixed model**, as lme4's `confint(method = "profile")`: `Fit::profile_intervals`, Python `Fit.profile_confint()`, R `confint(fit, method = "profile")`.
- `Dispersion`, the type of `FitOptions::dispersion`: `Default` or `Fixed(v)`.
- `Fit::n_groupings()`, `Fit::n_re(g)` and `formula::Model::ranef()`.
- `glmm::limits`: the `MAX_*` capacity constants.
- `loop_advanced`: pairwise contrasts (`FitView::contrast_t_sq`, `glm_contrast_t_sq`, `satterthwaite_with_contrasts`).
- `counters`: `EvalCounters::post_pin_searches`.

### Changed

- **The semver promise covers the formula frontend and the inference types**, next to `fit`, `fit_with_start`, `predict` and their types.
- `FitError` variants hold an `ErrorMessage` instead of a `String`, with the row as a field (`FitError::row()`). Python and R name the row of the data the caller gave.
- A pinned variance is exactly 0 with its whole column, and a diagonal is flagged in `pinned` exactly when it is 0 on a converged Laplace or LMM fit.
- GLMMs on very precise data reach the optimum in the final polish. A polish that runs out of evaluations reports `converged = false`.
- `loop_advanced::ols_contrast_t_sq` returns NaN for `p_col == n_col`.

### Removed

Breaking.

- The public fields of `Fit`. Use the accessors of the same name. `vcov()` is flat and row-major, and `varcorr(g)`, `ranef(g)`, `condvar(g)` and `stddev_se(g)` give one grouping. Python and R are unchanged.
- `Fit::tau2`. Use `Fit::varcorr(g)`.
- `FitOptions::dispersion` as an `Option<f64>`. Use `Dispersion`.
- `glmm::consts`. The `MAX_*` constants are in `glmm::limits`; the Gauss-Hermite tables are no longer public.
- `glmm::dual`, `glmm::scalar`, `glmm::linalg` and `glmm::simd_transcendental`, with no replacement.
- `glmm::THETA0`. Use `glmm::loop_advanced::THETA0`.
- `loop_advanced`: `sigmoid_stable` and `primary_lambda`, with no replacement; `lr_p_value_pub`, `wald_chisq_pub`, `type3_pub` and `TermHypothesis`: use `formula::anova::compare` and `formula::anova::term_tests`.
- Formula internals, now public only with `orchestrate`: `parse`, `ParsedFormula`, `Term`, `RandomEffect` and `materialize` (use `formula::lower`), `label_ranef` (use `formula::Model::ranef()`), `referenced_columns`, `unresolved_columns`, `numeric_only_columns`, and `anova::{Model, compare_stored}` (use `formula::anova::compare`).

## [0.7.0] — 2026-10-27

### Added

- **More random-effect forms:** `(x || g)`, `zerocorr(1 + x | g)`, slopes without a random intercept such as `(0 + x | g)`, and several terms on one grouping. On the matrix door: `ReTerm`, `Grouping::terms` and `.uncorrelated()`.
- **Random slopes on variables that are not fixed terms**, as lme4 fits them (`Design::re_columns` and `Data::re_columns` on the matrix door).
- The `^` operator in the fixed part, as in R.
- `anova()` gives a term with a random slope a likelihood-ratio row.
- **R² and ICC:** `Fit::r2` and `Fit::icc`, `m.r2()` and `m.icc()`, `r2(fit)` and `icc(fit)`, as `performance` computes them.
- Partial η² in the F tables of `anova()`.
- **`predict` on new data**, with SEs, intervals and bounds for a future observation.
- **Conditional variances of the random effects:** `FitOptions::condvar`, Python `postvar` and `condsd`, R `postVar`.
- **`Simulator`**, Python `Fit.simulate()` and R `simulate()`: seeded draws, the same on every platform.
- **Pairwise comparisons:** `formula::pairwise`, Python `glmm.pairwise()` and R `pairwise()`, as emmeans, with Holm, Bonferroni, Tukey or no adjustment.

### Changed

- `fit` and `fit_with_start` return a `FitError` on bad input instead of panicking.
- `nagq > 1` on a Gaussian model or a model without random effects is ignored instead of panicking.
- A matrix-door fit computes SEs by default.
- `ModelSpec`, `ReStructure`, `Grouping`, `GroupingRelation`, `Family`, the link enums, `GroupIds` and `StartValues` are `#[non_exhaustive]`. Build them with their constructors.
- `compare` and `term_tests` take a `formula::Model`.
- A grouping factor drops its unused levels, as lme4 does.
- A GLM whose standard errors cannot be computed keeps its estimates, with a note.
- Python and R: a fit saved by an older version must be refitted before `r2()`, `icc()`, `predict()`, `simulate()`, `pairwise()` or Python's `summary()`.
- `commonstats` moves to 0.3.

### Removed

Breaking.

- `fit_cold` and `fit_warm`. Use `glmm::fit(&data, &spec, &opts)` and `glmm::fit_with_start(&data, &spec, &start, &opts)`.
- `FitOptions::weights` and `FitOptions::offset`. Use `Data::weights` and `Data::offset`.
- `FitOptions::target_indices`. Use `FitOptions::se_for`.
- `Sizing`, `ReStructure::sizing`, and the fields of `GroupingRelation::Crossed` and `NestedWithin`. The level counts come from the `GroupIds`.
- `formula::Lowered::opts`. Use `Lowered::data()` and `Lowered::spec()`.
- `anova::Model::from_fit`. Use `formula::fit` or `formula::fit_lowered`.
- Errors and notes for cases that now fit: `ParseError::DuplicateGroupingVar`, `ParseError::RandomInterceptSuppressionUnsupported`, `formula::Error::SlopeVarNotInDesign`, `LinearNote::RandomSlopeColumn` and `Note::UnusedGroupingLevels`.
- `loop_advanced`: `spec_sized_from_ids_pub`, `Perm`, `LmmGroupings::from_cluster_spec` and `from_cluster_spec_ext`. `build_workspace` takes the plain `ModelSpec` and the `GroupIds`, and `fit_on` takes a `&Data`.

### Fixed

- A GLM on a nearly singular design converges.
- Logit and Poisson GLMs no longer run off from a far start and end `separated`.
- A random-effect term written right after a name, such as `x + zerocor(1 + x | g)`, is a syntax error.
- Clearer errors for random terms on interactions and nested groupings.
- A failed random-slope fit reports `tau2` at the right width.

## [0.6.2] — 2026-10-21

### Added

- `Fit.contrast_test(L)` (Python) and `contrast_test(object, L)` (R) test `L beta = 0` in one Wald test. A Gaussian mixed fit saved by 0.6.1 must be refitted first.
- Python: `glmm.model_matrix(data, formula)` and `glmm.term_labels(formula)`.
- `loop_advanced`: a `CurvatureHint` can be taken apart and rebuilt, and `FitWorkspace::set_beta_info_scaling`.

### Changed

- Warm-started Laplace GLMMs with two or more variance parameters use the faster BFGS search at any group size.
- GLMMs with several crossed groupings are faster.

## [0.6.1] — 2026-10-18

### Added

- Parentheses group terms in the fixed part of a formula, as in R: `a*(b + c)`, `(a + b)*(c + d)`.
- Each GitHub release has a Pyodide wheel. It is not on PyPI.

### Fixed

- GLMMs on counts spanning many orders of magnitude no longer stop far above the optimum while reporting convergence.
- An `A:B` grouping no longer merges two pairs whose labels join to the same string.
- A binomial fit on separated data at a huge predictor scale no longer reports a negative deviance.
- OLS fits from sufficient statistics no longer allocate on every call on Apple Silicon and WebAssembly.

## [0.6.0] — 2026-10-16

### Added

- **Satterthwaite degrees of freedom for Gaussian mixed models**, as lmerTest computes them: `Fit::coef_df`, `Fit::contrast_t` and `Fit::contrast_f`. On by default; `satterthwaite = false` skips them. OLS and GLMs with an estimated dispersion carry the residual df.
- **Fitting by maximum likelihood:** `reml` / `REML`, REML by default. `reml = true` on OLS reports the REML log-likelihood; on a GLM or GLMM it is ignored with a warning.
- **Hypothesis tests: `anova` and `compare`** in Python, R and Rust (`formula::anova`). See [`hypothesis-tests.md`](documentation/hypothesis-tests.md).
  - `anova(m)`: Type III or Type II tests of each fixed term. F tests where there are df, likelihood-ratio tests on a Poisson GLMM, Wald χ² elsewhere; `test` and `anova_test` choose.
  - `anova(m0, m1)`: two existing nested fits.
  - `compare(data, f0, f1)`: fits both formulas on the same rows, by REML or ML as the comparison needs.
  - A test of one variance component accounts for the zero boundary, with an exact simulated test for a single random intercept. A test of several at once does not, and says so.
- Python: `Fit.confint()`, `Fit.aic`, `Fit.bic`, `Fit.rss`, `Fit.r_squared`, `Fit.adj_r_squared`, `Fit.coef_p` and `Fit.df_method`. R: the matching fields, except the AIC and BIC methods below.
- R: `AIC()` and `BIC()` methods, which stop on fits that cannot be compared: REML fits with different fixed effects, or a REML fit beside an ML one.
- `Fit::nobs`, `Fit::objective`, `formula::Lowered::terms` and `Lowered::has_intercept`.
- `commonstats` is a new dependency.

### Changed

- **Coefficient tables and `confint()` use t where lmerTest, `lm` and `glm` do**, so those intervals are wider than in 0.5.0. Binomial, Poisson, negative binomial and GLMM fits keep Wald z.
- R: `tidy()` gains a `df` column, and `formula()` of a fit returns a formula object, so `update()` works.
- Binomial and Poisson random-intercept GLMMs with small groups are about a fifth faster under adaptive quadrature.
- `FitOptions` and `formula::Lowered` are `#[non_exhaustive]`.

### Removed

- Python: the `se` column of the random-effects block in `summary()`. `Fit.stddev_se` keeps the numbers.

### Fixed

- A formula that ends with `+` is refused, and `^` is refused with an error that names it.
- A non-Gaussian fit with fewer rows than random effects warns (`Note::FewRowsForRandomEffects`).
- A fit whose variance ends on the search limit carries `Note::VarianceAtLimit` and `Boundary::UpperLimit`.

## [0.5.0] — 2026-10-10

GLMMs on non-canonical links and Gamma GLMMs now reach the maximum of the Laplace likelihood itself, which is glmmTMB's objective and not lme4's.

### Changed

Results that change:

- **The Laplace approximation uses the observed curvature on non-canonical links** (probit, cloglog, negative binomial, Gamma with the log link), as glmmTMB does. Estimates differ from lme4's there.
- **A Gamma GLMM estimates φ by maximum likelihood**, and `dispersion` now holds φ at the given value on a GLMM.
- **Prior weights are precision weights on Gaussian, Gamma and inverse-Gaussian models**, as in `lm`, `summary(glm)` and lme4. See [`conventions.md`](documentation/conventions.md).
- The log-likelihood of a Gamma or inverse-Gaussian GLM is the maximised one of that model, not `logLik.glm`'s.
- Negative-binomial GLMM standard errors include the uncertainty in θ.
- Every fit standardizes its design internally, so the units and location of a predictor no longer move the answer. With a random slope, `nagq > 1`, `singular` and `pinned` can change on predictors far from zero.
- `stddev_se` on a random-slope block is the SE of the reported standard deviation.

Formulas and data:

- **Fixed-effect columns come in R's order, with R's interaction names.** Code that reads coefficients by position must switch to names, and saved warm starts must be reordered.
- A fixed factor with only one level is an error.
- A grouping with only one level is dropped with a warning.

Reports and warnings:

- Separated data give `converged = false` with NaN standard errors on every route. Strong but not separated binomial fits are no longer refused.
- A GLMM whose standard errors cannot be computed keeps its estimates, with `Note::SeUnavailable`. One stopped at its evaluation budget reports its best point.
- `singular` is no longer set on a fit that did not converge.
- Every warning text was rewritten, and Python and R give the same texts. Match on `kind` or the class, not on the text.

Speed:

- Laplace fits of binomial, Poisson and Gamma GLMMs with two or more variance parameters, and LMMs with random slopes on their only grouping, now search with a gradient method (BFGS). Whole fits take about a quarter to a half of their former time, and results move within the optimizer's tolerance.
- Adaptive quadrature, probit fits, crossed GLMMs and dense LMMs are faster.
- Hessian standard errors on large GLMMs, and large packed GLMMs, need much less memory.

### Added

- `nagq > 1` on negative-binomial and Gamma GLMMs.
- `StartValues::dispersion`: a warm start for the negative-binomial shape or the Gamma dispersion. Struct literals of `StartValues` need the new field or `..StartValues::default()`.
- `m.warnings` / `m$warnings`: every warning of a fit, with its tier, kind, title and message. Each has a class in Python and R; see [`warnings.md`](documentation/warnings.md).
- A fit that did not converge raises one severe warning that says why. Before, it raised nothing.
- New notes `IllConditioned` on GLMMs, `PrecisionLimited`, `Separated`, `GradientSearchFallback`, `NbShapeUnsettled` and `NonIntegerResponse`.
- Rows dropped for missing values are reported.
- `Diagnostics::n_grad`, `outer_stop` and `outer_decrement`, `Fit.dispersion_held` / `$dispersion_held`, and `formula::referenced_columns`.
- `loop_advanced`: curvature hints (`curvature_hint`, `fit_on_hinted`), `FitView::dispersion_start()`, `FitWorkspace::set_prestandardized`, `FitWorkspace::set_fixed_design` and `GlmFitView::separated`.

### Removed

Breaking.

- `Sizing::atom`, `Sizing::cluster_of_row`, `Scalar::abs` and `Scalar::mul_add`.
- `Note::ReDesignScaleSpread` and its Python and R classes: fits no longer depend on predictor scale.
- `loop_advanced`: `LmmGroupings::single` (use `from_cluster_spec`), `LmmSuffStats::new` (use `with_groupings`), `GlmmFit::tau_squared_hat` (use `FitView::dispersion()`), and `lmm_objective_at`, `lmm_sweep_fit`, `lmm_sweep_fit_on`, `build_lmm_seam_ws`, `LmmSeamWs` and `LmmSweepOutcome`.

### Fixed

Wrong or missing results:

- GLMs and GLMMs at very large counts or trial weights converge and keep their digits, also in the log-likelihood and the standard errors.
- Fits no longer depend on the units of the response, predictors, exposures or weights. Before, some were refused, stopped early, or reported convergence away from the optimum.
- OLS, GLM, LMM and GLMM fits keep their digits on nearly collinear predictors.
- GLMMs no longer report convergence above the optimum when a variance is pinned at zero, when the inner solve fails near the end point, or on a flat part of the objective.
- Warm-started GLMMs reach the cold optimum far more often from a far start.
- GLMs on probit, cloglog, Gamma, negative-binomial and inverse-Gaussian links that ended not converged now reach the maximum.
- Fixed effects of a GLMM are no longer held inside ±30.
- A held inverse-Gaussian dispersion enters the log-likelihood and AIC.
- A Gamma fit with a very small dispersion reports the right log-likelihood.
- An exact-fit Gaussian mixed model reports an infinite REML criterion on every platform.

Formulas and data:

- A factor inside an interaction without its main effect (`y ~ x:f`) is coded as in R. Before, a different model was fitted with no warning.
- `f:g` and `g:f` are one term.
- Non-ASCII names work everywhere in a formula, and an empty name in an interaction is a syntax error.
- A grouping column of whole numbers is accepted.
- The response and `dispersion` are checked against the family before fitting.
- Python and R: a logical or bool column is a factor with levels `FALSE` and `TRUE`, as in lme4.

Python:

- `fit()` reads only the columns the formula uses and drops rows with missing values in them.
- `weights=` and `offset=` are checked before fitting.
- A pyarrow dictionary column keeps its level order.
- The group count in `summary()` leaves out levels with no rows.

R:

- `fixef`, `ranef`, `VarCorr` and `isSingular` work together with lme4 in either load order.
- `REML =` is checked against the model.
- Non-default contrasts and ordered factors as fixed effects are refused instead of fitted with the wrong coding.
- An inverse-Gaussian model with random effects gives an error message, not a panic.

## [0.4.0] — 2026-09-22

### Changed

- The default GLMM standard errors (`WaldSe::Hessian`) come from an exact Hessian on more models, and are much faster. Finite differences stay as the fallback.
- Sparse fits and large crossed models are faster.
- A sparse LMM no longer refuses a badly conditioned design: it fits and adds an `IllConditioned` note.
- Rows with a fitted probability or mean very close to its limit keep their own weight, so a fit with such a row can move.
- The formula accepts a written intercept, `y ~ 1 + x`.
- The PIRLS iteration-cap warning in Python and R says which of four cases happened.

### Removed

- Python: the `faststats.glmm` import alias. Use `import glmm`.
- `Diagnostics::kkt_grad_norm`, `Diagnostics::boundary_score` and `FitOptions::boundary_score`.
- `loop_advanced`: `LmmGroupings::diagonal_has_nonzero_below`.

### Fixed

- A Laplace fit that runs out of evaluations reports its best point with `converged: false` instead of all NaN.
- The Laplace deviance is evaluated at the last inner iterate.
- `deviance` of a negative-binomial GLMM is exactly `−2·loglik`.
- An inverse-Gaussian GLM with the `1/μ²` link and a small mean converges.
- A GLMM with no usable fixed-effect column, or with no more rows than fixed-effect columns, comes back with NaN estimates and `converged: false`.
- A Gamma inverse-link GLMM no longer reports the deviance of a point outside the link's domain.
- R: `VarCorr()` no longer fails on a fit that found no optimum.

## [0.3.3] — 2026-09-11

### Changed

- The outer search may use twice as many evaluations.

### Removed

- The second search that 0.3.2 ran after a fit ended at a pinned variance. The fix below replaces it.

### Fixed

- The random-effect search no longer stops at a false boundary where a variance is 0. The last digits of any mixed fit can move.

## [0.3.2] — 2026-09-10

### Added

- `Diagnostics::kkt_grad_norm`, `Diagnostics::boundary_score` and `FitOptions::boundary_score`.
- The dev-only `counters` feature.

### Changed

- **The licence is `LGPL-3.0-or-later`, was `GPL-3.0-or-later`**, for the crate, the Python wheel and the R package.
- Negative-binomial GLMMs on the dense solver are many times faster: θ is searched together with the other parameters.
- `WaldSe::Hessian` uses exact derivatives on single-grouping, nested and small crossed models.
- Many Laplace GLMMs search over the variance parameters only. The optimum is the same; `n_eval` changes.

### Fixed

- `Fit::dispersion` is NaN on every fit that did not converge.
- A fit whose objective was almost never finite no longer reports `converged`.
- A fit with a random slope and a variance pinned at zero reports the same `theta`, `tau2`, `stddev_se` and `pinned` wherever the search stopped.
- A GLMM that ends at a pinned variance is searched once more.

## [0.3.1] — 2026-08-27

### Added

- Formula terms `log(x)`, `sqrt(x)`, `exp(x)` and `I(x^k)`, `offset(...)`, a `cbind(successes, failures)` response, and intercept removal with `- 1` or `0 +`.
- The binomial complementary log-log link, for GLMs and GLMMs.
- The inverse-Gaussian family, for GLMs only, with the `1/μ²` and log links.
- Python: `Fit.summary_object()` with text, HTML, LaTeX and Typst output, `Fit.residuals()`, and the fields `formula`, `family`, `link`, `nagq`, `nobs`, `y` and `weights`.
- R: `tidy()`, `glance()` and `residuals()`. `summary()` prints the blocks lme4 prints.

### Changed

- `loop_advanced`: the old scalar LMM fitter is removed.

### Fixed

- Pearson residuals of a `cbind()` response use the trial counts.
- `cbind()` with a negative count is an error.

## [0.3.0] — 2026-08-24

### Added

- `Note::ReDesignScaleSpread` and `Note::HessianSeFallback`, with matching Python and R classes.

### Changed

- **Random-slope columns are scaled internally**, so the result no longer depends on the units of the covariate. Badly scaled designs no longer end on a worse optimum than lme4 or report a false `singular`. Intercept-only models are bit-identical.

## [0.2.0] — 2026-08-07

### Added

- `Diagnostics`, `Boundary` and `Note`. `Diagnostics::pinned` says which variance components collapsed. Python `fit.diagnostics` and R `fit$diagnostics` carry the same, and each note has a warning class.
- `ranef` and `fitted` on Gaussian mixed models.
- Labelled random effects: `formula::label_ranef`, Python `Fit.ranef_blocks`, R `ranef()`.
- R: `fitted()`, `logLik()`, `AIC()`, `BIC()` and `offset =`. The new argument comes after `na.action`, so positional calls with `nAGQ` or later arguments shift by one.
- The `orchestrate` feature, the shared layer under the Python and R packages.
- Runnable examples and `coming-from-statsmodels.md`.

### Changed

- **Breaking:** `converged`, `singular` and `aliased` moved from `Fit` to `fit.diagnostics`, with accessors `Fit::converged()`, `Fit::singular()` and `Fit::aliased()`. In Python they stay as properties but are no longer dataclass fields, so `dataclasses.asdict(fit)` leaves them out. R is unchanged.
- **Breaking:** `Fit`, `Diagnostics`, `Boundary` and `Note` are `#[non_exhaustive]`.
- **Nearly collinear designs are fitted and flagged with `Note::IllConditioned`, not refused**, on OLS, GLM and dense LMM fits. Exactly dependent columns are still dropped, and sparse LMMs still refuse.
- GLMM standard errors are more accurate at large random-effect variances.
- Negative-binomial results move slightly and no longer flip on round-off.
- The singular-fit warning says `pinned at the variance boundary` and no longer reports `corr = ±1`.
- `bobyqa` moves to 0.2.0.
- `loop_advanced`: rank-deficient or badly scaled draws that came back as NaN are now fitted. Check `converged` and `ill_conditioned` in `FitView::diagnostics()` on every draw. That call replaces `boundary_hit()` and `pinned_components()`, and `fit_suff_stats_t_sq` lost its `eps_rank` parameter.

### Removed

- `loop_advanced`: `LmeScratch::ols_scratch` and `LmmFit::eps_rank_aliased`.

### Fixed

- **Weighted OLS could return wrong coefficients and report them as converged** when the weights made the design singular.
- GLMs are no longer refused because of a predictor's units.
- A zero variance in a random-slope block, and on sparse fits, is now reported.
- Poisson and negative-binomial fits handle a subnormal response.
- A dropped collinear column used as a random slope returns a non-converged fit instead of panicking.

## [0.1.3] — 2026-07-29

Estimates are bit-identical to 0.1.2.

### Changed

- Large GLMMs need far less memory: a 50,000-row random-intercept fit with 800 levels peaks at 27 MB, was 952 MB.
- `loop_advanced`: `fit_on` no longer allocates on every draw.

## [0.1.2] — 2026-07-22

### Changed

- The formula frontend takes random effects in the order they are written, except that a nested `(1|A/B)` comes first. A formula with an intercept-only term before a slope term can change its solver and the order of its variance components.

### Fixed

- Gamma inverse-link GLMMs no longer report convergence at the edge of the link's domain, far from the optimum.
- `Sizing::n_clusters_at` counts a trailing partial cluster.

## [0.1.1] — 2026-07-18

### Added

- `FitOptions::offset` and Python `fit(offset=)`, on every model.
- `Fit::loglik`, `Fit::df`, `Fit::reml`, `Fit::fitted`, `Fit::ranef` and `Fit::ranef_levels`, also in Python and R. `fitted` and `ranef` are empty on Gaussian mixed models.
- Seven user guides under `documentation/`.

### Changed

- The singular-fit warning names the variance components at zero.

## [0.1.0] — 2026-07-16

First release of the Python package, and the first crate release since 0.0.2. It fits OLS, GLMs, LMMs and GLMMs, with adaptive quadrature for up to 3 random effects per group on binomial and Poisson models with one grouping factor.

### Added

- `glmm::formula`, the R-style formula frontend, on by default. `default-features = false` gives the kernel without `regex`.
- `FitOptions::weights`: prior weights on all models, including aggregated binomial data. Not with `nagq > 1`.
- `Fit::vcov`, the full covariance of the fixed effects.
- Python: `Fit.n_eval`, `Fit.deviance` and `Fit.re_groups`.
- `loop_advanced`: `StartValues { beta, theta }`, the warm start.

### Changed

- **Breaking:** `ModelSpec` holds only the model structure. `wald_se`, `nagq` and `dispersion` moved to `FitOptions`; the variance magnitudes, `SlopeTerm`, and the payloads of `Family::Gamma` and `Family::NegativeBinomial` are gone.
- **Breaking:** the feature `mcpower` is renamed `loop_advanced`, and its `cluster_theta_truth` re-export is removed.
- **Breaking (Python):** `theta=` is renamed `init_theta=`, and `targets=` is removed.
- LMMs start from lme4's start values, which avoids worse local optima on models with many random slopes.
- GLMMs use a two-stage search, with about half the evaluations on a crossed Poisson test model.
- The inner GLMM solve halves a step that raises the deviance.

### Fixed

- A factor keeps the level order the caller gives; it was always sorted.
- Python: a categorical of numbers is a factor, not a numeric slope.
- Python: `summary()` prints the names of groupings and terms.
