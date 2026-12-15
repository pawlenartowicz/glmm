# Supported families and links

Every family below is wired end-to-end in `fit` for both fixed-only models
(`re: None` → OLS/GLM) and mixed models (`re: Some` → LMM/GLMM), including the
sparse over-envelope solver path, except `InverseGaussian`, which is
fixed-only and faults at the model-shape gate for `re: Some`. There are no
`unimplemented!` gaps in the family dispatch.

| Family | Links | Canonical | Fixed-only | Mixed | Validated against |
|---|---|---|---|---|---|
| `Gaussian` | identity (implicit) | yes | OLS | LMM (REML; ML with `reml=False`) | R `lm` / `lme4::lmer`, `lmerTest` (both criteria) |
| `Binomial` | `Logit`, `Probit`, `Cloglog` | `Logit` | logistic/probit/cloglog GLM | GLMM | R `glm(binomial)` / `lme4::glmer`; `glmmTMB` on probit and cloglog GLMMs (cloglog goldens `sim_cloglog_glm`, `sim_cloglog_glmm`) |
| `Poisson` | `Log` | yes | GLM | GLMM | R `glm(poisson)` / `lme4::glmer` (goldens `grouseticks_glm`, `grouseticks`) |
| `Gamma` | `Log`, `Inverse` | neither¹ | GLM | GLMM | R `glm(Gamma(link))` / `lme4::glmer(Gamma)` and `glmmTMB` (goldens `sim_gamma_*`) |
| `NegativeBinomial` | `Log` | no² | GLM (θ estimated) | GLMM | R `MASS::glm.nb` / `lme4::glmer.nb` and `glmmTMB` (goldens `sim_nb_*`) |
| `InverseGaussian` | `Log`, `InverseSquared` | neither³ | GLM | **not supported** (faults) | R `glm(inverse.gaussian(link))` (goldens `sim_igauss_glm`, `sim_igauss_inv_sq_glm`) |

¹ The Gamma canonical link is the *negative* inverse (`θ = −1/μ`); the offered
`Inverse` link (`g(μ) = 1/μ`) is therefore non-canonical. It uses the
Fisher-scoring branch, which equals a Newton step on this link because the
two links differ only in sign. `Log` takes Newton steps (observed weights),
with the Fisher step as fallback. `Log` is the recommended default —
`Inverse` can drive `μ ≤ 0` mid-IRLS and is domain-clamped (η held in
`[1e-75, 1e75]`).

² The NB canonical link `log(μ/(μ+θ))` is not offered; `Log` takes Newton
steps (observed weights), with the Fisher step as fallback.

³ The Inverse-Gaussian canonical link is `θ = −1/(2μ²)`; the offered
`InverseSquared` link (`g(μ) = 1/μ²`) only matches it up to sign and scale.
`InverseSquared` uses the Fisher-scoring branch, which equals a Newton step
on this link, and is domain-clamped like Gamma's `Inverse`. `Log` takes
Newton steps (observed weights), with the Fisher step as fallback.

**Which algorithm fits your model?** The table's row and column pick the
path: fixed-only rows go through OLS or IRLS-based GLM (both in
[`algorithms.md`](algorithms.md), which also carries the full dispatch graph
and the tuning-knob index), Gaussian mixed models go through the profiled
REML or ML LMM machinery ([`algorithms-lmm.md`](algorithms-lmm.md)), and non-Gaussian
mixed models go through PIRLS with Laplace/AGQ
([`algorithms-glmm.md`](algorithms-glmm.md)); a survey-weighted fit takes its own search instead ([`algorithms.md`](algorithms.md)).

## Details

- **Gaussian** has no link enum — identity is the only link, selected by
  `Family::Gaussian` alone.
- **Binomial** counts are fit as expanded 0/1 rows (the kernel is Bernoulli),
  or aggregated with `weights` (`y` = success proportion, `weights` = trial
  count — lme4's `cbind(s, m−s)` objective). `Logit` runs on the fused-SIMD
  canonical hot path; `Probit` (`μ = Φ(η)` via the high-precision `phi_hp`)
  and `Cloglog` (`μ = 1−exp(−exp(η))`, asymmetric — μ approaches 1 much faster
  than 0, and η is clamped at ±700 so `exp(η)` stays finite) both take
  Newton steps (observed weights), with the Fisher step as fallback.
- **Gamma**: `Fit::loglik` is always the maximised log-likelihood, at the ML
  φ̂ of the Gamma shape equation (`MASS::gamma.shape`'s equation at unit
  weights; see [`algorithms.md`](algorithms.md)). What `Fit::dispersion`
  reports differs by route: a fixed-only fit solves the shape equation
  post-fit but reports the **Pearson** moment `Σ wᵢrᵢ²/(n−p)` as
  `Fit::dispersion` and scales its SE by it — `summary.glm`'s convention,
  not the ML φ̂ that placed the log-likelihood; a mixed fit has no separate
  Pearson estimator, so `Fit::dispersion` is the ML φ̂ itself, carried as one
  more coordinate of the Laplace objective's outer search, and the SE comes
  from the same joint fit (glmmTMB's objective, not lme4's; see
  [`algorithms-glmm.md`](algorithms-glmm.md#gamma-dispersion)). `weights` is
  a precision weight (row `i` has dispersion `φ/wᵢ`; see
  [`conventions.md`](conventions.md#prior-weights)). The estimate-vs-fixed
  directive lives in `FitOptions`, not in the family.
- **NegativeBinomial** dispersion `θ` is estimated by an outer loop
  (`fit_glm_nb` / `run_glmm_nb_on`) and threaded explicitly through the variance
  function `V(μ) = μ + μ²/θ`.
- **InverseGaussian** (`V(μ) = μ³`) is GLM-only: mixed models fault at the
  model-shape gate because the profiled `inverse.gaussian()$aic` objective
  term the GLMM would need is not built. Dispersion `φ` is estimated post-fit
  by the Pearson moment estimator `φ̂ = Σwᵢrᵢ²/(n−p)`, and the log-likelihood
  is the precision-weight one, with `φ` profiled at its ML value `D/n`; at
  unit weights this is R's `inverse.gaussian()$aic`.
- Dispersion is fixed at `φ ≡ 1` for Binomial, Poisson, and NB (NB
  overdispersion lives in `θ`, not `φ`).
- **Prior weights** (`Data::weights`) are honored on every family
  above, fixed-only and mixed alike, at any `nagq`, including AGQ (`nagq > 1`)
  on the binomial, Poisson, negative-binomial and Gamma shapes it covers.
  They are precision weights on
  Gaussian, Gamma and inverse-Gaussian, trial counts on aggregated Binomial,
  and multiply the log-likelihood on NB — see
  [`conventions.md`](conventions.md#prior-weights) and
  `Data::weights`'s rustdoc for the exact per-path convention and
  oracle citations.
- **Offset** (`Data::offset`) is honored on every family above,
  fixed-only and mixed alike, at any `nagq`. See `Data::offset`'s
  rustdoc for the exact convention.
- **Survey weights** (`Data::survey_weights`) are honored on Gaussian, binomial logit (0/1 response) and Poisson log models with nested grouping factors, one per level above the rows: any number on Gaussian, at most two (three levels) on binomial and Poisson. See [`coming-from-wemix.md`](coming-from-wemix.md).
