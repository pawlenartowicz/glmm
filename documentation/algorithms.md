# Algorithm map — dispatch, knobs, OLS & GLM

This is the entry point of the `glmm` algorithm map. It documents, strictly as
built, how a call to `fit`/`fit_with_start` reaches a terminal solver, indexes
every tuning knob, and covers the two fixed-effect-only paths (OLS and GLM). The
mixed-model leaves get their own pages:

- [`algorithms-lmm.md`](algorithms-lmm.md) — Gaussian mixed models (LMM).
- [`algorithms-glmm.md`](algorithms-glmm.md) — non-Gaussian mixed models (GLMM).

Family and link coverage is tabled in
[`supported_families.md`](supported_families.md). Each page ends with a
comparison against lme4, MixedModels.jl, and (on the GLMM page) GLMMadaptive;
[`glmm-design.md`](glmm-design.md) summarises the algorithmic differences from
the other engines and the reasoning behind them.

## Full dispatch map

Every real fit enters through `fit` or `fit_with_start` (`fit` is exactly
`fit_with_start` with an empty `StartValues`). Both check the inputs in
`validate` (`check_model_shape`, followed by the finiteness/shape checks on
`x`, `y`, the group ids, `weights`, `offset`, any `StartValues` and the
response domain), which returns a `FitError` on the first failure. Then
`fit_checked` runs the rank-deficiency salvage and hands off to the unified
fit core in `src/fit/core.rs`: `build_workspace` sizes the spec from the group
ids and matches on `(family, re)` — the mixed arm routing through
`classify_design` to a dense (`NoZ`) or sparse (`Sparse`) solver, and within
each solver the family selecting the kernel — and `fit_on` solves on the
workspace it allocated. This is the whole as-built decision tree — one graph, no
unreachable arms (the packed GLMM layout's `nagq = 1` pin is a guard that no fit
reaches: `check_model_shape` refuses AGQ on every shape that layout serves).

The core is the *only* dispatch body. `fit_checked` allocates a throwaway
workspace per call and always assembles the full `Fit`; a `loop_advanced`
caller builds once per shape and reads the lean `FitView` per draw. Both walk
the identical tree, so routing cannot drift between the two tiers. The
`orchestrate` feature (`src/orchestrate/`, off by default, no semver
guarantee) is a third caller and not a fourth tier: it lowers a formula and a
data table, calls `fit` or `fit_with_start`, and flattens the result for the
Python and R packages, so it enters the tree at the same door they do.

A fit with `Data::survey_weights` leaves before `validate`: `fit` hands it to `survey::fit` (`src/survey/`), which runs its own refusals (`check`), then `validate`, and fits the pseudo-likelihood by its own search ([survey-weighted fits](#survey-weighted-fits)). `fit_with_start` refuses it (`START_REFUSED`), and so does the loop tier's `fit_on` (`WORKSPACE_REFUSED`).

```mermaid
flowchart TD
  E["fit / fit_with_start"] --> SV{"Data::survey_weights set?"}
  SV -->|"yes, fit"| SURV["survey::fit: check, validate, refuse aliased columns, ML start fit without the weights, then gaussian_fit or count_fit"]
  SV -->|"yes, fit_with_start"| SVR["refused (START_REFUSED)"]
  SV -->|no| SH["validate (check_model_shape)"]
  SH --> RD{"alias_check: any aliased column?"}
  RD -->|yes| RDF["fit_rank_deficient: drop columns, re-enter reduced"]
  RD -->|no| BW["build_workspace: match family, re"]

  BW -->|"Gaussian, None"| OLS["fit_ols_prebuilt (incl. WLS by weights)"]
  BW -->|"Binomial/Poisson/Gamma/InverseGaussian, None"| GLM["fit_glm_prebuilt (IRLS)"]
  BW -->|"NegativeBinomial, None"| GLMNB["fit_glm_nb (outer theta loop)"]
  BW -->|"any family, Some(re)"| CD{"classify_design: NoZ or Sparse"}

  CD -->|Gaussian| MLE["lmm_fit_with_retries -> fit_lmm, then lmm_view (Dense or Sparse LmmKernel)"]
  CD -->|NegativeBinomial| GNB["run_glmm_nb_on (blocked, structured or packed layout)"]
  CD -->|"Binomial/Poisson/Gamma"| GMM["run_glmm_on (blocked, structured or packed layout)"]
```

A random slope reads its values from column `c` of `X` when its slope index
`c < p`, or from column `c − p` of the random-effect-only columns `Z_r`
(`Data::re_columns`, row-major `n × s`) when `p ≤ c < p + s`; the route is
the same either way.

**Rank-deficiency salvage.** Before any solver runs, `alias_check` decides which columns of `X` depend on earlier ones and gives a basis of the null space of `X` from the same pass, which `predict` reads. If any fixed column is aliased, `fit_rank_deficient` drops those columns, fits the reduced model past the gate, and scatters β/SE back to full width with the dropped slots left `NaN` (lme4's `NA`-coefficient behaviour; the fit still converges).

- *The rule.* With an intercept (the first column whose entries are all exactly 1), a later column is aliased when the norm of its residual on the kept columns before it is at most `ALIAS_TOL` = 1e-7 of its centred norm (the column minus its mean). A separate test drops an exact copy of the intercept: a centred norm of at most `ALIAS_COPY_TOL` = 1e-12 of the raw norm. Without an intercept, and for the columns up to the intercept, the residual is compared with the raw norm, as R's `dqrdc2` does. An intercept that is itself aliased still counts as one; when it was dropped with a residual above 1e-12 of its norm, the means are not subtracted, because the kept columns do not span it.
- *The order.* Left to right with no pivoting, `dqrdc2`'s convention: of a collinear pair, the *later* column is always the one dropped, regardless of magnitude, so the `NaN` slots land where lme4 puts its `NA`s.
- *The method.* One pass over the rows gives each column's mean and spread; a column after the intercept whose centred norm is at most `ALIAS_SHIFT` = 1e-2 of its norm has its mean subtracted. The squared residuals come from the Cholesky factor of the Gram `XᵀX`, formed skipping zeros, each with a bound on its rounding error: about `(n + 4p)·ε` times the square of the summed norms of the terms the residual is made of. It grows with the row count, since equal products round the same way. A column whose squared residual is not above 256 times the bound (on 20,000 rows, a residual of about 3.4e-5 of the size of its terms) is settled on `X` itself: its residual is computed on the columns in two passes, with the factor for the columns decided on the Gram and with the stored unit residual of each column that was itself settled and kept. So the cost is that of the Gram, plus a few passes over the nonzeros of `X` per doubtful column.

A random slope on a dropped column keeps reading the same values: in the reduced fit it is a random-effect-only column (`Z_r`), one per dropped column, shared by every grouping that names it. This preprocessing is path-agnostic: it serves OLS, GLM, LMM and GLMM alike. A survey-weighted fit does not use it: it refuses an aliased column instead ([survey-weighted fits](#survey-weighted-fits)).

**Identification notes.** `fit_resolved` (`src/fit/mod.rs`) runs `identification_notes` (`src/fit/common.rs`) once per user fit, on the caller's design; the aliased re-entry and the trial fits of the weight-power search (`fit_delta`, `src/fit/delta.rs`) do not. It reads only the ids, the slope columns and the response, compares values exactly, and adds a note for each random-effect structure the data cannot identify: a single-level grouping, two groupings with the same groups that share a random-effect column, slopes constant within the levels of a block with a random intercept that take too few distinct values for their covariance parameters, and a binomial response constant within every level when some level holds more than one trial. No estimate depends on it.

**`classify_design` routing (mixed arm only).** A mixed design routes to `Solver::Sparse` when it is over the dense envelope (primary width `q_p > MAX_PRIMARY_Q`, or more than `MAX_EXTRA_GROUPINGS` extra groupings), **or** any extra grouping carries a random slope. Otherwise the crossed tail decides, with `e` the total `Crossed` level count, and the design stays `Solver::NoZ` when:

- a non-Gaussian family: the structured layout's `e × e` buffers (four, counting the packed conditional-variance triangle as one) fit in `DENSE_TAIL_MAX_BYTES` (1 GiB, 256 MiB on wasm32), which is `e ≤ 5,792`, or 2,896 on wasm32;
- a Gaussian fitted with `FitOptions::condvar` on: `e ≤ MAX_CROSSED_LEVELS` (500), because only the dense kernel forms conditional variances;
- a Gaussian with `condvar` off: `e ≤ DENSE_KERNEL_MAX_TAIL` (64) or the tail's coupling fill is at least `DENSE_KERNEL_MIN_FILL` (0.023), and the dense kernel's buffers fit in `DENSE_TAIL_MAX_BYTES` (`gaussian_dense_fits`). The kernel holds 2 `e × e` buffers with a primary slope, 4 on a scalar primary, and `3 + w(w+1)/2` with a nested grouping of family width `w`, plus the `n_primary · w · e` family couplings `bt` (`w` = 1 plus the primary slopes plus the nested children per parent), so the bound is just under 8,192 crossed levels with a primary slope and 5,792 on a scalar primary when the primary has few levels, half that on wasm32, and lower as the primary grows.

The coupling fill (`SizedSpec::tail_fill`, `src/fit/common.rs`) is the mean share of the tail's lower triangle that one primary level's coupling block fills, `Σ_f e_f(e_f+1)/2 ÷ (P · e(e+1)/2)`, with `P` primary levels and `e_f` the crossed columns that primary level `f`'s rows meet. When the crossed groupings overlap little the fill is low, and the sparse kernel is faster there. The fill rule and its 64-level floor were set in November 2026 from instruction counts on 41 Gaussian models and checked on 14 held-out ones, natively, on WebAssembly and on macOS. So `condvar` can change a Gaussian fit's kernel, and its numbers by round-off.

Before classifying, `spec_sized_from_ids` (`src/fit/common.rs`) picks the reading and the order of the groupings the kernel sees from the group ids, so every spelling of one model (the order of the groupings, `g1/g2`, `g1:g2` or two plain groupings, the matrix entry point) reaches one kernel input. It runs three steps:

1. **Nests.** A declared `NestedWithin` grouping, and any two declared-crossed groupings where the child is intercept-only and its ids are nested in the parent's: every child level under one parent, and the padded layout at most `NESTING_INFLATION_BOUND` (2) times the child level count.
2. **Readings.** A nest keeps its nested reading only while its widest parent has at most K children: `NEST_MAX_CHILDREN_GAUSSIAN` (7, the primary column plus the child slots within `MAX_PRIMARY_Q`) on a Gaussian model, `NEST_MAX_CHILDREN_GLMM` (5) otherwise. A wider nest is read crossed, on its observed (parent, child) pairs. Of several nests the kernel holds the one whose parent has the most columns, and the others are read crossed. A GLMM keeps only the readings that land on the blocked or structured layout, and a Gaussian with `condvar` on only those that land on the dense kernel, when any does.
3. **Order.** The kept nested reading goes first. Otherwise the grouping with the most random-effect columns (levels × (1 + slopes)) becomes the primary; ties keep the declared order. The primary is eliminated at a cost linear in its level count, while every extra lands in one tail whose factorization is cubic in its width.

`Perm` carries the order back, and `unpermute_fit` reports every result in declaration order; a declared nest read crossed is mapped back to its padded slots.
The caps are a
scratch-capacity boundary, not a model limit — the router redirects rather than
aborts, so every wired family fits on whichever side it lands and there is **no
reachable `unimplemented!` / panic** in the mixed dispatch. Two of the clauses
have non-obvious reasons:

- *Slope-carrying extras always go Sparse* for two independent reasons. On the
  Gaussian side it is a measured performance crossover (the sparse kernel won
  4–13× on the 2026-07-02 sweep). On the non-Gaussian side it is the only
  implementation: only the packed-row `A`-layout applies a full `q_g×q_g` Λ
  block per extra level, so the blocked and structured layouts stay
  intercept-only on extras.
- *`MAX_CROSSED_LEVELS` (500) is a performance boundary, not a scratch ceiling*, and it applies only to a Gaussian with `condvar` on: the dense crossed tail is cubic in the total crossed column count (a measured 22,714-level crossed factor cost ~10¹³ flops and ~6 GB of scratch per deviance eval), while at 500 levels the cubic term is negligible. `DENSE_TAIL_MAX_BYTES` is not a speed crossover either: it only stops a multi-gigabyte allocation. The other three caps size stack buffers and are hard.

**Uncorrelated and intercept-free blocks.** A grouping's terms
(`ReTerm`: in a formula `(x || g)`, `zerocorr(…)`, `(0 + x | g)`, or several
terms on one grouping) do not change the route. The grouping is one block over
all its columns, and `classify_design` counts its full width, as for an
unstructured block. `LmmGroupings` derives a mask from the terms: the θ entries
between two terms, and on a block without a random intercept the whole θ
column of its intercept, are held at zero (`structural_theta`). Every outer
search (`optim::bobyqa_minimize`, `optim::bfgs::bfgs_minimize`) runs on the
free entries only. It gathers the start and the bounds over them, and a
private `Masked` objective scatters each point back into the full θ, with the
held entries at zero, before a kernel reads it. The search sizes, the
curvature hint and the route gates count free θ; on a block with no held
entry, which is every unstructured block, the drivers run the unmasked code
unchanged. The kernels read the full packed θ as before. Held entries in a
start are zeroed (`zero_structural`), and so again after each floor, guard and
the sign and pin canonicalization. A block without a random intercept keeps
its intercept column in the kernel at zero variance, and that column is hidden
from every output (`drop_hidden`): `varcorr`, `tau2`, `stddev_se` and `ranef`
report the block's slopes only. `Fit::df`, Satterthwaite and the GLMM joint
Hessian count and differentiate free θ only. A masked block counts its full
triangle against the dense envelope and the vector-AGQ limit `q_p ≤ 3`, so a
block without a random intercept reaches them one slope sooner.

The hard rejections are shape checks. `check_slope_columns` returns a
`FitError` on a slope index `c ≥ p + s` and on a random-effect-only column no
slope reads. `check_model_shape` returns a
`FitError` on inputs no model takes (a bad `nagq`, a slope column repeated within one grouping, more than one nested grouping, more than 64 variance components, which the pin flags' 64-bit mask cannot hold) — and, as a family × random-effects
gate, on `(Family::InverseGaussian, Some(re))`: the GLMM objective needs a
profiled `inverse.gaussian()$aic` term that is not built, so the entry refuses
it before `build_workspace` allocates anything (`InverseGaussian` reaches only
the fixed-only GLM arm above). The tail clauses read the real `Crossed`
level counts and the coupling fill, so `build_workspace` sizes the spec from the row ids
(`spec_sized_from_ids`) before classifying.

**Code:** `fit`/`fit_with_start`, `fit_checked`, `FitError`, `Solver`,
`FitOptions` (`src/fit/mod.rs`); `validate`, `alias_check`,
`detect_aliased`, `ALIAS_TOL`, `ALIAS_COPY_TOL`, `ALIAS_SHIFT`, `fit_rank_deficient`, `check_model_shape`, `check_slope_columns`,
`spec_sized_from_ids` (`src/fit/common.rs`); `ReTerm` (`src/spec.rs`);
`LmmGroupings::{structural_theta, zero_structural}` (`src/lmm/mod.rs`),
`drop_hidden` (`src/lmm/re_map.rs`); `Masked` (`src/optim/mod.rs`);
envelope caps in `src/consts.rs`. **Convention:** lme4's
rank-deficiency handling (drop aliased columns, `NA` coefficient, still
converge); the `NoZ`/`Sparse` split is a per-shape kernel choice invisible to
the model — both target the identical lme4/MixedModels.jl optimum.
**Validation:** the salvage is pinned by
`fit_rank_deficient_drops_and_matches_reduced` (`src/fit/common_tests.rs`); the
routing boundary and both solver arms are pinned across the mixed corpus — see
the LMM and GLMM pages for the per-kernel rungs (Dyestuff, sleepstudy,
Penicillin, Pastes, sim_slope_extra on the Gaussian side; cbpp, grouseticks,
`sim_sparse_binomial`, `sim_sparse_poisson` on the non-Gaussian side).

**Conditional variances after the optimum.** `Fit::condvar` (lme4's
`ranef(condVar = TRUE)`) and the pieces `predict` reads for its standard
errors are formed once, when the `Fit` is assembled, from the factors at the
optimum, and only when `FitOptions::condvar` asks for them (default `false`,
in the ports too); the search does not change. The matrix is `A = Λ̂ᵀZᵀWZΛ̂ + I`, with
`W` the prior weights on the LMM (`LmmKernel::condvar_blocks`) and the
observed curvature at the conditional modes on the GLMM
(`glmm::condvar_blocks`, in `src/glmm/se.rs`). The GLMM first solves the
mode again at the optimum, because the standard-error pass can leave its
factors at another point, and puts the mode back afterwards. `A` is
`[[F, B], [Bᵀ, T]]`, `F` block-diagonal over the families (a primary level
with its nested children) and `T` the crossed tail. With the Schur complement
`S = T − BᵀF⁻¹B` and `W_f = F_f⁻¹B_f`, a family's block of `A⁻¹` is
`F_f⁻¹ + W_fS⁻¹W_fᵀ` and the tail's is `S⁻¹`. `Fit::condvar` keeps each
level's own block of `Λ̂A⁻¹Λ̂ᵀ` (times `σ̂²` on the LMM), and the same solves
give the rows of `Λ̂A⁻¹Λ̂ᵀZᵀWX` (`Fit::condvar_x`, from which the covariance
between the modes and `β̂` follows). The covariance between levels of
different groupings is kept in `CondvarCross` (`src/fit/mod.rs`): each
family's whole block (a level and its nested children), the tail's `S⁻¹`, and
`W_f`, rescaled to the reported columns, on the tail levels the family's rows
share (the coupling), so its size
grows with the families and with `t²` for `t` tail levels, never with `n²`.
The solves cost far more than one deviance evaluation on a large crossed
model: on `lmm_cross4_g30000p20_bal_base` (four crossed groupings of 1 500
levels) about 9 ms against about 90 µs for one evaluation, close to the
16 ms of the whole fit, which is why they are off by default. The sparse LMM solver and the GLMM's packed layout
form none (`condvar` is empty), since they would need a selected inverse of
the whole `A`.

## Survey-weighted fits

A fit with `Data::survey_weights` maximizes the pseudo-log-likelihood of Rabe-Hesketh and Skrondal (2006), the objective WeMix uses, in `survey::fit` (`src/survey/mod.rs`). It reuses no fit kernel: the ordinary fit only gives its search a start. A fit without survey weights never enters this code. The user-facing page is [`coming-from-wemix.md`](coming-from-wemix.md).

**The levels.** A survey fit reads its levels from the group ids, not from the formula (`levels::chain`, `src/survey/levels.rs`). Grouping A nests in B when all rows of every unit of A lie in one unit of B. The groupings, sorted by their number of units (most first, ties in declaration order), must each nest in the next. The first is level 2, and the last is the top level `L`. Two groupings where neither nests in the other are refused, and so are two that nest in each other (as many units: they group the rows the same way). `Groups::new` sorts the rows by their ids from the top level down, stably, and holds for each level its units, each unit's range of children, its conditional weight and its id (`Level`). `SurveyInfo::levels` reports the grouping of each level.

**The objective.** From the unconditional weights `w_u` of every level, unit `u` gets the conditional weight `c_u = w_u / w_parent(u)`, or `c_u = w_u` at the top, and row `i` gets `a_i = w_i / w_unit(i)`. The pseudo-log-likelihood is `ℓ = Σ_u T_u` over the top-level units, with

`T_u = c_u · ln ∫ φ(r_u) Π_{children c} [ ∫ φ(r_c) Π … Π_i f(y_i | η_i)^{a_i} … dr_c ]^{c_c} dr_u`,

each unit's random effects independent of the other units' and of the other levels'. At two levels this is `T_j = w_j · ln ∫ Π_i f(y_i | u)^{a_i} φ(u; 0, Σ) du`. The log-densities are full: Poisson keeps `−ln y!`. Grouping `g`'s random-effect covariance is `Σ_g = σ²Λ_gΛ_gᵀ` on Gaussian and `Λ_gΛ_gᵀ` on binomial and Poisson. θ holds the vech of each grouping's lower Λ block in the LMM's layout (`Layout`, built on `LmmGroupings`), so the entries a grouping's terms hold at zero stay at zero.

**Scaling the row weights.** By default the weights are used as given, as WeMix uses them. With `Data::survey_scaling` set to `SurveyScaling::Size` or `SurveyScaling::Effective`, `Groups::new` rescales the row weights `a_i` within each level-2 unit `j` of `n_j` rows after it builds them (`Groups::scale_rows`), as Pfeffermann et al. (1998) and Rabe-Hesketh and Skrondal (2006) advise and Stata's `mixed` does with `pwscale(size)` and `pwscale(effective)`. `Size` sets `a_i ← a_i · n_j / Σ_{i∈j} a_i`, so they sum to `n_j`. `Effective` sets `a_i ← a_i · Σ_{i∈j} a_i / Σ_{i∈j} a_i²`, so they sum to the unit's effective sample size `(Σ a_i)² / Σ a_i²`. Both are idempotent. Only the row weights change, at any number of levels: the conditional weights `c_u` of level 2 and above are used as given. The unconditional row weights (`Groups::w`) and `N_w` are then recomputed as `a_i·w_j`, so the fit is the unscaled fit of those weights: `BetaScale`, `search_div`, the Gaussian `σ̂²` and `SurveyInfo::sum_weights` all read them. `SurveyInfo::scaling` reports the scaling. With `SurveyScaling::None` no pass runs.

**Refusals and the start.** `fit` hands the call to `survey::fit` before `validate`. `check` refuses, in this order: `Data::survey_scaling` other than `SurveyScaling::None` without survey weights (`SCALING_REFUSED`); a weight vector of the wrong length, or a weight outside `[1/MAX_DATA_ABS, MAX_DATA_ABS]` (the range of `Data::weights`); a number of weight vectors other than the number of grouping factors plus one; a binomial or Poisson model with more than two grouping factors; groupings that do not form a chain (above); a weight that changes within a unit of its level; fewer than two top-level units; a family other than Gaussian, binomial logit and Poisson log; a binomial response other than 0 or 1; `Data::weights`; `reml = Some(true)`; a `weight_power`; `se_type = Some(SeType::Model)`; a `nagq` that is even (other than 0, automatic) or above `MAX_NAGQ`; and, on binomial and Poisson with `nagq > 1`, more than `MAX_AGQ_Q` (3) random effects over all levels. Then `validate` runs with `se_type` cleared and `nagq = 1`, since the ordinary fit's quadrature shapes refuse a model with more than one grouping, and an aliased column (`alias_gate`) is refused with `FitError::Shape`, not dropped. The start is the ordinary ML fit of the same model without the survey weights (`fit_checked`, with `weight_power`, `se_type`, Satterthwaite and the conditional variances off), at the caller's `nagq` at two levels and at `nagq = 1` above or when `nagq` is automatic (0). On binomial and Poisson an automatic `nagq` then runs `SURVEY_AUTO_NAGQ` (25) nodes with at most `MAX_AGQ_Q` random effects over all levels, and `nagq = 1` with `Note::SurveyAgqNotUsed` above. Its random-effect covariance of every grouping, divided by its σ̂² on Gaussian, gives the start θ (`start_theta`), clamped into the search box; an entry that is not finite (a start fit with no endpoint) starts at 0. On binomial and Poisson the start fit's β is the start β.

**The search.** The search runs on the standardized design that `fit_on` builds for a design without prior weights (`column_scaling`, see [internal standardization](#internal-standardization-of-the-design)), so `PIN_THETA`, `RHO_END` and `THETA_HI` act on the θ of a unit-scale design. The response units step of the ordinary fit does not run. Instead the objective is divided by `search_div`: the mean level-1 weight `N_w / n` rounded to the nearest power of two, so the division is exact. Unlike `GlmmWorkspace::search_div` it is not capped at 1: survey weights scale the whole objective, while BOBYQA's stopping tests and the pin check's absolute slack are sized for unit weights. Weights times a power of two then give the same searched objective bit for bit, and the same pins. Each search is one BOBYQA (`search`) from cold radii, with θ in the box `[−THETA_HI, THETA_HI]`, β̃ unbounded, the structural θ entries held at 0, and a point whose objective is not finite read as `+∞`. There is no gradient route, no polish and no precision retry.

- **Gaussian** (`gaussian_fit`): BOBYQA over the free θ, with β and σ² profiled out in closed form, one reduction per level (`gaussian_terms`; the formulas are in the module comment of `src/survey/gaussian.rs`). Row `i` carries `v_i = [Λ_2ᵀz_{2,i} | … | Λ_Lᵀz_{L,i} | x_i | y_i − o_i − x_iβ₀]`, with `β₀` the unweighted least-squares β, which keeps the digits of the residual sums when `y` is large against its residuals. A unit `u` of level `ℓ` sums its children's Grams, `K_u = Σ_c c_c G_c` (a row's `G_i = v_iv_iᵀ`, its weight `a_i`), splits off its own `q_ℓ` columns (block 1) and passes up `M_u = I + K_11 = L_uL_uᵀ`, `G_u = K_22 − K_21M_u⁻¹K_12` and `D_u = Σ_c c_c D_c + ln|M_u|`; `M_u` is factored with the identity kept apart from the sum (`block_chol_unit_shift`). At the top, `S = Σ_u c_u G_u` over the columns `[X | y − o − Xβ₀]` gives `S_XX δ = S_Xy`, `β̂ = β₀ + δ`, `σ̂² = (S_yy − δᵀS_Xy) / N_w` and `−2ℓ = N_w(1 + ln 2πσ̂²) + Σ_u c_u D_u`. At two levels this is `−2ℓ = N_w(1 + ln 2πσ̂²) + Σ_j w_j ln|M_j|` with `M_j = I + ΛᵀZ_jᵀA_jZ_jΛ`. The terms at fixed parameters (`gaussian_terms_at`, generic over `Scalar` for the sandwich) run the same reduction on `e = y − o − Xβ`. The search reads the rows once: `Groups::new` orthogonalizes them level by level (`Factors`), the QR step of Pinheiro and Bates (2000, §2.2) taken at every level. With `d_i = [z_{2,i} | … | z_{L,i} | x_i | y_i − o_i − x_iβ₀]` every `v_i` is `Bᵀd_i` with one `B` for all rows. Givens rotations of a unit's rows `√a_i·d_i` leave `q_ℓ` rows `R_u` that hold all of its own columns, and rows without them, which pass up to the parent unit times `√c_u`. What passes the top level is `[0 | E]`, which no θ touches. So `K_u = BᵀR_uᵀR_uB + Σ_c c_c G_c` and `S = EᵀE + Σ_u c_u G_u`, with `EᵀE` formed once and `G` without its part of it. A level-2 unit, with `R_uB = [V_1 | V_2]`, gives `ln|M_u| = ln|I + V_1V_1ᵀ|` and `G_u = V_2ᵀ(I + V_1V_1ᵀ)⁻¹V_2`, a sum of squares, where `K_22 − K_21M_u⁻¹K_12` cancels at a large θ; the levels above keep the subtraction, within each unit. An evaluation costs one `q_2 × q_2` factor and one sum of squares of `q_2` rows per level-2 unit, and one Schur complement per unit above. A unit of level `ℓ` holds `q_ℓ` rows of at most `Σ_{m≥ℓ} q_m + p + 1` numbers. The terms at fixed β also need each top-level unit's own `E`: `Factors` keeps its rows (`p + 1` numbers each) or their triangle (`(p + 1)(p + 2)/2`), whichever holds fewer numbers. The settings are the LMM's: `RHO_BEGIN`, `RHO_END`, `npt = theta_npt(n_θ)` and `apply_shipped_schedule`. The reported modes (`gaussian_ranef`) are the conditional means, top down: at each unit, with its ancestors' modes taken out of `e`, `r̂_u = Λ_ℓM_u⁻¹K_u[own, e]`, read off the factors by back substitution.
- **Binomial and Poisson** (`count_fit`): one BOBYQA over `[θ | β̃]`, set up as the GLMM's `Joint` route: `GLMM_RHO_BEGIN`, `GLMM_RHO_END`, BOBYQA's default `npt = 2n + 1` and `apply_shipped_schedule`. β is searched in that route's coordinates `β̃ = Lᵀβ` (`BetaScale`), set here on the level-1 weights. With the standardized effects `u = Λ_3s` of a top-level unit and `v_j = Λ_2t_j` of its level-2 units, each evaluation finds the unit's joint mode `(ŝ, t̂)` of `h(s, t) = Σ_j c_j [Σ_i a_i ln f(y_i | η_i) − ½‖t_j‖²] − ½‖s‖²` by Newton with step halving (`count_terms`), started at the previous evaluation's modes, to a squared Newton decrement of `NEWTON_TOL` (1e-12) times `1 + |h|`, then one closing full step. The Hessian is block-arrow: level-2 blocks `c_jH_j`, `H_j = I + Σ_i a_iV(μ_i)U_{2,i}ᵀU_{2,i} = R_jR_jᵀ`, cross blocks `c_jC_j`, `C_j = Σ_i a_iV(μ_i)U_{2,i}ᵀU_{3,i}`, and the top block, solved through the Schur complement `H_s = I + Σ_j c_j[Σ_i a_iV(μ_i)U_{3,i}ᵀU_{3,i} − C_jᵀH_j⁻¹C_j] = R_sR_sᵀ`. A unit whose mode search fails makes the point `+∞`. The quadrature is nested: the outer nodes `s_m = ŝ + R_s⁻ᵀx_m` on the Gauss–Hermite product grid over the top level's dimensions, and for each level-2 unit at each outer node the inner nodes `t_jmn = t̂_j − H_j⁻¹C_j(s_m − ŝ) + R_j⁻ᵀx_n`, whose centers move linearly with the outer node (WeMix's `makeAdaptedPts`; there is no inner mode search per outer node). With `p_m`, `p_n` the rule's weights and `lse` the log-sum-exp, the term is `T_u = c_u[−½ ln|H_s| − ½ Σ_j c_j ln|H_j| + lse_m(ln p_m + ½‖x_m‖² − ½‖s_m‖² + Σ_j c_j lse_n(ln p_n + ½‖x_n‖² − ½‖t_jmn‖² + Σ_{i∈j} a_i ln f(y_i | η_imn)))]`. At `nagq = 1` it is the nested Laplace term `c_u[h(ŝ, t̂) − ½ ln|H_s| − ½ Σ_j c_j ln|H_j|]`. The grid skips a hidden intercept column, and a row costs `nagq^(q_2 + q_3)` evaluations. At two levels the outer grid has one node with `s` empty, and the term is the per-group adaptive quadrature `w_j[−½ ln|H_j| + ln Σ_k p_k exp(h_j(v̂_j + R_j⁻ᵀx_k) + ½‖x_k‖²)]`. There is no PIRLS and no β profile.

**Pins.** After a search that converged or ran out of budget, `pin_pass` runs the LMM's pin pass on θ: the sign fix, `pin_endpoint` (every diagonal at or below `PIN_THETA` set to exactly 0, then the canonical fold), and the incumbent check `pin_kept` against the search's best objective. A pin more than `PIN_DEVIANCE_SLACK` (or `PIN_NOISE_ULPS` ULPs of the best) above it is undone. On binomial and Poisson β̃ stays at the search's endpoint during the check. There is no trough polish.

**The `Fit`.** `assemble` maps the endpoint to the caller's units as the LMM does, grouping by grouping: `β = Bβ̃`, `Σ_g = σ̂²·N_gΛ̃_gΛ̃_gᵀN_gᵀ` and each unit's `b = N_g·b̃`. `ranef` and `predict` use the layout of the start fit, the ordinary fit of the same model. The fit is converged when BOBYQA converged and `ℓ` is finite. A search that ran out of budget reports `Boundary::NoOptimum` and `StopReason::SearchBudget`. `Fit::loglik` is `ℓ`, `Fit::deviance` is `−2ℓ`, `Fit::reml` is false and `Fit::se_type` is `SeType::Robust`. `singular` comes from the pins and `SINGULAR_REL_TOL`, as on the other mixed fits, and a θ on the box adds `Note::VarianceAtLimit`. The fitted values and `ranef` are filled only on a converged fit. No conditional variances are formed, whatever `FitOptions::condvar` says. `coef_df` is NaN (no Satterthwaite pass), `stddev_se` is NaN, and `model_vcov` and `robust` are empty. `fit` then adds the notes that read the data alone (`push_data_notes`), as on every user fit.

**The sandwich.** `fit_sandwich` forms `V = I⁻¹JI⁻¹` over `ψ = (β, vech Σ_g of each grouping in declaration order, σ²)` in the caller's units: the fixed effects, each grouping's random-effect covariance on the variance scale without its structural zeros, and σ² on Gaussian. `I` is the negative Hessian of `ℓ = Σ_u T_u`, and `J = n/(n − 1)·Σ_u s_u s_uᵀ` over the scores `s_u = ∂T_u/∂ψ` of the `n` top-level units: the sandwich is clustered at the top level. The route depends on the number `k` of free coordinates alone (`sandwich::sandwich`). Up to `MAX_DUAL_N` (12), both come exactly from one pass of the vector of terms over `HyperDual<N, H>`, `N` the rung `NLanes::pick(k, true)` gives (`sandwich::exact`): each free coordinate is seeded on its own lane, the scores are the first-order lanes and `I` the negated sum of the second-order ones. The pass maps ψ to the kernel's Λ̃, β̃ and σ² over the dual scalar (`KernelMap`): `Σ̃ = N⁻¹(Σ/σ²)N⁻ᵀ` and `β̃ = Bβ` with `f64` coefficients, then a Cholesky factor of Σ̃ with the pivot pattern of the `f64` factor at `ψ̂`, whose dropped columns stay zero in every lane; when all of Σ is held, Λ̃ is the `f64` factor at `ψ̂` divided by the dual σ. It first checks that this map reproduces `Psi::to_kernel` at the point (`KernelMap::matches`): β̃ within 1e-10, and Λ̃ within `10·ε·κ` of its largest entry, never below 1e-10, with κ the squared ratio of the largest to the smallest kept pivot of the `f64` factor; a failure gives NaN, as a failed evaluation does. On binomial and Poisson the joint modes are found in `f64` (`count_terms`) and lifted to the dual scalar by `LIFT_STEPS` (2) Newton steps of the joint system (`count_terms_dual`), so the modes, the log-determinants and the node positions carry their derivatives. Above `MAX_DUAL_N`, both come from central finite differences of the vector of terms (`sandwich::information`): the diagonal of `I` and the scores share the evaluations at `ψ̂ ± h_a e_a`, and each off-diagonal entry takes the four corners `ψ̂ ± h_a e_a ± h_b e_b` (`fd_mixed_diff`), `1 + 2k + 2k(k − 1)` evaluations in all. Each step is `STEP_REL` (1e-3) times its coordinate's own scale (`sandwich::steps`): a variance or σ² its own size, a covariance `√(Σ_rr·Σ_cc)`, and a β `max(|β̂_k|, σ̂/rms(x_k))`, with σ̂ = 1 on binomial and Poisson. A step is halved until every point it evaluates has a positive-definite free part of Σ and a positive σ². Each point is mapped back to the kernel's θ̃, β̃ and σ² (`Psi::to_kernel`). On binomial and Poisson every evaluation starts its mode searches at the endpoint's modes (`KernelTerms`), so a term does not depend on the order of the evaluations. A variance at 0 is held at `ψ̂` with every covariance in its row and column. A correlation at ±1, or a free part of Σ that is not positive definite at `ψ̂`, holds all of Σ (`Psi::new`). A held coordinate's row and column of `V` are NaN. When `I` over the free coordinates is not finite or not positive definite, every entry is NaN and the fit carries `Note::SandwichInformationNotPd`. `apply_sandwich` writes the β block to `Fit::vcov`, and the roots of its diagonal to `Fit::se`, for the columns `FitOptions::se_for` selects (NaN outside them). It keeps all of `V` in `SurveyInfo::vcov` (read through `Fit::survey`), labelled by `SurveyInfo::names` (`beta[k]`, `cov[g][r,c]` for entry `(r, c)` of grouping `g`'s covariance, `sigma2`). `FitOptions::wald_se` is not read.

**Code**: `fit`, `check`, `Groups`, `Groups::scale_rows`, `SurveyScaling`, `SCALING_REFUSED`, `Level`, `Layout`, `column_scaling`, `gaussian_fit`, `count_fit`, `search`, `search_div`, `start_theta`, `pin_pass`, `assemble`, `Psi`, `KernelMap`, `KernelTerms`, `fit_sandwich`, `apply_sandwich`, `SurveyInfo`, `START_REFUSED`, `WORKSPACE_REFUSED` (`src/survey/mod.rs`); `chain`, `constant_within`, `DesignError` (`src/survey/levels.rs`); `Factors`, `gaussian_terms`, `gaussian_terms_at`, `gaussian_ranef` (`src/survey/gaussian.rs`); `count_terms`, `count_terms_dual`, `NEWTON_TOL`, `LIFT_STEPS` (`src/survey/counts.rs`); `sandwich`, `exact`, `steps`, `information`, `meat`, `cov_from`, `STEP_REL` (`src/survey/sandwich.rs`). **Convention**: the pseudo-likelihood and the sandwich of Rabe-Hesketh & Skrondal (2006), as WeMix fits them; WeMix's Gaussian SEs drop the β–variance blocks of `V`, and above two levels the blocks between levels, which glmm keeps. **Validation**: the 17 WeMix 4.0.3 fits in `validation/goldens/survey/` (two, three and four levels), and the three-level binomial and Poisson terms of an independent R evaluator of the nested rule at 1, 5 and 13 nodes (`svy3_eval.json`, from `validation/tools/goldens_survey3_eval.R`), checked by the oracle tier (`survey_corpus`, `tests/validation_oracle.rs`), two of the fits also in the default `cargo test` (`tests/survey_wemix.rs`); in `src/survey/tests_levels.rs`, the level chain and the three-level Gaussian reduction against the ordinary ML deviance at unit weights, duplicated units, scaled weights and the conditional modes; in `src/survey/tests.rs`, the unit-weight fits against the ordinary ML fit (`gaussian_survey_unit_weights_equal_ml_fit`, `count_survey_unit_weights_equal_ordinary_fit`), the scaled row weights against weights scaled before the call (`gaussian_survey_scaling_matches_prescaled`, `count_survey_scaling_matches_prescaled`, and `survey3_scaling_matches_prescaled` at three levels) and the sandwich checks (`sandwich_bread_matches_ml_vcov`, `sandwich_meat_two_groups_by_hand`, `exact_information_matches_finite_differences`, `kernel_map_matches_f64_route`).

## Internal standardization of the design

Every fit runs on a transformed fixed-effect design and reports in the caller's
units. At the start of `fit_on`, before any route reads `X`, each column `j`
gets two statistics from this draw's data and prior weights `wᵢ` (1 when
absent; binomial trial counts as they are):

```
mⱼ = Σwᵢxᵢⱼ / Σwᵢ          if X has an intercept, else 0
sⱼ = √(Σwᵢ(xᵢⱼ − mⱼ)² / Σwᵢ)
x̃ᵢⱼ = (xᵢⱼ − mⱼ) / sⱼ
```

Left as they are (`mⱼ = 0`, `sⱼ = 1`): the intercept (the first column whose
entries are all exactly 1), every 0/1 column (factor dummies, binary
covariates), and every column whose `sⱼ` is zero or not finite. Without an
intercept nothing is centered and `sⱼ` is the weighted RMS about zero. One
exception: a 0/1 (or constant) column that a random-effect block reads as a
slope is scaled without being centered, `mⱼ = 0` and `sⱼ` its weighted RMS
about zero, so its zeros stay exact zeros and the random-effect search sees
the slope in units of its root mean square
([random-effect design column scaling](algorithms-lmm.md#random-effect-design-column-scaling)). The
response, the offset and the weights get their own units step, right after
this one ([internal units](#internal-units-of-the-response-the-weights-and-the-offset)). The statistics are
applied inside the column-major fill every route already does, so no extra
copy of `X` is made: every route, the NB ones included, reads the same
column-major `x̃` buffer of the workspace.

Centering is exact only where an intercept absorbs the constant `−mⱼβⱼ` it
adds. In `X` that is the intercept column. A random slope is a column of `X`
too, so its block reads the same `x̃ⱼ`, and there the block's own random
intercept absorbs the shift, but only when the slope is in the same
unstructured term as that intercept. A slope in any other term (`(x || g)`, or
a block without a random intercept) is scaled about zero and not centered, as
a 0/1 slope is, and a column that is such a slope in one grouping is not
centered in any. `y ~ 0 + x + (1 + x | g)` therefore scales `x` without
centering it. A slope column of `Z_r` has no coefficient to absorb a shift,
so it too is scaled about zero and never centered.

The transform is a preconditioner, not a model change. The fit is the same
model in other coordinates, nothing downstream assumes `x̃` has mean 0 or
standard deviation 1, and the results map back exactly:

- **Fixed effects.** `β = Bβ̃`, with `B` the identity except `Bⱼⱼ = 1/sⱼ`
  and, on the intercept row, `B₀ⱼ = −mⱼ/sⱼ`. Every SE path forward-solves
  against row `t` of `B` where it solved against `eₜ` (one solve per target,
  as before), so `se`, `vcov`, the per-target `t²` and the joint Wald
  statistic come out in the caller's units. The GLMM Hessian arm maps its
  covariance as `B·Ṽ·Bᵀ`.
- **Random effects.** Per block `b = N·b̃`, where `N` has the shape of `B` on
  the block's coordinates. `varcorr` is `N·Σ̃·Nᵀ` and `ranef` is `N·b̃`. The
  caller's relative factor `Λ` (`tau2`, and the loop tier's `FitView::theta`)
  is the lower Cholesky factor of `N·Λ̃Λ̃ᵀ·Nᵀ`, taken with the semidefinite
  factorization that canonicalizes pinned blocks, so a rank-deficient `Λ̃`
  maps to a `Λ` of the same rank with exact zeros: the factorization is capped
  at Λ̃'s rank, so a dependent column's rounding residual is not taken for a
  direction. With no centered slope `N` is diagonal and no factorization runs.
  `stddev_se` is the SE of each reported stddev `√Σ_kk`, by the delta method
  on θ̃: `Σ_kk` is a polynomial in θ̃, so one formula serves every block and
  no factorization is differentiated.
- **REML deviance.** `ln|X̃ᵀV⁻¹X̃| = ln|XᵀV⁻¹X| − 2·Σⱼ ln sⱼ` (a shift has
  determinant 1), so a REML LMM fit adds `2·Σⱼ ln sⱼ` back to its deviance
  and log-likelihood (the ML criterion has no `X` term), and the OLS REML
  log-likelihood adds it as well. No other criterion contains an `X` term.
- **Warm starts.** A `StartValues` is in the caller's units and is mapped
  forward per draw: `β̃ = B⁻¹β`, and `Λ̃` the lower factor of
  `N⁻¹·ΛΛᵀ·N⁻ᵀ`. Its `dispersion` (NB shape, Gamma φ) needs no map: neither
  depends on the design's column scales. On the loop tier a θ̂ carried from one draw is mapped forward
  with the next draw's statistics. A start component of the wrong width or
  with a non-finite entry, or a dispersion that is not finite and > 0, is
  dropped, a cold start for that component (`fit_on`).

Three diagnostics read the fit's own coordinates. `pinned` is reported in the
caller's: under a centered slope a zero can move from the intercept diagonal
to the slope diagonal. `singular` compares the kernel's internal standard
deviations, so on a predictor whose mean is far from zero the intercept's is
taken at the mean, not at `x = 0`. `ill_conditioned` is measured on the
standardized design, so a column that is ill-conditioned only through its
distance from zero is not flagged. Vector AGQ (`nagq > 1` on a block
with a slope) takes its quadrature in the centered coordinates: the model is
the same, and the reported AGQ deviance differs from the uncentered one by the
quadrature error. Laplace, the Gaussian LMM and scalar AGQ are exact under
centering.

On the loop tier, `FitWorkspace::set_prestandardized(true)` skips the
transform: the design is fitted as given, except that every random-slope
column is scaled by its weighted RMS about zero, as a 0/1 slope is above, and
every other map is the identity.

**Code**: `ColumnScaling` (`src/standardize.rs`); the
random-effect maps (`src/lmm/re_map.rs`); `fit_on`, `FitView::new`
(`src/fit/core.rs`); `fill_col_major_std`, `vcov_from_chol`, `varcorr_block`
and the ranef assemblers (`src/fit/common.rs`). **Convention**: lme4 fits the
design as given and warns on badly scaled predictors (`checkScaleX`).

## Internal units of the response, the weights and the offset

Right after the column statistics, `fit_on` computes one `Units` per draw
(`src/standardize.rs`), and every route fits on the values it gives:

- **Weights.** On the families with a dispersion (Gaussian, Gamma,
  inverse Gaussian) the prior weights are precision weights, so dividing
  them all by one constant only moves the dispersion. Every route fits on
  `ŵ = w/s`, `s` the power of two nearest the geometric mean of `w`
  (`family::weight_scale`, exactly 1 when unweighted), and reports the
  dispersion times `s`. Binomial, Poisson and NB weights are trials or
  exposure, part of the model, and stay as given.
- **Response scale.** Gaussian, Gamma and inverse-Gaussian fits run on `y/c`,
  `c` a power of two: on Gamma and inverse Gaussian the one nearest the
  `ŵ`-weighted geometric mean of y, on Gaussian the one nearest the weighted
  root mean square of the shifted response below. A log link without an
  intercept keeps `c = 1`, since nothing absorbs the shift of η.
- **Gaussian shift.** The Gaussian response is first replaced by
  `y − o − x̃β̃₀`, `β̃₀` the weighted least-squares fit of `y − o` on x̃, so
  the offset is folded in and neither Gaussian route gets one. The OLS
  residuals and the profiled LMM criterion read y only through the residual,
  so the shift is exact; it removes the cancellation a response far from zero
  brings into the Gram.
- **Offset centre.** On a log link with an intercept and an offset (Poisson,
  NB, Gamma and inverse-Gaussian log), the offset is centred at its weighted
  mean `m`, and the intercept takes `m` back.

Every scale is a power of two, so it adds no rounding; the shift and the
log-link intercept move results by round-off. The map back runs where the
column map runs (`FitView::new`, the kernels' `var_diag` and `t²`, and
`into_fit`), so no reader sees internal units. With `β̃ = k·(β̃_int + δ̃)` on
x̃'s columns:

| | Gaussian | Gamma, IG, log link | Gamma, inverse link | IG, 1/μ² link |
|---|---|---|---|---|
| internal offset | none (in y) | `o − m` | `c·o` | `c²·o` |
| `k`, `δ̃` | `c`, `β̃₀/c` | `1`, `ln c − m` on the intercept | `1/c`, 0 | `1/c²`, 0 |
| `Var(β̂)` | `·c²` | unchanged | `/c²` | `/c⁴` |
| τ², varcorr | `·c²` (θ unchanged) | unchanged | `/c²` (θ `/c`) | no mixed model |
| dispersion | `·s·c²` | Gamma `·s`, IG `·s/c` | `·s` | `·s/c` |
| fitted μ | from the caller's β | `·c` | `·c` | `·c` |
| log-likelihood | `− ν·ln c` | `− n·ln c` | `− n·ln c` | `− n·ln c` |

ν is `n` on ML and `n − p` on REML (the REML criterion is the density of
`n − p` error contrasts); a deviance takes `+2` times the same factor. The
Wald `t²` and the joint Wald statistic are formed from the caller's β and
variance. Poisson and NB take only the offset centre; binomial takes nothing.
The derivations are on `Units`. A GLMM search runs on the same internal values
(`fit_glmm_in_units`, [GLMM response units](algorithms-glmm.md#response-units)).

The loop-tier `fit_suff_stats_t_sq` and `glm_irls_fit` run on the data as
given (`Units::IDENTITY`).

**Code**: `Units` (`src/standardize.rs`); `fit_on`, `FitView::new`
(`src/fit/core.rs`). **Convention**: R's `lm`, `glm` and lme4 fit the data
as given.

## Legend

- **Node** = a named function the dispatch actually calls; the terminal leaves
  (`fit_ols_prebuilt`, `fit_glm_prebuilt`, `fit_glm_nb`, `lmm_fit_with_retries`,
  `run_glmm_on`, `run_glmm_nb_on`, and on a survey-weighted fit `survey::gaussian_fit` and `survey::count_fit`) are the solvers.
  **Diamond** = a real branch in the code (`match`, `classify_design`, a guard).
  **Edge label** = the condition under which that branch is taken.
- **Code citations** across all three pages use the form `src/path/file.rs` (relative to
  `glmm-rs/`) plus the item name (fn/struct/const) — never line numbers, so a
  citation survives edits to the file. When an item name is unique in the crate the file alone
  locates it. (The `fit` and `sparse` modules are directories: the entry and its
  preprocessing live in `src/fit/mod.rs` and `src/fit/common.rs`, the dispatch
  itself in `src/fit/core.rs`, the per-path entry points in
  `src/fit/{ols,glm,lmm,glmm}.rs`, their tests in the sibling `*_tests.rs`
  files, and the sparse solver in `src/sparse/`.)
- The map grows with the crate: future optimizer tiers and additional families
  will add leaves and edges, but this document tracks only what currently ships.

## Knob index

Every tuning surface, one line each, pointing at the page that owns it. Public
`FitOptions` knobs are documented at their use site; internal constants are
tuned on the crate's validation corpus (the 49 rungs of `validation/manifest.json`
and the accuracy grid in `validation/grid/` — see the LMM/GLMM validation sections)
and are not user-facing.

### Public `FitOptions` fields (`src/fit/mod.rs`, `struct FitOptions`)

| Knob | Meaning | Owned by |
|---|---|---|
| `se_for` | fixed-effect columns to compute SE for: `SeFor::All` (default) or `SeFor::Only(columns)`; on a survey fit it masks `Fit::se` and `Fit::vcov` only, while `SurveyInfo::vcov` keeps every entry | [OLS](#ordinary-least-squares-ols) / [GLM](#generalised-linear-models-glm) here; LMM SE in [`algorithms-lmm.md`](algorithms-lmm.md#standard-errors); GLMM SE in [`algorithms-glmm.md`](algorithms-glmm.md#standard-errors) |
| `wald_se` | `Hessian` (default) vs `Rx` Wald covariance | GLMM only — [`algorithms-glmm.md`](algorithms-glmm.md#standard-errors) (ignored on OLS/GLM/LMM and on survey fits) |
| `nagq` | AGQ node count, default 0 (automatic): 25 on a binomial or Poisson survey fit with at most `MAX_AGQ_Q` (3) random effects over all levels (`consts::SURVEY_AUTO_NAGQ`), 1 (Laplace) with `Note::SurveyAgqNotUsed` on one with more, 1 on every other fit (resolved in `fit_checked`, `core::build_workspace` and `survey::fit`) | GLMM only — [`algorithms-glmm.md`](algorithms-glmm.md#adaptive-gausshermite-quadrature-agq) |
| `dispersion` | Gamma or inverse-Gaussian φ directive: `Dispersion::Default` estimates, `Dispersion::Fixed(v)` fixes | [GLM Gamma and inverse-Gaussian](#generalised-linear-models-glm) here; Gamma GLMM in [`algorithms-glmm.md`](algorithms-glmm.md#laplace-approximation) |
| `Data::weights` (on `Data`, not `FitOptions`) | per-row prior weights `wᵢ`: precision weights on every family with an estimated dispersion (row `i` has dispersion `φ/wᵢ`) — Gaussian, Gamma, inverse-Gaussian; trial counts on aggregated Binomial; same fit either way on Poisson; multiply the log-likelihood on NB. See [`conventions.md`](conventions.md#prior-weights). Refused together with `Data::survey_weights` | every path — [OLS](#ordinary-least-squares-ols)/[GLM](#generalised-linear-models-glm) here, mixed paths in the LMM/GLMM pages, **including** AGQ (`nagq > 1`) on the binomial/Poisson/NB/Gamma shapes AGQ covers |
| `Data::offset` (on `Data`, not `FitOptions`) | per-row offset `oᵢ` added to the linear predictor | every path — [OLS](#ordinary-least-squares-ols)/[GLM](#generalised-linear-models-glm) here, mixed paths in the LMM/GLMM pages |
| `Data::survey_weights` (on `Data`, not `FitOptions`) | per-row sampling weights at every level, one unconditional vector per level, lowest first: the row's weight, then the weight of its unit at each level above. The fit maximizes the pseudo-likelihood, by ML only, on nested grouping factors (one per level above the rows; the levels come from the ids) and a Gaussian (any number of levels), binomial logit (0/1) or Poisson log model (at most three levels) | [survey-weighted fits](#survey-weighted-fits) here |
| `Data::survey_scaling` (on `Data`, not `FitOptions`) | `SurveyScaling::None` (default, the weights as given), `Size` or `Effective`: rescales the row weights within each unit of the lowest grouping, Stata's `pwscale(size)` and `pwscale(effective)`; needs `Data::survey_weights` | [survey-weighted fits](#survey-weighted-fits) here |
| `max_cores` | how many cores an AGQ fit may use in a build with the `parallel` feature: `None` (default) is the caller's rayon pool, one core on the loop tier; `Some(1)` one core; `Some(n)` a pool of at most `n` threads. Frozen on the workspace at build. The results are the same bits at every value; `Diagnostics::cores_used` reports the cores used | GLMM only, `nagq > 1` on more than one block of clusters: [`algorithms-glmm.md`](algorithms-glmm.md#blocks-of-clusters-and-max_cores) |
| `stop` | a flag another thread sets to end the fit with `FitError::Cancelled`; default `None`. Read before every evaluation of BOBYQA and BFGS, at each step of the Hessian and Satterthwaite passes, in every survey sandwich evaluation, at the start of each weight-power probe and before the fit returns. A fit that is not stopped has the same bits as under `None` | every path; a fit without random effects finishes its solve first |
| `satterthwaite` | run the Satterthwaite pass after a Gaussian LMM fit (`Fit::coef_df`, `Fit::contrast_t`, `Fit::contrast_f`); default `true`, `false` leaves `coef_df` NaN and the contrasts return `NoDfReason::Disabled`. Not run on a survey fit, whose `coef_df` is NaN | LMM only, [`algorithms-lmm.md`](algorithms-lmm.md#satterthwaite-degrees-of-freedom); OLS and the dispersion GLMs keep their residual df `n − p` whatever it says |
| `reml` | the Gaussian criterion: `None` (default) and `Some(true)` fit a Gaussian mixed model by REML, `Some(false)` by ML; frozen on the workspace at build, and `Fit::reml` reports the resolved value. On OLS the estimates are the same under every value and `Some(true)` reports the REML log-likelihood. On a GLM or GLMM every value is the ML fit (`Some(true)` is ignored silently; the ports' `orchestrate::run_fit` strips it and sets `FitResult::reml_warning`). A survey fit is ML only: there `Some(true)` is an error on every family | LMM, [`algorithms-lmm.md`](algorithms-lmm.md#profiled-reml-and-ml-objectives); OLS, [OLS](#ordinary-least-squares-ols) here |

### Loop-tier settings (`loop_advanced`, no semver guarantee)

| Knob | Meaning | Owned by |
|---|---|---|
| `FitWorkspace::set_prestandardized` | `true` fits the design as given, skipping the per-draw standardization except the random-slope scale; default `false`. `fit`/`fit_with_start` always standardize | [internal standardization](#internal-standardization-of-the-design) |
| `FitWorkspace::set_fixed_design` | `true` promises the same `x`, ids and weights on every following `fit_on` (only `y` and the offset change): the column statistics, the design fill and, on the dense LMM route, the fixed-effect factor and the design part of the sufficient statistics are reused; bit-identical; a debug build checks the promise by a hash; default `false` | [internal standardization](#internal-standardization-of-the-design), [`algorithms-lmm.md`](algorithms-lmm.md#fixed-effect-orthogonalization) |
| `curvature_hint` / `fit_on_hinted` | a frozen inverse Hessian at a pilot fit's optimum that each later draw's BFGS search starts from (LMMs on the per-group route, over θ; binomial, Poisson and Gamma Laplace GLMMs and binomial logit/probit and Poisson AGQ GLMMs with one scalar random intercept on the gradient route, over `[θ \| β̃]`, and `[θ \| β̃ \| ln φ]` on a free Gamma dispersion, the pilot search's own estimate); read only, so results do not depend on call order; a hint of another search dimension panics | [`algorithms-lmm.md`](algorithms-lmm.md#gradient-search-on-the-per-group-route-bfgs), [`algorithms-glmm.md`](algorithms-glmm.md#gradient-search-bfgs-on-laplace-and-scalar-intercept-agq-fits) |
| `satterthwaite(&mut ws, &mut df_out)` | the stable path's Satterthwaite df of the last `fit_on` draw, on demand (the loop tier runs no pass otherwise, so a `Fit` from `FitView::into_fit` carries no df); Gaussian LMM workspaces only; reads θ̂ without writing it, so it and `curvature_hint` run in either order; its buffers live on the workspace | [`algorithms-lmm.md`](algorithms-lmm.md#satterthwaite-degrees-of-freedom) (`src/fit/core.rs`) |

### Internal tuning constants

| Knob | Value / formula | Owned by |
|---|---|---|
| BOBYQA `npt` | `2·n_θ + 1` for `n_θ < 3`, else `(3·n_θ).div_ceil(2) + 1`; also the Gaussian survey search, while the binomial and Poisson survey search keeps BOBYQA's default `2·n + 1` | [`algorithms-lmm.md`](algorithms-lmm.md#general-path-bobyqa-over-θ) (`src/lmm/mod.rs`) |
| `rho_begin` per search | LMM `RHO_BEGIN = 0.5` blind, `RHO_BEGIN_WARM = 0.1` warm; GLMM stage 1 and the `Joint` route `GLMM_RHO_BEGIN = 0.2` (stage 1 from a kept warm θ₀ 0.1), the polish `GLMM_RHO_POLISH = 0.03` (0.1 after a stage-1 optimum with a diagonal below `POLISH_NEAR_SINGULAR = 1e-2`, and 0.1 for the polish of an AGQ gradient-search endpoint); the survey searches, always cold, take `RHO_BEGIN` on Gaussian and `GLMM_RHO_BEGIN` on binomial and Poisson | [`algorithms-lmm.md`](algorithms-lmm.md#general-path-bobyqa-over-θ), [`algorithms-glmm.md`](algorithms-glmm.md) (`src/lmm/mod.rs`) |
| `rho_end` | LMM `RHO_END = 1e-6`; GLMM searches `GLMM_RHO_END = 3e-6`; the survey searches `RHO_END` on Gaussian and `GLMM_RHO_END` on binomial and Poisson | [`algorithms-lmm.md`](algorithms-lmm.md#general-path-bobyqa-over-θ), [`algorithms-glmm.md`](algorithms-glmm.md) (`src/lmm/mod.rs`) |
| BOBYQA `prima_parity` | `false` on every search: Powell's RESCUE factor at a fully determined model (one-dimensional searches); no effect at any other `npt` | [`algorithms-lmm.md`](algorithms-lmm.md#general-path-bobyqa-over-θ) (`apply_shipped_schedule`, `src/lmm/mod.rs`) |
| LMM outer optimizer | BFGS where the per-group regression route is armed (slopes on the primary only, `n_θ ≥ 3`), BOBYQA elsewhere and as its polish/fallback; a Gaussian survey fit is BOBYQA only | [`algorithms-lmm.md`](algorithms-lmm.md#gradient-search-on-the-per-group-route-bfgs) (`lmm_outer_optimizer`, `src/lmm/mod.rs`) |
| GLMM outer optimizer | BFGS over `[θ \| β̃]` on binomial (any link), Poisson and Gamma (log and inverse link) Laplace fits with `n_θ ≥ 2` on the blocked or structured layout, cold or warm (on AGQ, and on Laplace on the loop tier's `FitWorkspace::set_beta_info_scaling`, off by default, β̃ whitened by the β information at the start, `BetaScale::set_info`, one `ProfilePql` solve, and its start curvature seeded with `1/(2·Σ prior weight)`, on AGQ `1/(2·min(Σ prior weight, 100))`, unless a curvature hint is given), with a free Gamma `ln φ` as one more coordinate (its start curvature seeded on the inverse link), and on the exact AGQ gradient on binomial logit/probit and Poisson AGQ fits with one scalar random intercept below 50 rows per primary level, cold or warm (a warm one only from every diagonal θ₀ ≥ 0.05); BOBYQA elsewhere and as its polish/fallback; 2000 iterations; a binomial or Poisson survey fit is BOBYQA only | [`algorithms-glmm.md`](algorithms-glmm.md#gradient-search-bfgs-on-laplace-and-scalar-intercept-agq-fits) (`gradient_route_plan`, `src/glmm/mod.rs`) |
| BFGS stops and certificate | projected gradient `< 1e-6`; decrease `< max(fdelta_abs, FDELTA_ULPS = 16 · ε·\|f\|)`, `fdelta_abs` = 1e-9 on the LMM route, 1e-10 on the GLMM route; accepted when the decrement `½·gᵀHg ≤ CERT_DECREMENT = 1e-8` and no diagonal θ `< CERT_NEAR_ZERO = 1e-3`; Armijo `c = 1e-4`, 30 halvings (a failure from an updated `H` restarts once from the start matrix), first step capped at 0.5 and stopped `ZERO_LANDING_SHORT = 1e-4` of the step short of an exact 0; 1000 iterations on the LMM route, 2000 on the GLMM route | [`algorithms-lmm.md`](algorithms-lmm.md#gradient-search-on-the-per-group-route-bfgs), [`algorithms-glmm.md`](algorithms-glmm.md#gradient-search-bfgs-on-laplace-and-scalar-intercept-agq-fits) (`BfgsConfig`, `src/optim/bfgs.rs`) |
| `GRAD_WARM_THETA_MAX` / `GRAD_THETA_FAR` / `PLATEAU_PROBE_THETA` | `10` / `100` (`0.1·THETA_HI`) / `10`: a warm GLMM fit whose θ start has a diagonal above 10 takes the BOBYQA route and is searched again from the cold start; a gradient-search endpoint with a diagonal θ at or above 100 hands over to BOBYQA; the post-pin plateau probe tries each diagonal θ at or above 10 at θ/e and θ·e | [`algorithms-glmm.md`](algorithms-glmm.md#gradient-search-bfgs-on-laplace-and-scalar-intercept-agq-fits) (`src/glmm/grad_route.rs`; `PLATEAU_PROBE_THETA` in `src/glmm/pin.rs`) |
| `GRAD_WARM_AGQ_THETA_MIN` | `0.05`: a warm AGQ fit on a covered shape whose θ start has a diagonal below 0.05 keeps the joint BOBYQA search: from at or near a zero variance the endpoint is never certified and the polish costs more than warm BOBYQA | [`algorithms-glmm.md`](algorithms-glmm.md#gradient-search-bfgs-on-laplace-and-scalar-intercept-agq-fits) (`src/glmm/grad_route.rs`) |
| `PG_GRAD_BLOCK` | 512 groups per stacked solve of the LMM gradient | [`algorithms-lmm.md`](algorithms-lmm.md#gradient-search-on-the-per-group-route-bfgs) (`src/lmm/pg_grad.rs`) |
| Satterthwaite `EXACT_TAIL_MAX` / `ETA` | `500` / `3e-4`: the pass takes exact derivatives of the profiled deviance on every model whose crossed tail has at most 500 random-effect columns, and the value route above that, with the step `h_k = ETA·m_b` on each free θ̃ coordinate (`m_b` the largest free `\|θ̃\|` of the coordinate's covariance block, central differences of the deviance), pinned by a step sweep over which the df stay flat. The pseudo-inverse of the profiled Hessian, scaled to a unit diagonal, keeps eigenvalues above `1e-8·λ_max` | [`algorithms-lmm.md`](algorithms-lmm.md#satterthwaite-degrees-of-freedom) (`src/lmm/satterthwaite.rs`, `EXACT_TAIL_MAX` in `src/lmm/satterthwaite_exact.rs`) |
| `THETA0` / `THETA_HI` | `1.0` — blind θ start on each diagonal entry (off-diagonals start at `0`); `1e3` — the symmetric search box `[−THETA_HI, THETA_HI]` on every θ entry, the survey searches' θ included | [`algorithms-lmm.md`](algorithms-lmm.md#covariance-parameterization-θ-cholesky) (`src/lmm/mod.rs`) |
| `THETA_TRUTH_FLOOR` | `0.01` — a truth-seeded θ start is clamped to at least this, above `PIN_THETA`, so it never starts on the boundary | [`algorithms-lmm.md`](algorithms-lmm.md#boundary-handling-pin_theta) (`src/lmm/mod.rs`) |
| `PIN_THETA` | `1e-4`: diagonal variance component pinned to `0`, tested on the internal (scaled) θ, and again inside the canonical fold, so no pinned diagonal sits above a live entry | [`algorithms-lmm.md`](algorithms-lmm.md#boundary-handling-pin_theta) (`src/lmm/mod.rs`) |
| `PIN_DEVIANCE_SLACK` / `PIN_POLISH_DROP` / `PIN_PROBE_STEP` / `PIN_NOISE_ULPS` | `1e-6` / `1e-7` / `1e-3` / `64`. The polish thresholds are GLMM only. The incumbent check, `PIN_DEVIANCE_SLACK` floored at `PIN_NOISE_ULPS` ULPs alone (`lmm::pin_kept`), also judges the LMM's and the survey fits' pins. On the GLMM a pin more than `1e-6` above the incumbent is undone; one that lowers it by more than `1e-7`, or whose free θ coordinates a probe `1e-3` either way finds that far off their optimum, runs the one trough polish (a θ coordinate the probe finds stiffer than the β̃ axes is rescaled to their curvature), whose endpoint, when lower, is pinned again and judged by the same incumbent check, with no second polish; both thresholds are floored at the larger of 64 ULPs of the incumbent and the deviance's rounding estimate `ε·(|D| + tr_x)` | [`algorithms-glmm.md`](algorithms-glmm.md#boundary-handling-and-the-singular-flag) (`src/lmm/mod.rs`) |
| `SINGULAR_REL_TOL` | `1e-3` — post-hoc relative check: any RE stddev `≤ 1e-3 ×` the largest ⇒ `singular`, on the internal (scaled) stddevs | [`algorithms-lmm.md`](algorithms-lmm.md#boundary-handling-pin_theta) (`src/fit/mod.rs`) |
| RE design column scale | per random-slope column of the standardized design, `√(Σ wᵢx̃ᵢ²/Σ wᵢ)`; intercept subcolumns exactly `1.0`; always on, no trigger | [`algorithms-lmm.md`](algorithms-lmm.md#random-effect-design-column-scaling) (`src/lmm/mod.rs`) |
| `GRAM_PIVOT_MIN` | `1e-3`: the smallest pivot ratio `R_jj²/(X'WX)_jj` at which the dense LMM route reads its fixed-effect factor off the accumulated Gram; below it the Givens QR runs | [`algorithms-lmm.md`](algorithms-lmm.md#fixed-effect-orthogonalization) (`src/lmm/kernel.rs`) |
| `TAIL_SPARSE_MIN` | `128` — crossed Schur tails of size `e ≤ 128` keep the dense factor; larger tails take the fill-reducing sparse LLT | [`algorithms-lmm.md`](algorithms-lmm.md#the-sparse-kernel-two-level-schur-block-cholesky) (`src/sparse/mod.rs`) |
| `outer_search` route | `ExactProfile` on the `exact_profile_shape` shapes (nAGQ=1 on the blocked or structured layout, not the packed one; canonical or not, Gamma included); else `Joint` when `nAGQ>1 \|\| (n_θ ≤ 2 && p ≤ 4)`; else `PqlThenJoint` | [`algorithms-glmm.md`](algorithms-glmm.md#β-profiling--the-three-outer-routes) (`src/glmm/workspace.rs`, `src/glmm/mod.rs`) |
| `ExactProfile` stage-1 PIRLS tolerance | `clamp(RHO_TOL_C·ρ², pirls_tol, RHO_TOL_MAX)` with BOBYQA's ρ, `RHO_TOL_C = 1e-2`, `RHO_TOL_MAX = 1e-5`; `pirls_tol` on the first evaluation and once ρ ≤ `RHO_TOL_FULL_FACTOR·GLMM_RHO_END` (3e-5); a loose incumbent re-solved at `pirls_tol` | [`algorithms-glmm.md`](algorithms-glmm.md) (defined in `src/glmm/mod.rs`, used in `src/glmm/bobyqa_route.rs`) |
| `JOINT_RECHECK_TOL` | `1e-9` relative: after a converged joint `[θ \| β̃]` search (on AGQ, also after a gradient-search finish), a PQL re-solve of β at the incumbent (then, on AGQ, the AGQ objective there) lower by more than this starts a second pass from it, on β̃ scaled by the β information | [`algorithms-glmm.md`](algorithms-glmm.md#β-profiling--the-three-outer-routes) (`src/glmm/bobyqa_route.rs`) |
| Gamma-inverse response units | first search on `y/c` rescaled by the power of two nearest 1 that brings the largest cluster η into `[8, 16]`; a search that fails or ends no lower than the GLM point (`UNITS_RETRY_TOL = 1e-6` relative) is retried with the smallest start η in `[1/2, 64]` and the largest cluster η in `[4, 8]` and `[8, 16]`, skipping the first search's units | [`algorithms-glmm.md`](algorithms-glmm.md#response-units) (`src/fit/glmm.rs`) |
| `ETA_DIVERGENCE_CAP` | `30` — GLM divergence guard: a fit that ends unsettled (at `MAX_IRLS_ITERS`, on an η its link does not evaluate, or on a failed solve) with some `|η_i − η₀| > 30` and a last step that still moves some η by more than `SEPARATION_STEP` → non-converged and separated; crossing 30 alone stops nothing, `η₀ = oᵢ` on the binomial links and `oᵢ + ln μ₀` (the null-model seed) on the log links; skipped under the Gamma inverse and inverse-Gaussian `1/μ²` links | [GLM](#generalised-linear-models-glm) (`src/glm.rs`) |
| `PROB_EPS` / `UPPER_TAIL_Q` / `LOG_TAIL_ETA` | `1e-12` / `1e-4` / `230` — tail-row switch: binomial μ within `1e-12` of 0 or `1e-4` of 1, NB/Gamma/IG-log `\|η\| > 230` → deviance, score and weights from their η forms | [GLM](#generalised-linear-models-glm) (`src/family.rs`) |
| `STEP_ULPS` | `16` — GLM round-off stop: a step that moved no η by more than 16 ULPs of max \|η\| ends the fit as converged | [GLM](#generalised-linear-models-glm) (`src/glm.rs`) |
| `CANONICAL_RISE` | `1e-3` — GLM step-halving threshold on the canonical links (logit, Poisson/log): a pass whose deviance rises by more than this (relative, with the stop rule's floor) is halved back; the other links halve above `DEVIANCE_TOL` | [GLM](#generalised-linear-models-glm) (`src/glm.rs`) |
| `SEPARATION_STEP` | `0.01` — GLM separation stop: a deviance stop whose last step still moved some η by more than 0.01 → non-converged; skipped under the Gamma inverse and inverse-Gaussian `1/μ²` links | [GLM](#generalised-linear-models-glm) (`src/glm.rs`) |
| `MAX_PRIMARY_Q` | `8` — primary width cap (over → Sparse) | [dispatch](#full-dispatch-map) (`src/consts.rs`) |
| `MAX_EXTRA_Q` | `4` — per-extra-grouping width cap | [dispatch](#full-dispatch-map) (`src/consts.rs`) |
| `MAX_EXTRA_GROUPINGS` | `6` — extra-grouping count cap | [dispatch](#full-dispatch-map) (`src/consts.rs`) |
| `MAX_THETA` | derived θ-length ceiling: `vech(Λ_p)` + one `vech(Λ_g)` block per extra = `8·9/2 + 6·(4·5/2) = 96` | [dispatch](#full-dispatch-map) (`src/consts.rs`) — sizes every θ-length stack buffer |
| `MAX_CROSSED_LEVELS` | `500` — total crossed-level cap of a Gaussian with `condvar` on (over → Sparse; a performance boundary, not scratch) | [dispatch](#full-dispatch-map) (`src/consts.rs`) |
| `DENSE_KERNEL_MIN_FILL` / `DENSE_KERNEL_MAX_TAIL` | `0.023` / `64` — Gaussian with `condvar` off: a crossed tail of more than 64 levels whose coupling fill is below 0.023 → Sparse | [dispatch](#full-dispatch-map) (`src/fit/mod.rs`) |
| `DENSE_TAIL_MAX_BYTES` | 1 GiB (256 MiB on wasm32) — the dense `e × e` tail buffers a route may hold; over → Sparse (a Gaussian with `condvar` off, a GLMM's structured layout); not a speed crossover | [dispatch](#full-dispatch-map) (`src/fit/mod.rs`) |
| `NEST_MAX_CHILDREN_GAUSSIAN` / `NEST_MAX_CHILDREN_GLMM` | `7` / `5` — the most children the widest parent of a nest may have for the nest to keep its nested reading; a wider nest is read crossed | [dispatch](#full-dispatch-map) (`src/fit/common.rs`) |
| `MAX_NAGQ` | `25` — largest odd AGQ order the GH table stores | [`algorithms-glmm.md`](algorithms-glmm.md#adaptive-gausshermite-quadrature-agq) (`src/consts.rs`) |
| `MAX_DUAL_N` / `MAX_DUAL_H` | `12` / `78` — the top instantiated dual and hyper-dual rung; lanes are instantiated at `N ∈ {4, 5, 6, 8, 12}`. Above `MAX_DUAL_N` the gradient chunks, and so does the joint Hessian, which the assembled pass reads off first-order lanes; the hyper-dual Hessian cannot chunk and refuses above the cap | [`algorithms-glmm.md`](algorithms-glmm.md#standard-errors) (`src/glmm/derivative.rs`) |
| `AGQ_GD_STEP_REL` / `AGQ_GD_ASYM_MAX` | `1e-5` / `1e-6`: the AGQ gradient-difference Hessian (rung 2a: logit, probit and Poisson-log AGQ on a scalar intercept): each coordinate moves by `1e-5·max(1, |γ̂|)` each way, and a result asymmetric beyond `1e-6·√(|H_rr·H_cc|)` falls back to the hyper-dual rung. No lane cap, so these shapes keep an exact-gradient Hessian above `MAX_DUAL_N` | [`algorithms-glmm.md`](algorithms-glmm.md#standard-errors) (`src/glmm/se.rs`) |
| `STEP_REL` | `1e-3`: the finite-difference step of the survey sandwich above `MAX_DUAL_N` (12) free coordinates, as a fraction of each coordinate's own scale (a variance or σ² its size, a covariance `√(Σ_rr·Σ_cc)`, a β `max(\|β̂_k\|, σ̂/rms(x_k))`), halved until every evaluated point has a positive-definite Σ and a positive σ² | [survey-weighted fits](#survey-weighted-fits) (`src/survey/sandwich.rs`) |
| `MU_ZERO_REL` / `LAMBDA_GRID` | `1e-10`: a normalized eigenvalue of `ZᵀP₀Z` below it is zero and merges into the tail of the exact RLRT's null; the λ grid is `0` and `exp` of 199 points equally spaced on `[−10, 8]`, in units of `1/μ_max` (RLRsim's) | [`algorithms-lmm.md`](algorithms-lmm.md#exact-rlrt-for-one-random-intercept) (`src/inference/rlrt.rs`) |

The NB GLM outer-loop constants (`NB_MAX_OUTER = 25`, `NB_THETA_TOL = 1e-6`,
`NB_THETA_LO = 1e-6`, `NB_THETA_HI = 1e4`) are covered in the
[GLM section](#generalised-linear-models-glm) below; the GLMM NB route, dense and
sparse alike, reuses the same bounds as the box on its outer BOBYQA's `ln θ`
coordinate
([`algorithms-glmm.md`](algorithms-glmm.md#negative-binomial-outer-θ-loop)).

## Ordinary least squares (OLS)

**Code:** `fit_ols_prebuilt` + `ols_view_to_fit` (`src/fit/ols.rs`);
`OlsSuffStats::add_rows`,
`fit_suff_stats_t_sq`, `PANEL_ROWS` (`src/ols.rs`). **Convention:** the textbook
Gaussian OLS normal equations, with R `lm()`'s residual-df and dispersion
conventions. **Validation:** `fit_ols_weighted_matches_r_lm`
(`src/fit/ols_tests.rs`). OLS is the fixed-only
Gaussian leaf and is not a dedicated mixed-model validation rung; it is exercised
implicitly as the `q_p = 1` degenerate of the LMM kernels.

`fit_ols_prebuilt` accumulates the sufficient statistics `XᵀX` (lower triangle), `Xᵀy`,
and `yᵀy` in a single panel-blocked pass (`OlsSuffStats::add_rows`, repacking
`PANEL_ROWS = 256`-row panels so the GEMM stays cache-resident), then solves the
normal equations by a Cholesky of `XᵀX`: `L z = Xᵀy`, `Lᵀ β̂ = z`
(`fit_suff_stats_t_sq`). The residual sum of squares is summed from the
residuals of the rows the statistics came from, because the closed form
`yᵀy − β̂ᵀXᵀy` cancels when y is far from 0; the closed form stays only on the
loop tier's streaming `fit_suff_stats_t_sq`, which keeps no rows. The dispersion is
`σ̂² = RSS/(n − p)` with **raw-row** residual df `n − p`, and the SE of a target
column is `√(σ̂²·‖L⁻¹e_j‖²)` from one forward solve against the Cholesky factor
(the diagonal of `σ̂²(XᵀX)⁻¹`). The Gram squares `X`'s condition number, so
when its Cholesky shows a pivot ratio below `lmm::GRAM_PIVOT_MIN` (1e-3, or
fails), the statistics are accumulated again on `X·U⁻¹`, `U` from a QR of
`√W·X` (`lmm::DesignQr`, as the LMM kernels use), and `β̂` and the factor are
mapped back (`β̂ = U⁻¹β̃`, `L = Uᵀ·L̃`); a well-conditioned design keeps the
direct path. Only a genuine Cholesky failure (non-PD factor)
returns a non-converged, `NaN`-filled fit; a near-singular but PD factor is
fitted, and its scale-invariant pivot ratio (`min_pivot_ratio`) is measured
and, below `PIVOT_MIN = 1e-12`, recorded as an `IllConditioned` note on
`Fit::diagnostics` rather than refused. `fit_suff_stats_t_sq` takes no
`eps_rank` parameter. `Fit::dispersion` carries `σ̂²` on this path (`NaN` on
any non-converged return); `Fit::deviance` is **always** `NaN` on the OLS
path — it is never populated, converged or not.

**Log-likelihood.** `Fit::loglik` is the ML log-likelihood of `logLik(lm)` by
default. Under `FitOptions::reml = Some(true)` it is the REML one, as
`logLik(lm, REML = TRUE)`: the profiled REML deviance
`2·Σⱼ ln L_jj + (n − p)·ln(RSS_w/(n − p)) − Σ ln wᵢ` (with the standardization
shift added back, as on the LMM), through the LMM's own `lmm_loglik` with
`ν = n − p`, so it sits on the scale of a Gaussian mixed fit pinned at zero
variance. `Fit::reml` is `true` then. β̂, the SEs, σ̂² and the RSS do not
depend on it. The value is read at assembly (`ols_view_to_fit`), so an OLS
workspace is not frozen on it.

**Offset.** A `Data::offset` is applied as an exact response pre-shift:
the accumulator sees `y − o`, applied *before* any weight scaling so the two
compose correctly. (The GLM path below handles its offset differently — inside
η each iteration.)

**WLS by row scaling.** Prior weights (`Data::weights`) are applied as
`√wᵢ` row pre-scaling of both `X` and `y` before the unit-weight accumulator
runs, so the Grams become `XᵀWX`, `XᵀWy`, `yᵀWy`; then `RSS = Σ wᵢ(yᵢ − xᵢβ̂)²`
is the weighted RSS and `σ̂² = RSS/(n − p)` keeps the raw-row df, matching
R `lm(weights=)`. Constant weights leave the fit invariant. Two of the
accumulator's by-products (`sum_y`, `sst`) are not weight-consistent under this
scaling; they are deliberately never mapped into `Fit`.

## Generalised linear models (GLM)

**Code:** `fit_glm_prebuilt` + `glm_view_to_fit` and (for negative binomial)
`fit_glm_nb` (`src/fit/glm.rs`);
the IRLS kernel `glm_irls_fit` with its constants `MAX_IRLS_ITERS = 50`,
`DEVIANCE_TOL = 1e-12`, `WEIGHT_CLAMP = 1e-300`, `ETA_DIVERGENCE_CAP = 30`,
`STEP_ULPS = 16`, `SEPARATION_STEP = 0.01`, `CANONICAL_RISE = 1e-3`
(`src/glm.rs`); the SIMD
transcendental fast paths in `src/simd_transcendental.rs`; per-family link,
variance and deviance in `src/family.rs`. **Convention:** McCullagh & Nelder
IRLS with the canonical working response and prior-weight sense; R `glm()`'s
deviance and dispersion, and `MASS::glm.nb` for the NB θ profile.
**Validation:** the weighted goldens `fit_glm_gamma_weighted_matches_r`,
`fit_glm_binomial_weighted_aggregated_matches_r` (`src/fit/glm_tests.rs`),
`glm_weighted_deviance_null_golden_value` (`src/glm.rs`), and for NB
`fit_glm_nb_matches_mass` / `fit_glm_nb_weighted_matches_mass`
(`src/fit/glm_tests.rs`). GLM is a fixed-only leaf with no external three-way
validation rung of its own; the cbpp/grouseticks rungs exercise the same family
math through the GLMM cold-start GLM fit.

`fit_glm_prebuilt` runs adaptive IRLS cold-started at β = 0 (at the null-model β on the reciprocal links, see below), converging on
R's `glm.fit` rule `|Δ deviance| / (|deviance| + 0.1) < DEVIANCE_TOL` with a
`MAX_IRLS_ITERS` safety cap. On Gamma and inverse-Gaussian the floor
(`dev_floor`) is R's plain `0.1`: the core fits these families on `ŵ` and
`y/c` ([internal units](#internal-units-of-the-response-the-weights-and-the-offset)),
so their deviance has the same units whatever the units of y or the overall
scale of the weights, and so has the stopping point. The loop-tier
`glm_irls_fit` fits the data as given, so there the floor is 0.1 of the
caller's deviance. On binomial, Poisson and NB R's `0.1` is in units of one
case: weights of a case or more (trial counts, frequency weights) keep it
exactly, and weights below one case scale it down with them
(`min(1, weight_scale)`). On Poisson and NB the floor is also
multiplied by `min(1, ȳ)`: R's own rule while ȳ ≥ 1, and scaled with y below
that, where a non-integer y in tiny units makes the deviance small.

Two more stops read the step that produced the current β, `max_i |Δηᵢ|`:

- **Round-off stop:** a step that moved no η by more than `STEP_ULPS = 16`
  ULPs of `max_i |ηᵢ|` (floored at 1 on the links the divergence guard below
  runs on) ends the fit as converged. At large means (Poisson or NB at
  μ ≳ 1e5) the deviance evaluated at float β carries round-off above
  `DEVIANCE_TOL`, so the iterates wander within a few ULPs of the MLE while
  the relative rule never fires. On ordinary fits both stops fire at the same
  pass.
- **Separation stop:** a deviance stop whose last step still moved some η by
  more than `SEPARATION_STEP = 0.01` is non-converged. Without a finite
  maximum (complete or quasi-complete separation, a category with only zero
  counts) the separated rows' deviance terms drop below `DEVIANCE_TOL` while
  their η still moves: about 1 per step on logit, Poisson, NB and the cloglog
  lower tail, about 0.14 on probit, and 0.037 to 0.040 on the cloglog upper
  tail. At a finite maximum the last step was at most 3.2e-5 over 3586
  measured deviance stops. Skipped on the two reciprocal links, where η carries the
  response's units.

**Nearly collinear designs.** Each pass factors `X'WX` by Cholesky, and the
Gram squares `X`'s condition number. A pass whose factor has a pivot ratio
below `lmm::GRAM_PIVOT_MIN` (1e-3), or whose factor fails, solves on
`X̃ = X·U⁻¹` instead, `U` from a QR of `√W·X` at that pass's weights
(`lmm::DesignQr`), as the OLS route and the GLMM's Schur do: the Cholesky of
`X̃'WX̃` is well conditioned, and `β = U⁻¹β̃`. From the first such pass on,
every pass also solves for the step `β_new − β` from the working residual
`z − η` instead of for `β_new` from `z`: the solve's error is then relative to
a step that shrinks to zero, and the fixpoint is the one the residual defines.
On such a pass the factor the SEs read is `Uᵀ·L̃`, `L̃` the Cholesky factor of
`X̃'WX̃`. Where the QR has a zero or non-finite diagonal at a column that is
not zero under the weights, that column has broken down: its row of `U` and
its row and column of `X̃'WX̃` are set to the unit vector, so the step along it
is zero and it stays at its start value, and the Newton step is skipped on
that pass. A fit whose last solve broke down keeps its estimates, deviance and
`converged`, and withholds its SEs (`GlmFitView::se_unavailable`,
`Note::SeUnavailable` with `Note::IllConditioned` naming the first such column,
and `Fit::beta` NaN at all of them). A column zero under the weights keeps the Gram's own
factor, and a failed factor on `X̃` ends the fit not converged. On
`[1, a, a + δb]` at cond(X) ≈ 2e6 a solve from the Gram moves η by about 1e-3
per pass and the fit runs out its budget; the solve on `X̃` matches β and its
SE to the well-conditioned `[1, a, b]` fit to about 1e-10. At `δ = 2⁻²⁷`
(pivot ratio 5e-17) the Gram is singular to rounding, and the solve on `X̃`
still lands β within 1e-8 of that fit. The linear predictor then sums terms
near 1e8 that cancel, so it carries about 1e-8 of rounding, and the deviance
moves more than the relative stop allows from one pass to the next. From the
first pass solved on `X̃` on, the round-off stop is therefore measured against
the size of those terms, `maxᵢ (|oᵢ| + Σⱼ |xᵢⱼβⱼ|)`, instead of `max |η|`, and
the logit, probit and Poisson fits converge there. Once the round-off bound
exceeds `SEPARATION_STEP` (0.01), the step can no longer show whether the fit is
still moving: a stop there is not converged, and separated when some η is past
`ETA_DIVERGENCE_CAP`. A fit with no finite maximum ends there when a solve on a
singular `X'WX` throws η out to 1e15 or beyond, after which η absorbs every
step; the most collinear designs, whose terms pass about 3e12, end not
converged.
A design that never crosses the bound takes the direct solve, bit for bit.

When the separation stop fires, or the divergence guard judges the unsettled
end of a binomial, Poisson or NB fit as running off, the view's `separated`
flag is set; the GLMM cold start reads it (see
[`algorithms-glmm.md`](algorithms-glmm.md#warm-starts-and-workspace-reuse)).

The cold seed is **family-specific** — a plain η = 0 start is wrong for most
of the regimes:

- **Logit/probit/cloglog binomial:** η = 0 (μ = ½), the standard start.
- **The reciprocal links, Gamma's inverse `g(μ) = 1/μ` and inverse-Gaussian's `InverseSquared` `g(μ) = 1/μ²`:** η = 0 puts μ at ∞ and η ≤ 0 is outside the domain. With an intercept column the seed is the null-model β (intercept `link(ȳ)`, every slope 0), a real β: its deviance is accepted at pass 0, so a first Fisher step that leaves the domain is halved back toward it like any later step. Without an intercept, a column whose entries all share one sign gives a β in the domain the same way, `βⱼ = link(ȳ)/x̄ⱼ`. With neither, or when `o + Xβ` at that β leaves the domain on some row, η seeds per row at μ₀ = y (`η = 1/yᵢ` on Gamma, `1/yᵢ²` on inverse-Gaussian; R's `mustart = y`) with β = 0, clamped to the link's own η bounds (`clamp_eta`). The response itself is not floored, so neither seed depends on y's units.
- **Log-link families (Poisson, NB, Gamma, inverse-Gaussian):** each row seeds
  the null model with the offset, `η₀ᵢ = oᵢ + ln r` with `r = Σwy / Σw·e^o`
  (`r = ȳ` without an offset; R starts every row at `μ₀ = y`, or `y + 0.1` for
  the counts, instead). A plain η = 0 start (μ = 1) overshoots so badly once
  the mean sits far from 1 that IRLS diverges, and a start that ignores the
  offset does the same once the exposures differ by a few decades between
  rows. `r` is not floored; only an all-zero count response takes `ȳ = 0.1`.
  A log-link fit with an offset that fails from this seed is run once more
  from R's per-row seed (`μ₀ = y + 0.1` on the counts, `μ₀ = y` on Gamma and
  inverse-Gaussian, no offset), and reports that run.

The per-iteration row pass — η clamps, inverse link, Fisher weight with its prior
weight and `WEIGHT_CLAMP` floor, working response `z = η + r`, and the `Σ wᵢdᵢ`
fold — is one batched call, `simd_transcendental::family_pass`, shared with the
three GLMM PIRLS variants. It dispatches once on `family` to a vectorised arm
rather than once per row:

- **Unweighted binomial logit on a 0/1 response** hands off to the fused kernel
  `pw_and_log1pexp_sum`, which computes the probability `p`, the working weight
  `W`, and the `Σ log1pexp(η)` deviance fold in one vectorised pass, sharing a
  single `exp(−|η|)` evaluation between the probability and the deviance term.
  This is the loop tier's hot path. Its deviance identity `2·(Σ log1pexp(η) − Σ y·η)` holds only
  for unweighted Bernoulli rows, which is why prior weights, and a response
  with a value other than 0 and 1, route elsewhere (`glm_irls_fit`'s
  `weighted` flag, which also picks the null deviance's form).
- **Probit** evaluates Φ through a branch-free SIMD `erfc` — Cody's CALERF with
  all three `|x|` regions computed and blended by mask, since one lane vector
  straddles the region seams — and `dμ/dη = φ(η)` through the same owned `exp`.
- **Log links** (Poisson, Gamma-log, NB-log, Inverse-Gaussian-log) compute
  `exp(η)` **once** and reuse it for both μ and `dμ/dη`, where the scalar
  `link_inv`/`mu_eta` pair evaluated it twice.
- **Cloglog** computes both of its exponentials (`exp(η)`, then `exp(−exp(η))`
  for μ and `exp(η − exp(η))` for `dμ/dη`) through the same owned
  `simd_exp_reduced` the other arms use — a real vectorized arm, not a scalar
  fallback.
- **Inverse-Gaussian `InverseSquared`** (`μ = η^(−1/2)`) uses pulp's
  `sqrt_f64s`, which is IEEE-exact, so this arm's SIMD and scalar halves agree
  to the bit.
- **Weighted logit** and **Gamma-inverse** have arms of the same shape. On
  both reciprocal links (`μ = 1/η` and `μ = η^(−1/2)` need `η > 0`), an
  `η ≤ 0` row is flagged by `family_pass`'s `out_of_range` scan of the raw η,
  not inside the arm.

Every arm is a `pulp` SIMD body plus a bit-identical scalar tail for the
sub-lane remainder, and reads its formulas from `src/family.rs`, which stays the
scalar statement of the math. The transcendentals are the crate's own minimax
polynomials (Cody–Waite range reduction, degree-11 `exp`, degree-9 `log1p`; ≤ 2
ULP against libm). On native targets they fuse with hardware FMA; on `wasm32`
they compile to plain mul/add, because wasm SIMD has no FMA and the soft-float
libcall fallback measured 9–41× slower. The deviance itself stays on
`family::dev_resid_at` outside the unweighted-logit arm: its `ln` arguments run
over the whole positive line, outside the restricted domain of this module's
owned `ln`.

**Tail rows.** The fitted μ carries no floor that flattens the objective. A
row where the μ-form formulas lose precision or overflow is a tail row
(`family::in_tail`), and its unit deviance (`family::dev_resid_at`), score
`ρ = −½·∂d/∂η` (`family::row_score`), Fisher weight
(`family::tail_weight_and_resid`), observed weight and their η-derivatives
(the tail branches of `observed_weight`, `observed_weight_eta_deriv`,
`weight_eta_deriv`) are computed from η in a form that stays finite.
`family_pass` refills a tail row's weight and working residual after its
SIMD arm, in scalar code:

- **Binomial** (all three links), μ at or past `PROB_EPS = 1e-12` from 0, or
  `1 − μ` at or below `UPPER_TAIL_Q = 1e-4`. The μ forms take `1 − μ` by
  subtraction from the stored μ, which leaves it `ε/(1 − μ)` relative error:
  1e-12 at the switch, 1e-4 at `1 − μ = 1e-12`, where a y = 0 row's score
  `−μ'/(1 − μ)` would carry it into β. The switch sits at 1e-4 rather than
  μ = ½ because the probit η form costs an `erfc` per row (measured at ½: 1.9
  to 2.6 times the instructions of a probit GLMM fit).
  With `a = (ln μ)'` and `b = −(ln(1−μ))'`: score `y·a − (1−y)·b`, Fisher
  weight `a·b`, deviance on `ln μ` and `ln(1−μ)` taken from η — logit
  `−log1pexp(∓η)`; probit `ln Φ` and the Mills ratio `φ/Φ` from `erfc`, past
  `|η| = 4√2` from Cody's third `erfc` region
  (`simd_transcendental::erfc_region3_r`), whose derivatives are taken off
  that same approximant; cloglog `ln(−expm1(−e^η))` and `−e^η`.
  Probit and cloglog still store μ inside `[PROB_EPS, 1−PROB_EPS]` so no
  μ-form formula divides by `V = 0`; logit stores `σ(η)` unbounded, on both
  the weighted and the fused unweighted route.
- **NB, Gamma-log, inverse-Gaussian-log**, `|η| > LOG_TAIL_ETA = 230`, where
  `V(μ)` (`μ + μ²/θ`, `μ²`, `μ³`) nears overflow or underflow: the ratio forms
  `θ/(θ+μ)`, `1/μ`, `1/μ²` replace `μ'/V`.
- **Poisson** and the inverse links have no tail: their μ forms stay finite
  over the whole clamped η range. Log-link μ is `e^η` on `|η| ≤ ETA_MAX = 700`,
  never 0 or `inf`; the Gamma inverse and inverse-Gaussian `InverseSquared`
  links clamp η to `[1e-75, 1e75]`, where their μ-form weights stay finite.

The tail forms are the same functions of η as the μ forms, so the deviance
keeps growing past the old clamp points (`MU_FLOOR = 1e-10` on log-link μ,
`PROB_EPS` on binomial μ) and the score and weights stay its exact
derivatives: a PIRLS exit with tail rows is a real mode. The two forms meet
at the switch to round-off (on the binomial upper side to the μ form's own
1e-12). Past the η
clamps (`|η| > 700` on the log links and cloglog, `[1e-75, 1e75]` on the two
inverse links) the deviance does stop moving, so a PIRLS trial with a raw η
there is a failed step and the exit refresh refuses it
(`family::eta_infeasible`), unless the row's data agree with the bound — a
y = 0 row below the log links' lower bound sits at its deviance's own limit,
where the true objective is flat too. `MU_FLOOR` floors only the Poisson and
negative-binomial null means (`family::clamp_mu`); Gamma and inverse-Gaussian
responses are positive and are never floored.

**Offset.** With `Data::offset`, the linear predictor is `η = o + Xβ`
throughout; each IRLS iteration solves the weighted normal equations against
the shifted working response `z − o`, so β never absorbs the offset.

**Guards beyond the deviance fixpoint.** Four additional exits protect the
loop, all in `glm_irls_fit`:

- A **divergence guard**: a fit that ends unsettled — it reaches
  `MAX_IRLS_ITERS`, an η its link does not evaluate, or a failed solve — while some
  `|η_i − η₀| > ETA_DIVERGENCE_CAP (30)` and its last step still moves some η
  by more than `SEPARATION_STEP` is running off to infinity: non-converged and
  `separated`. Crossing 30 alone does not stop the fit. A fit with a finite
  maximum whose η passes ±30 at extreme x (logit, β = 1.6 over x in ±25, η up
  to ±41) settles and converges as usual. `η₀` is the link's
  null-model location: the offset `oᵢ` on the binomial links, where |η| = 30
  is already probability ≈ 1 − 1e-13 — a fit still moving out there at the
  cap is separation, unless the caller's offset put the row there — and on the
  log links `oᵢ + ln r`, the same value the cold start seeds (`r = Σwy / Σw·e^o`,
  the null-model rate). There the bound reads "a fitted rate more than
  e³⁰ ≈ 1e13 times off the data's own rate", which is where a y = 0 row runs
  when its mean is driven to 0, while counts near e³⁰ or near 1e-20, a Gamma
  response in tiny units, or rows whose exposure is 1e-15 of the rest shift
  η by the same amount as η₀ and pass. Bounding η rather than β is what makes the decision
  independent of the caller's units: rescaling a predictor column divides its
  coefficient by the same factor and leaves η, the fitted values and the
  deviance untouched, so a bound on `|β_j|` would accept or reject the same
  model depending on whether a height column is in metres or kilometres;
  centring on `oᵢ + ln r` does the same for the units of the response, the
  weights and the offset on a log link.
  The guard is skipped for the two
  reciprocal links, `Family::Gamma { link: Inverse }` (η = 1/μ) and
  `Family::InverseGaussian { link: InverseSquared }` (η = 1/μ²), where a
  small-mean fit carries a large |η| honestly — under 1/μ² already at μ = 0.18;
  those arms exit through `clamp_eta`'s bounds (`[1e-75, 1e75]`), the
  non-finite guard, or `MAX_IRLS_ITERS` instead.
- A **degenerate-response short-circuit**: an all-0 or all-1 (weighted)
  Bernoulli response returns early rather than dividing by zero in the working
  response, reported as separated (`StopReason::IrlsDiverged`, β NaN).
- A **Cholesky failure** on the Fisher `XᵀWX` (non-PD) → non-converged.
- An **infeasible pass**: when the step puts some row's raw η outside the
  link's domain (`family::eta_infeasible`), the pass has clamped it, so its
  deviance is not the objective at β and the fit ends non-converged. On the
  inverse-Gaussian `1/μ²` link, which skips the divergence guard, the next
  solve would otherwise put every row near η → 0 (μ → ∞), where each row's
  deviance flattens to 1/y and the relative rule stops on that plateau.

**Step-halving** runs on every link, as in R package glm2 (Marschner 2011):
when the deviance at the β a solve produced rises above the accepted one by
more than `DEVIANCE_TOL` (relative, with the stop rule's floor;
`CANONICAL_RISE = 1e-3` on the canonical links, see below), is not finite, or
comes from an η the link does not evaluate, β moves half way back toward the
accepted β and the deviance is re-evaluated, up to `PIRLS_MAX_HALVINGS = 16`
times per pass. R's `glm.fit` halves only on the last two. Fisher steps raise
the deviance where the observed curvature is far from the expected one: from
the null-model start an inverse-Gaussian/log fit can run off to β ~ 1e74 while
a finite maximum exists. When a finite rise outlasts all 16 halvings, within
the PIRLS band (`pirls_tol`) the fit returns to the accepted β and the
round-off stop ends it there as converged: the Fisher step is a descent
direction, so such a rise is the deviance's own round-off, which at large NB
counts sits above `DEVIANCE_TOL`. A larger finite rise is kept. An
infeasible or non-finite one ends the fit non-converged. A per-row or
null-location seed's η is not `Xβ`, so the first solve from it is never halved;
the null-model β of the reciprocal links is a real β, whose deviance is the
halving reference from pass 0. On the canonical links (logit,
Poisson/log) the deviance is convex and Fisher scoring is Newton's method, but
from a far start on a nearly singular `XᵀWX` a Newton step can still overshoot
and the fit runs off: on an ill-conditioned logit design the first bad pass
raises the deviance by 18% (relative), and the steps after it grow without
bound. A canonical link therefore halves only on a rise above `CANONICAL_RISE`.
A lower threshold would halve on noise: the deviance's own round-off reaches
about 1e-6 relative at Poisson counts near 2.6e10 (see `STEP_ULPS`), and
halving at `DEVIANCE_TOL` moved 14 well-conditioned fits. So the
unweighted-logit hot path stays one family pass per iteration on every pass
whose deviance does not rise by more than 1e-3. A fit whose deviance never
rises is untouched. (The mixed PIRLS
loop halves in the same retrospective form — see
[`algorithms-glmm.md`](algorithms-glmm.md#pirls-inner-loop).) The other
relaxation is **period-2 damping**, with the PIRLS constants
`PIRLS_OSC_TRIGGER = 3` and `PIRLS_OSC_RATIO = 0.8`: on a link whose observed
curvature differs from the Fisher weight (probit, cloglog, Gamma/log, NB/log,
inverse-Gaussian/log), once the β step has reversed the one before it three
passes in a row, each at no less than 0.8 of its length, every later step is
halved. Fisher scoring's map has Jacobian `I − F⁻¹H` at the MLE, so where the
observed information `H` exceeds twice the expected `F` in some direction the
MLE repels and plain IRLS steps back and forth across it with growing amplitude
(R's `glm.fit` does not converge there either); at very large counts the
iterates can also two-cycle between neighbouring floats. Halving maps an
eigenvalue λ of the map to `(1 + λ)/2`. The links on which Fisher scoring is
Newton's method (logit, Poisson/log, Gamma/inverse, inverse-Gaussian/`1/μ²`)
never run the detector, and a fit it does not fire on is bit-identical.

**Newton step.** On those same links (probit, cloglog, Gamma/log, NB/log,
inverse-Gaussian/log) each pass after the first also solves the weighted
normal equations on the observed weight `W_obs = −∂²ℓᵢ/∂ηᵢ²`
(`family::observed_weight`, the weight the PIRLS Newton step uses) with the
score `ρ = −½·∂dᵢ/∂η` (`family::row_score`) on the right-hand side (on probit
both are read through `family::ProbitRows`, which takes φ(η) from the
vectorised `exp`), and steps
with that solution: Newton's method, quadratic near the maximum. Fisher
scoring converges only linearly there, slowly enough on flat
inverse-Gaussian/log surfaces to run out the 50-pass budget, and on a cloglog
y = 0 row past η ≈ 6.6 its weight underflows while the score is `−e^η`, so the
working response overflows; `W_obs` is `e^η` on that row. The Fisher solution
is the fallback: it is taken when `XᵀW_obsX` is not positive definite (an
inverse-Gaussian/log row with μ > 2y has `W_obs < 0`), and when the Newton
step raises the deviance it is replaced by the Fisher step from the same
accepted β, which then halves as usual — far from the maximum a near-zero
`W_obs` (Gamma/log at μ ≫ y) can make the Newton step 1e7 long, past what
the halvings bring back. The first pass from a cold seed whose η is not `Xβ`
takes the Fisher step, since there is no accepted β to fall back to. The SEs
keep the Fisher factor `(XᵀWX)⁻¹` of the last pass (expected information, as
`glm.fit`).

**Dispersion.** Binomial and Poisson hold `φ ≡ 1`, so `(XᵀWX)⁻¹` is the full
covariance. **Gamma** and **inverse-Gaussian** recover `φ` post-fit: the mean
model is φ-independent, so φ stays out of the IRLS, and either
`FitOptions::dispersion = Dispersion::Fixed(v)` fixes it or
`Dispersion::Default` estimates it.
`weights` is a precision weight here, the same convention as `lm`,
`summary(glm)`, and glmm's own Gaussian path: row `i` has dispersion
`φ/wᵢ`, so its Gamma shape is `aᵢ = wᵢ/φ` (see
[`conventions.md`](conventions.md#prior-weights)).

`Fit::dispersion` reports the Pearson moment
`φ̂_Pearson = Σ wᵢrᵢ²/(n − p)` (raw weights, raw-row df) on both families,
and the SE is scaled by its square root — `summary(glm)`'s convention
exactly, at every weight scale.

On Gamma, `Fit::loglik` uses a different estimator: the maximum-likelihood
φ̂, the root of `Σᵢ wᵢ·(ln aᵢ − ψ₀(aᵢ)) = D/2`
(`family::gamma_ml_dispersion`; at unit weights this is
`MASS::gamma.shape`'s equation). It only places `loglik`; it is not
reported. Rescaling every weight by a constant scales this φ̂ by the
same constant and changes nothing else about the fit. Like the whole fit,
the ML search runs on the internal `ŵ = w/s` and `y/c`
([internal units](#internal-units-of-the-response-the-weights-and-the-offset)),
so its search box and starting point stay fixed whatever the weights' own
scale. `Fit::loglik` is `−½·(D/φ + Gₚ)` on those internal values, at the
internal root or a held `v` entered as `v/s`, less `n·ln c` (the density's
Jacobian for `y/c`). The weight scale needs no term: `aᵢ = wᵢ/φ =
ŵᵢ/(φ/s)`. `Fit::loglik` is
thus the maximised log-likelihood of the precision model, so a Gamma GLM and
a Gamma GLMM report comparable log-likelihoods. On a fit that reproduces the
data exactly, `D` is rounding noise and the likelihood rises without bound as
φ → 0: the maximum sits at the tiny φ̂ that noise gives, and a `D` that rounds
to zero or below gives `+∞`. β is `stats::glm`'s.
`logLik(glm)` still differs from `Fit::loglik`: R's
`logLik.glm` treats `weights` as case weights — it multiplies each row's
log-density by `wᵢ` — and plugs in `D/Σwᵢ` for φ, which is neither the
precision model's maximum nor `summary(glm)`'s Pearson value.
On **inverse-Gaussian**, `Fit::loglik` places φ at its ML value `D/n` (or a
held `v`) in closed form (`family::inv_gaussian_aic`).

**Negative-binomial outer θ-loop.** `fit_glm_nb` alternates, `MASS::glm.nb`-style:
(1) fit the GLM at fixed θ; (2) 1-D maximise the NB profile log-likelihood
`nb_profile_loglik` over `ln θ` on the bracket `[ln 1e-6, ln 1e4]`
(`NB_THETA_LO`/`NB_THETA_HI`) by golden-section (`golden_max` /
`optimize_nb_theta`); (3) repeat until `|Δθ|/θ < NB_THETA_TOL = 1e-6`, capped at
`NB_MAX_OUTER = 25` alternations. Every fit after the first starts from the
last fit's β, as `MASS::glm.nb` passes `etastart`: from a cold start each
round stopped wherever its stop rule first fired, at large counts up to a
Fisher step short of the maximum and at a point that jumps between nearby θ,
so θ̂ could alternate between two values and never settle. The profile is
`MASS::theta.ml`'s, with each row formed without cancellation at large counts
(see [`algorithms-glmm.md`](algorithms-glmm.md#negative-binomial-outer-θ-loop)).
θ̂ is reported as `Fit::dispersion`; the β SE conditions on θ̂ (θ-uncertainty out
of scope, the lme4/MASS convention). The cold seed is a method-of-moments
`θ₀ = ȳ²/max(s²−ȳ, ε)`, clamped into the `[NB_THETA_LO, NB_THETA_HI]` bracket
so a degenerate moment estimate cannot start the search outside the
golden-section domain.

One reporting caveat, pinned by `fit_glm_nb_outer_cap_semantics`
(`src/fit/glm_tests.rs`): if the `NB_MAX_OUTER` cap exhausts before the θ
tolerance is met, `converged` reflects only the **last inner IRLS fit**; β/SE
are refit at the reported `dispersion`, and the fit carries a
`NbShapeUnsettled` note with the round count. A caller who needs the
alternation itself converged must check for that note, not just the flag. (The
GLMM NB route, dense and sparse alike, seeds its `ln θ_NB` coordinate
from exactly this alternation, so a cap-exhausted prefit hands it a stale start
— a start only, which the outer search then moves — see
[`algorithms-glmm.md`](algorithms-glmm.md#negative-binomial-outer-θ-loop).)

## How the other engines organize this

The reference engines split this page's territory across packages; `glmm` folds
it behind one entry point because its warm-loop callers (simulation, power
analysis) need to swap family and RE structure without changing API.

| | entry surface | fixed-only models | rank-deficient X |
|---|---|---|---|
| `glmm` | `fit`/`fit_with_start`, one dispatch over `(family, re)` | built in (OLS, IRLS GLM, NB outer loop) | drop aliased columns, `NaN` coefficients, fit converges (lme4 convention, `dqrdc2` column order) |
| lme4 | `lmer`/`glmer` | delegated to base R `lm()`/`glm()` (`MASS::glm.nb` for NB) | drop aliased columns, `NA` coefficients |
| MixedModels.jl | `LinearMixedModel`/`GeneralizedLinearMixedModel` | delegated to the separate GLM.jl package | pivots the fixed-effect matrix to a full-rank subset |
| GLMMadaptive | `mixed_model()` | none (mixed models only) | not applicable here — see the GLMM page |

Two consequences: `glmm`'s GLM is the same IRLS kernel the GLMM cold start
runs (`glm_warm_start_beta`), so the fixed-only path is exercised by every
mixed validation rung; and `glmm` pins its GLM/OLS behaviour (deviance,
dispersion, `etastart`, weighted df) to R's `glm()`/`lm()`, since those are
the fixed-only conventions users compare against.

## Where this goes

The leaves of the dispatch map are intended to become the coverage checklist for
path-level testing and timing: every terminal solver, and every routing edge that
reaches it, is a cell that should be pinned by a rung or a golden and, eventually,
timed. Wiring the map into the grid/test harness, and any file restructuring the
map motivates, is follow-up work and deliberately outside this documentation
change.

## References

- McCullagh, P. & Nelder, J. A. (1989). *Generalized Linear Models* (2nd ed.).
  Chapman & Hall. — the IRLS/Fisher-scoring formulation `glm_irls_fit` implements.
- Venables, W. N. & Ripley, B. D. (2002). *Modern Applied Statistics with S*
  (4th ed.). Springer. — `MASS::glm.nb` / `theta.ml`, the NB outer-loop
  convention `fit_glm_nb` matches.
- Bates, D., Mächler, M., Bolker, B. & Walker, S. (2015). Fitting Linear
  Mixed-Effects Models Using lme4. *Journal of Statistical Software*, 67(1),
  1–48. — the rank-deficiency (`NA`-coefficient) and mixed-model conventions
  the dispatch targets.
- Rizopoulos, D. *GLMMadaptive: Generalized Linear Mixed Models using Adaptive
  Gaussian Quadrature*. R package (CRAN). — the third comparison engine on the
  GLMM page.
- Pinheiro, J. C. & Bates, D. M. (2000). *Mixed-Effects Models in S and S-PLUS*. Springer. — the orthogonalized rows of the Gaussian [survey-weighted fits](#survey-weighted-fits).
- Rabe-Hesketh, S. & Skrondal, A. (2006). Multilevel modelling of complex survey data. *Journal of the Royal Statistical Society A*, 169(4), 805–827. — the pseudo-likelihood and the sandwich of [survey-weighted fits](#survey-weighted-fits).
- Pfeffermann, D., Skinner, C. J., Holmes, D. J., Goldstein, H. & Rasbash, J. (1998). Weighting for unequal selection probabilities in multilevel models. *Journal of the Royal Statistical Society B*, 60(1), 23–40. — the scaling of the row weights of [survey-weighted fits](#survey-weighted-fits).
