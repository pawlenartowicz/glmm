# LMM — Gaussian mixed models

This is the LMM page of the algorithm map — the path taken when
`ModelSpec.family == Family::Gaussian` and `re: Some(..)`, on data without survey weights (a fit with `Data::survey_weights` takes its own search, [survey-weighted fits](algorithms.md#survey-weighted-fits)). It documents only
what the code does. For the dispatch overview, the knob index, and the
OLS/GLM paths, start at [`algorithms.md`](algorithms.md); for the family table
see [`supported_families.md`](supported_families.md). The page ends with a
[comparison](#how-the-other-engines-fit-an-lmm) against lme4 and
MixedModels.jl.

An LMM here is a Gaussian response with one or more grouping factors, each
carrying an intercept and optionally random slopes. Estimation is **REML by
default and ML on request**: `FitOptions::reml` (`None` or `Some(true)` for
REML, `Some(false)` for ML; Python `reml=`, R `REML =`) is resolved once per
workspace by `resolve_criterion` (`src/fit/common.rs`) into
`lmm::Criterion::{Reml, Ml}`, frozen at `build_workspace` (a later `fit_on`
with a value that resolves differently panics), and carried by every kernel.
`Fit::reml` reports the criterion the kernel minimized. A survey-weighted Gaussian fit is ML only and refuses `Some(true)` ([survey-weighted fits](algorithms.md#survey-weighted-fits)). Every objective below
is the profiled deviance of that criterion; the two differ only in the tail
term and the divisor of σ̂² (see
[Profiled REML and ML objectives](#profiled-reml-and-ml-objectives)), so the
routes, kernels and optimisers are the same for both. The fixed effects β and
the residual scale σ² are profiled out analytically; the optimiser sees only
the relative covariance parameter θ.

## Notation

The recurring symbols on this page, defined once here before first use:

- **θ** — the relative covariance parameter; the vector the outer search
  optimises (BFGS on the per-group route, BOBYQA everywhere else; see
  `lmm_outer_optimizer`). It is the `vech` of Λ stacked across grouping factors.
- **Λ = Λ(θ)** — the lower-triangular *relative* Cholesky factor of a grouping
  factor's random-effect covariance; "relative" means scaled by the residual
  variance σ². Each factor's absolute covariance is `σ²·ΛΛ′`.
- **`vech`** — the column-major stacking of a lower triangle into a vector; the
  `q(q+1)/2` entries that make up θ per factor.
- **q_p / q_g** — the random-effect width of the primary grouping / of an extra
  grouping (1 for intercept-only, 2 for intercept+slope, and so on).
- **β, σ²** — the fixed-effect coefficients and the residual variance; both are
  profiled out analytically, leaving the objective a function of θ alone.
- **N, P** — the row count and the fixed-effect count; `N − P` is the raw-row
  residual degrees of freedom.
- **V** — the marginal covariance of the response. The deviance is read off an
  augmented Cholesky rather than by forming V.

## Dispatch within the LMM path

Three real routing decisions sit between `fit`/`fit_with_start` and a returned
`Fit`. A survey-weighted fit leaves before all three ([survey-weighted fits](algorithms.md#survey-weighted-fits)):

1. **Solver class** — `classify_design` (`src/fit/mod.rs`) returns `Solver::NoZ` (dense, bounded stack scratch) or `Solver::Sparse` (heap sparse-Z). A design routes to `Sparse` iff it is over the dense envelope (`extra_groupings.len() > MAX_EXTRA_GROUPINGS` or primary width `q_p > MAX_PRIMARY_Q` — the caps in `src/consts.rs`), **or** any extra grouping carries a random slope, **or** the crossed tail is past its limit for the fit's `condvar`: with `condvar` on, more than `MAX_CROSSED_LEVELS` (500) `Crossed` levels; with `condvar` off, more than `DENSE_KERNEL_MAX_TAIL` (64) levels at a coupling fill below `DENSE_KERNEL_MIN_FILL` (0.023), or dense tail buffers past `DENSE_TAIL_MAX_BYTES` (1 GiB). Otherwise `NoZ`. Before this check the fit picks the reading and order of the groupings from the ids: nests kept up to 7 children per parent, then the grouping with the most columns first ([dispatch map](algorithms.md#full-dispatch-map)).
2. **Kernel** — every Gaussian design without survey weights goes to `accumulate_lmm_rows` +
   `lmm_fit_with_retries` (`src/fit/lmm.rs`) → `fit_lmm` (`src/lmm/mod.rs`), then `lmm_view`, which
   evaluates the profiled objective of the fit's criterion through the dense
   sufficient statistics (`NoZ`) or the sparse-Z Gram/Schur workspace (`Sparse`,
   `src/sparse/mod.rs`). One seed and one recovery block over both, and the θ searches of [the precision retries](#precision-retries-the-qr-kernel-and-the-rescale);
   the sparse kernel is a superset that reproduces the
   dense fit to machine precision on any in-envelope design (see
   [the sparse section](#the-sparse-kernel-two-level-schur-block-cholesky)
   for why that equivalence is structural, not approximate).
3. **Deviance sub-path** (inside `fit_lmm`'s `reml_deviance`, `src/lmm/kernel.rs`) —
   an intercept-only primary with a balanced level structure takes the
   closed-form collapse shortcut; random slopes on the primary grouping alone
   take the per-group regression route when every level's random-effect Gram
   is well conditioned; everything else takes the general
   family-by-family elimination.

```mermaid
flowchart TD
    A["Gaussian, re: Some"] --> B{"classify_design"}
    B --> N["lmm_fit_with_retries -> fit_lmm, then lmm_view"]
    N -->|"Solver::Sparse: over envelope / slope on extra / crossed tail past its limit"| S["sparse kernel: sparse_reml_deviance"]
    N -->|"Solver::NoZ: in envelope"| C{"reml_deviance sub-path"}
    C -->|"intercept-only primary, balanced"| CO["balanced collapse shortcut"]
    C -->|"slopes on the primary only, every G_g well conditioned"| PG["per-group regressions"]
    C -->|"otherwise"| GP["general family elimination"]
```

**Code**: `classify_design` (`src/fit/mod.rs`); `build_workspace`/`fit_on`
(`src/fit/core.rs`); `accumulate_lmm_rows`, `lmm_fit_with_retries`, `lmm_view` (`src/fit/lmm.rs`);
`fit_lmm` (`src/lmm/mod.rs`); `reml_deviance`,
`precompute_balanced_collapse`, `precompute_group_regressions` (`src/lmm/kernel.rs`); `SparseLmmWorkspace`,
`sparse_reml_deviance` (`src/sparse/mod.rs`); caps in `src/consts.rs`.
**Convention**: the NoZ/Sparse split is a scratch-capacity boundary, not a model
limit — lme4 and MixedModels.jl fit any of these designs with one solver; `glmm`
picks the faster kernel per shape and both give the same fit, on either criterion.
**Validation**: Dyestuff (rung 1, single intercept), sleepstudy (rung 2,
intercept+slope), Penicillin (rung 3, crossed), Pastes (rung 4, nested) exercise
the NoZ kernel; sim_slope_extra (rung 7, a slope-carrying crossed extra) is the
landed Gaussian rung that routes to `Sparse`.

## Covariance parameterization (θ-Cholesky)

Each grouping factor's `q×q` random-effect covariance is written `σ²·Λ(θ)Λ(θ)′`,
where Λ is the lower-triangular **relative** Cholesky factor — relative to the
residual scale σ², exactly lme4's `Λ_θ` convention. The optimiser works on θ, the
column-major `vech` of the lower triangle of Λ: `q(q+1)/2` entries per factor,
packed `[primary, extras in declaration order]`. For an intercept-only factor
(`q = 1`) θ is a single scalar (the relative standard deviation); a `q = 2`
slope factor contributes three entries (two diagonal, one off-diagonal
covariance), and so on.

Diagonal `vech` entries are the relative variances — they carry a start of
`THETA0 = 1.0`. Off-diagonal entries are signed covariances — they start at
`0`. Every entry, diagonal included, is searched in the symmetric box
`[−THETA_HI, THETA_HI]` with `THETA_HI = 1e3`: `Σ = ΛΛ′` does not change when a
whole column of Λ is negated, so the deviance is even in each block column, and
a diagonal boxed at `≥ 0` would make the face `Λ_jj = 0` a place the search can
stop on from the wrong sign half (every in-box move raises the deviance there).
A diagonal that ends the search negative has its whole column negated at exit
(`fix_column_signs`, `src/lmm/mod.rs`; same Σ, same deviance), so the reported
Λ has non-negative diagonals. MixedModels.jl searches the same unbounded box;
lme4 keeps the diagonals at `≥ 0`. A fit whose θ ends on the wall of this box
(some entry with `|θ| ≥ THETA_HI·(1 − 1e-6)`, in the units the search ran in) is
not at an optimum: it carries `Note::VarianceAtLimit` and reports
`Boundary::UpperLimit` where it would otherwise read `Interior`
([`conventions.md`](conventions.md), [`warnings.md`](warnings.md)).

After the fit, the absolute covariance is recovered per grouping factor by
`assemble_varcorr` (`src/fit/common.rs`): it walks the θ vector in
`[primary_q, extra_q…]` declaration order, unpacks each factor's Λ
(`primary_lambda`), and reports the `vech` of
`D[r][c] = σ̂²·Σ_{k ≤ min(r,c)} Λ[r][k]·Λ[c][k]` — i.e. `σ̂²·ΛΛ′` block by
block (`tau2 = θ²·σ̂²` in the scalar case).

**Code**: `LmmGroupings` (θ-layout: `n_theta`, `diagonal_theta`,
`blind_theta_and_bounds`), `primary_lambda`, constants `THETA0`/`THETA_HI`
(`src/lmm/mod.rs`); `assemble_varcorr` (`src/fit/common.rs`). **Convention**: lme4's
relative Cholesky factor `Λ_θ`; θ is σ-relative, so σ² factors cleanly out of
the objective. **Validation**: the covariance recovery is checked by the varcomp
std-dev gate (relative ~1e-3) on sleepstudy (a full `2×2` Λ with a correlation),
Penicillin, and Pastes.

## Random-effect design column scaling

The θ search is made independent of the units of the random-effect columns.
A random slope is a column of the fixed-effect design, and every route fits the
standardized design
([internal standardization](algorithms.md#internal-standardization-of-the-design)),
so the slope's block reads the same transformed column `x̃` the fixed effects
do. A continuous slope is centered and scaled when it is in the same
unstructured term as its grouping's random intercept. A slope in any other term
(`(x || g)`, or a block without a random intercept) has no random intercept to
absorb the shift, so it is scaled about zero and not centered, in every
grouping that reads it. A 0/1 (or constant) slope
column, which the standardization would otherwise leave as it is, is scaled
without being centered, by `s = √(Σ wᵢxᵢ² / Σ wᵢ)`, its prior-weighted
root-mean-square about zero, so its zeros stay exact zeros. The implicit
intercept subcolumn is never scaled.

The scaling part is an exact model identity, not an approximation. Scaling a
block's design `Z` by `diag(1/sᵢ)` and the matching rows of its relative
Cholesky factor by `sᵢ` leaves `ZΛ`, and so the whole criterion, unchanged:

```
Z̃ = Z·diag(1/sᵢ)      Λ̃[i][j] = sᵢ·Λ[i][j]      Z̃Λ̃ = ZΛ
```

What changes is the coordinate BOBYQA searches: it minimises over `θ̃ = s·θ`, so
a slope whose column is in the thousands and an intercept no longer sit decades
apart in θ, and one global trust radius can resolve both. Without it a column of
sd ~10³ against an intercept of 1 puts the two fitting θ components four decades
apart, and the search freezes the intercept directions before the slope
direction becomes resolvable at all. The fixed-effect side of the same column
is mapped back by `B` (`βⱼ = β̃ⱼ/sⱼ`), and the LMM's REML deviance adds back
`2·ln sⱼ` for it as for every scaled column (the ML deviance has no
`log|X'V⁻¹X|` term, so nothing is added back there).

Everything derived from θ̂ is mapped back on the way out by the block's column
map `N`: for a slope that is only scaled, `varcorr` as
`D[i][j] = D̃[i][j]/(sᵢ·s_j)`, conditional modes as `b = b̃/sᵢ`, `tau2` by
the same row-wise division; a centered slope adds the shift onto the
intercept row. The GLMM `stddev_se` is the SE of each reported stddev
`√Σ_kk` (`Σ = N·Λ̃Λ̃ᵀ·Nᵀ`), by the delta method on θ̃ on every block. A caller's warm-start θ is in the
design's own units and is forward-mapped before the solve. `Fit` exposes no θ,
so nothing else needs the map; the loop tier's `FitView::theta` maps it back
for the warm-start carry.

The scale is a property of the data, not of the model shape, so it is
recomputed per draw with the rest of the column statistics, at the start of
`fit_on`.

**Code**: `ColumnScaling::with_re_slopes` / `compute` (`src/standardize.rs`);
the random-effect maps (`src/lmm/re_map.rs`); the back-maps in `varcorr_block` /
`assemble_ranef_sparse` / `assemble_ranef_dense` (`src/fit/common.rs`).
**Convention**: lme4 leaves the RE design alone and warns on badly scaled
predictors instead (`checkScaleX`); `glmm` scales internally and reports the
fit in the caller's units.

## Fixed-effect orthogonalization

Both kernels work from Gram matrices of the fixed-effect design (`X'X`, `Z'X`),
and a Gram squares the condition number of `X`. On a nearly collinear `X` that
costs about half the digits of `log|X'V⁻¹X|`, of the RSS and of β̂. So before
any row is accumulated, each fit orthogonalizes its design once. That design is
the standardized `X`
([internal standardization](algorithms.md#internal-standardization-of-the-design)),
written `X` in the rest of this section:

```
√W·X = Q·R          (QR, Givens rotations one row at a time)
U = D⁻¹·R           (D = diag(R); U unit upper triangular)
X̃ = X·U⁻¹           (columns orthogonal in the W metric)
```

The kernels then accumulate `[X̃ y]` wherever they accumulated `[X y]`:
`c`, `s`, the sparse kernel's `Z'[X y]` and `[X y]'[X y]`. The substitution
`X = X̃·U` is an exact reparametrization, and `det U = 1`, so the REML criterion
needs no correction term. The augmented factor maps back after the fit:

```
L_XX = Uᵀ·L̃_XX      (y row unchanged)
β̂ = U⁻¹·β̃
```

so β̂, `Var(β̂)`, the joint Wald statistic and the ill-conditioning pivot are all
read off the `[X y]` factor as before. The conditional modes are recovered on
`X̃` with `β̃`, since that is what the Grams hold. Random-slope covariates are
Z entries, not fixed effects, so they are always read from `X` (standardized,
not orthogonalized); the dense accumulator keeps an `X` twin of `s` (`s_raw`)
for the slope-covariate Gram entries it reads.

Why `U` and not `R`: with `R` the intercept column becomes `1/√N`, and its Gram
entry `Σ 1/N` carries a rounding error of order `N·ε` that the fitted mean then
multiplies into the RSS (on InstEval, `N = 73421`, that is 3e-7 on the
deviance). With `U` a leading intercept column stays exactly 1 and the large-`N`
error matches the raw-`X` Gram (8e-9 there, against a long-double reference).

The dense kernel reaches `U` in one of two ways. It accumulates its rows once
on the unorthogonalized `X` and takes the Cholesky factor of the accumulated
`X'WX`, which in exact arithmetic is the QR's `R` (`X'WX = RᵀQᵀQR = RᵀR`).
When every pivot ratio `R_jj²/(X'WX)_jj`, the share of column j's weighted
squared length that the earlier columns do not explain, is at least
`GRAM_PIVOT_MIN` = 1e-3, it keeps that `U` and maps what it accumulated:
`X̃'X̃ = D²` exactly, `X̃'y = U⁻ᵀX'y`, each `s` column's `x` part `U⁻ᵀ·Σx`.
The Gram squares the condition number of `X`, so a pivot at ratio `τ` carries
the Gram's round-off amplified by about `1/τ`: three digits at the threshold.
Under it the kernel runs the Givens pass and accumulates again through it, so a
collinear design gets exactly the `U` of the QR. The sparse kernel always runs
the Givens pass first and then scatters its rows once through it. A
well-conditioned design thus costs no extra pass over the rows, and the step
costs no copy of `X`. It is always on. When `R` has a zero or non-finite
diagonal (an all-zero weighted column, fewer rows than columns) `U` stays the
identity and the kernels see the standardized `X` unorthogonalized. On
`fit` / `fit_with_start` the pre-dispatch alias gate (`detect_aliased`) drops
exactly redundant columns first. On the loop tier they reach the kernel: their
pivot ratio is at round-off level, so they take the Givens pass.

**Code**: `DesignQr` (`set_from_rows`, `solve_row`, `map_factor`, `map_beta`),
`LmmSuffStats::set_design_qr` / `add_rows_multi`,
`LmmSuffStats::orthogonalize_from_gram`, `GRAM_PIVOT_MIN` (`src/lmm/kernel.rs`);
`accumulate_lmm_rows` (`src/fit/lmm.rs`); `SparseLmmWorkspace::new`
(`src/sparse/mod.rs`); the back-map in `fit_lmm` (`src/lmm/mod.rs`).
**Convention**: lme4 and MixedModels.jl factor crossproducts of the raw `X`
(lme4's `RX` comes from `X'X`). On `sim_entangled_pair_lmm` the reported REML
criteria of lme4 and glmmTMB are off the 60-digit value by −1.4e-4 and
−6.0e-4; glmm's is off by 2e-10. **Validation**: `lmm_entangled_pair_reml_is_exact_and_invariant`
(`src/fit/lmm_tests.rs`) fits the `sim_entangled_pair_lmm` design (`t` and `v`
collinear to 3e-6) and pins its REML criterion to the 60-digit value in
`validation/grid/dev_ref.json` and β_t to its 60-digit value.

## Profiled REML and ML objectives

Given θ, β̂ and σ̂² are their closed-form solutions under the fit's criterion,
so the objective is a function of θ alone:

```
REML:  dev(θ) = log|V| + log|X'V⁻¹X| + (N − P)·log(σ̂²),    σ̂² = r²/(N − P)
ML:    dev(θ) = log|V|               +       N·log(σ̂²),    σ̂² = r²/N
```

with `r²` the penalized residual sum of squares at β̂(θ). β̂(θ) is the same
generalized least-squares solution under both; the ML criterion drops the
`log|X'V⁻¹X|` term and divides `r²` by `N`. Adding `(N − P)(1 + ln 2π)` to the
REML value gives lme4's REML criterion, and `N(1 + ln 2π)` to the ML value
gives lme4's ML deviance (Bates et al. 2015). The log-likelihood is
`−(dev + ν(1 + ln 2π))/2` with `ν` the divisor of σ̂² (`N − P` on REML, `N` on
ML), `fit::common::lmm_loglik`.

Both criteria are read directly off an augmented Cholesky rather than by forming the `N×N` marginal
covariance V. The kernel factors Ω_θ over the stacked
`[primary | nested children | crossed | X̃ y]` system (`X̃` is the
orthogonalized design of
[the section above](#fixed-effect-orthogonalization); `log|X̃'V⁻¹X̃| =
log|X'V⁻¹X|` because `det U = 1`): `log|V|` comes from the
random-effect pivots (family blocks plus the crossed-tail diagonal),
`log|X'V⁻¹X|` from the trailing fixed-effect factor `L_XX` (REML only; its
pivots are checked for positivity on both criteria, since β̂ and `Var(β̂)` are
read off them), and `ν·log σ̂²` from the residual entry `L[p,p]²` — no
per-evaluation β backsolve. `N − P` is the raw-row residual degrees of
freedom.

The design the kernel fits is the standardized one, and
`log|X̃'V⁻¹X̃| = log|X'V⁻¹X| − 2·Σⱼ ln sⱼ` against the caller's `X` (a shift has
determinant 1). The criterion is reported for the caller's design:
on a REML fit `lmm_view_to_fit` adds `2·Σⱼ ln sⱼ` to the deviance and the loglik
([internal standardization](algorithms.md#internal-standardization-of-the-design)).
The ML criterion reads X only through its column space (`r²` and `|V|`), so
an ML fit needs no such shift.

**Prior weights.** With `Data::weights`, the sufficient-statistics
accumulator (`LmmSuffStats::add_rows_multi`, `src/lmm/kernel.rs`) folds `√wᵢ` into
every accumulated quantity exactly once per side, so every Gram product carries
`wᵢ` — but the level counts and df stay raw-row (`n − p`). The θ search runs
on `ŵᵢ = wᵢ/s`, where `s` is the power of two nearest the geometric mean of
the weights and exactly `1` when unweighted (`standardize::Units`, the one
units step every route shares; see
[internal units](algorithms.md#internal-units-of-the-response-the-weights-and-the-offset)).
This keeps θ's internal box (`PIN_THETA`, `THETA_HI`)
meaningful whatever the raw scale of `w`. Only σ̂² moves with that scale, so
`lmm_view_to_fit` reports `σ̂²·s`; β̂, the SEs, τ² and varcorr need no
correction, since the factors of `s` in the internal θ̂ and σ̂² cancel. The weighted
Gaussian deviance needs one further θ-independent term, `−Σ log wᵢ` (on both
criteria); because it
does not move the optimum, `lmm_view_to_fit` (`src/fit/lmm.rs`) applies it to
the deviance (and recomputes the loglik) *after* optimization rather than paying
it per evaluation. It sits in the `Fit` assembly, the one site every caller
reaches, so no caller applies it a second time.

**Offset and response units.** A `Data::offset` is an exact response shift
under the identity link. The kernel fits `(y − o − x̃β̃₀)/c`: `β̃₀` the
weighted least-squares fit of `y − o` on the standardized design and `c` the
power of two nearest the weighted root mean square of that residual
(`standardize::Units`, the same step as the OLS path). The profiled criterion
reads y only through the residual, so the shift is exact and removes the
cancellation an uncentred response brings into the Gram's `r²`. `fit_lmm`
maps β back as `c·β̃ + β̃₀` before the column map; σ², τ², varcorr and the
variances take `c²`, the random effects `c`, and the deviance `+2ν·ln c`
(`ν = n` on ML, `n − p` on REML). θ, relative to σ, does not move.

The objective returns `f64::INFINITY` on any Cholesky failure or non-positive σ̂²
(every Gram kernel — dense and sparse — also on a residual r² ≤ dim·ε·yᵀy,
an exact fit whose last pivot is round-off of either sign) — that value is the deviance failure surface BOBYQA is driven over. The QR kernel of [the precision retries](#precision-retries-the-qr-kernel-and-the-rescale) has no such floor test: it computes `r` directly, and fails only on a non-finite or zero pivot or `r = 0`.

**Code**: `reml_deviance`, `LmmSuffStats::add_rows_multi`
(`src/lmm/kernel.rs`); `accumulate_lmm_rows`, `lmm_view_to_fit` (`src/fit/lmm.rs`); `sparse_reml_deviance`
(`src/sparse/mod.rs`); `resolve_criterion`, `lmm_loglik` (`src/fit/common.rs`).
The two tails (`reml_deviance`, `sparse_reml_deviance`) evaluate either
criterion; their names predate ML.
**Convention**: lme4's profiled `devfun`, REML or ML: β and σ² profiled out,
optimiser on θ. **Validation**: the deviance gate holds LMM rungs to the DEVIANCE band
(`dev_eps` through `dev_band` in `validation/grid/tol.R`; ~1e-9 observed) across Dyestuff, sleepstudy,
Penicillin, Pastes; sim_slope_extra pins the sparse objective against the same
references. The ML criterion is checked against a brute-force
`ln|V| + N·ln(r²/N)` on the dense routes, the dense and sparse
kernels against each other, and against the balanced one-way ANOVA estimators
(`balanced_one_way_matches_the_anova_estimators`); an ML fit pinned at zero
has the OLS ML log-likelihood (`ml_fit_pinned_at_zero_has_the_ols_loglik`).

## Closed-form single-intercept shortcut

The shortcut fires when the primary grouping is intercept-only (`q_p = 1`) and
its level structure is **balanced** — equal per-level row counts over an active
prefix. In that case the family-by-family loop collapses to closed-form
arithmetic. `precompute_balanced_collapse` runs once per fit: it scans the
per-level counts for an equal-count active prefix starting at family 0, and
additionally requires the *nested-child* counts to match one common template
across the active families and to be exactly zero outside it — any hole in the
prefix silently disarms the collapse (`collapse_n_active = 0`) rather than
producing a wrong answer. The collapse is a reassociation of the same
criterion, not a different one, so it moves the deviance only in its last
ulps. No analytic gradient reads it: the shortcut needs an intercept-only
primary, and the per-group gradient route needs slopes, so a collapsed fit
always searches θ with BOBYQA. The
[Satterthwaite pass](#satterthwaite-degrees-of-freedom) evaluates the deviance
on it once, at θ̂, and takes its derivatives from one walk over the families,
as the conditional-mode recovery does. When armed,
it accumulates the θ-independent
cross-Grams `G_rr′` once; each θ-evaluation then replaces the per-family loop
with three cheap pieces: a single Crout of the common block `A(θ)`, an
`n_active·log|L|` term for the family log-determinant, and one θ-independent
Gram combine for the tail downdate. This reduces to the per-cluster
shrink-downdate arithmetic up to floating-point re-association, so the `q = 1`
corpus reproduces on this machine. Unbalanced counts, or any slope on the
primary, fall back to the loop.

## Random slopes on the primary alone: per-group regressions

With random slopes on the primary grouping (`q_p ≥ 2`) and no other grouping,
each level `g` is its own small regression. Write `G = ZᵀZ` for its `q×q`
random-effect Gram, `C = Zᵀ[X̃ y]` and `D = ΛΛᵀ`. When `G` is invertible, the
Woodbury identity (Henderson & Searle 1981) rewrites the level's contribution
with `K = D + G⁻¹` and `A = G⁻¹C`:

```text
log|I + ZDZᵀ|                     = log|G| + log|K|
[X̃ y]ᵀ(I + ZDZᵀ)⁻¹[X̃ y]           = ([X̃ y]ᵀ[X̃ y] − CᵀG⁻¹C) + AᵀK⁻¹A
```

valid for every positive-semidefinite `D`, zero and rank-deficient included.
The first bracket is the within-level residual cross-product, free of θ;
summed over levels it is `P₀`. `precompute_group_regressions` runs once per fit
and stores `B_g = G_g⁻¹`, `A_g`, `P₀` and `Σ log|G_g|`. Each θ-evaluation then
forms `D` once, and per level only `K_g = D + B_g`, its Cholesky `L_g` and
`M_g = L_g⁻¹A_g`; the tail is `P₀ + Σ_g M_gᵀM_g` (one stacked GEMM), which the
shared tail Cholesky reads exactly as it reads the family loop's tail. The loop
instead assembles `I + ΛᵀG_gΛ` and `ΛᵀC_g` per level and subtracts `ΣB_fᵀB_f`
from `[X̃ y]ᵀ[X̃ y]`; the route skips both assemblies and adds positive-semidefinite
terms, so at large θ it does not cancel where the loop does. Nothing requires
the random-effect columns to span the fixed ones. When a fixed column does lie
in every level's span, its row and column of `P₀` are zero in exact arithmetic,
and the precompute sets them to exactly zero (residual share at most `1e-11`).

The route is armed only when every non-empty level's `G_g` passes the
pivot-ratio test of the fixed-effect Gram route (`GRAM_PIVOT_MIN`); a level
with fewer rows than `q_p`, or a slope constant within a level, keeps the loop.
Weighted fits take it unchanged: the sufficient statistics are already
`√w`-scaled. The conditional-mode recovery still rebuilds the loop's per-level
factors at θ̂, so it is shared with the loop.

**Code**: `precompute_group_regressions`, `group_regression_tail`,
`reml_deviance` (`src/lmm/kernel.rs`). **Validation**:
`slope_deviance_matches_brute_force` and `multislope_deviance_matches_brute_force`
check both eliminations against the dense observation-space deviance at fixed
θ, including `D = 0`, rank-one `D` and θ at `THETA_HI`.

## Gradient search on the per-group route (BFGS)

Where the per-group regression route is armed for the dataset (random slopes
on the primary grouping only, so `n_θ ≥ 3`, and every level's `G_g` passes the
pivot test), `fit_lmm` searches θ with a projected BFGS on the analytic
gradient instead of BOBYQA. Every other LMM shape searches with BOBYQA as
before. The rule is a function of the shape and the data's level Grams, not of
the start, so cold and warm fits route alike (`lmm_outer_optimizer`).

**Gradient.** With `K_g = L_gL_gᵀ`, `M_g = L_g⁻¹A_g` (the value pass's `bt`
block), `L_xx` the leading block of the tail factor, `N_g = M_{g,x}L_xx⁻ᵀ`,
`m_g = M_g e` with `e = [−β̂; 1]`, `r² = l_yy²` and `ν` the divisor of σ̂²
(`n − p` on REML, `n` on ML):

```text
REML:  ∂f/∂D = Σ_g L_g⁻ᵀ (I − N_g N_gᵀ − (ν/r²) m_g m_gᵀ) L_g⁻¹,    ∂f/∂Λ = 2 (∂f/∂D) Λ
ML:    ∂f/∂D = Σ_g L_g⁻ᵀ (I            − (ν/r²) m_g m_gᵀ) L_g⁻¹
```

The `N_g N_gᵀ` term is the derivative of `log|X'V⁻¹X|`, so the ML gradient
drops it and skips the triangular solve that forms `N_g`.

The θ-gradient is `∂f/∂Λ` (`2 (∂f/∂D) Λ` on both criteria) read off the lower
triangle in vech order. It is taken from the state the
last value evaluation left (`L_g` kept in `pg_l`, `bt`, the tail factor): one
stacked triangular solve for every `N_g`, in blocks of `PG_GRAD_BLOCK = 512`
groups so its scratch does not grow with the group count, plus a per-group
kernel monomorphized over `q = 1..8`. A value plus its gradient costs 1.35 to
2.0 values (`q = 2` to `q = 8`, measured 2026-10-07).

**Search.** The shared optimizer layer (`src/optim/`) runs it: Armijo
backtracking (`c = 1e-4`, halving, at most 30 trials) on value-only
evaluations, the gradient once per accepted point; coordinates held on a bound
the gradient pushes against; Shanno scaling at the first update; the first
step after a (re)start capped at 0.5 in max norm and stopped `1e-4` of the step
short of an exact 0; a failure from an updated `H` restarts once from the start
matrix. Stops: projected gradient
below `1e-6`; an accepted decrease below `max(fdelta_abs = 1e-9,
16·ε·|f|)` after the second iteration (absolute, because the deviance is O(n)
and a relative stop grows with it); a line search whose every trial's
predicted decrease is below that floor with the decrement below `1e-8` (the
noise floor, where a warm start at the optimum stops after one value and one
gradient).

**Certificate and fallback.** A BFGS endpoint is accepted when it stopped on a
convergence test, its decrement `½·gᵀHg ≤ 1e-8` (deviance units), and no
diagonal θ ended below `1e-3` in absolute value (near a variance collapse the
decrement can understate the remaining gain). Otherwise BOBYQA runs from the
endpoint at `RHO_BEGIN_WARM`: as a polish when BFGS had converged, and as a
fallback (`Note::GradientSearchFallback`) after a failed line search, an
unavailable gradient or the iteration cap. The status and `converged` are the
finishing optimizer's; `n_eval` counts the value evaluations of both (the
gradients reuse them and are not counted). The pin, canonicalization and
recovery below run unchanged on the endpoint.

**Curvature hint** (`loop_advanced`). `curvature_hint` takes the inverse of a
forward-difference Hessian of the gradient at a pilot fit's θ̂, and
`fit_on_hinted` starts each later draw's BFGS from it instead of the identity.
The fit only reads it, so a loop's results depend on (data, start, hint) and
not on the order of the calls.

**Code**: `search_theta`, `lmm_outer_optimizer`, `LmmObjective`,
`lmm_curvature_hint` (`src/lmm/mod.rs`); `pg_gradient` (`src/lmm/pg_grad.rs`);
`bfgs_minimize`, `BfgsConfig::LMM`, `CurvatureHint` (`src/optim/`).
**Convention**: lme4 and MixedModels.jl search every LMM with a
derivative-free optimizer (BOBYQA / NLopt); glmmTMB uses `nlminb` on an
AD gradient. **Validation**: `pg_gradient_matches_finite_differences` (q = 2,
3, 4, 8; near-singular, rank-one, small and large θ; weighted; across solve
blocks), the `optim` unit tests (contract, certificate, state reuse, hints),
and the grid and stress cells of the route, where every endpoint is equal or
better than BOBYQA's within `dev_eps`.

## General path: BOBYQA over θ

For everything the shortcut and the gradient route do not cover (unbalanced
designs, slope primaries the per-group route refuses, crossed and nested
extras), and as the gradient route's polish and fallback, `fit_lmm` minimises
`reml_deviance` over the box-bounded θ with **BOBYQA** (Powell 2009), a derivative-free trust-region method over an
interpolation set. `Bobyqa::new` is the only allocation site; `minimize` is
zero-alloc on the warm path.

The schedule set by `LmmWorkspace::for_cluster_spec_ext` (the shipped `fit`
route) is:

| Parameter | Value | Source |
|---|---|---|
| `rho_begin` (initial trust radius) | `RHO_BEGIN = 0.5` from the blind start; `RHO_BEGIN_WARM = 0.1` from a caller's θ₀, on a second solver built at the first warm fit | `for_cluster_spec_ext`, `fit_lmm` |
| `rho_end` (final trust radius) | `RHO_END = 1e-6` | `src/lmm/mod.rs` |
| `npt` (interpolation points) | `2·n_θ + 1` for `n_θ < 3`, else `⌈3·n_θ/2⌉ + 1` (`(3·n_θ).div_ceil(2) + 1`) | `for_cluster_spec_ext` |
| `max_fun` | `1000·n_θ` (twice PRIMA's default; with the restart trigger at 1/8 of the remaining budget, the first cycle restarts at 750 evaluations for n_θ = 6) | `apply_shipped_schedule` |
| `prima_parity` | `false`: Powell's RESCUE factor `0.5` on a fully determined model (every n_θ = 1 search), where PRIMA's test is decided by rounding; every other `npt` runs PRIMA's path bit for bit | `apply_shipped_schedule` |

The blind start's radius is 0.5 and a warm start's 0.1: a search from far
needs a wide first model, one from near the optimum spends evaluations on it.
Measured on aarch64 against 0.1 everywhere, 0.5 takes 0.78 to 0.95 of the
evaluations per n_θ band on a stratified sample of the Gaussian grid cells and
0.66 to 0.88 on the widest cells, at the same optimum; from a warm start, 0.1
is the best of 0.03 to 0.2. PRIMA nudges any start that lands within `rho_begin` of a bound, and
the box is `2·THETA_HI` wide on every coordinate, so no start is near one. `RHO_END = 1e-6` was measured equivalent to
`1e-8` on every validation check under the crate's absolute floors, at ~25% fewer
evals. (The neighbouring constant `GLMM_RHO_END` in the same file is the GLMM
outer loop's own, separately-swept schedule — it never applies here.)

The `npt` mid-size (`⌈1.5n⌉+1`, used from `n ≥ 3`) beats Powell's `2n+1` on every
measured dimension ≥ 3; below that it *is* `2n+1`. PRIMA requires
`n+2 ≤ npt ≤ (n+1)(n+2)/2`, which the formula respects.

The Gaussian survey search (`survey::gaussian_fit`) reuses this schedule: `RHO_BEGIN`, `RHO_END`, `npt = theta_npt(n_θ)` and `apply_shipped_schedule`, always from the blind radius, on a closed form that reduces one level at a time, at any number of levels ([survey-weighted fits](algorithms.md#survey-weighted-fits)).

**Code**: `fit_lmm`, `LmmWorkspace::for_cluster_spec_ext`, constants
`RHO_BEGIN`/`RHO_BEGIN_WARM`/`RHO_END`/`THETA0` (`src/lmm/mod.rs`); the external `bobyqa` crate supplies the solver.
**Convention**: derivative-free BOBYQA over relative-Cholesky θ, as in lme4's
default `nloptwrap`/`bobyqa` optimiser for `lmer`. **Validation**: sleepstudy
(`n_θ = 3`, correlated slope), Penicillin (crossed), Pastes (nested) drive the
general elimination; sim_slope_extra drives the sparse variant. The tuning
constants were swept against the validation corpus (the 49 rungs of
`validation/manifest.json` and the accuracy grid in `validation/grid/`).

## Boundary handling (PIN_THETA)

A singular fit — a variance component collapsing to zero — presents as a diagonal
θ entry driven to zero. After BOBYQA converges, `fit_lmm` first negates every
block column whose diagonal ended negative (`fix_column_signs`; the box lets a
diagonal cross zero — see
[Covariance parameterization](#covariance-parameterization-θ-cholesky) — and
Σ is unchanged by the negation), then applies a
deterministic per-component pin: every **diagonal** variance component `≤
PIN_THETA (1e-4)` is set to exactly `0.0`, the fit is still counted as converged,
and the component's bit is recorded in `pinned_components`. Off-diagonal
covariances are never pinned — a correlation running to `±1` shows up as the
*diagonal* `λ_dd → 0` under the Cholesky parameterization, so pinning the
diagonal is the complete policy. `PIN_THETA = 1e-4` is the default tolerance
of lme4's `isSingular`. The test is on the **internal**
(scaled) θ — see
[Random-effect design column scaling](#random-effect-design-column-scaling) — so
its verdict does not change when a random-slope covariate is re-expressed in
different units. lme4 applies the same 1e-4 to θ in the caller's units, so on a
badly scaled design the two can flag different terms. The `Fit::diagnostics.singular` flag is set when any
component was pinned (`boundary_hit == 1`) **or** by the post-hoc
`has_negligible_component()` check at `Fit` assembly (`src/fit/mod.rs`,
`SINGULAR_REL_TOL = 1e-3`): any RE standard deviation `≤ 1e-3 ×` the largest —
a relative check that catches scale-degenerate fits the absolute θ pin misses.
It compares the **internal** standard deviations for the same reason the pin
does: an intercept's standard deviation is in response units and a slope's is in
response per covariate unit, so their raw ratio moves with the covariate's
units, while the internal one does not.
The sparse path applies the identical pin, and the GLMM path runs the same
pin pass after its outer search and again at the endpoint of its trough
polish when that lowers the deviance (a fit polishes at most once)
([`algorithms-glmm.md` §Boundary handling](algorithms-glmm.md#boundary-handling-and-the-singular-flag)
— change together).

### Canonical Λ after the pin

On a `q ≥ 2` block, a pinned diagonal `λ_jj = 0` leaves the entries *below* it in
column `j` unidentified: rotating that column changes θ but not `Σ = ΛΛ′`, so it
changes neither the deviance nor β̂, `varcorr` or `ranef`, and BOBYQA can stop
anywhere on that flat circle. So the pin is followed by
`canonicalize_pinned_blocks` (`src/lmm/mod.rs`), which rebuilds `Σ` from each
pinned block's Λ and re-factors it with a semidefinite-tolerant lower Cholesky,
with the pin inside the factorization: a pivot at or below `q·ε·tr Σ`, or one
whose square root is at or below `PIN_THETA`, is skipped, and its whole column
is zero. The variance that was sitting below a pinned diagonal folds into the
trailing diagonals, where it is a component the caller can read, and a trailing
diagonal the fold would leave at or below `PIN_THETA` pins in the same pass,
with its column zero too. The flags are the diagonals the fold leaves exactly
0. One fold, no loop: a second fold of a canonical Λ need not reproduce it bit
for bit. A pinned pivot's own mass stays in the trailing Schur complement, so
Σ̂ loses only the pinned column's conditional variance (at most `PIN_THETA²`)
and its conditional covariances with the later components; the reported
answer moves by no more than a pin does. Where no pivot pins in the fold (the
common case, one pinned diagonal with nothing left below it) the result is the
same, bit for bit, as a Σ-preserving fold followed by a second pin. A block
with no pinned diagonal is skipped untouched, so a non-singular fit is
bit-identical.

`Diagnostics::pinned` depends on this canonical form: a zero θ diagonal has an
exactly zero column, so it marks a rank-deficient direction of Σ̂ (zero
variance conditional on the earlier components of the block), which on a
non-canonical Λ it need not, and a diagonal is flagged exactly when it is
0. It is not in general a zero standard deviation: at a correlation boundary
(`|ρ| = 1`) the trailing diagonal pins while that component's own variance,
the rest of its Λ row, stays positive. The GLMM
path runs the same step, except on its AGQ route, where only the pin flags use
the canonical form ([`algorithms-glmm.md`](algorithms-glmm.md) has the reason).
`canonicalize_pinned_blocks` itself skips a block
whose `q` is past `MAX_PRIMARY_Q` (`src/lmm/mod.rs`), which only the sparse
route ever builds, so on that route a pinned diagonal can sit above a live
off-diagonal after all.

A truth-seeded warm start is clamped to `THETA_TRUTH_FLOOR = 0.01` first, so a
near-zero true θ never begins the search on the boundary itself.

Distinct from a pin, the failure/cap-out outcomes (`boundary_hit == 2`) split
into two cases — the **plateau policy**, pinned by
`maxfun_cap_reports_honest_endpoint` (`src/lmm/tests.rs`):

- A `MaxFunReached` cap-out runs the full β̂/σ̂²/SE recovery and returns **real
  finite numbers** with `converged: false` — the best point found is reported
  rather than discarded, with no rank check on its factor. (When BOBYQA hits
  `max_fun` on a flat deviance plateau, that point is usually close to the
  optimum.)
- `ModelDegenerate` (no accepted endpoint), or a non-finite deviance at the
  endpoint, yields the NaN-filled, non-converged fit. The endpoint's factor
  carries no rank guard: `fit_lmm` fits a near-singular but
  finite endpoint instead of refusing it.

Both kernels run the same pin pass and plateau policy, one copy in
`fit_lmm`. The pin pass itself (sign fix, pin, canonical Λ with the pin
inside the factorization) is `pin_endpoint`, which `fit_glmm` calls too.

**Code**: the pin pass `pin_endpoint` and the endpoint recovery in `fit_lmm`,
constants `PIN_THETA`/`THETA_TRUTH_FLOOR` (`src/lmm/mod.rs`). **Convention**:
lme4 reports such fits as `isSingular`; `glmm` pins to exactly `0` (FP-stable
across platforms) and still returns the fit. **Validation**: Dyestuff sits near
the interior; the boundary behaviour is pinned by in-crate τ̂≈0 tests
(`src/lmm/tests.rs`) that assert `boundary_hit == 1` and `θ̂ == 0.0`, the plateau
policy by `maxfun_cap_reports_honest_endpoint`, and the singular-fit handling
by the reference engines flagging the same data.

## Precision retries: the QR kernel and the rescale

The Gram kernels read `r²` and the `X̃'V⁻¹X̃` pivots off differences of accumulated products, so each is known only to about ε times the products it came from. Under prior weights that span many decades two things go wrong (measured on a random-intercept fit, `dataset(13, 150, 10, 1.0, 1e16, 1.5)` in `src/fit/delta_tests.rs`):

- **Rounding.** `r²` falls below the rounding of `y'Wy`, whose large part there is `Σŵb²`, which the response shift does not remove; the search stops at the exact-fit floor. Or a fixed-effect pivot cancels (an intercept beside a random intercept at large θ), the REML deviance jitters by about a unit, and the search stops in that noise. Both raise `precision_limited`.
- **Scale.** θ's search constants (`THETA_HI`, `RHO_END`, `PIN_THETA`, `THETA0`) are absolute on the kernel θ, whose scale follows the weight scale `s` (`θ_kernel = θ_caller·√s`). θ̂ can then sit past the box, or below the final trust radius and the pin threshold, where the pin is tried and undone and the endpoint depends on the start.

`fit::lmm::lmm_fit_with_retries` runs every fit of the fit core in this order:

1. Accumulate at the plain weight scale on the Gram kernel and search, as above.
2. **QR switch.** On a finite endpoint that `precision_limited` flags, on a shape the QR kernel covers, build the QR kernel from the rows and search again, warm from exactly θ̂, without the `THETA_TRUTH_FLOOR` a caller's start gets. The covered shapes are the dense family path: a primary grouping of any width up to `MAX_PRIMARY_Q`, with or without nested intercept children, weighted or not, with no crossed factor, no slope on an extra grouping, and at least one fixed-effect column. The switch is accepted as it ends, with no comparison against the Gram value, which by the trigger is not known to 0.01.
3. **Rescale**, on every shape, sparse and crossed included. While the endpoint is finite and a diagonal θ̂ is on the box (the test of `note_theta_at_limit`, shared as `at_theta_limit`) or a pin was undone (a diagonal in `(0, PIN_THETA]`, which a kept pin never leaves), at most 4 times: with `t` that diagonal (the largest on the box, else the smallest nonzero) and `k = round(log₂ t)`, set `s′ = s·4^−k` in `Units` (`set_weight_scale`). Then `ŵ′ = ŵ·4^k` and `θ′ = θ̂·2^−k` exactly; the rows are accumulated again and the search runs warm from exactly `θ′`, without the `THETA_TRUTH_FLOOR` a caller's start gets, so the round starts at the last round's criterion. **Keep-lower:** the criterion in caller units, `deviance + n·ln s`, is compared with the round before; a round that is higher by more than the two endpoints' rounding estimates (`r_sq_floor/σ̂² + pivot_noise` each), or not finite, is undone (the previous `s` restored, the rows accumulated again, the search run again from exactly that round's θ̂) and the loop stops. The restored search starts at that θ̂ and pins again, so "never worse" holds to `PIN_DEVIANCE_SLACK`. After each kept round on the Gram kernel, step 2 runs again: a rescale can let the search walk to the precision wall.
4. The fit reports the last search's endpoint, with `n_eval` the sum over every search (the `counters` feature reports the last search's counts). `variance_at_limit` and `precision_limited` are computed on the final kernel and scale, so they mean "still at the limit after the retries".

A fit that triggers neither retry runs exactly the code it ran before, bit for bit, which covers the loop tier and WASM. One common `s` moves every θ together, so a design whose components sit decades apart is not settled by it; a round that would push the largest component past the box is skipped, the cap stops the loop and the notes report what is left. On a fit with no finite optimum (a residual variance going to zero) a round is usually better than the last, and the fit ends where the last kept search stopped. On the ports' MIXED fixture (`a_theta_without_a_finite_optimum_is_noted_and_an_interior_one_is_not`) each round lowers the criterion by about 194, and the last search stops inside the box, where `r` is so small that the QR deviance is itself lost in rounding: the fit ends with `precision_limited`. An unweighted fit that rescales runs on the constant `ŵ = 1/s′`: the same model, its deviance takes `−Σ ln ŵᵢ` and its σ̂² the factor `s′` as a weighted fit does, and it has no design summary. A search can stop just inside the box (within a few thousandths of `THETA_HI` on the kernel θ, outside the box test's `1e-6` relative band), where no rescale starts and no note fires.

**The QR kernel.** The same criterion, read off orthogonal factorizations of the penalized least-squares system (Bates & DebRoy 2004; Bates et al. 2015, §3)

```
[ √Ŵ·Z·Λ   √Ŵ·X̃   √Ŵ·y ]
[   I        0      0   ]
```

Once per accumulation (every rescale round refills it), each primary level's rows `√ŵᵢ·[z_f,i | x̃ᵢ | yᵢ]` are merged one at a time by Givens rotations into an upper triangle of width `w + m` (`w` the family width, `m = p + 1`); only its first `w` rows are kept per level, `w(w+1)/2 + w·m` numbers, and the rest of each row, which does not depend on θ, goes into one shared `m × m` triangle `R_within`. It uses the `U` the Gram accumulation set, so the two kernels share `X̃`. Per θ each level's `w` rows, times its relative factor `Λ_f`, are merged into the penalty rows `[I_w | 0]`: `2·Σ ln` of the diagonal of the triangle they leave is the level's share of `ln|I + ΛᵀZᵀŴZΛ|` (`ln|L_ZZ|²`), and its `m`-wide remainder is merged into the tail `T`, which starts as `R_within`. Then `log|X̃'V⁻¹X̃| = 2·Σ_{j<p} ln T_jj` and `r = T_pp`, so `r` is known to about `ε·‖√Ŵy‖` rather than `r²` to `ε·y'Wy`, and the pivots are products of rotations, not differences (Golub & Van Loan 2013, §5.1–5.3). Nothing is allocated per evaluation; the buffers are allocated the first time a workspace takes the switch and refilled in place after.

The fit reads the kernel through the same calls as the Gram one. The factor is `Tᵀ` with a positive diagonal, so β̂, the SEs and the Wald statistics read it unchanged; the conditional modes back-substitute per level on the triangle each level leaves at θ̂ (`qr_recover_ranef`). Its precision estimate is `2ε·(ν·√C_pp/r + 1[REML]·Σ_{j<p} √C_jj/T_jj)` (`LmmKernel::pivot_noise`; `C` the accumulated `[X̃ y]'Ŵ[X̃ y]`, so `√C_pp = ‖√Ŵy‖`), one rounding of each norm to first order, and `r_sq_floor` is 0. It has no conditional variances: `Fit::condvar` is empty on a fit that ended on it, even with `condvar = true`. The per-group gradient route is not armed while it is on, so the search runs BOBYQA. The Satterthwaite pass takes its exact derivatives from the same level triangles, with no subtraction (`QrKernel::family_inputs`; see [Satterthwaite degrees of freedom](#satterthwaite-degrees-of-freedom)). Profile intervals and the Satterthwaite pass run on the kernel and weight scale the fit ended on. The exact derivatives scale exactly with a power-of-two rescale (`4^k` on `H_p`, `2^k` on `g_p`), so the df of a rescaled fit equal those of the same pass at the plain scale (`rescaled_fit_df_match_the_pass_at_the_plain_scale`, `src/fit/lmm_tests.rs`, bit for bit on its two fixtures). The value route that a wide crossed tail takes keeps the same property: its step on each θ̃ coordinate is the step factor times the largest free `|θ̃|` of the coordinate's covariance block, with no absolute floor, so the steps scale with θ̃. The ports' fixture `_PARITY_*` (`glmm-py/tests/test_warnings.py`, the same data in `glmm-r/tests/testthat/test-warnings.R`: `y ~ z + (1 + z | g)` with `z` near 1e4 and `y` exact in `z` and `g`) takes both retries, the QR switch and a rescale with `k = 20`; its df are 38.0 (intercept) and 11.75 (slope) under REML, and 40.0 and 12.17 under ML.

**Reuse across draws.** Every draw starts at its plain `s` on the Gram kernel. A draw after one that retried accumulates in full, even under `set_fixed_design(true)`, whose shortcut keeps statistics built at the previous draw's scale (`LmmWorkspace::retried`). `FitView::theta` reports θ̂ at the plain scale (`θ̂·2^rescale_exp`), so a carry into the next draw keeps its meaning, and `curvature_hint` returns `None` after a fit that rescaled.

**Code**: `lmm_fit_with_retries`, `precision_limited`, `rescale_trigger` (`src/fit/lmm.rs`); `QrKernel`, `qr_deviance`, `qr_recover_ranef` (`src/lmm/qr.rs`); `LmmKernel::{qr_covers, start_qr, stop_qr, pivot_noise}` and `LmmWorkspace::{rescale_exp, retried}` (`src/lmm/mod.rs`); `Units::set_weight_scale` (`src/standardize.rs`); `at_theta_limit` (`src/fit/common.rs`). **Validation**: on the dataset above, against a 110-digit evaluation of the REML criterion (±0.01 on the log-likelihood): `fixed_power_one_point_five_reaches_the_reference`, `fixed_powers_one_and_point_seven_reach_the_reference`, `negative_powers_reach_the_reference_from_every_start` (δ = −2 and −1.5 from seven starts), the δ fit in `reml_search_reaches_the_grid_best`, and `upper_powers_leave_the_box_from_every_start` (starts agree within their estimates) in `src/fit/delta_tests.rs`. The QR kernel against the Gram one at the Gram optimum (deviance within the Gram's estimate, conditional modes within 1e-8) on Dyestuff, sleepstudy, weighted sleepstudy and Pastes, `qr_deviance_equals_gram_at_the_gram_optimum` and `qr_ranef_equals_gram_at_the_gram_optimum`; a triggered random-slope and nested fit against a dense Householder evaluation of lme4's weighted REML criterion, `a_triggered_fit_on_slopes_and_nesting_matches_a_householder_reference` (`src/fit/lmm_tests.rs`); the reuse rules in `a_draw_after_a_retried_draw_matches_a_fresh_workspace`, `a_retried_view_reports_theta_at_the_plain_scale` and the bounded-allocation `lmm_qr_refill_bounded_alloc` (`src/fit/core_tests.rs`).

## The sparse kernel: two-level Schur-block Cholesky

`fit_lmm`'s sparse kernel (`src/sparse/mod.rs`) minimises the same objective
but factorises a differently-shaped system, in an elimination order chosen for
sparse Z. Per θ-evaluation, `sparse_schur_factor` runs:

1. **Family blocks** — a per-family `w×w` Crout for `L11`, whose pivots
   accumulate `log|L_ZZ|²`;
2. **Coupling** — per-family `e×w` triangular solves for `L21`;
3. **Schur tail** — the downdate `S22 = A22 − L21·L21ᵀ`, then an LLT of `S22`
   that is itself dense-or-sparse: past the `TAIL_SPARSE_MIN` threshold it
   switches to fill-reducing compact panels and faer's AMD sparse LLT — the
   same analyze-once/factorize-per-eval split CHOLMOD gives lme4;
4. **Fixed tail** — a forward-solve-only `U = L⁻¹B` (never backsolved — the
   deviance and recovery need only `BᵀA⁻¹B = UᵀU`), and a dense Cholesky
   (`cholesky_in_place`) of `S = C_xy − UᵀU` into the augmented `[X y]` factor.

The dense-equivalence claim from the dispatch section is structural: at the
same θ both kernels factor the same SPD system, and by
Cholesky uniqueness the sparse factor equals the dense path's augmented factor
— so the two fits agree to machine precision wherever both apply, and the
sparse kernel can serve as the superset solver without a separate tolerance.
The sparse kernel's caller is `fit_lmm` through
`LmmKernel::Sparse`, built by `accumulate_lmm_rows` on the first call and
refilled in place on every later one. The search
around them is one copy: the seed, the BOBYQA schedule, the pin pass, β̂ and
`Var(β̂)` off the factor, and the joint Wald statistic are `fit_lmm`'s,
whichever kernel evaluates the objective. The ill-conditioning policy is one
copy too: `min_pivot_ratio` measured off whichever factor the kernel left is
flagged `IllConditioned` below `lmm::PIVOT_MIN`, never refused. The one thing
the sparse kernel does not carry is the per-group analytic gradient
(`pg_gradient` reads dense-kernel state), so a sparse fit always searches θ
with BOBYQA.

**Code**: `sparse_reml_deviance`, `TAIL_SPARSE_MIN` (`src/sparse/mod.rs`);
`sparse_schur_factor`, `schur_phase_b` (`src/sparse/schur.rs`). **Validation**:
sim_slope_extra (rung 7) externally; the dense-vs-sparse deviance equivalence
by in-crate cross-checks.

## Standard errors

The LMM standard error is the profiled SE of the fit's criterion (σ̂² below is
`r²/(N − P)` on REML and `r²/N` on ML, as lme4's `vcov` on each): one method, not the
Hessian/Rx split that the GLMM path carries (`Fit::stddev_se(g)` is NaN for an LMM,
and `FitOptions::wald_se` is ignored here). At θ̂, `Var(β̂_j) = σ̂²·‖L_XX⁻¹ e_j‖²`
from a forward solve against the fixed-effect Cholesky factor, and the squared
Wald statistic is `t² = β̂_j² / Var(β̂_j)`. `L_XX` here is the factor already
mapped back to `X` (`Uᵀ·L̃_XX`, see
[Fixed-effect orthogonalization](#fixed-effect-orthogonalization)). SEs are computed only for the columns in
`FitOptions::se_for`. A joint Wald χ² over the target set is available via
the shared `joint_wald_chi_sq` helper, `W = ‖R⁻ᵀβ̂_T‖²/σ̂²` from a QR `C_T = Q·R` of
the same forward-solve columns `C_T = [L_XX⁻¹bₜ]`, so no Gram is formed.

A survey-weighted Gaussian fit takes none of this: its SEs come from the sandwich covariance ([survey-weighted fits](algorithms.md#survey-weighted-fits)).

**Code**: the recovery block in `fit_lmm`, `joint_wald_chi_sq`
(`src/lmm/mod.rs`). **Convention**:
lme4's profiled fixed-effect covariance `σ̂²·(X'V⁻¹X)⁻¹`; all engines compute
the LMM SE identically. **Validation**: the LMM `se` gate is tight (~1e-3)
across Dyestuff, sleepstudy, Penicillin, Pastes; on the grid lme4, glmmTMB
and MixedModels.jl all report it. The t test on this SE takes its degrees of
freedom from the next section.

## Satterthwaite degrees of freedom

The t test of a fixed-effect contrast `lᵀβ` uses lmerTest's Satterthwaite
degrees of freedom (Satterthwaite 1946; Giesbrecht & Burns 1985; Fai &
Cornelius 1996; Kuznetsova et al. 2017), computed by one derivative pass at θ̂
after the fit, with no refit. The pass fills `Fit::coef_df` (the df of each
unit contrast `e_j`, the `df` column of the summaries) and leaves a private
state that `Fit::contrast_t` (one contrast) and `Fit::contrast_f` (a contrast
matrix) read. It runs by default on the stable path (`fit`, `fit_with_start`)
while the fit's workspace still lives; `FitOptions::satterthwaite = false`
skips it. On the loop tier it runs only when called:
`loop_advanced::satterthwaite(&mut ws, &mut df_out)` after `fit_on` or
`fit_on_hinted`, with the view dropped; its buffers live on the workspace, so
a call after the first allocates only the pseudo-inverse's blocks.
`loop_advanced::satterthwaite_with_contrasts` runs the same pass and also
gives the df of each requested pairwise contrast (`l = e_p − e_n` in the
identity below), from the same pass the unit contrasts use, with no extra
deviance evaluation.

**The identity.** lmerTest differentiates the deviance of the fit's criterion
(the REML deviance, or the ML deviance on a `REML = FALSE` fit) in `(θ, σ)` with
σ not profiled: for `v = lᵀCl`, `C = Var(β̂)`, it takes `g_k = lᵀ(∂C/∂φ_k)l`
over the variance parameters `φ = (θ, σ)`, `A = 2H⁻¹` from the Hessian `H` of
that deviance, and `df = 2v²/(gᵀAg)`. The crate minimizes the deviance with
`τ = σ²` profiled out, `d_p(θ)` (see
[Profiled REML and ML objectives](#profiled-reml-and-ml-objectives)), and the
two are related exactly, on either criterion. `τ̂(θ)` is the exact minimizer at every θ, so the Schur complement of
the τ block of `H` is the profiled Hessian `H_p = ∇²d_p`, and τ's own term
has a closed form (`g_τ = v/τ̂` and `H_ττ = ν/τ̂²` at τ̂). Together:

```text
df = v² / ( g_pᵀ H_p⁺ g_p + v²/ν ),     g_p = ∇_θ (lᵀ C_p(θ) l)
```

with `C_p(θ) = σ̂²(θ)·(X′V⁻¹X)⁻¹` the profiled covariance the fit reports and
`ν` the divisor of `σ̂²`: `N − P` on the REML criterion, `N` on the ML
criterion (`Criterion::nu`, read off the kernel by `residual_nu`, never off the
options), `P` the retained (non-aliased) columns. So the pass differentiates only the profiled deviance
the search minimized, and needs no derivative coordinate for σ. `1/df` is
`g_pᵀH_p⁺g_p/v² + 1/ν`, so `0 < df ≤ ν` whenever `H_p⁺` is positive
semidefinite; a fit with no free variance parameter gets `ν` exactly (the
code returns it directly), and every other df is capped at `ν`, which the
division does not always round back to. The state stores the equivalent
lmerTest form over `(θ_free, τ)`: `A_eff = 2·blockdiag(H_p⁺, τ̂²/ν)` and
`Jac_eff = [∂C_p/∂θ_k …, C/τ̂]`, so lmerTest's `contest1D`, `contestMD` and
`get_Fstat_ddf` port line for line with `A_eff` and `Jac_eff` in place of its
`vcov_varpar` and `Jac_list`. Every `p × p` matrix in the state is in the
caller's column order, with the standardization and the fixed-effect
orthogonalization mapped out.

**Two derivative routes.** Both run on the kernel's θ̃ (the relative Cholesky
factor on the standardized design, see
[Random-effect design column scaling](#random-effect-design-column-scaling)),
a fixed smooth reparameterization of the caller's θ; at a stationary θ̂ the
quantity `gᵀH⁻¹g` does not depend on it. The route depends only on the
design: a crossed tail of at most `EXACT_TAIL_MAX` = 500 random-effect columns
(levels, on intercept-only crossed factors) takes the exact pass, a wider one
the value route (`exact::covers`). Every draw of one design on the loop tier
takes the same route. The GLMM's exact Hessian stops at the same width
(`glmm::derivative::DUAL_TAIL_MAX`).

- **Exact pass** (every kernel and layout within the width: the family loop,
  nested children, the balanced collapse, the per-group regression shapes,
  the QR kernel, and the crossed tail on the dense and the sparse kernel).
  `H_p` and `∂C_p/∂θ_k` are closed forms (Harville 1977; Searle, Casella &
  McCulloch 1992, ch. 6; Wolfinger, Tobias & Sall 1994). In the kernel's
  units, with `V = I + ZΛΛᵀZᵀ`, `Φ = (X̃ᵀV⁻¹X̃)⁻¹`,
  `P = V⁻¹ − V⁻¹X̃ΦX̃ᵀV⁻¹`, `r² = yᵀPy`, `D_k = ∂(ΛΛᵀ)/∂θ_k`, `V_k = ZD_kZᵀ`,
  `V_kl = Z·∂²(ΛΛᵀ)/∂θ_k∂θ_l·Zᵀ` and `a_k = yᵀPV_kPy`, the REML forms are

  ```text
  H_kl      = tr(P V_kl) − tr(P V_k P V_l) + (ν/r²)·(2·yᵀPV_kPV_lPy − yᵀPV_klPy) − (ν/r⁴)·a_k·a_l
  ∂C_p/∂θ_k = −(a_k/ν)·Φ + σ̂²·ΦX̃ᵀV⁻¹V_kV⁻¹X̃Φ
  ```

  and under ML `V⁻¹` takes the place of `P` in the two trace terms. `V` is
  quadratic in θ, so `V_kl ≠ 0`. This is the observed Hessian, the one
  lmerTest's numerical Hessian estimates. No `n × n` matrix is formed: every
  product moves into the random-effect space (`S = ZᵀV⁻¹Z`, `F = ZᵀV⁻¹X̃`,
  `w = ZᵀPy`). The terms with `S` between two `D_k` become sums over the
  pairs of levels that `S` couples, and the rest sums over single levels
  (the formulas are in the header of `src/lmm/satterthwaite_exact.rs`).
  Without a crossed factor `S` is block-diagonal by family (a primary level
  and its nested children), so the pass is one walk over the families. Per
  family it forms `S_ff = Z_fᵀV_f⁻¹Z_f` and `Z_fᵀV_f⁻¹[X̃ r]`, with the
  residual `r = y − X̃β̂` contracted before any product with θ, from the
  factors that layout's own deviance reads. On the Gram kernels these come
  from Woodbury (Henderson & Searle 1981) on the family's Gram statistics,
  with its factor `L_f` rebuilt at θ̂ as the conditional-mode recovery
  rebuilds it, also on the collapse and the per-group shapes. On the QR kernel
  they come from the level triangles with no subtraction
  (`QrKernel::family_inputs`). A crossed tail of `e` columns adds the
  Woodbury correction `S = S⁰ − U·T_c⁻¹·Uᵀ`, `S⁰` the same product with the
  families' covariance alone and `T_c` the crossed tail the kernels already
  factor. The blocks of `S` a family reads (its own block, its rows against
  every crossed column, and the crossed block) are formed whole, and two
  different families couple only through the low-rank remainder, which pairs
  every two crossed columns through `T_c⁻¹`. Splitting the crossed block the
  same way would cancel by about `T_c²`, large for a crossed factor with many
  rows per level. The remainder needs `T_c⁻¹` in full, which a sparse
  factor's pattern does not give, so the pass holds `6 + n` dense `e × e`
  buffers (`n` the free coordinates, 2 MB each at `e = 500`) and costs
  `O(n·e³)`; that is the reason for the width. The pass is one deviance
  evaluation at θ̂ and the walk, with no step, so its df depend on no step
  factor and scale exactly with a rescale.
- **Value route** (a crossed tail wider than `EXACT_TAIL_MAX`; also the
  in-crate reference the exact pass is checked against). `H_p` comes from
  central finite differences of the same `f64` profiled deviance the search
  minimized (`LmmKernel::deviance`), and `∂C_p/∂θ_k` from central
  differences of `C_p` at the axis points. The stencil is the axis pairs
  `θ̃ ± h_k e_k` plus, for each pair of coordinates, the two points
  `θ̃ ± (h_i e_i + h_j e_j)` (numDeriv's `genD` pairing without its Richardson
  ladder): `n² + n + 1` deviances for `n` free coordinates, `θ̂` included,
  re-evaluated at the start so the pass never depends on what an earlier call
  left in the kernel. Each free coordinate's step is `h_k = ETA·m_b`, with
  `m_b` the largest `|θ̃|` over the free coordinates of the coordinate's
  covariance block (`vech(Λ_g)`); with no absolute floor the steps scale with
  θ̃, so a rescale retry leaves the df unchanged
  ([Precision retries](#precision-retries-the-qr-kernel-and-the-rescale)). The step factor is `ETA = 3e-4`, set by the step sweep (`step_sweep_is_flat_at_eta`): over the steps 3e-5, 1e-4, 3e-4 and 1e-3 the df is flattest between 3e-4 and 1e-3 (largest change 1.9e-5), while the deviance's round-off from the random effects moves it by up to 6.6e-5 between 1e-4 and 3e-4 and 1.3e-3 between 3e-5 and 1e-4. The
  stencil evaluates on the response shifted by the fit's own fitted fixed
  part (`y − X̃β̂`, exact algebra on the sufficient statistics): the profiled
  deviance does not depend on the shift, but its round-off does, because each
  evaluation reads `r²` off a downdate of `y′y`, and the second differences
  divide that round-off by `h²`. The statistics are restored bit for bit
  afterwards. Steps across zero are interior evaluations: the box is
  symmetric ([Covariance parameterization](#covariance-parameterization-θ-cholesky))
  and the deviance is even in each Λ column. A step past `THETA_HI` is
  evaluated as is. On a block whose θ̂ is small next to its group size the
  deviance's rounding swamps the curvature at this step, and the df come out
  too large (53 instead of the exact 29 on the one-way design of
  `small_theta_df_match_the_closed_form`); the exact pass has no such error.

**What the pass evaluates.** `C_p` is `C̃ = σ̂²(L̃_XX L̃_XXᵀ)⁻¹`, formed from
the augmented factor and `σ̂²` the kernel's evaluation left, in the kernel's
coordinates, and mapped once to the caller's columns (`C = M·C̃·Mᵀ`, `M` the
standardization times the inverse of the orthogonalization factor `U`); the
exact `∂C_p/∂θ_k` is mapped the same way, and the pass never maps the factor
in place. No prior-weight factor enters `C`: the kernel's `σ̂²` and its
`(L̃_XX L̃_XXᵀ)⁻¹` carry the weight scale in opposite directions. The pass
reads θ̂ from `LmmWorkspace::theta` and never writes it, like the curvature
hint, so the two run in either order.

**Boundary fits and the note.** The deviance and `C_p` depend on Λ only
through `ΛΛᵀ`, so both are even in each Λ column. At a column that is exactly
zero in θ̂ (a pinned component after
[the canonical Λ](#canonical-λ-after-the-pin)), the gradient on that column's
coordinates and every mixed second derivative between them and the rest
vanish, so the pass drops those coordinates, leaving `gᵀH⁺g` unchanged; their
own curvature block can be singular, which is the second reason to drop them.
The test is on the value of the column, not on the pinned bit. The θ entries
a grouping's terms hold at zero (between two terms, as in `(x || g)`, and the
intercept column of a block without a random intercept) are not coordinates
at all: `free_coordinates_into` leaves them out, so the pass never differentiates in them.
The remaining
`H_p` is scaled to a unit diagonal, `D^−½·H_p·D^−½` with `D` its diagonal,
and inverted by an eigendecomposition that keeps only eigenvalues above
`1e-8·λ_max`, counts those below `−1e-8·λ_max` as negative and the rest as
dropped; the inverse is mapped back by `D^−½`. When a diagonal entry is not
positive and finite, `H_p` is inverted unscaled. lmerTest cuts its unscaled
`(θ, σ)` Hessian at an absolute `1e-8`. The two cuts differ only where a
coordinate's scale alone puts an eigenvalue below the threshold. Measured
(2026-11-21) on the ports' fixture `_PARITY_*` (`glmm-py/tests/test_warnings.py`;
`H_p` eigenvalue ratio 9e-14 under REML, scaled eigenvalues `1 ± 4e-10`),
the slope's df are 11.75 (38, which is ν, under the unscaled cut; 12.8 over
1000 simulated replicates) and `satterthwaite_curvature` is not raised. On
no Gaussian mixed cell of the `--fast` grid do the two cuts differ (measured
2026-11-18). On a block wider
than `MAX_PRIMARY_Q`, which the canonical form skips, a pinned diagonal can
sit above a live entry; the flat rotation direction there is a zero
eigenvalue that the pseudo-inverse removes. The pass raises
`Note::SatterthwaiteCurvature { dropped, negative, converged, nonfinite }`
when a direction was dropped or negative, when the endpoint did not converge
(a `MaxFunReached` endpoint, where the df are computed at the last point), and
when the pass failed. It fails for the whole fit when the deviance, a
family factor or `C` at θ̂ is not finite (on the value route, a deviance or
`C` on the stencil), when the eigendecomposition fails, or when the fit
has no finite endpoint at all (no pass runs then): every `coef_df` is NaN,
`nonfinite` is set, and the contrasts return `NoDfReason::Failed`. The ports
then test with z and give normal intervals (`df_method = "failed"`).

**Contrasts.** `contrast_t(l)` and `contrast_f(l, rows)` take `l` over all
`p` caller columns (row-major for `L`) and read only the state: no data, no
refit. `contrast_t` returns lmerTest's `contest1D`: the estimate, its SE, t,
`df = 2v²/(gᵀ·A_eff·g)` and the two-sided p. For `e_j` this equals
`coef_df[j]` to rounding (the latter is the pass's own form, capped at ν).
`contrast_f` is `contestMD`: one row gives `F = t²`; otherwise
`L·C·Lᵀ = P·D·Pᵀ`, the rank `q` counts the eigenvalues above
`√ε_mach·d₁`, `F = Σ_m (PᵀLβ̂)_m²/d_m/q`, each retained direction has its own
`ν_m`, and the denominator df follows `get_Fstat_ddf`: one ν gives ν, equal
ν (within `1e-8`) give their mean, any `ν_m ≤ 2` gives 2, otherwise
`2E/(E − q)` with `E = Σ ν_m/(ν_m − 2)`. A rank below the row count adds
`ContrastNote::RankDeficientL`. The denominator df depends on the basis of
`L`, not only on its row space, so an F row matches lmerTest only on
lmerTest's own hypothesis matrix. On a rank-deficient fit the state covers
the retained columns: a contrast with a non-zero entry on an aliased column
gives NaN fields and `ContrastNote::AliasedColumn` (estimability is not
tested). Where there is no df the methods return `ContrastError::NoDf` with
the reason (`NotGaussianMixed`, `Disabled`, `StateMissing` for a Gaussian LMM
`Fit` the loop tier's `FitView::into_fit` built, REML or ML, `Failed`), never a z test.

**Other families.** OLS and the Gamma and inverse-Gaussian GLMs with φ
estimated carry a residual-only record: the full `C` and `ν = n − P`, no
variance parameters, so every `coef_df` is `n − P`, `contrast_t` is the
classical t and `contrast_f` the classical F, whatever
`FitOptions::satterthwaite` says. A dispersion held through
`FitOptions::dispersion` keeps z, as `summary.glm(dispersion = )` does.
Binomial, Poisson, negative binomial and every GLMM have no df.

**Intervals.** The ports' `confint` (R `confint()`, Python `Fit.confint()`)
call one Rust function, `orchestrate::confint`: `β̂_j ± q·se_j`, with `q` the
Student t quantile on `coef_df[j]` where that df is finite and positive and
NaN where the df was lost under `residual`, `satterthwaite`,
`bell_mccaffrey` or `pustejovsky_tipton`, and the normal quantile under
`none`, `disabled` or `failed`, taken at `(1 − level)/2` and its complement as `confint.lm` takes them.

**Code**: `pass`, `pass_targets`, `collect_into`, `exact_into`, `stencil`,
`assemble`, `ETA` (`src/lmm/satterthwaite.rs`); `exact_terms`, `walk`,
`EXACT_TAIL_MAX` (`src/lmm/satterthwaite_exact.rs`); `contest_1d`, `contest_md`, `fstat_ddf`
(`src/inference/contest.rs`); `Fit::contrast_t`, `Fit::contrast_f`
(`src/inference/contrast.rs`); `attach_satterthwaite`, `satterthwaite`
(`src/fit/core.rs`); `confint` (`src/orchestrate/stored.rs`). **Convention**:
lmerTest 3.2-1's `summary()`, `contest()` and `anova()` df; its Hessian is
numDeriv's Richardson extrapolation on `(θ, σ)`, the crate's the exact
observed Hessian on the profiled θ̃ (a single-step central stencil above the
tail width). **Validation**: the contest layer
reproduces lmerTest's frozen `contest1D`, `contestMD` and `get_Fstat_ddf`
outputs from its own frozen inputs (`src/inference/contest_tests.rs`); the
pass at lme4's θ̂ is checked against lmerTest's df on every frozen fixture,
REML and `REML = FALSE` alike, on the exact pass and on the value route,
within a band of lmerTest's own finite-difference spread (the value route's
band adds its own step error), and
on the three boundary fixtures the directions it drops are checked against
lmerTest's (`gate1_at_lme4_theta`, `--features oracle-tests`); the df and
the interval bounds at the crate's own θ̂ are gated end to end in
`tests/inference_oracle.rs`, registry-backed like the SEs, which also gates
each ML fixture's deviance against lmerTest's hard. The exact pass gives
the closed forms of balanced designs: `K − 1` on a one-way design
(`balanced_one_way_intercept_df_is_k_minus_one`), the small-θ̂ one-way and
random-slope designs within 1e-9 at the closed-form θ̂
(`small_theta_df_match_the_closed_form`), and the classical Satterthwaite df
of a two-way crossed design on both kernels
(`two_way_crossed_df_match_the_closed_form`). It agrees with the value route
on the same fit under both criteria within the value route's band
(`exact_pass_agrees_with_value_route`); the dense and sparse kernels agree,
and so do the QR and Gram kernels, to round-off
(`dense_and_sparse_kernels_agree`, `qr_pass_df_match_the_gram_pass`); the
width holds at its edge (`exact_pass_stops_at_the_tail_width`); and the step
sweep pins `ETA` (`step_sweep_is_flat_at_eta`). On the 26 frozen
`REML = FALSE` references (lmerTest 3.2-1) the ML rows sit inside the REML
bands, with no registered exception: at lme4's θ̂ the exact pass's df come
closest to their band at 0.63 of it (relative 2.28e-6; the largest relative
gap is 3.50e-6), end to end the df agree to 3.5e-4 (band 1e-3) and the
interval bounds to 4.0e-5 of the width, the per-term F denominator df to
2.5e-5, and a pinned fit (`Dyestuff2`, `REML = FALSE`) gets `df = ν = N`
exactly. On
the accuracy grid the `lmerTest` engine fits every Gaussian mixed cell and its
ML twin, and `compare.R` gates `coef_df` against it. Every band is in
`validation/grid/tol.R`.

## Profile-likelihood intervals

`Fit::profile_intervals` gives lme4's `confint(method = "profile")`: for each
random-effect SD and correlation, the residual SD σ and each coefficient, the
parameter is held at points on each side of its estimate, the rest are
re-optimized, and a bound is a root of `ζ(v) = ±z`, with
`ζ(v) = sign(v − v̂)·√max(0, dev(v) − dev̂)` and `z = Φ⁻¹((1 + level)/2)`.
The ports call it through `orchestrate::profile_intervals` (R
`confint(method = "profile")`, Python `Fit.profile_confint`).

**The ML refit.** Every profile is of the ML deviance. The model is refitted by
ML from a cold start (`fit_keep_workspace`, `src/fit/mod.rs`: the
`fit` path with `FitOptions { reml: Some(false), satterthwaite: false,
condvar: false, .. }`), so an ML fit made by `fit` is reproduced exactly and a
REML fit is replaced by its ML twin, as lme4's profile does (`refitML`). The
workspace survives the refit: its LMM kernel, factor and warm solver serve
every held search. Only differences of the deviance enter `ζ`, so every
θ-independent term the kernel's deviance leaves out (`N(1 + ln 2π)`,
`−Σ log wᵢ`) cancels, and `dev` below is the kernel's ML deviance
(`dev(θ) = log|V| + N·ln σ̂²`, [above](#profiled-reml-and-ml-objectives)).

**Variance parameters.** The coordinates are lme4's: per random-effect block, in θ order, the column-major `vech` entries that are not structural zeros (an SD on the diagonal, a correlation below it), then σ, all in the caller's units. A vector `v` maps to the kernel's θ̃ through the relative covariance (the held row's own block; the other blocks are copied as θ̃, see the held searches below). With `s` the prior-weight scale ([prior weights](#profiled-reml-and-ml-objectives)) and `c` the response scale the kernel runs under, the kernel's residual variance is `σ_int² = σ²/(s·c²)`. Each block's `Σ = D·R·D` (`D` the SDs, `R` the correlations) is divided by `σ²/s` (the `c²` cancels), moved onto the fitted design (`Σ̃ = M⁻¹·Σ·M⁻ᵀ`, `M` the map `src/lmm/re_map.rs` calls `N`) and factored there by `semidef_lower_chol` with the trace floor. On the fitted design the columns are commensurate; in the caller's units a slope column's scale or centering shift can put a diagonal below the floor and cut a real direction. A factor that does not reproduce `Σ̃` to `1e-8·tr` means `R` is not positive semidefinite, and the point's deviance is `+∞`. The factor, packed, is θ̃, structural entries zeroed. One kernel evaluation at that θ̃ gives `dev_p = dev(θ̃)` with σ profiled and `σ̂² = r²/N`. The ML deviance at the given σ is

```
dev(v) = log|V| + N·ln σ_int² + r²/σ_int² − N
       = dev_p + N·(ln(σ_int²/σ̂²) + σ̂²/σ_int² − 1)
```

using `r² = N·σ̂²`; at `σ_int = σ̂` it is `dev_p`, the kernel's ML deviance
without lme4's constant `N(1 + ln 2π)`. Holding coordinate `k` at a value, every
block but `k`'s own is searched as θ̃ in the fit's box, as a coefficient's search
moves θ̃ (σ's search moves every block so): with σ fixed any θ̃ is a valid
covariance `σ²Λ̃Λ̃ᵀ`, so the held value constrains only its own block, and on the
fitted design a slope column far from zero does not push an intercept SD up
and a correlation towards ±1, as it does on lme4's scale. The rest of `k`'s own
block and σ, where holding an SD or a correlation is a nonlinear constraint on
θ̃, are searched by BOBYQA in scaled units `u = v/c`: `c` is the estimate for a positive
SD and for σ, `σ̂` for an SD estimated at 0, and 1 for a correlation. The box
is `[−1, 1]` on a correlation, `[1/THETA_HI, THETA_HI]` on σ, and on an SD
`[0, THETA_HI·max(1, σ̂_int/(s_c·c))]`, at least the fit's own box for that SD
(`s_c` the standardization scale of the SD's column, 1 on an intercept), so a
small SD the fit did not pin can still grow while another parameter is held.

**Coefficients.** At a fixed θ̃ the penalized residual sum of squares is
`r²(β) = r² + (β − β̂)ᵀA(β − β̂)`, so its minimum over the other coefficients
with `β_j = b` is `r² + (b − β̂_j)²/(A⁻¹)_jj`. Profiled over σ,

```
dev_j(θ̃, b) = dev_p + N·ln(1 + (b − β̂_j)²/(N·Var_j)),    Var_j = σ̂²·(A⁻¹)_jj
```

`β̂_j` and `Var_j` come off the unmapped factor of the evaluation, as the
Satterthwaite pass reads `C`: row `j` of `M = B·U⁻¹` (`caller_map_into`; `B`
maps the standardized coefficients back to the caller's, `U` is the
[orthogonalization](#fixed-effect-orthogonalization)'s) gives
`β̂_j = M_j·β̃`, with β̃ from the backward solve on `X̃`, and
`Var_j = σ̂²·‖L̃⁻¹M_jᵀ‖²`. The held minimization runs over θ̃ in the fit's box
`[−THETA_HI, THETA_HI]`, structural entries held at 0. A coefficient so needs
no refit with its column dropped and `x_j·b` in the offset, lme4's route,
which the kernel could not run on an intercept-only model (it refuses `p == 0`).

Both held searches run `bobyqa_minimize` with the workspace's own schedule and
warm radius (`warm_bobyqa`), on as many coordinates as the fit's free θ (one
variance coordinate is held, and σ takes its place), so the workspace's warm
solver serves both. The fit's θ̂ is never written.

**Root search.** A side with a finite limit (0 below an SD, ±1 on a
correlation) evaluates the limit first: an estimate on the limit, or
`|ζ(limit)| ≤ z`, gives the limit as the bound, a one-sided interval that keeps
the two-sided cutoff, as lme4. Otherwise the bound lies between the estimate and
the limit. A side with no finite limit expands until `|ζ| ≥ z`: a coefficient
by `β̂_j ± z·se_j·2^k` (`se_j` the ML refit's Wald SE), σ and a positive SD's
upper side by `ln v = ln v̂ ± (z/√(2m))·2^k` (`m = N` for σ, the grouping's
level count for an SD), and an SD estimated at 0 by `v = σ̂·2^(k−3)`, at most
`MAX_EXPAND = 30` steps. Brent's method then finds `|ζ| − z = 0` to
`ZETA_TOL = 1e-6`, at most `MAX_ROOT_EVALS = 60` evaluations a side. Each held
search starts from the argmin of the farthest point on that side with
`|ζ| < z` (the first from the estimate), so an argmin on a boundary past the
bound never becomes a start. Walking out can follow a local minimum of the
held problem away from the global one, so once the path has moved, each point
also runs a held search from the estimate and keeps the lower minimum (a
search that did not converge never wins); this roughly doubles the held
searches of such a side (`path`, `src/inference/profile.rs`). A side that never brackets, a held search that
does not converge, a `|ζ|` that falls by more than `ZETA_TOL` from one
expansion step to the next, or a Brent search that does not reach `ZETA_TOL`
gives NaN, and the row's `lower_note` or `upper_note` names the cause as a
`ProfileNote`: `NoBracket`, `HeldSearchFailed`, `ZetaFell` or `RootNotFound`
(`bound` and `root`, `src/inference/profile.rs`). A side with a bound has no
note. A held deviance below the fit's by more
than `BETTER_OPTIMUM_TOL = 1e-6` is `ProfileError::BetterOptimum`, as lme4
stops on "profiling detected new, lower deviance"; a smaller drop reads as
`ζ = 0`. A correlation next to an SD estimated at 0 is not identified: its row
is NaN on both sides with no note, and it stays a free coordinate of the
other searches.

**Refusals.** Before any work: `level` outside `(0, 1)` and a `which` naming a
parameter the model does not have (`FitError::OptionValue`); a model without
random effects, a family other than Gaussian, or an aliased fixed-effect
column (`FitError::Unsupported`); a fit whose weight power was estimated or
fixed at a value other than 1 (`FitError::Unsupported`, `weight_power_refusal`:
the profiles refit on the weights as given, another model); a survey-weighted fit, or `data` with survey weights (`FitError::Unsupported`, `survey::PSEUDO_LIKELIHOOD`: a pseudo-likelihood has no profile); `data` with
another `n` or `p` than the fit, or `spec` with another set of random-effect
blocks (`FitError::Shape`). An ML refit that does not converge is
`ProfileError::NotConverged`. The GLMM path has no closed form for β and σ
at θ and is not profiled.

**Code**: `Fit::profile_intervals`, `weight_power_refusal`, `profile_on`, `profile_params`, `bound`,
`root`, `path` (`src/inference/profile.rs`); `ProfileKernel`, `hold_var`,
`hold_beta`, `var_dev`, `beta_dev`, `theta_into` (`src/lmm/profile.rs`);
`caller_map_into` (`src/lmm/satterthwaite.rs`); `semidef_lower_chol`,
`LmmGroupings::block_std` (`src/lmm/re_map.rs`); `fit_keep_workspace`
(`src/fit/mod.rs`); `FitWorkspace::profile_kernel` (`src/fit/core.rs`); `profile_intervals`, `profile_names`
(`src/orchestrate/stored.rs`). **Convention**: lme4 2.0-6's
`confint(method = "profile")` with `signames = FALSE` names; its cutoff, its
ML refit of a REML fit, and its one-sided intervals at a limit; not its ζ
spline. **Validation**: four frozen lme4 references (sleepstudy, Penicillin,
Dyestuff2 with an SD estimated at 0, a weighted random-slope model) gate every
bound to `1e-3` of lme4's interval width, a lme4 bound of exactly 0 to exactly
0, and the ML refit's deviance hard against lme4's (`tests/inference_oracle.rs`,
`profile_ci_rel` in `validation/grid/tol.R`). Measured: at most `2.8e-5` of the
width on sleepstudy, Penicillin and the weighted model; `2.7e-4` on
Dyestuff2's intercept, lme4's spline error, since direct ML refits agree with
glmm there to `1.4e-8` of the width and a finer lme4 profile
(`delta.cutoff = 1/32`) to about `1.6e-6`. On the weighted model
lme4 2.0-6 mis-profiles the slope, so its coefficient rows are lme4 ML refits
with the coefficient in the offset. In-crate tests cover the weighted scale
round trip, an SD held at 0 on a centered-slope block, a correlation at its
limit, the sparse kernel and a correlation next to an SD at 0
(`src/lmm/profile_tests.rs`, `src/inference/profile_tests.rs`).

## Exact RLRT for one random intercept

A Gaussian LMM whose only random term is one random intercept `(1 | g)` can be
tested against the OLS model with the same fixed part by the restricted
likelihood ratio test (RLRT) under its exact finite-sample null, simulated
from the spectral representation of Crainiceanu & Ruppert (2004). The null
hypothesis is `λ = σ_b²/σ² = 0`, where `σ_b²` is the between-level variance and
`σ²` the residual one; in this page's parameterization `λ = θ²`. Nothing is
refitted: the test reads the design summary the `(1 | g)` fit keeps and two
REML log-likelihoods, and it reads no `Fit`, no `x` and no `y`. Every item is
crate-internal; the entry point is `exact_rlrt` (`src/inference/rlrt.rs`).
Users reach it through the comparison calls, which take `nsim` and `seed`
(see [`hypothesis-tests.md`](hypothesis-tests.md)).

**The representation.** Let `n` be the row count, `p` the retained
fixed-effect column count (the Notation's `N` and `P`, with `p` counted after
aliased columns are dropped), `P₀ = I − X(XᵀX)⁻¹Xᵀ` the residual projection of
the fixed part, `Z` the `n × K` level indicators, and `μ_1 ≥ … ≥ μ_k > 0` the
nonzero eigenvalues of `ZᵀP₀Z`. Under the null, the RLRT has the distribution
of

```text
T = sup over λ ≥ 0 of  f(λ) = (n − p)·log1p(N(λ)/D(λ)) − Σ_s log1p(λ·μ_s)

N(λ) = Σ_s  λμ_s/(1 + λμ_s) · χ_s
D(λ) = Σ_s  χ_s/(1 + λμ_s)  +  χ_tail
```

with `s = 1..k`, the `χ_s` independent `χ²₁` and `χ_tail` an independent `χ²`
on `n − p − k` degrees of freedom (Crainiceanu & Ruppert 2004, the RLRT
representation that follows Theorem 1). The response does not enter: the
null depends on the design alone, through `n − p` and `μ`. `GridTables::at`
evaluates `f` at one grid point from three precomputed tables,
`fN[i][s] = λ_iμ_s/(1 + λ_iμ_s)`, `fD[i][s] = 1/(1 + λ_iμ_s)` and
`SL[i] = Σ_s log1p(λ_iμ_s)` (`GridTables::new`), so a draw costs two dot
products and one `log1p` per grid point.

**The design summary a fit keeps.** A fit has `Fit::design_summary` (a
crate-internal field, `src/fit/mod.rs`, struct `DesignSummary`) exactly when
the fit is a Gaussian LMM whose only random term is one random intercept, with
no prior weights and at least one fixed-effect column. An offset is allowed,
and a `(1 | a:b)` interaction grouping is one grouping. The summary is there
whatever the criterion (REML or ML) and whether or not the fit converged,
since it depends on the design alone. `lmm_view_to_fit` (`src/fit/lmm.rs`)
copies it out of the dense accumulator (`design_summary` there), which such a
fit always uses, so no fit computes anything extra for it. Its three flat
arrays, on the design the fit ran on (aliased columns dropped, so `p` is the
retained count, and in the orthogonalized basis `X̃` of
[Fixed-effect orthogonalization](#fixed-effect-orthogonalization)):

- `counts`, length `K` (the highest level id with rows, plus one): the row
  count of each level, 0 for a level id with no rows;
- `s`, length `p·K`, `X̃ᵀZ` column-major: `s[a·p + j]` is the sum of column `j`
  of `X̃` over the rows of level `a`;
- `c`, length `p·p`, `X̃ᵀX̃` column-major with both triangles filled.

**`μ` without `Z`** (`rlrt_design`). With `ZᵀZ = diag(counts)`,

```text
ZᵀP₀Z = ZᵀZ − ZᵀX(XᵀX)⁻¹XᵀZ = diag(counts) − sᵀc⁻¹s
```

`P₀` depends on `X` only through its column space, and `X̃ = X·B·U⁻¹` (`B` the
column standardization, `U` the fixed-effect factor, both invertible) spans
the same space, so the summary's `s` and `c` give the same matrix as the
caller's `XᵀZ` and `XᵀX`. `rlrt_design` takes `n = Σ counts` (row counts, as
there are no weights) and `p` from the size of `c`, then:

1. factors `c = LLᵀ` (`SeqLlt`) and solves `G = L⁻¹s` over the levels with
   rows only (an empty level adds a zero row and column, hence only a zero
   eigenvalue);
2. forms `M = diag(counts) − GᵀG` (`K' × K'` over the `K'` non-empty levels)
   and its eigenvalues (`sym_eigen`, `src/inference/evd.rs`);
3. clamps negative round-off to 0, sorts descending, divides by the largest,
   and drops every value below `MU_ZERO_REL = 1e-10`. The result is
   `RlrtDesign { mu, n_minus_p, tail_df }`: `mu[0] = 1`, `k = mu.len()`,
   `n_minus_p = n − p` and `tail_df = n − p − k`.

The division is free because `T` is invariant to a common rescaling of `μ`
(`λ` absorbs it), and the grid below is in units of `1/μ_max`. The drop is
exact: a zero `μ_s` adds its `χ_s` to `D` and nothing to `N` or to the log
term, so it merges into the tail, which is why the tail has `n − p − k`
degrees of freedom. Zero eigenvalues are structural: with an intercept in
`X`, one for the intercept and one per group-level covariate. The work is
`K·p` numbers in and a `K' × K'` eigendecomposition, in place of an `n × K`
design.

**The θ = 0 value.** At `θ = 0` the REML criterion of the `(1 | g)` model is
that of the OLS model with the same `X`. An OLS fit made with
`FitOptions::reml = Some(true)` reports that value as `Fit::loglik`
(`ols_view_to_fit`, `src/fit/ols.rs`; see
[OLS](algorithms.md#ordinary-least-squares-ols)): the profiled REML deviance,
on the caller's `X`

```text
d = ln|XᵀX| + (n − p)·ln(RSS/(n − p))
```

(the code takes `ln|XᵀX|` from the OLS fit's Cholesky factor of the
standardized Gram plus the standardization shift, the same number), put
through the LMM's own `lmm_loglik(d, ν) = −½·(d + ν·(1 + ln 2π))` with
`ν = n − p`. So it sits on the scale of the `(1 | g)` fit's `Fit::loglik` and
the constants cancel in the difference. An exact OLS fit (`RSS = 0`) reports
`+∞`.

**The observed statistic** (`lr_statistic` in `src/inference/lr.rs`, the
comparison's statistic, which `exact_rlrt` takes as given). Here it takes
`loglik_full`, the REML `Fit::loglik` of the `(1 | g)` fit, as the larger
model's; `loglik_reduced`, the θ = 0 value above, as the smaller model's; and
`pinned`, whether the `(1 | g)` fit's variance is exactly zero (`compare`
reads it from the fit's variance; see
[Boundary handling](#boundary-handling-pin_theta)). The rules, in the order
the code applies them:

| case | statistic |
|---|---|
| `loglik_full` or `loglik_reduced` is NaN or `−∞` (a fit that failed or collapsed) | NaN, pinned or not |
| `pinned` | `0.0`, by rule |
| otherwise | `t = 2·(loglik_full − loglik_reduced)`; `t` if `t > 0` or NaN, else `0.0`: so `+∞` when only `loglik_full` is `+∞`, `0.0` when only `loglik_reduced` is |

A NaN or `−∞` log-likelihood on either side gives NaN, never `0.0`, whether
or not the fit is pinned. On a pinned fit the statistic is otherwise `0.0`,
whatever the two log-likelihoods are (`+∞` included): the two agree to
round-off, and the sign of that round-off must not decide a test whose null
has an atom at 0. The floor at `0.0`: a search that ended at a lower
log-likelihood than at `θ = 0` still tests as 0, and so does a finite
`loglik_full` against `loglik_reduced = +∞` (an exact OLS fit). The mirror,
`loglik_full = +∞` against a finite `loglik_reduced`, gives `+∞` and so
`p = 1/(nsim + 1)`, but no `(1 | g)` fit reports `+∞`: `lmm_loglik` maps a
non-finite deviance to NaN. On an exact fit (`y` in the column space of `X`)
the OLS fit reports `+∞` and the `(1 | g)` fit's deviance is non-finite, so
the pair tests as NaN (`statistic_rules` checks this on a constant `y`); a
pair where only the OLS residual is exactly 0 would test as 0.

**The λ grid** (`LAMBDA_GRID`). `λ = 0`, then `exp` of 199 points equally
spaced on `[−10, 8]`, 200 points in all, in units of `1/μ_max`. These are
RLRsim 3.1-9's `make.lambdagrid` defaults (Scheipl, Greven & Küchenhoff 2008),
`c(0, exp(seq(-10, 8, length = 199)))`, built with R's `seq` arithmetic:
grid index 0 is 0, and grid index `j ≥ 1` holds `exp(−10 + (j − 1)·(18/198))`,
with the exponents at `j = 1` and `j = 199` exactly −10 and 8, so the grid
matches RLRsim's to `exp`'s rounding. One draw's `T` is the global maximum of
`f` over the 200 grid points, never a walk that stops at the first decrease,
and ties keep the first index (`max_on_grid`). There is no refinement between
grid points.

**The atom at zero.** At `λ = 0`, `N = 0` and `SL[0] = 0`, so `f(0) = +0.0`
exactly whenever `D > 0`, and every `T` is at least `+0.0`. A draw whose
maximum sits at index 0 is an exact zero of the null, and any other draw is
positive; `rlrt_null` keeps the positive draws sorted (`draws_pos`) and the
draw count `nsim`; the other `nsim − draws_pos.len()` are the null's mass at
zero. `D > 0` always holds: each `χ_s`
is a squared normal, and `commonstats`' `Normal` takes the normal quantile at
`(w + 0.5)/2³²` for a 32-bit word `w`, which is never exactly 1/2, so
`|z| ≥ 2.9e-10` and `χ_s > 0`; and a design has `k ≥ 1`. A draw whose
maximum is at the last grid point is an edge hit, where the supremum may lie
beyond the grid.

**The p-value** (`RlrtNull::p_value`, after Phipson & Smyth 2010). For an
observed `t > 0` against `nsim` draws `T_b`,

```text
p = (1 + #{b : T_b ≥ t}) / (nsim + 1)
```

never below `1/(nsim + 1)`. For `t = 0` the p-value is exactly 1, since the
atom holds every draw at least the observed value; `exact_rlrt` then makes no
draws at all and reports `nsim = 0`, so no caller prints a draw count that
was never made. A NaN statistic gives a NaN p-value, also with no draws, and
a positive one against `nsim = 0` (a caller error) gives NaN.

**The draws and the stream tag** (`null_draws`). `RlrtConfig` carries `nsim`
and `seed`, both chosen by the caller (`rlrt.rs` keeps no default and no RNG
state), and `parallel_inner`. Draw `b` (`b = 0, …, nsim − 1`) reads only its
own stream, `CommonStatsRng::new_tagged(seed, b, STREAM_TAG_RLRT)` from
`commonstats` (the tag is `0x524C_5254_4E55_4C4C`, ASCII `RLRTNULL`):

1. one standard normal per `μ_s`, in the descending-`μ` order of
   `RlrtDesign::mu`, each squared to `χ_s` (`commonstats`' `Normal` takes the
   normal quantile of one 32-bit word `w`, at `(w + 0.5)/2³²`);
2. then, when `tail_df > 0`, one `χ²` on `tail_df` degrees of freedom
   (`ChiSquared`, a Gamma draw by Marsaglia and Tsang's method, which takes a
   variable number of words); when `tail_df = 0` the tail is `0.0` and no
   word is drawn.

So a draw is a pure function of `(seed, b)` and the design: the first `B`
draws of a longer run are the same values, and the draws run in fixed chunks
of `NULL_CHUNK = 1024`, each writing its own slice of the output, so
`parallel_inner` (live only in a `parallel` build on a non-`wasm32` target)
is bitwise the serial loop. Of the result (`RlrtResult`), a caller reads
`statistic`, `p_value`, `nsim` (the draws made) and `seed`.

**The envelope and the refusals.** `exact_rlrt` checks neither the criterion
nor convergence, nor that the two fits share their data: its caller passes
the summary and REML `Fit::loglik` of a converged `(1 | g)` fit and the
`Fit::loglik` of the OLS fit with the same `X`, `y` and offset made with
`reml = Some(true)`. A fit with no summary (weights, another random term, a
non-Gaussian family, no fixed-effect column) is outside the envelope before
the core is called. Before the core, the comparison refuses `K' > 100`
(`K'` the levels with rows, `RLRT_MAX_LEVELS`) with `TooManyLevels`, so that
reason wins over the ones below: a design with more than 100 levels with
rows that `rlrt_design` would also refuse reports `TooManyLevels`. From the
summary, `rlrt_design` refuses with an
`RlrtRefusal` (never a panic), in this order, and the caller falls back to
another reference and reports `RlrtRefusal::reason`:

| refusal | when |
|---|---|
| `MalformedSummary` | sizes that disagree, a non-finite entry, or a count that is not a non-negative whole number |
| `NoResidualDf` | `n − p < 1` |
| `MalformedSummary` | the Cholesky factorization refuses `c` |
| `Eigen` | the eigendecomposition of `M` fails |
| `NoGroupVariation` | the largest eigenvalue is at most `MU_ZERO_REL` times the largest count: the fixed effects absorb the grouping factor (`M ⪯ diag(counts)`, so `M` is zero up to round-off) |
| `MalformedSummary` | more nonzero `μ` than `n − p` (`rank(ZᵀP₀Z) ≤ n − p` on every real design) |

A refusal comes before the statistic is read, so a pinned fit on a design the
test cannot handle is still refused.

Why the comparison caps `K'`: the exact null approaches the 50:50 mixture as
`K'` grows, while its cost grows with `K'`. In RLRsim's simulated nulls of
the frozen references (10⁵ draws each), the mass at zero is 0.563 at `K = 6`
(`rlrt_dyestuff`), 0.525 at 45 (`rlrt_cake`) and 0.501 at 1000
(`rlrt_large_k`), and the upper 5% point is 2.31, 2.51 and 2.71, against the
mixture's 0.5 and 2.71. The cost is a `K' × K'` eigendecomposition, `8K'²`
bytes of `M`, and per draw a grid sweep over up to `K'` eigenvalues. The cap
is the comparison's alone: `rlrt_design`, `rlrt_null` and `exact_rlrt` take
any `K`, and the oracle tests run them at `K = 1000`.

**Worked example: Dyestuff.** Thirty rows, `K = 6` batches of five, `X = 1`,
so `p = 1` and `n − p = 29`.

- `μ`. In the caller's basis `XᵀZ = (5, …, 5)` and `XᵀX = 30`, so
  `ZᵀP₀Z = 5·I₆ − (25/30)·11ᵀ`, with eigenvalue 5 five times (the contrasts
  between batches) and 0 once (the constant vector, which the intercept
  absorbs). Normalized and with the zero dropped: `μ = (1, 1, 1, 1, 1)`,
  `k = 5`, `tail_df = 29 − 5 = 24`.
- The observed statistic. The REML log-likelihood of `Yield ~ 1 + (1 | Batch)`
  is −159.827138421129 and that of the OLS fit at `θ = 0` is
  −163.011616077939 (lme4 and R's `logLik(lm, REML = TRUE)`), so
  `t = 2·(−159.827138421129 + 163.011616077939) = 6.368955313620`; the
  crate's own two fits give the same `t` to its printed digits. The fit is
  not pinned, so `t` stands. On this balanced design `T` is an increasing
  function of the one-way ANOVA `F` on 5 and 24 degrees of freedom, so the
  exact p-value is the `F` test's, 4.398e-3 at the observed `F = 4.598`, and
  the null's mass at zero is `P(F ≤ 1) = 0.561`; `exact_rlrt` at
  `seed = 20261015` and `nsim = 10⁵` gives 4.470e-3.
- One draw. At `seed = 20261031`, draw `b = 0` reads five normals
  `1.0859566885495353, 1.3947187453664207, 1.022981022282418,
  0.44803347687547923, 2.171780465147319`, so `χ_s` = their squares
  (1.17930…, 1.94524…, 1.04649…, 0.200734…, 4.71663…), then the tail
  `χ²₂₄ = 23.256923763947288`. On the grid, `f` peaks at index 110,
  `λ = exp(−10 + 109·18/198) = 0.913101`, where `T_0 = 0.932251448882816`.
  On this balanced design the continuous supremum has a closed form,
  `29·ln((24 + 5F)/29) − 5·ln F = 0.933052` at
  `F = (Σ χ_s/5)/(χ_tail/24) = 1.875756`, so the grid maximum sits `8.0e-4`
  below it, the price of taking the supremum on the grid.

The draw values depend on `commonstats`' streams; `determinism`
(`src/inference/rlrt_tests.rs`) pins this draw and the sum of the first
thousand, and a release that moves the streams moves the pins with it.

**Cost.** Per call, from the code: the eigenvalues cost a `p × p` Cholesky,
a `p × K'` triangular solve, the `K' × K'` product `GᵀG` and a `K' × K'`
symmetric eigendecomposition (order `K'³`); `GridTables::new` fills
`2·200·k` table entries and `200·k` `log1p` once per null; each draw costs
`k` normals, at most one `χ²`, and on each of the 200 grid points `2k`
multiply-adds, one division and one `log1p`. No `n`-sized work is done at
all.

**Code**: `rlrt_design`, `LAMBDA_GRID`, `GridTables`,
`max_on_grid`, `null_draws`, `rlrt_null`, `RlrtNull::p_value`, `exact_rlrt`,
`RlrtRefusal` (`src/inference/rlrt.rs`); `lr_statistic` (`src/inference/lr.rs`); `DesignSummary` (`src/fit/mod.rs`);
`design_summary`, `lmm_view_to_fit` (`src/fit/lmm.rs`); `ols_view_to_fit`
(`src/fit/ols.rs`). **Convention**: RLRsim's `exactRLRT` (Scheipl, Greven &
Küchenhoff 2008), with the same normalization and grid, and four
departures: the supremum is the global grid maximum (RLRsim's walk stops at
the first decrease); zero eigenvalues are merged into the tail (RLRsim keeps
them with their own `χ²₁`, the same distribution); the p-value is
`(1 + #{T_b ≥ t})/(nsim + 1)` (RLRsim's is the share of draws above `t`, which
can be 0); and a pinned fit tests as exactly 0 with `p = 1`, where RLRsim
simulates on any positive statistic, round-off included. On Dyestuff2, whose
between-batch variance is estimated at exactly 0, RLRsim's statistic is
`5.68e-14` and its p-value 0.4392 (one minus the null's mass at zero); the
crate gives 0 and 1. **Validation**: the `Z`-free `μ` against the spectrum of
an explicit `ZᵀP₀Z` (`explicit_z_matches_z_free_route`); on balanced designs,
where the RLRT is an increasing function of the one-way ANOVA `F`, the
simulated null against the `F` distribution (`balanced_null_matches_anova_f`)
and Dyestuff's p-value against the `F` test's
(`rlrt_dyestuff_p_matches_anova_f`); and, in the oracle tier
(`src/inference/rlrt_oracle_tests.rs`, `--features oracle-tests`), `μ`, single
draws on RLRsim's own `χ²` values, the simulated null, the θ = 0 value, and
the observed statistic and p-value against frozen RLRsim and R references,
with the Dyestuff2 p-value a registered oracle defect. Every band is in
`validation/grid/tol.R`.

## Validation

The accuracy grid (`validation/grid/`) fits each Gaussian cell on the same CSV
with three of the four pinned oracles — lme4, glmmTMB and MixedModels.jl
(GLMMadaptive fits only non-Gaussian cells) — and with `glmm`. The REML
deviance gates hard against the best converged oracle on the cell; β and
varcomp std-devs (relative `1e-3`) and the LMM `se` (relative `1e-3`) are
compared against the nearest oracle, and a difference beyond the band passes
only once it is registered in `validation/grid/divergences.json`. The in-crate
oracle tier (`cargo test --features oracle-tests`) checks the frozen goldens
at the same bands, with the REML loglik at absolute `2e-6`. The committed data
plus the reference results are frozen and never regenerated to absorb a
disagreement. The rung manifest (`validation/manifest.json`) carries 49
datasets. The core Gaussian LMM rungs:

| Rung | Dataset | Structure | Path exercised |
|---|---|---|---|
| 1 | Dyestuff | single random intercept | NoZ, balanced-collapse shortcut |
| 2 | sleepstudy | intercept + correlated slope (`q_p = 2`) | NoZ, general elimination |
| 3 | Penicillin | crossed factors | NoZ, crossed tail |
| 4 | Pastes | nested factor | NoZ, nested family block |
| 7 | sim_slope_extra | slope-carrying crossed extra | Sparse kernel |

Further Gaussian rungs in the corpus (Machines `q = 3`, Oats real nesting, cake
interaction grouping, sim_three_level, sim_max_q_slope at the `q = 8`
`MAX_PRIMARY_Q` boundary, sim_unbalanced_nested, sim_nested_crossed_mix) are
landed and green — they exercise the same kernels through the same gates.

**ML.** The rungs above are REML fits. The ML criterion is checked in two
places. The frozen lmerTest `REML = FALSE` references
(`validation/goldens/inference/lmertest/`, 26 models plus 6 per-term `anova`
twins) carry lme4's ML deviance, and on glmm's own θ̂ the ML deviance agrees
with it to 1.5e-9 relative (glmm is lower on the largest gap,
`sim_max_q_slope`, by 5.6e-6 deviance units, and never above it by more than
6e-10 units); β, the SEs and σ agree to 1.2e-5, 6.9e-5 and 6.7e-6 relative, the
gaps that the θ̂ differences at each engine's optimizer tolerance leave. At
lme4's own θ̂ the deviance agrees to 7.2e-12. On the accuracy grid 129 of the
130 Gaussian mixed cells have an ML twin (tagged `ml`), which lme4, glmmTMB,
MixedModels.jl and lmerTest fit with their own ML switch; `run.sh --ml` adds
the twins to a `--fast` or `--timed` run, and a full run fits them.

## How the other engines fit an LMM

All three engines that fit LMMs share Doug Bates' formulation: the relative
Cholesky `Λ_θ`, the profiled deviance with β and σ² eliminated analytically,
and an optimiser over θ alone — derivative-free in lme4 and MixedModels.jl,
and in `glmm` everywhere except the per-group route, where BFGS uses the
analytic gradient. The differences are defaults, optimiser and linear
algebra, not objective. (GLMMadaptive does not appear on this page — it
targets non-Gaussian GLMMs and defers Gaussian LMMs to nlme/lme4.)

| | lme4 (`lmer`) | MixedModels.jl | `glmm` |
|---|---|---|---|
| Criterion default | REML (ML switch) | **ML** (REML switch) | REML (ML switch: `FitOptions::reml = Some(false)`) |
| Optimiser | BOBYQA via nloptwrap (default) | NEWUOA via NLopt (v5.0.0 default; θ unconstrained, Λ canonicalised to non-negative diagonals post-fit; BOBYQA kept for scalar RE) | BFGS on the analytic gradient where the per-group route is armed (slopes on the primary only, `n_θ ≥ 3`); BOBYQA (PRIMA) elsewhere and as its polish/fallback, tuned `npt`/ρ schedule |
| Linear algebra per eval | sparse Cholesky of `ΛᵀZᵀZΛ + I` (CHOLMOD), Z materialised | blocked/amalgamated Cholesky, Z materialised | dense path: **no Z at all** — sufficient statistics + family-block elimination, with a closed-form collapse for balanced single-intercept designs; sparse path: Schur-block Cholesky (AMD sparse tail) |
| Singular fit | fits, `isSingular` warns | fits, flags | pins diagonal components ≤ `1e-4` to exact `0`, still `converged`, sets `Diagnostics::singular`/`Diagnostics::pinned` |
| Optimiser cap-out | warns, returns last point | warns, returns last point | returns the best finite point, `converged: false`, `Diagnostics::boundary == Boundary::NoOptimum` (the same on the dense and the sparse kernel, since `fit_lmm` sets it once with no kernel branch); the Python and R packages raise a `search_limit` warning there |
| BLUPs / `ranef` | yes | yes | yes — `Fit::ranef`, recovered once at θ̂ by back-substitution on converged fits (`lmm_view_to_fit` → `assemble_ranef_sparse`) |

The rows that matter in practice: the **criterion default** (comparing `glmm`
to MixedModels.jl at defaults differs by REML-vs-ML variance-component bias,
not by a bug: set `REML=true` on the Julia side, or fit `glmm` with
`reml = Some(false)`, to match), and the
**singular-fit reporting** (the information lme4 puts in a warning, `glmm`
puts in flags a caller must read; the estimate itself is the same pinned-zero
fit all engines return). The no-Z sufficient-statistics evaluation is why
refit loops are cheap: each dense θ-evaluation works on per-cluster Grams, so
its cost scales with the cluster count rather than the row count. The full
list of differences from the other engines, with justification, is in
[`glmm-design.md`](glmm-design.md).

## References

- Bates, D., Mächler, M., Bolker, B. & Walker, S. (2015). Fitting Linear
  Mixed-Effects Models Using lme4. *Journal of Statistical Software*, 67(1),
  1–48. — the relative-Cholesky `Λ_θ` parameterization, the profiled REML
  objective, and the singular-fit conventions this page follows.
- Bates, D. M. & DebRoy, S. (2004). Linear mixed models and penalized least
  squares. *Journal of Multivariate Analysis*, 91(1), 1–17. — the penalized
  least-squares system the QR kernel factors.
- Bates, D. et al. *MixedModels.jl* (Julia package). — the second reference
  engine; same profiled objective, ML default; NEWUOA over unconstrained θ
  since v5.0.0 (BOBYQA retained for scalar RE).
- Crainiceanu, C. M. & Ruppert, D. (2004). Likelihood ratio tests in linear
  mixed models with one variance component. *Journal of the Royal Statistical
  Society: Series B (Statistical Methodology)*, 66(1), 165–185. The spectral
  representation of the RLRT's finite-sample null that
  [Exact RLRT for one random intercept](#exact-rlrt-for-one-random-intercept)
  simulates.
- Fai, A. H.-T. & Cornelius, P. L. (1996). Approximate F-tests of multiple
  degree of freedom hypotheses in generalized least squares analyses of
  unbalanced split-plot experiments. *Journal of Statistical Computation and
  Simulation*, 54(4), 363–378. The multi-df F test's denominator df from
  per-direction Satterthwaite df, which lmerTest's `contestMD` follows.
- Giesbrecht, F. G. & Burns, J. C. (1985). Two-stage analysis based on a
  mixed model: large-sample asymptotic theory and small-sample simulation
  results. *Biometrics*, 41(2), 477–486. The Satterthwaite df of a fixed-effect
  contrast in a mixed model, through the covariance of the variance
  parameters.
- Golub, G. H. & Van Loan, C. F. (2013). *Matrix Computations*, 4th ed.
  Johns Hopkins University Press. §5.1–5.3 — Givens rotations and the
  accuracy of QR least squares behind the QR kernel.
- Henderson, H. V. & Searle, S. R. (1981). On deriving the inverse of a sum
  of matrices. *SIAM Review*, 23(1), 53–60. — the Woodbury forms behind the
  per-group regression route.
- Kuznetsova, A., Brockhoff, P. B. & Christensen, R. H. B. (2017). lmerTest
  package: Tests in linear mixed effects models. *Journal of Statistical
  Software*, 82(13), 1–26. The `summary()`, `contest()` and `anova()` df the
  Satterthwaite pass reproduces, and the reference engine it is gated
  against.
- Phipson, B. & Smyth, G. K. (2010). Permutation p-values should never be
  zero: calculating exact p-values when permutations are randomly drawn.
  *Statistical Applications in Genetics and Molecular Biology*, 9(1),
  Article 39. The Monte Carlo p-value `(1 + #{T_b ≥ t})/(nsim + 1)` of the
  exact RLRT.
- Powell, M. J. D. (2009). *The BOBYQA algorithm for bound constrained
  optimization without derivatives*. Report DAMTP 2009/NA06, University of
  Cambridge. — the θ optimizer; the `npt` bounds cited in the schedule table
  are Powell's.
- Satterthwaite, F. E. (1946). An approximate distribution of estimates of
  variance components. *Biometrics Bulletin*, 2(6), 110–114. The approximate
  degrees of freedom of a linear combination of variance estimates, behind
  every df of [Satterthwaite degrees of freedom](#satterthwaite-degrees-of-freedom).
- Scheipl, F., Greven, S. & Küchenhoff, H. (2008). Size and power of tests
  for a zero random effect variance or polynomial regression in additive and
  linear mixed models. *Computational Statistics & Data Analysis*, 52(7),
  3283–3299. The RLRsim package, whose `exactRLRT` the exact RLRT is compared
  against and whose λ grid it uses.
