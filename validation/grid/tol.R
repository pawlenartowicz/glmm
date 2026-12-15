TOL <- list(
  # The bands of the gates, by class. glmm-rs/src/fit/common_tests.rs holds the
  # Rust class constants and glmm-rs/tests/oracle_support/class.rs their
  # integration-test copies; each names its entry here. Change together.
  #
  # beta_se  SEARCH with an SE, against an external engine: |delta beta| in units
  #          of glmm's own SE (se_hessian, else se_rx). 0.01 SE moves a z or t by
  #          0.01, which changes no conclusion. Mirrors SE_FRAC.
  beta_se         = 0.01,
  # beta_se_own  SEARCH with an SE, glmm against another glmm fit: 0.0001 SE.
  #          Mirrors SE_FRAC_OWN.
  beta_se_own     = 1e-4,
  # stddev_rel, se_rel, se_hessian_rel  SEARCH with no SE, relative: 0.1% of an
  #          SD or an SE changes no conclusion, and a wrong SE formula misses by
  #          more. Mirrors NO_SE_REL.
  stddev_rel      = 1e-3,
  se_rel          = 1e-3,
  se_hessian_rel  = 1e-3,
  # corr_abs  SEARCH with no SE, for a correlation: 1e-3 absolute, since a
  #          relative difference has no meaning near zero. A band, not a floor.
  corr_abs        = 1e-3,

  # glmm (Rust) against its Python and R ports, gate 4. EXACT: each port drives
  # the same kernel with the same lowering and a deterministic optimizer, and
  # Rust, Python and R all write shortest-round-trip f64, so every gated
  # quantity is bit-identical and a miss is a wiring bug. Mirrors EXACT_REL.
  port_rel        = 1e-10,

  # Absolute floor below which `rel_max` stops asking a RELATIVE question. Same
  # defect `agq_corr_abs` below addresses -- a relative difference has no
  # meaning once both sides are at zero -- but reached from the other direction:
  # there the whole quantity lives near zero, here a single coordinate does.
  #
  # The case: glmm PINS a variance component to a hard 0.0 while an oracle's
  # optimizer stops on its own residue (1e-5-ish). Both engines say "this
  # component is zero"; `rel_max`'s 1e-12 denominator floor scores it exactly
  # 1.0, and no residue is small enough to escape -- shrinking the oracle's
  # residue shrinks the denominator with it. Two fixtures were already built
  # AROUND this rather than through it: sim_binomial_zerosd's seed is frozen on
  # a draw where BOTH engines return bit-exact 0.0 (tools/prep/gen_large_theta_data.R),
  # and fit_glmm_binomial_zerosd_is_pinned asserts bit-equality instead of a
  # band (src/fit/glmm_tests.rs). Both stay as they are -- they assert something
  # stronger than this floor and lose nothing by it.
  #
  # MEASURED (2026-08-06) over the answer-agreement campaign's 510 cells, every
  # stddev coordinate where both engines sit under 1e-2: 16 coordinates spanning
  # 1.06e-5 .. 9.06e-3, with the pairwise DIFFERENCE at 4.92e-4 or below on ten
  # of them and 1.90e-3 .. 9.06e-3 on the rest. 1e-3 = ceil-to-one-significant-
  # figure(2 x 4.92e-4). It is deliberately the CONSERVATIVE cut of that
  # spread: the four coordinates between 1.9e-3 and 9.1e-3 keep failing,
  # because nothing yet says whether they are residue or a real disagreement.
  # The largest genuine disagreement in that campaign
  # (lmm_q4sx2_g300p20_bal_lowsnr: glmm 0.62484 against lme4's exact 0.0)
  # clears this floor by 600x.
  #
  # Gates on the COORDINATE'S OWN MAGNITUDE (the larger of the two sides), never
  # on the difference. That distinction is the whole constant: a floor on the
  # difference reads "1e-3 apart is close enough", which on an O(1) quantity IS
  # the relative band and leaves the gate unable to fail. A floor on the
  # magnitude reads "this coordinate is zero in both engines", which touches
  # nothing that carries signal. Exempting a coordinate can only turn a fail
  # into a pass, so raising this is relaxing every band at once. beta on a
  # Laplace cell is read in SE units (beta_se) and takes no floor.
  near_zero_abs   = 1e-3,

  # sd_boundary_abs  the near-zero floor of a stddev comparison between two fits at
  # the same optimum (aligned deviances within dev_eps; runs.R::sd_floor): an SD
  # below it on both sides scores 0. The deviance is flat in a near-zero SD, so
  # equal deviances with different tiny SDs say the data do not determine them.
  # near_zero_abs above stays the floor of every other comparison, and of a stddev
  # comparison whose fits sit at different optima.
  # Rule: ceil1(2 x the largest such residue). MEASURED (2026-10-27) on the kept
  # 0.7.0 run, every SD glmm pins to exactly 0 where glmmTMB, at glmm's optimum,
  # leaves a residue: 3.72e-03 on gami_q2d_g3000p20_bal_base (glmm's deviance
  # 2.0e-05 the lower), then 2.15e-03 (gami_nest2), 2.03e-03 (gami_nest3) and
  # 1.06e-03 (gami_cross6), all g3000 Gamma-identity cells; ceil1(7.44e-03) = 8e-03.
  sd_boundary_abs = 8e-03,

  # The grid's AGQ cells against GLMMadaptive at the same k (runs.R, band_for):
  # another quadrature of the same model, so the class band plus the two
  # engines' k-truncation errors; beta is relative here, not in SE units. glmm
  # runs the same adaptive Gauss-Hermite rule at the same k, so its truncation
  # is taken to be GLMMadaptive's: NO_SE_REL + 2 * GA_k. GA_k is GLMMadaptive's
  # own error, max |q_k - q_25| over the vector-RE AGQ goldens
  # (tools/prep/glmmadaptive_k_truncation.R); every AGQ cell of the grid is at
  # k = 7. Mirrors tol::agq_bands and GA_K7_* in
  # glmm-rs/tests/oracle_support/mod.rs; change together.
  agq_beta_rel       = 1e-3 + 2 * 0.0010023047249049135,
  agq_stddev_rel     = 1e-3 + 2 * 0.0005868160064159473,
  agq_corr_abs       = 1e-3 + 2 * 0.001266195925029981,  # ABSOLUTE: correlations near 0 break relative
  agq_se_hessian_rel = 1e-3 + 2 * 0.01170192247800572,

  # ── the deviance gate and the truth gate ────────────────────────────────────
  # `tol_for` STOPS on an NA rather than gating against it: a band of NA
  # compares false and would turn every gate that reads it into a silent pass,
  # which is the one failure mode a tolerance table must not have.
  #
  # dev_eps  DEVIANCE: converged deviances on the same objective, absolute.
  #          Near the optimum delta dev ~ z^2, so 0.01 SE in deviance terms is
  #          1e-4. dev_band() below adds the round-off floor 1e-11 x |dev|. It is
  #          also the grid's one "same optimum" cut: a parameter reference
  #          (compare.R at_glmm_optimum), gate 5's no-ref test and sd_floor
  #          (runs.R) read it through dev_band. Mirrors DEV_ABS.
  dev_eps     = 1e-4,
  # dev_eps_agq_vec  glmm's OWN deviance on a vector-AGQ cell (nagq > 1 with more
  #          than one random effect per group; every such grid cell has a centered
  #          continuous slope), against a reference whose quadrature grid sits
  #          elsewhere. A product Gauss-Hermite grid is not rotation-invariant
  #          (dev_align.R, ga_rule_dev) and glmm places it in the coordinates of
  #          the standardized design, so a change in how the design is
  #          standardized moves this deviance by the quadrature difference at the
  #          same optimum. It is the band for comparing a glmm run cell by cell
  #          with an earlier glmm run on these cells; every other cell keeps
  #          dev_eps there. Gate 1 does not read it: against GLMMadaptive it scores
  #          glmm's point under GLMMadaptive's own rule, and on the cells where
  #          that rule evaluates, glmm sits 2.0e-07 to 7.1e-07 below GLMMadaptive
  #          on both kept runs named below, inside dev_eps.
  #          Rule: ceil1(10 x max benign |Delta dev|) over the 8 vector-AGQ
  #          cells, benign = beta/se/stddev in band against GLMMadaptive.
  #          Measured between two glmm runs that standardize the design
  #          differently (slopes centered or not):
  #          4.307e-05 on binb_q2s_g3000p20_bal_base_agq7 (beta 1.3e-05,
  #          se_hessian 2.1e-04, stddev 5.3e-05 from GLMMadaptive); the other
  #          seven gaml_q2s_g60p5 +8.0e-06, nb_q2s_g3000p20 -3.2e-06,
  #          pois_q2s_g3000p20 +3.5e-07, the rest below 6e-08. Two runs with
  #          the same standardization differ by at most 6.3e-10 on these cells.
  dev_eps_agq_vec = 5e-04,
  # dev_big  a convention-mismatch constant, not a fit difference. It must sit
  #          far above the benign |Delta dev| spread and far below the smallest
  #          real convention constant. Both edges measured 2026-09-22: the
  #          benign spread tops out at 3.8e-06 on the pilot, and the nAGQ saturated
  #          deficit -- a real convention constant -- is 5729.45 deviance units
  #          on pois_int1_g3000p20_bal_base_agq7, where lme4's reported logLik
  #          plus the saturated term lands 5.2e-08 from GLMMadaptive's. The two
  #          AGQ cells the pilot itself carries are Bernoulli, where that term is
  #          identically zero and measures nothing, which is why the deficit was
  #          taken on a Poisson AGQ cell. 0.5 stays clear of both ends, the
  #          argument the 48-rung corpus also settled on.
  dev_big     = 0.5,
  # truth_floor  below this |truth| the truth-gate error is ABSOLUTE, not
  #          relative. Sized from the deliberate near-zero coordinates the grid
  #          generates: the `nearzero` regime sets a true RE sd to 0.02 and
  #          `boundary` sets one to exactly 0.
  #          Rule: ceil1(2 x max |truth| over those coordinates). Measured
  #          2026-09-22 over the pilot: 2 such coordinates, spanning 0 .. 0.02,
  #          one of them exactly zero, so ceil1(2 x 0.02) = 0.04.
  #          NOTE this is NOT near_zero_abs: that is a round-off floor for the
  #          cross-engine gate and is far too small for a nearzero cell.
  truth_floor = 0.04,
  # ci_ref_rel  the saved-reference check, tests/grid_reference.rs: the `fast`
  #          cells refitted by the test build against the kept glmm run. On the
  #          anchor (x86_64 Linux, where the kept run is fitted) the run is a pin
  #          and every parameter is EXACT, this band, on the scale 1 + |ref|.
  #          On any other target the parameters take the SEARCH bands (beta_se,
  #          and NO_SE_REL relative for the rest, a correlation on the scale 1). Deviance and log-likelihood take the
  #          DEVIANCE band on every target. Mirrors EXACT_REL through PARAM_REL
  #          in tests/grid_reference.rs.
  ci_ref_rel  = 1e-10,
  # coef_df_rel  compare.R gate 5: glmm's per-coefficient Satterthwaite df
  #          against lmerTest's on the Gaussian LMM cells, by rel_max_by_coef.
  #          SEARCH with no SE: the df moves with theta-hat, which the two
  #          engines share only to their optimizers' tolerance. Mirrors
  #          NO_SE_REL.
  coef_df_rel = 1e-3
)

# ── truth-error band, per family ─────────────────────────────────────────────
# glmm fails a family when err_glmm > err_best + band. The band is TWICE THE
# STANDARD ERROR OF THE MEAN of the paired per-cell difference
# err_glmm(cell) - err_best(cell), both engines on the same data. The pairing is
# what makes it a band about the glmm-versus-oracle gap rather than about the
# spread between a 60-row and a 30000-row cell.
#
# MEASURED on the full grid (compare.R --dev-floor, kept 0.7.0 run).
# The largest best-oracle 2*SEM per family, over groups with n >= 2:
# binomial 1.70e-04 (agq / beta, n = 13), gamma 2.18e-04 (agq / corr, n = 2),
# gaussian 1.06e-05 (laplace / stddev, n = 214), negativebinomial 1.89e-05
# (laplace / corr, n = 46), poisson 1.49e-04 (agq / stddev, n = 3). Bands at
# ceil1 of those fail gate 3 on negativebinomial agq / corr and poisson agq / corr,
# one vector-AGQ cell each, where no SEM exists and glmm sits 2e-05 and 4.5e-04
# above GLMMadaptive (the quadrature-grid placement of dev_align.R's ga_rule_dev).
# A per-family band cannot cover a one-cell group, so the pilot bands below stay
# until the rule says what such a group is read against.
#
# MEASURED ON THE PILOT, 2026-09-22. The gate reads one band per family but
# fires per (family, arm, quantity) group, so a family's band is the LARGEST
# best-oracle 2*SEM over its own groups -- anything smaller would leave a group
# the band does not cover. A family with fewer than 4 paired cells takes the
# POOLED across-family figure instead, because a 2- or 3-cell SEM is not a band:
# pooling the 48 best-oracle paired differences over every group gives
# sd = 7.8443e-03, 2*SEM = 2.2645e-03, ceil1 = 3e-03.
TOL_TRUTH_BAND <- list(
  # largest group 1.4867e-03 (stddev vs glmmTMB, n = 3; the beta group has n = 4,
  # which is what qualifies the family for its own band)
  gaussian = 2e-03,
  # largest group 7.2409e-03 (beta vs glmmTMB, n = 13)
  binomial = 8e-03,
  # pooled: the pilot's poisson groups reach n = 3. Its own largest group is
  # 2.1466e-06, three orders tighter, so this band is loose for poisson.
  poisson = 3e-03,
  # pooled: the pilot's gamma groups reach n = 2. Its own largest group is
  # 1.4382e-02, so this band is TIGHTER than gamma's measured spread.
  gamma = 3e-03,
  # pooled: the pilot's negativebinomial groups reach n = 2 (own largest
  # 1.8987e-02, so this band is tighter than the measured spread).
  negativebinomial = 3e-03,
  # pooled, and NOT measured on this family: the pilot's one inverse-Gaussian
  # cell carries a truth vector but no seed, so the truth gate skips it and
  # there is no paired difference to take a SEM from.
  inversegaussian = 3e-03
)

# The band for one quantity. `cell_id` names the cell asking, so every call site
# reads the same way. An unknown `quantity` stops -- a typo would otherwise gate
# against NULL and silently pass -- and so does an unmeasured band: NA compares
# false, so gating against it passes everything.
tol_for <- function(cell_id, quantity) {
  band <- TOL[[quantity]]
  if (is.null(band)) stop(sprintf("tol_for: no such tolerance `%s`", quantity))
  if (is.na(band))
    stop(sprintf(paste0("tol_for: TOL$%s has not been measured yet. Its comment in ",
                        "grid/tol.R names the run that measures it; write the number ",
                        "there with its measurement."),
                 quantity))
  band
}

# The DEVIANCE band at deviance `dev`: dev_eps, or 1e-11 x |dev| when that is
# larger, since round-off grows with |dev| (1.9e-12 relative measured at |dev|
# about 1.6e10). An NA or NULL `dev` gives dev_eps. Mirrors dev_band in
# glmm-rs/tests/oracle_support/class.rs and src/fit/common_tests.rs.
dev_band <- function(cell_id, dev) {
  max(tol_for(cell_id, "dev_eps"), 1e-11 * abs(as.numeric(dev)), na.rm = TRUE)
}

# ── inference ────────────────────────────────────────────────────────────────
# The bands of the inference tests (df, p-values, test statistics), which fall in
# three classes:
#   fit-free arithmetic  a formula evaluated on frozen inputs: a hard band, and
#                        no registry entry excuses a miss.
#   end-to-end           a fit compared with a frozen reference under
#                        goldens/inference/: a miss passes only under an
#                        'oracle-tier' entry of divergences.json whose `cell` is
#                        the reference's name and whose `quantities` list the
#                        quantity's own label (`df`, `p_value`, `lrt`, `f` or
#                        `confint` end to end; `df_at_lme4`, `dendf_at_lme4` or
#                        `f_at_lme4` for gate 1 at lme4's theta-hat). Each driver
#                        reads only the entries under its labels.
#   Monte Carlo          seeded draws: the band comes from a DKW or binomial
#                        standard error.
# Each band enters here with its class and its derivation; a reference's own
# error enters with its measurement.
# "Gate N" in this list is the inference tier's: 1 df and F against lmerTest,
# 2 the contest layer's arithmetic, 3 step stability, 4 dense against sparse.
# compare.R's grid gates (TOL above; its gate 5 is coef_df_rel) are numbered apart.
# A SEPARATE LIST FROM TOL: `tol_for` never reads it, so no grid gate can pick
# up an inference band. Mirrored in tests/oracle_support/mod.rs::tol for the
# integration gates and, for a gate on a crate-private item, beside the in-crate
# test that reads it. Change together.
# Monte Carlo band: a seeded estimate against its expected value, in units of
# its standard error (binomial for a rate or coverage, sampling for an estimate
# against its generating truth). Every k * SE Monte Carlo check of the crate and
# of the R port reads this one value. Why 4.5: it keeps the family-wise error of
# all of them near 1%. The calibration tier's 4416 level and coverage checks
# expect 0.014 chance failures at their declared margins (exact binomial tails),
# and the other ~90 checks add 6.8e-6 each (two-sided normal), about 1.5% in
# all. The DKW and KS bands set their own alpha. Mirrors MC_SE_K in
# src/fit/common_tests.rs and glmm-r/tests/testthat/helper-bands.R; change
# together.
MC_SE_K <- 4.5

TOL_INFERENCE <- list(
  # Floor of lmerTest's own FD spread in the per-coefficient Satterthwaite df
  # (end-to-end class; the gate at lme4's theta-hat, whose per-coefficient band
  # is the route's class band, EXACT on the exact pass and SEARCH with no SE on
  # the value route, plus max(spread, floor) + nonstat + lmerTest's measured own
  # error: `band` in src/lmm/satterthwaite_tests.rs).
  # The spread is |df - df_second| / df,
  # the larger of the two settings, read from each reference's frozen `df` and
  # `df_second` (goldens/inference/lmertest/, tools/goldens_lmertest.R: the df
  # recomputed after vcov_varpar and Jac_list are re-derived at numDeriv Hessian
  # d = 0.05 and 0.2, Jacobian d = 5e-5 and 2e-4, r = 4, around lmerTest's
  # d = 0.1 and 1e-4). MEASURED (2026-10-11) over the 52 lmertest references (142
  # coefficients): maximum 2.96e-6 on lmertest_sim_dynrange_lmm_ml, (Intercept);
  # REML maximum 7.56e-7 on lmertest_sim_dynrange_lmm, u; every fixture other
  # than sim_dynrange_lmm at or below 1.5e-7 (lmertest_sim_unbalanced_nested_ml).
  # 1e-6 is a set floor, not derived from the spread: a fixture above it carries
  # its own spread in its band. nonstat = |df(theta0) - df(theta0 - H_p^+ g)|,
  # theta0 lme4's theta-hat mapped to the kernel, is the df's move over one
  # Newton step toward glmm's stationary point. Gated in
  # src/lmm/satterthwaite_tests.rs (gate1_at_lme4_theta, per coefficient,
  # registry quantity `df_at_lme4`), which holds the Rust copy, and
  # src/formula/hypotheses_oracle_tests.rs (the per-term DenDF,
  # `dendf_at_lme4`, the spread read from `DenDF_second`). Its own
  # labels keep an end-to-end `df` or `f` entry from excusing a miss here. MEASURED (2026-10-11, pawel,
  # x86_64) over the 26 REML per-coefficient references (71 coefficients): worst
  # |df - df_lmerTest| / df_lmerTest 9.10e-6 (lmertest_sim_dynrange_lmm, u; band
  # 2.73e-5) and 8.83e-6 (lmertest_sim_nested_crossed_mix, (Intercept); band
  # 2.80e-5), every other reference at or below 1.88e-6
  # (lmertest_sim_wide_crossed, (Intercept)); nonstat up to 2.99e-4
  # (lmertest_Machines, MachineC, where the df error is 5.4e-8). Per-term rows
  # (8 REML references, Type III and II): DenDF worst 1.25e-6
  # (lmertest_anova_sleepstudy, Days), F worst 1.3e-12. These are the value
  # route's. The exact pass, MEASURED (2026-11-21, pawel, x86_64) on the 26 REML
  # references (71 coefficients): worst 1.18e-6 (lmertest_sim_dynrange_lmm, u),
  # at its band 1.18e-6 (spread 7.56e-7 under the floor, nonstat 1.84e-7), and
  # 9.97e-7 against 1.33e-6 (lmertest_sleepstudy, Days); on the 26 ML references
  # worst 3.50e-6 (lmertest_sim_max_q_slope_ml, x3), the closest to its band
  # 2.28e-6 against 3.62e-6 (lmertest_sim_dynrange_lmm_ml, (Intercept)). The
  # sleepstudy gap lies outside the crate's derivatives: the exact pass and the
  # value route agree there once Richardson removes the value route's
  # truncation, and lmerTest's df does not move across its numDeriv settings
  # (spread 1.36e-8). The gap is the reference's own error: lmerTest's df at an
  # lme4 refit with `xtol_abs` 1e-14 moves by it, and the per-reference table
  # `DF_LMERTEST_REF_REL` (validation/tools/prep/lmertest_df_reference_error.R)
  # carries it. Per-term rows
  # on the exact pass: DenDF worst 9.97e-7 (lmertest_anova_sleepstudy, Days;
  # band 1.33e-6) under REML and 2.96e-6 (lmertest_anova_sleepstudy_ml, Days)
  # under ML, F worst 1.8e-13.
  df_lmertest_floor_rel = 1e-6,
  # Contest layer, fit-free (gate 2, src/inference/contest_tests.rs): the
  # crate's contest1D, contestMD and get_Fstat_ddf, fed lmerTest's frozen beta,
  # vcov_beta, vcov_varpar and Jac_list (and the frozen L for contestMD),
  # against lmerTest's own estimate, std error, df, t, F, DenDF and p and the
  # get_Fstat_ddf case table. The same arithmetic on the same inputs with no
  # search on either side, so every output is EXACT (assert_exact, EXACT_REL in
  # src/fit/common_tests.rs), the p-values too: each comes from the same frozen
  # statistic and df as lmerTest's. contestMD's DenDF depends on the
  # eigenvectors of L C L', whose error is about eps * d1 / gap, so every frozen
  # L has a relative eigen-gap of at least 1e-4 (about 2e-12 at that gap). A
  # frozen p of exactly 0 (an underflow) passes only on an exact 0.
  contest_rel = 1e-10,
  contest_p_rel = 1e-10,
  contest_md_rel = 1e-10,
  # Gate 1 end to end (end-to-end class, registry quantity `df`, and `f` for the
  # per-term F): glmm's per-coefficient Satterthwaite df at its own theta-hat
  # against lmerTest's (tests/inference_oracle.rs::lmertest_end_to_end), and the
  # per-term DenDF and F end to end (src/formula/hypotheses_oracle_tests.rs,
  # at NO_SE_REL in glmm-rs/src/fit/common_tests.rs). df moves with theta-hat as the SE does, and
  # the two engines agree on theta-hat only to their optimizers' tolerance, so the
  # band is the cross-engine LMM SE band. MEASURED (2026-10-11, pawel, x86_64)
  # over the 26 REML per-coefficient references (71 coefficients): maximum
  # 2.96e-4 (lmertest_Machines, MachineC; its df at lme4's theta-hat agrees to
  # 5.4e-8, so the gap is the two theta-hats'), every other reference at or below
  # 1.64e-4 (lmertest_sim_wide_crossed, (Intercept)). Per-term rows: DenDF
  # maximum 2.91e-4 and F 1.18e-4 (lmertest_anova_Machines, Machine). Each fit
  # takes the derivative route its kernel takes, the exact pass on all 26;
  # RE-MEASURED (2026-11-21, pawel, x86_64) on it: maximum unchanged at 2.96e-4
  # (lmertest_Machines), every other reference at or below 1.64e-4
  # (lmertest_sim_wide_crossed).
  df_e2e_rel = TOL$se_rel,
  # Gate 1's interval comparison (end-to-end class, registry quantity
  # `confint`): the bounds beta-hat -/+ qt(1 - (1 - level)/2, df) * SE at glmm's
  # own theta-hat against lmerTest's contest1D(m, L, confint = TRUE) lower and
  # upper (tests/inference_oracle.rs::lmertest_confint). Each bound's difference
  # is measured in units of lmerTest's interval width, since a bound may sit near
  # 0, where a difference relative to the bound has no fixed scale. A bound moves
  # by d(beta) + q d(SE) + SE d(q); over the width 2 q SE each term is half a
  # relative move of beta (on the SE scale), of SE or of q. With beta at 0.01 SE
  # and SE and df at se_rel: 0.01 / (2 x 1.96) + se_rel / 2 + se_rel / 2 = 3.6e-3
  # (q >= 1.96, |d ln q / d ln df| <= 1), rounded up. MEASURED (2026-10-11, pawel, x86_64)
  # over the same 71 coefficients: maximum 8.61e-5 (lmertest_Machines,
  # MachineB), every other reference at or below 2.61e-5 (lmertest_Penicillin).
  # On the scale of the bound itself the maximum is 6.14e-4 (the same bound,
  # 1.74 against a width of 12.4). RE-MEASURED (2026-11-21, pawel, x86_64) with
  # each fit on the exact pass: maximum 8.60e-5 (lmertest_Machines), every other
  # reference at or below 2.59e-5 (lmertest_Penicillin).
  confint_rel = 5e-3,
  # Exact RLRT, the design eigenvalues (hard: no registry entry excuses a miss).
  # glmm's normalized nonzero eigenvalues of Z'P0Z, from a (1 | g) fit's design
  # summary, against RLRsim's frozen `mu` (goldens/inference/rlrt/,
  # tools/goldens_rlrt.R), with the same count below 1e-10
  # (src/inference/rlrt_oracle_tests.rs::rlrt_mu_matches_rlrsim). Both routes
  # give the eigenvalues of one symmetric matrix, so the band is EXACT, per
  # value on the scale of the largest. Mirrors EXACT_REL in
  # src/fit/common_tests.rs; change together.
  rlrt_mu_rel = 1e-10,
  # Exact RLRT, the grid kernel against RLRsim's paired draws (hard: no
  # registry entry excuses a miss). RLRsim's frozen `mu` (zeros kept), grid and
  # per-draw `Chi1` and `ChiK` fed to glmm's profile, RLRsim's first-decrease
  # rule applied to it, against RLRsim's `res` within
  # rlrt_paired_rel * max(1, |res|), and the 1-based index equal to `lambdaind`
  # (src/inference/rlrt_oracle_tests.rs::paired_profile_matches_rlrsim). The
  # same arithmetic on the same inputs, so the band is EXACT, on a scale of at
  # least 1 since a draw's `res` can sit at 0. Mirrors EXACT_REL in
  # src/fit/common_tests.rs; change together.
  rlrt_paired_rel = 1e-10,
  # Exact RLRT, the simulated null against RLRsim's frozen null (Monte Carlo).
  # Per RLRsim reference, glmm's null at B = 1e5 draws (seed 20261021 + the
  # entry's index among the manifest's rlrt entries) against RLRsim's 1e5
  # (src/inference/rlrt_oracle_tests.rs::ks_null_matches_rlrsim, which reads the
  # Rust copies in src/inference/rlrt_refs.rs::bands): the two-sample KS
  # distance within rlrt_ks_coef * sqrt((B + B_ref) / (B * B_ref)), the
  # asymptotic critical value at alpha = 0.001 (0.0087 at 1e5 against 1e5; the
  # atom at zero makes the KS conservative), and the mass at zero within
  # rlrt_zero_mass_se pooled two-proportion standard errors. MEASURED
  # (2026-10-12, pawel, x86_64) over the six RLRsim references: worst KS
  # 4.90e-3, 56% of the band (rlrt_cake), every other reference at or below
  # 4.04e-3 (rlrt_large_k); worst mass-at-zero gap 1.77 standard errors
  # (rlrt_cake), every other reference at or below 1.34 (rlrt_few_unbal).
  rlrt_ks_coef = 1.95,
  rlrt_zero_mass_se = MC_SE_K,
  # Exact RLRT, the observed statistic against RLRsim's (gate 5,
  # registry-backed, quantity `rlrt`). glmm's statistic, 2 (l_R1 - l_R0) from
  # the (1 | g) fit and the OLS fit made with reml = TRUE, against RLRsim's
  # frozen statistic, absolute (src/inference/rlrt_oracle_tests.rs::
  # rlrt_observed_matches_rlrsim, which reads the Rust copy in
  # src/inference/rlrt_refs.rs::bands). A likelihood-ratio statistic, the
  # difference of two REML deviances, so the sum of their DEVIANCE bands, as
  # lrt_abs below.
  rlrt_stat_abs = 2 * TOL$dev_eps,
  # Exact RLRT, gate 1's fit-free part (Monte Carlo): on four balanced
  # intercept-only designs, (K, J) = (6, 5), (3, 4), (4, 5) and (10, 3) with
  # seeds 20261011 to 20261014, glmm's null at B = 1e5 against the one-way
  # ANOVA F test, of which the RLRT is a function there: |ECDF(g(F_q)) - q|
  # at the F quantiles above the atom, and the mass at zero against
  # P(F <= 1), each within the DKW band sqrt(log(2 / alpha) / (2 B)) at
  # alpha = rlrt_dkw_alpha, 6.165e-3 at B = 1e5
  # (src/inference/rlrt_tests.rs::balanced_null_matches_anova_f, which reads
  # the Rust copy in src/inference/rlrt_refs.rs::bands). MEASURED
  # (2026-10-12, pawel, x86_64): worst 1.76e-3, 29% of the band (the mass at
  # zero of (K, J) = (10, 3)); every quantile gap at or below 1.48e-3.
  rlrt_dkw_alpha = 1e-3,
  # Exact RLRT, the simulated p-value (Monte Carlo): within rlrt_p_se
  # binomial standard errors plus 1 / (B + 1), the p-value's own floor, at
  # B = 1e5. Against RLRsim's frozen p (gate 6, registry-backed, quantity
  # `p_value`; src/inference/rlrt_oracle_tests.rs::rlrt_observed_matches_rlrsim,
  # seed 20261021 + the entry's index among the manifest's rlrt entries), the
  # standard error of two independent nulls, sqrt(2 p (1 - p) / B) with p
  # RLRsim's, so where RLRsim's p is 0 the band is 1 / (B + 1) and glmm's p
  # must be exactly 1 / (B + 1). Against Dyestuff's exact F-test p (gate 1,
  # hard; src/inference/rlrt_tests.rs::rlrt_dyestuff_p_matches_anova_f, seed
  # 20261015), sqrt(p (1 - p) / B) with p the F test's. Both read the Rust copy
  # in src/inference/rlrt_refs.rs::bands. MEASURED (2026-10-12, pawel, x86_64):
  # against RLRsim, worst 39% of the band (rlrt_few_unbal, 2.540e-3 against
  # 2.170e-3), rlrt_dyestuff 9% (4.380e-3 against 4.260e-3); rlrt_sleepstudy,
  # rlrt_cake and rlrt_large_k at exactly 1 / (B + 1) against RLRsim's 0;
  # rlrt_dyestuff2 exactly 1 against RLRsim's 0.4392, the registered oracle
  # defect (|1 - 0.4392| / 0.4392 = 1.2769). Against the F test, 8% of the
  # band (4.470e-3 against 4.398e-3).
  rlrt_p_se = MC_SE_K,
  # Exact RLRT, gate 7, the level at nominal alpha (Monte Carlo, feature
  # montecarlo-tests). On three designs under H0, the X and groups of
  # rlrt_dyestuff, rlrt_few_unbal and rlrt_cake with y iid N(0, 1), R = 2000
  # datasets each (seeds 20261051 to 20261053), every statistic against one
  # null of B = 1e5 draws per design (seeds 20261041 to 20261043): the
  # rejection rate at alpha in {0.01, 0.05, 0.10} within
  # rlrt_level_se * sqrt(alpha (1 - alpha) / R_kept) of alpha, R_kept the
  # datasets kept (R less those whose (1 | g) fit did not converge or whose
  # statistic is NaN, at most 1%), +-0.0219 at alpha = 0.05 with all R kept
  # (src/inference/rlrt_montecarlo_tests.rs::level_rejection_rates, which reads
  # the Rust copy in src/inference/rlrt_refs.rs::bands). The shared null's own
  # error at B = 1e5 adds at most sqrt(alpha (1 - alpha) / B), about 7e-4 at
  # alpha = 0.05. The study runs at release.
  rlrt_level_se = MC_SE_K,
  # The REML log-likelihood at theta = 0 against R (gates 5 and 11, hard): the
  # OLS fit made with reml = TRUE against the frozen logLik(lm, REML = TRUE) on
  # every rlrt reference, the weighted rlrt_reml0_weighted included
  # (src/inference/rlrt_oracle_tests.rs::ols_reml_loglik_matches_lm_reml).
  # Both sides evaluate one closed form with no search, so the band is EXACT,
  # relative (assert_exact, EXACT_REL in src/fit/common_tests.rs).
  reml0_loglik_rel = 1e-10,
  # The model comparisons end to end (end-to-end class, registry quantities
  # `lrt`, `p_value`, `f`): every pair of goldens/inference/anova/ and every
  # ranova row (full formula against the row's reduced one), both sides fitted
  # by glmm and compared through formula::anova::compare
  # (tests/inference_oracle.rs::anova_pairs). The deviance gate is read first,
  # per side, on -2 logLik from the frozen `logLik`: glmm at most the deviance
  # band (dev_band in tests/oracle_support/class.rs) above it. MEASURED
  # (2026-10-12, pawel, x86_64) over 48 sides: worst |gap| 1.30e-5
  # (anova_glmm_pair_grouseticks, glmm below lme4 on both sides by 1.30e-5 and
  # 1.15e-5), every other side at or below 1.6e-7. Two pairs are not read
  # against their own logLik: anova_glmm_vs_glm_sim_nb's glmer.nb side is read
  # against the glmmTMB fit of the same model (goldens/sim_nb_glmm_tmb.json; gap
  # -1.2e-9), since glmer.nb maximises another objective (lme4's reported
  # deviance 0.0243 below glmm's, the goldens tier's registered sim_nb_glmm
  # entries); the Gamma GLM pair, whose reference is a Wald F, has no deviance
  # gate (R's logLik of a weighted Gamma glm multiplies each log-density by its
  # weight and takes phi as the mean deviance: -358.999 against glmm's
  # precision-weight maximum -330.523, which R reproduces by optimising
  # sum(dgamma(y, w / phi, scale = mu phi / w, log = TRUE)) over phi).
  # The statistic, absolute: twice dev_eps (DEV_ABS), the sum of
  # the two sides' bands (assert_lr_close in src/fit/common_tests.rs, LRT_ABS in
  # tests/oracle_support/mod.rs). MEASURED (2026-10-12, pawel, x86_64) over the 22
  # likelihood-ratio rows: worst 1.49e-6 (anova_glmm_pair_grouseticks), every
  # other row at or below 1.5e-7 (anova_glmm_pair_sim_binomial_slope1);
  # anova_glmm_vs_glm_sim_nb 2.43e-2 (glmm's statistic the smaller), the
  # registered objective gap above. anova_ml_pair_sleepstudy_fixed, whose
  # smaller model Reaction ~ 1 + (Days | Subject) has a random slope whose
  # variable is no fixed term: MEASURED (2026-10-26, pawel, x86_64) 2.472e-8.
  lrt_abs = 2 * TOL$dev_eps,
  # The likelihood-ratio p-value against the one the entry's `reference` names
  # (p_chisq or p_mixture; none on the two rows inside the exact test's
  # envelope, whose p is gated against RLRsim above), relative. lrt_abs carried
  # through the tail: |d ln p| = h dT, h = -d ln p / dT read in R off the frozen
  # statistic and reference of each gated row: maximum 0.848
  # (anova_ranova_pastes, row 1: T = 0.658, the mixture with k = 0), every other
  # row at or below 0.577. 0.848 x lrt_abs = 1.7e-4, rounded up: 2e-4. MEASURED
  # (2026-10-12, pawel) over 20 rows: worst 7.60e-7
  # (anova_glmm_pair_grouseticks); anova_glmm_vs_glm_sim_nb 1.26e-2, registered.
  lr_p_rel = 2e-4,
  # The per-term likelihood-ratio rows' p-value against the frozen afex, car
  # and car-containment glmer tables (tests/inference_oracle.rs::
  # anova_lrt_rows, the lrt_terms references), relative. The rule of
  # lr_p_rel: lrt_abs carried through the tail, |d ln p| = h dT with
  # h = dchisq(T, df) / pchisq(T, df, lower.tail = FALSE) at each gated row's
  # frozen statistic. These rows hold null-term statistics near 0 on 1 df,
  # where the tail is steep: maximum 7.046 (anova_lrt2_glm_sim_factorial_bern
  # and anova_lrt3_glm_sim_factorial_bern, row x: T = 0.00352), then 3.180
  # (the GLMM x rows, T = 0.0195), 2.877 (anova_lrt3_glmm_sim_factorial_bern,
  # h), 2.445 (anova_lrt2car_glmm_sim_factorial_bern, h), 1.192 and 1.081 (the
  # GLM h rows), every other row at or below 0.51. 7.046 x lrt_abs = 1.41e-3,
  # rounded up: 2e-3. lr_p_rel stays for its own readers (h at or below
  # 0.848). MEASURED (2026-10-13, pawel, x86_64) over the 22 rows of the 8
  # gated references: p worst 7.60e-7 (anova_lrt3_glmm_grouseticks and
  # anova_lrt2_glmm_grouseticks, cHEIGHT); the statistic, read against lrt_abs
  # by the same gate, worst 1.49e-6 (the same rows); the GLM rows at or below
  # 2e-13 on both.
  lt_lr_p_rel = 2e-3,
  # A bound of a profile-likelihood interval (Fit::profile_intervals) against
  # lme4's confint(m, method = "profile") on the ML refit, hard (no registry
  # quantity), in units of lme4's interval width, as confint_rel reads an
  # interval. A bound is a point of the ML deviance surface, located as the
  # estimate is, so the band is the std-dev band; lme4's interpolation of its
  # profile by a spline adds its own error inside it. A bound lme4 puts at
  # exactly 0 (an SD estimated at 0) must come back exactly 0. Before the
  # bounds, the ML deviance the profiles start from: glmm's at most lme4's
  # deviance(refitML(m)) plus the deviance band. The coefficient rows of an entry with
  # beta_method "offset_refit" come from the generator's ML refits with the
  # coefficient held through an offset and are gated the same
  # (tests/inference_oracle.rs::profile_intervals, 4 references, 19 rows).
  # MEASURED (2026-10-29, mac-m4, aarch64): profile_sleepstudy worst 2.80e-5
  # (cor_Days.(Intercept)|Subject, upper); profile_penicillin 1.72e-5
  # (sd_(Intercept)|sample, lower); profile_lmm_slope_weighted 1.31e-5
  # (cor_x.(Intercept)|g, upper) on its lme4-profile rows and 1.15e-8 (x,
  # lower) on its offset-refit rows; profile_dyestuff2 2.72e-4 ((Intercept),
  # lower; the SD's lower bound 0 on both sides). That last is lme4's spline:
  # profile(m, delta.cutoff = 1/32) moves lme4's bounds to 4.312842 and
  # 7.018358, and the offset refits put the roots at 4.3128375 and 7.0183625,
  # where glmm's are (4.3128375 and 7.0183625). Every other bound at or below
  # 2.80e-5; the ML deviance gaps at most 1.8e-10.
  profile_ci_rel = TOL$stddev_rel
)

# Max relative difference over two aligned numeric vectors; NA on length mismatch
# so it shows up as a hard failure rather than a silently-recycled false pass.
#
# Coordinates whose own magnitude (the larger of the two sides) is at or below
# TOL$near_zero_abs score 0 rather than a ratio: see that constant for why a
# relative question stops having an answer down there, and for the measurement
# the cut was sized from. Pass
# `atol = 0` to get the pure relative metric back -- the port gate does, because
# TOL$port_rel is an EXACT band and an absolute grace of 1e-3 would swallow the
# entire wiring bug it exists to catch.
rel_max <- function(x, y, atol = TOL$near_zero_abs) {
  if (length(x) != length(y)) return(NA_real_)
  # A coordinate that is NULL ON BOTH SIDES is not a comparison, so it is dropped
  # rather than poisoning the whole vector: a rank-deficient fit records the
  # aliased column it dropped as null, in the same position on every engine, and
  # max() over an NA reports the entire vector as non-comparable. Null on ONE side
  # only is a genuine shape disagreement and still returns NA, and a vector that
  # is null on both sides in every position has nothing left to compare.
  both_null <- is.na(x) & is.na(y)
  if (any(both_null)) {
    if (all(both_null)) return(NA_real_)
    x <- x[!both_null]; y <- y[!both_null]
  }
  s <- pmax(abs(x), abs(y), 1e-12)
  max(ifelse(s <= atol, 0, abs(x - y) / s))
}

# The port gate's metric: same kernel on both sides, so the honest expectation is
# bit-identity and TOL$port_rel is an EXACT band. Any absolute
# grace would launder a wiring bug into a pass, so this one keeps the pure ratio.
# compare.R's two port blocks call this and nothing else -- change together.
port_rel_max <- function(x, y) rel_max(x, y, atol = 0)

# Tolerant of a torn LAST line only (the kill -9 watchdog can truncate the line
# being written), so a run killed mid-write still yields every complete record
# before the tear, with a warning naming the dropped line. Any other unparseable
# line stops: it is a record an engine wrote wrongly (a bare NaN, say), and
# dropping it would take its cell out of every gate without a word.
# Namespaced fromJSON so this file works when sourced on its own, without a
# caller that has already attached jsonlite.
read_jsonl <- function(path) {
  lines <- readLines(path); lines <- lines[nzchar(lines)]
  recs <- list()
  bad <- integer(0)
  for (i in seq_along(lines)) {
    rec <- tryCatch(jsonlite::fromJSON(lines[[i]], simplifyVector = TRUE), error = function(e) NULL)
    if (is.null(rec)) bad <- c(bad, i) else recs[[length(recs) + 1L]] <- rec
  }
  if (length(bad)) {
    if (any(bad < length(lines)))
      stop(sprintf("%s: %d unparseable line(s) before the last (non-empty line %s)", path,
                   sum(bad < length(lines)), paste(bad[bad < length(lines)], collapse = ", ")),
           call. = FALSE)
    warning(sprintf("%s: dropped 1 unparseable line, the last (a torn write)", path),
            call. = FALSE)
  }
  setNames(recs, vapply(recs, `[[`, "", "cell"))
}

# Manifest cells keyed by cell id. simplifyDataFrame = FALSE keeps `cells` a
# list of per-cell lists, so `cell$family` etc. read off one cell; the default
# would collapse the array into a data.frame.
grid_cells_by_id <- function(path) {
  m <- jsonlite::fromJSON(path, simplifyDataFrame = FALSE)
  setNames(m$cells, vapply(m$cells, `[[`, "", "cell"))
}

# ONE SPELLING for a grouping factor's name, and the key every varcomp block is
# ordered and paired by. An interaction grouping is written three ways across the
# engines -- glmm `g1:g2`, lme4 and glmmTMB `g2:g1`, MixedModels `g1 & g2` -- and
# the same factors in any order are the same grouping, so the label is split on
# `:` and `&`, each factor trimmed, then sorted and rejoined with `:`. Without it
# a sort on the raw label puts the same two blocks in opposite orders on the two
# sides (measured on Oats, Pastes, Arabidopsis, cake and six sim_* cells), and a
# positional comparison then reads one engine's first block against the other's
# second.
canon_group <- function(x) {
  vapply(strsplit(x, "[:&]"),
         function(parts) paste(sort(trimws(parts)), collapse = ":"), "")
}

# varcomp -> stddev vector and off-diagonal correlations, flattened across
# grouping factors in CANONICAL NAME order (the deterministic join key; glmm
# records g1,g2,..., an oracle the same factors under its own spelling).
# Positional alignment within a group is the term order both engines emit
# ((Intercept), slope, ...), which varcomp_keys checks.
stddevs_of <- function(rec) {
  vc <- rec$varcomp
  if (is.null(vc) || length(vc) == 0) return(numeric(0))
  if (is.data.frame(vc)) vc <- lapply(seq_len(nrow(vc)), function(i) as.list(vc[i, ]))
  vc <- vc[order(canon_group(vapply(vc, function(g) g$group, "")))]
  unlist(lapply(vc, function(g) as.numeric(unlist(g$stddev))))
}

# The join key stddevs_of and corrs_of flatten against: one entry per grouping
# factor in canonical name order, each carrying that group's term names with the
# cosmetic label formatting removed (MixedModels writes a contrast `Machine: B`
# where glmm writes `MachineB`). Two records whose keys differ are describing
# different covariance blocks, or the same blocks with different terms in them, so
# their flattened vectors are not comparable coordinate by coordinate even when
# they are the same length.
varcomp_keys <- function(rec) {
  vc <- rec$varcomp
  if (is.null(vc) || length(vc) == 0) return(character(0))
  if (is.data.frame(vc)) vc <- lapply(seq_len(nrow(vc)), function(i) as.list(vc[i, ]))
  groups <- canon_group(vapply(vc, function(g) g$group, ""))
  vc <- vc[order(groups)]; groups <- sort(groups)
  paste(groups, vapply(vc, function(g)
    paste(norm_coef(unlist(g$terms)), collapse = ","), ""), sep = "|")
}

# Off-diagonal correlations (upper triangle) flattened across groups, in the same
# canonical name order. Scalar groups ([[1]]) contribute nothing.
corrs_of <- function(rec) {
  vc <- rec$varcomp
  if (is.null(vc) || length(vc) == 0) return(numeric(0))
  if (is.data.frame(vc)) vc <- lapply(seq_len(nrow(vc)), function(i) as.list(vc[i, ]))
  vc <- vc[order(canon_group(vapply(vc, function(g) g$group, "")))]
  unlist(lapply(vc, function(g) {
    m <- g$corr
    if (is.null(m)) return(numeric(0))
    # After the data.frame round-trip above, corr is a length-1 LIST wrapping
    # the k x k matrix; as.matrix on that gives a 1x1 list-matrix and the
    # nrow<2 guard silently drops every correlation. Unwrap first.
    if (is.list(m)) m <- m[[1]]
    m <- as.matrix(m); if (nrow(m) < 2) return(numeric(0))
    m[upper.tri(m)]
  }))
}
