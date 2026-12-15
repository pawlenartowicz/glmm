#!/usr/bin/env Rscript
# lmerTest's own error on the Satterthwaite df of the gate-1 rows that sit
# closest to their band at lme4's theta-hat (`gate1_at_lme4_theta` in
# glmm-rs/src/lmm/satterthwaite_tests.rs, exact route). For each reference the
# script:
#   1. refits as validation/tools/goldens_lmertest.R does and prints the
#      distance of contest1D's df to the frozen value (`repro`, ~1e-15);
#   2. recomputes vcov_varpar and Jac_list at numDeriv steps 4 and 1/4 times
#      the default (r = 4) on the generator's devfun and prints the larger
#      move of the df from the default setting (`fd sweep`); the frozen
#      `df_second` covers steps 2 and 1/2 only;
#   3. refits lme4 with nloptwrap at xtol_abs 1e-14, ftol_abs 1e-15, stops
#      unless the optimizer reports convergence (code 0, no lme4 message) and
#      the criterion did not go up, prints the criterion's drop, and prints the
#      move of lmerTest's df from the frozen value (`lme4 stop`): the error
#      lme4's stopping point leaves in lmerTest's (theta, sigma) coordinates;
#      and the refit's df gap to glmm's exact pass (`tight gap`);
#   4. prints the frozen value's gap to glmm's exact pass at the frozen
#      theta-hat (`gap`), the frozen spread (`spread`), and glmm's own one
#      Newton step df move (`nonstat`), both copied from the gate's GATE1 lines;
#   5. prints the reference's own error, `fd sweep + lme4 stop` rounded up to
#      three significant digits (`ref_err`): `DF_LMERTEST_REF_REL` in
#      satterthwaite_tests.rs copies these values; change together.
# Nothing here reads glmm at run time; the glmm values are copied below.
#
# R must be at validation/grid/versions.json's `R` pin, or the run stops.
# Needs lme4, lmerTest, numDeriv, jsonlite. Run from the repository root:
#   Rscript validation/tools/prep/lmertest_df_reference_error.R

suite_dir <- normalizePath(file.path(dirname(sub(
  "--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
local({
  grid_dir <- file.path(suite_dir, "grid")
  source(file.path(grid_dir, "engines", "versions.R"), local = TRUE)
  V <- grid_versions(grid_dir)
  if (!identical(norm_version(getRversion()), norm_version(V[["R"]])))
    stop(sprintf("R version mismatch: grid/versions.json pins %s, running %s",
                 V[["R"]], getRversion()), call. = FALSE)
})
suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
})
cat(R.version.string, " lme4", format(packageVersion("lme4")), " lmerTest",
    format(packageVersion("lmerTest")), "\n")

# glmm's exact-pass df at the frozen theta-hat and its `nonstat`, per coefficient.
REFS <- list(
  list(name = "lmertest_sim_dynrange_lmm", data = "data/simulated/sim_dynrange_lmm.csv",
       factors = "g", glmm = c(22.9999908000045, 22.999990798533144, 974.0000030679627),
       nonstat = c(1.84e-7, 1.84e-7, 1.45e-9)),
  list(name = "lmertest_sim_dynrange_lmm_ml", data = "data/simulated/sim_dynrange_lmm.csv",
       factors = "g", glmm = c(25.00001105056956, 25.000011049117404, 974.9999963166782),
       nonstat = c(6.56e-7, 6.56e-7, 5.61e-9)),
  list(name = "lmertest_sleepstudy", data = "data/empirical/sleepstudy.csv",
       factors = "Subject", glmm = c(16.99972612281622, 17.000000680195587),
       nonstat = c(1.59e-5, 3.33e-7)))
FD_DEFAULT <- list(hessian_d = 0.1, jacobian_d = 1e-4, r = 4)
TIGHT <- lmerControl(optimizer = "nloptwrap", optCtrl = list(
  xtol_abs = 1e-14, ftol_abs = 1e-15, xtol_rel = 0, ftol_rel = 0, maxeval = 1e5))

# As goldens_lmertest.R's fd_inputs.
fd_inputs <- function(varpar, devfun, reml, p, s) {
  h <- numDeriv::hessian(func = lmerTest:::devfun_vp, x = varpar,
                         method.args = list(d = s$hessian_d, r = s$r),
                         devfun = devfun, reml = reml)
  e <- eigen(h, symmetric = TRUE)
  pos <- e$values > 1e-8
  h_inv <- e$vectors[, pos, drop = FALSE] %*% diag(1 / e$values[pos], nrow = sum(pos)) %*%
    t(e$vectors[, pos, drop = FALSE])
  jac <- numDeriv::jacobian(func = lmerTest:::get_covbeta, x = varpar,
                            method.args = list(d = s$jacobian_d, r = s$r), devfun = devfun)
  list(vcov_varpar = 2 * h_inv,
       Jac_list = lapply(seq_len(ncol(jac)), function(i) array(jac[, i], dim = rep(p, 2))))
}
coef_df <- function(m) {
  p <- length(m@beta)
  vapply(seq_len(p), function(i) {
    e <- numeric(p)
    e[i] <- 1
    lmerTest::contest1D(m, e)$df
  }, 0)
}
rel <- function(a, b) abs(a - b) / abs(b)
# x > 0 rounded up to three significant digits, printed as R reads it back.
up3 <- function(x) {
  u <- 10^(floor(log10(x)) - 2)
  sprintf("%.2e", ceiling(x / u) * u)
}

for (ref in REFS) {
  j <- jsonlite::fromJSON(file.path(suite_dir, "goldens", "inference", "lmertest",
                                    paste0(ref$name, ".json")))
  d <- read.csv(file.path(suite_dir, ref$data), stringsAsFactors = FALSE)
  for (f in ref$factors) d[[f]] <- factor(d[[f]])
  args <- list(formula = stats::as.formula(j$r_formula), data = d, REML = j$reml)
  m <- suppressWarnings(do.call(lmerTest::lmer, args))
  devfun <- suppressWarnings(do.call(lme4::lmer, c(args, list(
    devFunOnly = TRUE, control = lme4::lmerControl(check.rankX = "silent.drop.cols")))))
  frozen <- unlist(j$df)
  p <- length(m@beta)
  varpar <- lmerTest:::getVarPar(m)
  df_at <- function(k) {
    s <- list(hessian_d = FD_DEFAULT$hessian_d * 2^k,
              jacobian_d = FD_DEFAULT$jacobian_d * 2^k, r = FD_DEFAULT$r)
    fd <- fd_inputs(varpar, devfun, j$reml, p, s)
    m2 <- m
    m2@vcov_varpar <- fd$vcov_varpar
    m2@Jac_list <- fd$Jac_list
    coef_df(m2)
  }
  base <- df_at(0)
  fd_sweep <- apply(abs(sapply(c(-2, 2), df_at) - base) / base, 1, max)
  m_tight <- do.call(lmerTest::lmer, c(args, list(control = TIGHT)))
  conv <- m_tight@optinfo$conv
  if (conv$opt != 0 || length(conv$lme4$messages) > 0)
    stop(sprintf("%s: the tight refit did not converge (code %s: %s)", ref$name, conv$opt,
                 paste(conv$lme4$messages, collapse = "; ")), call. = FALSE)
  crit <- function(fit) -2 * as.numeric(logLik(fit))
  drop <- crit(m) - crit(m_tight)
  if (drop < 0)
    stop(sprintf("%s: the tight refit's criterion is %.3e higher", ref$name, -drop),
         call. = FALSE)
  tight <- coef_df(m_tight)
  stop_move <- rel(tight, frozen)
  second <- matrix(unlist(j$df_second), nrow = p)
  spread <- apply(abs(second - frozen) / frozen, 1, max)
  cat(ref$name, sprintf(" tight refit: code %d, criterion %.3e lower\n", conv$opt, drop))
  for (i in seq_len(p)) {
    cat(sprintf(paste0("  %-12s repro %.1e  default-setting repro %.1e  gap %.2e  ",
                       "spread %.2e  nonstat %.2e  fd sweep %.2e  lme4 stop %.2e  ",
                       "tight gap %.2e  ref_err %s\n"),
                j$coef_names[i], rel(coef_df(m)[i], frozen[i]), rel(base[i], frozen[i]),
                rel(frozen[i], ref$glmm[i]), spread[i], ref$nonstat[i], fd_sweep[i],
                stop_move[i], rel(tight[i], ref$glmm[i]), up3(fd_sweep[i] + stop_move[i])))
  }
}
