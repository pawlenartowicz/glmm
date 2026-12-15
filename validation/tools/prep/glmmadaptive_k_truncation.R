#!/usr/bin/env Rscript
# GLMMadaptive's own quadrature truncation on the six vector-RE AGQ goldens
# (`validation/goldens/sim_*_slope*_agq_k*.json`): the reference error of the
# `GA_K*_*` constants in glmm-rs/tests/oracle_support/mod.rs.
#
# Each golden is GLMMadaptive's fit at its k. The script refits each one at its
# own k (`repro`, the distance to the frozen values: the refit is the
# reference) and at k = 25 with `goldens_agq.R`'s tightened controls, and
# prints per golden and quantity max |frozen - k25|: relative on beta,
# se_hessian and the SDs, absolute on the correlations. The constants in
# mod.rs are the largest of these per k and quantity, printed last by name at
# full digits.
#
# Needs GLMMadaptive and jsonlite. Run from the repository root:
#   Rscript validation/tools/prep/glmmadaptive_k_truncation.R

suite_dir <- normalizePath(file.path(dirname(sub(
  "--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
suppressMessages({
  library(GLMMadaptive)
  library(jsonlite)
})
cat(R.version.string, " GLMMadaptive", as.character(packageVersion("GLMMadaptive")), "\n")

manifest <- fromJSON(file.path(suite_dir, "manifest.json"), simplifyDataFrame = FALSE)
specs <- Filter(function(s) identical(s$oracle, "GLMMadaptive"), manifest$m3_goldens)
ctrl <- list(iter_EM = 300, iter_qN_outer = 60,
             tol1 = 1e-8, tol2 = 1e-10, tol3 = 1e-12, update_GH_every = 1)
fam <- function(s) switch(s$family, binomial = binomial(link = s$link),
                          poisson = poisson(link = s$link))

quantities <- function(m) {
  D <- m$D
  list(beta = unname(fixef(m)),
       se_hessian = unname(sqrt(diag(vcov(m, parm = "fixed-effects")))),
       stddev = unname(sqrt(diag(D))),
       corr = unname(cov2cor(D)[lower.tri(D)]))
}
frozen_of <- function(g) {
  vc <- g$estimates$varcomp[[1]]
  corr <- matrix(unlist(vc$corr), length(vc$stddev))
  list(beta = unlist(g$estimates$beta), se_hessian = unlist(g$estimates$se_hessian),
       stddev = unlist(vc$stddev), corr = corr[lower.tri(corr)])
}
gap <- function(q, a, b) if (q == "corr") max(abs(a - b)) else max(abs(a - b) / abs(b))

k25_of <- list()
constant <- list()
suffix <- c(beta = "BETA_REL", se_hessian = "SE_HESSIAN_REL", stddev = "STDDEV_REL",
            corr = "CORR_ABS")
for (s in specs) {
  df <- read.csv(file.path(suite_dir, "data", "simulated", paste0(s$data, ".csv")))
  for (f in unlist(s$factors)) df[[f]] <- factor(df[[f]])
  fit_at <- function(k) mixed_model(fixed = as.formula(s$ma_fixed),
                                    random = as.formula(s$ma_random), data = df,
                                    family = fam(s), nAGQ = k, control = ctrl)
  frozen <- frozen_of(fromJSON(file.path(suite_dir, "goldens", paste0(s$name, ".json")),
                               simplifyDataFrame = FALSE))
  own <- quantities(fit_at(as.integer(s$nagq)))
  if (is.null(k25_of[[s$data]])) k25_of[[s$data]] <- quantities(fit_at(25L))
  k25 <- k25_of[[s$data]]
  for (q in names(frozen)) {
    trunc <- gap(q, frozen[[q]], k25[[q]])
    cat(sprintf("%-28s k=%-2d %-10s repro %.3e  frozen-k25 %.17g\n", s$name,
                as.integer(s$nagq), q, gap(q, own[[q]], frozen[[q]]), trunc))
    key <- sprintf("GA_K%d_%s", as.integer(s$nagq), suffix[[q]])
    constant[[key]] <- max(constant[[key]], trunc)
  }
}
for (key in sort(names(constant))) cat(sprintf("%s %.17g\n", key, constant[[key]]))
